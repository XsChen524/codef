from importlib.metadata import PackageNotFoundError, version
import math
from pathlib import Path
import platform
import random
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch
from torch import nn
from tqdm import tqdm

from .data import get_dataloaders
from .models import build_model


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate(model, loader, loss_fn, device):
    model.eval()
    squared_error, absolute_error, count = 0.0, 0.0, 0
    losses = []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        prediction = model(x)
        losses.append(loss_fn(prediction, y).item())
        errors = (prediction - y).cpu().numpy()
        squared_error += np.square(errors).sum(dtype=np.float64).item()
        absolute_error += np.abs(errors).sum(dtype=np.float64).item()
        count += errors.size
    return {
        "mse": squared_error / count,
        "mae": absolute_error / count,
        "loss": float(np.mean(losses)),
    }


def cosine_warmup(optimizer, settings, steps_per_epoch):
    warmup = max(1, round(settings["warmup_epochs"] * steps_per_epoch))
    total_steps = settings["epochs"] * steps_per_epoch

    def factor(step):
        if step < warmup:
            return (step + 1) / warmup
        progress = min(1.0, (step - warmup) / max(1, total_steps - warmup))
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def describe_environment(device, backend, use_amp):
    packages = {"torch": str(torch.__version__), "numpy": np.__version__}
    names = ["pandas", "PyYAML", "tqdm"]
    if backend == "official":
        names += ["mamba-ssm", "causal-conv1d"]
    for name in names:
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None

    return {
        "python": platform.python_version(),
        "platform": platform.system(),
        "packages": packages,
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "cuda": torch.version.cuda,
        "mamba_backend": backend,
        "amp": use_amp,
    }


def train(cfg, device, mamba_backend, checkpoint: Path):
    settings = cfg["train"]
    seed = cfg["experiment"]["seed"]
    started = perf_counter()
    set_seed(seed)
    train_loader, val_loader, test_loader, n_channels = get_dataloaders(cfg)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    model = build_model(cfg, n_channels, device=device, mamba_backend=mamba_backend).to(device)
    print(f"[model] {device} | mamba={model.mamba_backend}", flush=True)
    print(
        f"[data] {n_channels} channels | train={len(train_loader.dataset)} "
        f"val={len(val_loader.dataset)} test={len(test_loader.dataset)}",
        flush=True,
    )

    loss_fn = nn.MSELoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=settings["lr"], weight_decay=settings["weight_decay"]
    )
    schedule = settings.get("lr_scheduler", "halve")
    if schedule not in {"halve", "cosine_warmup"}:
        raise ValueError(f"Unknown learning-rate schedule: {schedule}")
    scheduler = (
        cosine_warmup(optimizer, settings, len(train_loader))
        if schedule == "cosine_warmup"
        else None
    )
    use_amp = settings.get("amp", True) and device.type == "cuda"
    environment = describe_environment(device, model.mamba_backend, use_amp)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    best_loss = float("inf")
    bad_epochs = 0

    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=checkpoint.parent) as tmp:
        candidate = Path(tmp) / checkpoint.name
        for epoch in range(1, settings["epochs"] + 1):
            if scheduler is None:
                lr = settings["lr"] * 0.5 ** (epoch - 1)
                for group in optimizer.param_groups:
                    group["lr"] = lr

            model.train()
            running_loss, steps, skipped = 0.0, 0, 0
            for x, y in tqdm(train_loader, desc=f"epoch {epoch:02d}", leave=False):
                x, y = x.to(device), y.to(device)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, enabled=use_amp):
                    loss = loss_fn(model(x), y)
                if not torch.isfinite(loss):
                    skipped += 1
                    continue
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), settings["grad_clip"])
                scaler.step(optimizer)
                scaler.update()
                if scheduler is not None:
                    scheduler.step()
                running_loss += loss.item()
                steps += 1

            val = evaluate(model, val_loader, loss_fn, device)
            lr = optimizer.param_groups[0]["lr"]
            print(
                f"epoch {epoch:02d} | train_loss={running_loss / max(1, steps):.6f} "
                f"| val_mse={val['mse']:.6f} val_mae={val['mae']:.6f} "
                f"| lr={lr:.2e} | skipped={skipped}",
                flush=True,
            )
            if np.isfinite(val["loss"]) and val["loss"] < best_loss:
                best_loss = val["loss"]
                bad_epochs = 0
                torch.save(
                    {
                        "model_state": model.state_dict(),
                        "config": cfg,
                        "n_channels": n_channels,
                        "environment": environment,
                        "val_metrics": val,
                        "epoch": epoch,
                    },
                    candidate,
                )
            else:
                bad_epochs += 1
                if bad_epochs >= settings["patience"]:
                    break

        if not candidate.is_file():
            raise RuntimeError("Training did not produce a finite validation loss.")
        state = torch.load(candidate, map_location=device, weights_only=True)
        model.load_state_dict(state["model_state"])
        test = evaluate(model, test_loader, loss_fn, device)
        if not all(math.isfinite(metric) for metric in test.values()):
            raise RuntimeError("Test evaluation produced a non-finite metric.")
        candidate.replace(checkpoint)

    print(f"[test] mse={test['mse']:.6f} mae={test['mae']:.6f}", flush=True)
    return {
        "validation": state["val_metrics"],
        "test": test,
        "best_epoch": state["epoch"],
        "epochs_run": epoch,
        "environment": environment,
        "seconds": perf_counter() - started,
        "gpu_peak_allocated_bytes": (
            torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
        ),
    }
