import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, pstdev
from tempfile import mkdtemp

import yaml


ROOT = Path(__file__).resolve().parents[1]


def hash_file(path):
    digest = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_json(path, value):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")
    temporary.replace(path)


def run(dataset: str | None = None) -> None:
    description = f"Run CoDef on {dataset}." if dataset else "Run a CoDef dataset configuration."
    parser = argparse.ArgumentParser(description=description)
    if dataset is None:
        configs = sorted(path.stem for path in (ROOT / "configs").glob("*.yaml"))
        parser.add_argument("dataset", choices=configs)
    parser.add_argument("--horizons", nargs="+", type=int, help="Select horizons from the dataset configuration.")
    parser.add_argument("--seeds", nargs="+", type=int, help="Override the default random seeds.")
    parser.add_argument("--data-path", type=Path, help="Use a data file at another location.")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "checkpoints", help="Directory for run outputs.")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--mamba-backend", choices=("auto", "torch", "official"), default="auto")
    parser.add_argument("--workers", type=int)
    args = parser.parse_args()
    dataset = dataset or args.dataset
    config_path = ROOT / "configs" / f"{dataset}.yaml"
    config_bytes = config_path.read_bytes()
    base = yaml.safe_load(config_bytes)
    supported_horizons = base["data"]["horizons"]
    horizons = args.horizons or supported_horizons
    seeds = args.seeds or base["experiment"]["seeds"]
    if args.workers is not None and args.workers < 0:
        parser.error("--workers must be nonnegative")
    if any(horizon not in supported_horizons for horizon in horizons):
        parser.error(f"{dataset} supports horizons {', '.join(map(str, supported_horizons))}")
    if any(seed < 0 or seed >= 2**32 for seed in seeds):
        parser.error("--seeds must be between 0 and 4294967295")
    if len(set(seeds)) != len(seeds) or len(set(horizons)) != len(horizons):
        parser.error("seeds and horizons must be unique")
    data_path = (args.data_path or ROOT / base["data"]["path"]).expanduser().resolve()
    if not data_path.is_file():
        parser.error(f"Data file not found: {data_path}. See README.md or use --data-path.")
    base["data"]["path"] = str(data_path)
    if args.workers is not None:
        base["train"]["num_workers"] = args.workers

    import torch

    from .train import train

    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    preference = args.device
    if preference == "auto":
        preference = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(preference)
    if args.mamba_backend == "official" and device.type != "cuda":
        parser.error("The official Mamba backend requires a CUDA device")

    provenance = {
        "dataset": dataset,
        "data_file": data_path.name,
        "data_sha256": hash_file(data_path),
        "config_sha256": sha256(config_bytes).hexdigest(),
    }
    output_root = args.output_dir.expanduser().resolve() / dataset
    output_root.mkdir(parents=True, exist_ok=True)
    output = Path(mkdtemp(prefix="run-", dir=output_root))

    print(f"{dataset} | look-back={base['data']['seq_len']} | PyTorch {torch.__version__}", flush=True)
    print(f"Output directory: {output}", flush=True)
    summaries = []
    per_seed = {seed: [] for seed in seeds}
    for horizon in horizons:
        tests = []
        for seed in seeds:
            cfg = deepcopy(base)
            cfg["data"]["pred_len"] = horizon
            cfg["experiment"] = {"seed": seed}
            checkpoint = output / f"H{horizon}_seed{seed}.pt"
            print(f"\n{dataset} | horizon={horizon} | seed={seed}", flush=True)
            result = train(cfg, device, args.mamba_backend, checkpoint)
            result.update(provenance, seed=seed, horizon=horizon, checkpoint=checkpoint.name)
            result["config"] = {**cfg, "data": {**cfg["data"], "path": data_path.name}}
            save_json(checkpoint.with_suffix(".json"), result)
            tests.append(result["test"])
            per_seed[seed].append(result["test"])
        summaries.append({"horizon": horizon, **summarize(tests)})

    averages = [
        {key: mean(test[key] for test in tests) for key in ("mse", "mae")}
        for tests in per_seed.values()
    ]
    average = summarize(averages)
    save_json(output / "summary.json", {
        **provenance,
        "seeds": seeds,
        "horizons": summaries,
        "average": average,
    })

    print("\nHorizon   MSE (mean ± std)     MAE (mean ± std)")
    for row in summaries:
        print_summary(str(row["horizon"]), row)
    print_summary("Average", average)


def summarize(metrics):
    summary = {}
    for name in ("mse", "mae"):
        values = [entry[name] for entry in metrics]
        summary[f"{name}_mean"] = mean(values)
        summary[f"{name}_std"] = pstdev(values)
    return summary


def print_summary(label, row):
    print(
        f"{label:>7}   {row['mse_mean']:.6f} ± {row['mse_std']:.6f}   "
        f"{row['mae_mean']:.6f} ± {row['mae_std']:.6f}"
    )


if __name__ == "__main__":
    run()
