from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def resolve_mamba_backend(
    backend: str, device: torch.device
) -> type[nn.Module] | None:
    if backend not in ("auto", "official", "torch"):
        raise ValueError(f"Unknown Mamba backend: {backend!r}")
    if backend == "torch":
        return None
    if torch.device(device).type != "cuda":
        if backend == "official":
            raise ValueError("The official Mamba backend requires a CUDA device.")
        return None

    try:
        from mamba_ssm import Mamba
    except Exception as exc:
        if backend == "official":
            raise RuntimeError("Could not import the official Mamba backend.") from exc
        return None
    return Mamba


class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        norm = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (norm * self.weight.float()).to(x.dtype)


class MambaSSM(nn.Module):
    def __init__(self, d_model: int, d_state: int, d_conv: int, expand: int):
        super().__init__()
        self.d_state = d_state
        self.d_inner = expand * d_model
        self.dt_rank = math.ceil(d_model / 16)

        self.in_proj = nn.Linear(d_model, 2 * self.d_inner, bias=False)
        self.conv1d = nn.Conv1d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            kernel_size=d_conv,
            groups=self.d_inner,
            padding=d_conv - 1,
            bias=True,
        )
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)

        A = torch.arange(1, d_state + 1, dtype=torch.float32).repeat(self.d_inner, 1)
        self.A_log = nn.Parameter(torch.log(A))
        self.D = nn.Parameter(torch.ones(self.d_inner))
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    def _selective_scan(
        self,
        u: torch.Tensor,
        delta: torch.Tensor,
        A: torch.Tensor,
        B: torch.Tensor,
        C: torch.Tensor,
        D: torch.Tensor,
    ) -> torch.Tensor:
        batch, _, inner_dim = u.shape
        deltaA = torch.exp(delta.unsqueeze(-1) * A)
        deltaB_u = delta.unsqueeze(-1) * B.unsqueeze(2) * u.unsqueeze(-1)

        h = torch.zeros(batch, inner_dim, A.shape[1], device=u.device, dtype=u.dtype)
        outputs = []
        for step_A, step_B_u, step_C in zip(
            deltaA.unbind(1), deltaB_u.unbind(1), C.unbind(1)
        ):
            h = step_A * h + step_B_u
            outputs.append(torch.einsum("bdn,bn->bd", h, step_C))
        return torch.stack(outputs, dim=1) + u * D

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=x.device.type, enabled=False):
            return self._forward_fp32(x.float()).to(x.dtype)

    def _forward_fp32(self, x: torch.Tensor) -> torch.Tensor:
        length = x.shape[1]
        x_in, res = self.in_proj(x).chunk(2, dim=-1)
        x_in = x_in.transpose(1, 2)
        x_in = self.conv1d(x_in)[..., :length]
        x_in = F.silu(x_in.transpose(1, 2))

        A = -torch.exp(self.A_log.float())
        delta, B, C = torch.split(
            self.x_proj(x_in), [self.dt_rank, self.d_state, self.d_state], dim=-1
        )
        delta = F.softplus(self.dt_proj(delta))

        y = self._selective_scan(x_in, delta, A, B, C, self.D)
        return self.out_proj(y * F.silu(res))


class MambaLayer(nn.Module):
    def __init__(
        self,
        d_model: int,
        d_state: int,
        d_conv: int,
        expand: int,
        official_mamba: type[nn.Module] | None,
    ):
        super().__init__()
        self.norm = RMSNorm(d_model)
        self._official = None
        self.mixer = None
        if official_mamba is None:
            self.mixer = MambaSSM(d_model, d_state, d_conv, expand)
        else:
            self._official = official_mamba(
                d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        normed = self.norm(x)
        mixer = self._official if self._official is not None else self.mixer
        return x + mixer(normed)


class MambaEncoder(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_layers: int,
        d_state: int,
        d_conv: int,
        expand: int,
        official_mamba: type[nn.Module] | None,
    ):
        super().__init__()
        self.layers = nn.ModuleList(
            [
                MambaLayer(d_model, d_state, d_conv, expand, official_mamba)
                for _ in range(n_layers)
            ]
        )
        self.norm = RMSNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return self.norm(x)


class BiMambaEncoder(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_layers: int,
        d_state: int,
        d_conv: int,
        expand: int,
        official_mamba: type[nn.Module] | None,
        ffn_dropout: float,
    ):
        super().__init__()
        self.fwd_layers = nn.ModuleList(
            MambaLayer(d_model, d_state, d_conv, expand, official_mamba)
            for _ in range(n_layers)
        )
        self.bwd_layers = nn.ModuleList(
            MambaLayer(d_model, d_state, d_conv, expand, official_mamba)
            for _ in range(n_layers)
        )
        self.ffn_norms = nn.ModuleList(RMSNorm(d_model) for _ in range(n_layers))
        self.ffns = nn.ModuleList(
            nn.Sequential(
                nn.Linear(d_model, 2 * d_model),
                nn.GELU(),
                nn.Dropout(ffn_dropout),
                nn.Linear(2 * d_model, d_model),
            )
            for _ in range(n_layers)
        )
        self.norm = RMSNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for fwd, bwd, ffn_norm, ffn in zip(
            self.fwd_layers, self.bwd_layers, self.ffn_norms, self.ffns
        ):
            x = fwd(x) + bwd(x.flip(1)).flip(1) - x
            x = x + ffn(ffn_norm(x))
        return self.norm(x)
