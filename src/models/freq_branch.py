from __future__ import annotations

from collections.abc import Callable

import torch
import torch.nn as nn


class ComplexLinear(nn.Module):
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.wr = nn.Linear(in_features, out_features)
        self.wi = nn.Linear(in_features, out_features)

    def forward(
        self, xr: torch.Tensor, xi: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        yr = self.wr(xr) - self.wi(xi)
        yi = self.wr(xi) + self.wi(xr)
        return yr, yi


class FreqBranch(nn.Module):
    def __init__(
        self,
        seq_len: int,
        pred_len: int,
        d_model: int,
        *,
        freq_hidden: int,
        dropout: float,
        head_dropout: float,
        sparsity: float,
        backbone: str,
        make_channel_mixer: Callable[[float], nn.Module | None],
    ):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.n_freq = seq_len // 2 + 1
        self.sparsity = float(sparsity)

        if backbone == "fits":
            n_out_freq = (seq_len + pred_len) // 2 + 1
            self.spec_backbone = ComplexLinear(self.n_freq, n_out_freq)
            for linear in (self.spec_backbone.wr, self.spec_backbone.wi):
                nn.init.zeros_(linear.weight)
                nn.init.zeros_(linear.bias)
        elif backbone == "none":
            self.spec_backbone = None
        else:
            raise ValueError(f"Unknown frequency backbone: {backbone!r}")

        self.filter = ComplexLinear(self.n_freq, self.n_freq)
        self.proj = nn.Sequential(
            nn.Linear(2 * self.n_freq, freq_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(freq_hidden, d_model),
        )
        self.norm = nn.LayerNorm(d_model)
        self.channel_mixer = make_channel_mixer(dropout)
        self.head = nn.Sequential(
            nn.Dropout(head_dropout),
            nn.Linear(d_model, pred_len),
        )
        if self.spec_backbone is not None:
            nn.init.zeros_(self.head[-1].weight)
            nn.init.zeros_(self.head[-1].bias)

    def _low_pass_mask(self, device: torch.device) -> torch.Tensor:
        if self.sparsity <= 0.0:
            return torch.ones(self.n_freq, device=device)
        keep = max(1, int(round(self.n_freq * (1.0 - self.sparsity))))
        mask = torch.zeros(self.n_freq, device=device)
        mask[:keep] = 1.0
        return mask

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        xc = x.transpose(1, 2)
        spec = torch.fft.rfft(xc, dim=-1, norm="ortho")
        mask = self._low_pass_mask(x.device)
        xr = spec.real * mask
        xi = spec.imag * mask

        yr, yi = self.filter(xr, xi)
        feat = torch.cat([yr, yi], dim=-1)
        feat = self.norm(self.proj(feat))
        if self.channel_mixer is not None:
            feat = self.channel_mixer(feat)
        y = self.head(feat)

        if self.spec_backbone is not None:
            br, bi = self.spec_backbone(xr, xi)
            full = torch.fft.irfft(
                torch.complex(br.float(), bi.float()),
                n=self.seq_len + self.pred_len,
                dim=-1,
                norm="ortho",
            )
            y = y + full[..., self.seq_len :].to(y.dtype)
        return feat, y
