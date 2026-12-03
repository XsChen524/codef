from __future__ import annotations

import torch
import torch.nn as nn

from .freq_branch import FreqBranch
from .fusion import ForecastFusion
from .mamba_block import BiMambaEncoder, resolve_mamba_backend
from .time_branch import TimeBranch


class CoDef(nn.Module):
    def __init__(
        self,
        seq_len: int,
        pred_len: int,
        n_channels: int,
        *,
        d_model: int,
        time_kernel_size: int,
        time_dropout: float,
        mamba_layers: int,
        mamba_d_state: int,
        mamba_d_conv: int,
        mamba_expand: int,
        freq_hidden: int,
        freq_dropout: float,
        freq_sparsity: float,
        head_dropout: float,
        freq_backbone: str = "none",
        time_encoder: str = "mamba",
        channel_mixer_layers: int = 0,
        mixer_placement: str = "both",
        use_revin: bool = True,
        official_mamba: type[nn.Module] | None = None,
    ):
        super().__init__()
        if mixer_placement not in ("both", "shared"):
            raise ValueError(f"Unknown mixer placement: {mixer_placement!r}")
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.n_channels = n_channels
        self.use_revin = use_revin
        self.mamba_backend = "official" if official_mamba is not None else "torch"

        def make_channel_mixer(dropout: float) -> BiMambaEncoder | None:
            if channel_mixer_layers <= 0:
                return None
            return BiMambaEncoder(
                d_model=d_model,
                n_layers=channel_mixer_layers,
                d_state=mamba_d_state,
                d_conv=mamba_d_conv,
                expand=mamba_expand,
                official_mamba=official_mamba,
                ffn_dropout=dropout,
            )

        self.time_branch = TimeBranch(
            seq_len=seq_len,
            pred_len=pred_len,
            d_model=d_model,
            kernel_size=time_kernel_size,
            dropout=time_dropout,
            head_dropout=head_dropout,
            encoder=time_encoder,
            make_channel_mixer=make_channel_mixer,
            mamba_layers=mamba_layers,
            mamba_d_state=mamba_d_state,
            mamba_d_conv=mamba_d_conv,
            mamba_expand=mamba_expand,
            official_mamba=official_mamba,
        )
        self.freq_branch = FreqBranch(
            seq_len=seq_len,
            pred_len=pred_len,
            d_model=d_model,
            freq_hidden=freq_hidden,
            dropout=freq_dropout,
            head_dropout=head_dropout,
            sparsity=freq_sparsity,
            backbone=freq_backbone,
            make_channel_mixer=make_channel_mixer,
        )
        if mixer_placement == "shared":
            self.freq_branch.channel_mixer = self.time_branch.channel_mixer
        self.fusion = ForecastFusion(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_revin:
            mean = x.mean(dim=1, keepdim=True)
            std = torch.sqrt(x.var(dim=1, keepdim=True, unbiased=False) + 1e-5)
            x_norm = (x - mean) / std
        else:
            mean = torch.zeros_like(x[:, :1])
            std = torch.ones_like(x[:, :1])
            x_norm = x

        time_feat, y_time = self.time_branch(x_norm)
        freq_feat, y_freq = self.freq_branch(x_norm)
        y = self.fusion(time_feat, freq_feat, y_time, y_freq)

        return (mean.transpose(1, 2) + std.transpose(1, 2) * y).transpose(1, 2)


def build_model(
    cfg: dict,
    n_channels: int,
    *,
    device: torch.device,
    mamba_backend: str = "auto",
) -> CoDef:
    data = cfg["data"]
    return CoDef(
        seq_len=data["seq_len"],
        pred_len=data["pred_len"],
        n_channels=n_channels,
        official_mamba=resolve_mamba_backend(mamba_backend, device),
        **cfg["model"],
    )
