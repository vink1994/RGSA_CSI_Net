"""Composite loss of Eqs. (28)-(31)."""
from __future__ import annotations

import torch
import torch.nn as nn

from .transforms import to_spatial_frequency, to_subcarriers


def correlation(h_hat_sc: torch.Tensor, h_sc: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Per-sample generalised cosine correlation, averaged over subcarriers (Eq. 29).

    Inputs: complex (B, N_t, N_sc). Returns (B,).
    """
    num = (h_hat_sc.conj() * h_sc).sum(1).abs()
    den = h_hat_sc.abs().pow(2).sum(1).sqrt() * h_sc.abs().pow(2).sum(1).sqrt() + eps
    return (num / den).mean(-1)


class CompositeLoss(nn.Module):
    """I = I_rw + lambda1 I_cor + lambda2 I_spe.

    kind='composite' (RGSA-CSI-Net) or 'mse' (WaveCSI-Net's own loss).
    """

    def __init__(self, kappa=1.0, lambda1=0.1, lambda2=0.05, kind="composite", n_fft=257, n_sc=125):
        super().__init__()
        self.kappa, self.l1, self.l2, self.kind = kappa, lambda1, lambda2, kind
        self.n_fft, self.n_sc = n_fft, n_sc

    def forward(self, h_hat, h, rel=None):
        if self.kind == "mse":
            loss = ((h_hat - h) ** 2).mean()
            return loss, {"mse": loss.item()}

        err = h_hat - h  # the 0.5 offsets cancel
        energy = ((h - 0.5) ** 2).flatten(1).sum(1) + 1e-12
        w = 1.0 if rel is None else 1.0 + self.kappa * (1.0 - rel)
        i_rw = ((w * err) ** 2).flatten(1).sum(1).div(energy).mean()  # Eq. (28)

        terms = {"rw": i_rw.item()}
        loss = i_rw
        if self.l1 > 0:
            rho = correlation(to_subcarriers(h_hat, self.n_fft, self.n_sc),
                              to_subcarriers(h, self.n_fft, self.n_sc)).mean()
            i_cor = 1.0 - rho  # Eq. (29)
            loss = loss + self.l1 * i_cor
            terms["cor"] = i_cor.item()
        if self.l2 > 0:
            a = to_spatial_frequency(h_hat, self.n_fft, self.n_sc).abs()
            b = to_spatial_frequency(h, self.n_fft, self.n_sc).abs()
            i_spe = (a - b).abs().mean()  # Eq. (30), mean-normalised L1
            loss = loss + self.l2 * i_spe
            terms["spe"] = i_spe.item()
        return loss, terms
