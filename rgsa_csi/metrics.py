"""Evaluation metrics: NMSE (Eq. 32), correlation rho (Eq. 29), MRT spectral efficiency (Eq. 33)."""
from __future__ import annotations

import math

import torch

from .losses import correlation
from .transforms import to_complex, to_subcarriers


def nmse_per_sample(h_hat, h):
    """Per-sample NMSE in the angular-delay domain (linear). Equal to the
    spatial-frequency NMSE because the zero-padded DFT is unitary up to scale."""
    err = (to_complex(h_hat) - to_complex(h)).abs().pow(2).flatten(1).sum(1)
    return err / to_complex(h).abs().pow(2).flatten(1).sum(1).clamp_min(1e-20)


def mrt_spectral_efficiency(h_hat_sc, h_sc, snr_db: float):
    """Eq. (33). Channels are normalised per sample so that E_n ||h_n||^2 = N_t.

    Returns (B,) for the reconstructed CSI and (B,) for the perfect-CSI upper bound.
    """
    n_t = h_sc.shape[1]
    p = 10 ** (snr_db / 10)
    scale = n_t / h_sc.abs().pow(2).sum(1).mean(-1, keepdim=True).clamp_min(1e-20)  # (B,1)
    gain = (h_sc.conj() * h_hat_sc).sum(1).abs().pow(2) / h_hat_sc.abs().pow(2).sum(1).clamp_min(1e-20)
    se = torch.log2(1 + p * scale * gain).mean(-1)
    se_ub = torch.log2(1 + p * scale * h_sc.abs().pow(2).sum(1)).mean(-1)
    return se, se_ub


class MetricAccumulator:
    def __init__(self, n_fft=257, n_sc=125, se_snr_db=(10.0,)):
        self.n_fft, self.n_sc, self.se_snr_db = n_fft, n_sc, tuple(se_snr_db)
        self.nmse, self.rho = [], []
        self.se = {s: [] for s in self.se_snr_db}
        self.se_ub = {s: [] for s in self.se_snr_db}

    @torch.no_grad()
    def update(self, h_hat, h, h_true_sc=None):
        """h_true_sc: optional ground-truth subcarrier CSI (complex, B x N_t x N_sc),
        e.g. the HF_all test files; otherwise it is derived from the truncated input."""
        self.nmse.append(nmse_per_sample(h_hat, h).cpu())
        hh = to_subcarriers(h_hat, self.n_fft, self.n_sc)
        ht = h_true_sc if h_true_sc is not None else to_subcarriers(h, self.n_fft, self.n_sc)
        self.rho.append(correlation(hh, ht).cpu())
        for s in self.se_snr_db:
            a, b = mrt_spectral_efficiency(hh, ht, s)
            self.se[s].append(a.cpu())
            self.se_ub[s].append(b.cpu())

    def result(self):
        nmse = torch.cat(self.nmse).mean().item()
        out = {
            "nmse_db": 10 * math.log10(max(nmse, 1e-30)),
            "rho": torch.cat(self.rho).mean().item(),
        }
        for s in self.se_snr_db:
            out[f"se_{s:g}dB"] = torch.cat(self.se[s]).mean().item()
            out[f"se_perfect_{s:g}dB"] = torch.cat(self.se_ub[s]).mean().item()
        return out
