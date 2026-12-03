"""Normalisation and angular-delay <-> spatial-frequency helpers (manuscript Eqs. (2)-(2b)).

The network works on the normalised real tensor of Eq. (2a),
    X = 1/2 + [Re(H_a) || Im(H_a)] / (2 alpha)  in [0,1]^(2 x N_t x N_a),
with one global scale alpha per scenario taken from the training split, and the complex
estimate is recovered by Eq. (2b), H_a_hat = alpha (2 X_re - 1) + j alpha (2 X_im - 1).
Axis -2 is the antenna/angular axis (N_t = 32) and axis -1 the truncated delay axis
(N_a = 32), the layout of the public COST 2100 files. Those files are already in the
normalised form X; their alpha is then 1 by convention. NMSE, rho, rho_w^2 and the
(per-sample normalised) spectral efficiency do not depend on alpha.
"""
from __future__ import annotations

import torch


def normalise(h_a: torch.Tensor, alpha: float) -> torch.Tensor:
    """Eq. (2a): complex (B,N_t,N_a) -> real (B,2,N_t,N_a) in [0,1]."""
    return 0.5 + torch.stack([h_a.real, h_a.imag], 1) / (2.0 * alpha)


def to_complex(x: torch.Tensor, alpha: float = 1.0) -> torch.Tensor:
    """Eq. (2b): (B,2,N_t,N_a) in [0,1] -> complex alpha (2X - 1)."""
    return torch.complex(alpha * (2.0 * x[:, 0] - 1.0), alpha * (2.0 * x[:, 1] - 1.0))


def to_subcarriers(x: torch.Tensor, n_fft: int = 257, n_sc: int = 125) -> torch.Tensor:
    """Zero-pad the delay axis and transform to subcarriers.

    Returns complex (B, N_t, n_sc): column n is the antenna-domain vector of
    subcarrier n up to a unitary transform along the antenna axis, which leaves
    the correlation of Eq. (29) and the MRT gain of Eq. (32) unchanged.
    The defaults (257-point FFT, first 125 subcarriers) reproduce the evaluation
    convention used with the public COST 2100 data (HF_all files).
    """
    h = to_complex(x)
    pad = n_fft - h.shape[-1]
    h = torch.nn.functional.pad(h, (0, pad))
    return torch.fft.fft(h, dim=-1)[..., :n_sc]


def to_spatial_frequency(x: torch.Tensor, n_fft: int = 257, n_sc: int = 125) -> torch.Tensor:
    """F^{-1}(.) of Eq. (30): zero-padding + inverse of the 2D-DFT (both axes)."""
    h = to_subcarriers(x, n_fft, n_sc)
    return torch.fft.fft(h, dim=-2, norm="ortho")
