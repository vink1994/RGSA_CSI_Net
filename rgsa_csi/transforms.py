"""Angular-delay <-> spatial-frequency helpers (manuscript Eq. (2)).

Tensor layout follows the public COST 2100 files released with CsiNet:
real-valued tensors of shape (B, 2, N_t, N_a) in [0, 1], channel 0 = real part,
channel 1 = imaginary part, both offset by 0.5. Axis -2 is the antenna/angular
axis (N_t = 32) and axis -1 is the truncated delay axis (N_a = 32).
"""
from __future__ import annotations

import torch


def to_complex(x: torch.Tensor) -> torch.Tensor:
    """(B,2,N_t,N_a) in [0,1] -> complex (B,N_t,N_a) with the 0.5 offset removed."""
    return torch.complex(x[:, 0] - 0.5, x[:, 1] - 0.5)


def to_subcarriers(x: torch.Tensor, n_fft: int = 257, n_sc: int = 125) -> torch.Tensor:
    """Zero-pad the delay axis and transform to subcarriers.

    Returns complex (B, N_t, n_sc): column n is the antenna-domain vector of
    subcarrier n up to a unitary transform along the antenna axis, which leaves
    the correlation of Eq. (29) and the MRT gain of Eq. (33) unchanged.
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
