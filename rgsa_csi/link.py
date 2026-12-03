"""Quantised feedback over an unreliable link (manuscript Section III-C).

Implements
  * the B-bit uniform quantiser of Eq. (3) with a straight-through estimator,
  * natural-binary bit mapping (MSB first),
  * BPSK over AWGN, Eq. (4), with LLRs and hard decisions,
  * segment erasures (CRC failure beyond the retransmission budget / scheduling loss),
  * the per-entry reliability j_m of Eq. (5).

All functions work on batches: codewords have shape (B, M).
"""
from __future__ import annotations

from dataclasses import dataclass

import torch


# ----------------------------------------------------------------------------
# Quantiser, Eq. (3)
# ----------------------------------------------------------------------------
def quantise_index(s: torch.Tensor, bits: int) -> torch.Tensor:
    """Integer index round((2^B - 1) s) of each codeword entry s in [0, 1]."""
    levels = (1 << bits) - 1
    return torch.round(s.clamp(0.0, 1.0) * levels)


def quantise_ste(s: torch.Tensor, bits: int) -> torch.Tensor:
    """q = round((2^B-1) s)/(2^B-1) with a straight-through gradient."""
    levels = (1 << bits) - 1
    q = quantise_index(s, bits) / levels
    return s + (q - s).detach()


def index_to_bits(idx: torch.Tensor, bits: int) -> torch.Tensor:
    """(B, M) integer indices -> (B, M, bits) bits in {0,1}, MSB first."""
    idx = idx.long()
    shifts = torch.arange(bits - 1, -1, -1, device=idx.device)
    return ((idx.unsqueeze(-1) >> shifts) & 1).float()


def bits_to_index(b: torch.Tensor) -> torch.Tensor:
    """(B, M, bits) bits -> (B, M) integer indices (float)."""
    bits = b.shape[-1]
    weights = 2.0 ** torch.arange(bits - 1, -1, -1, device=b.device, dtype=b.dtype)
    return (b * weights).sum(-1)


# ----------------------------------------------------------------------------
# Link model
# ----------------------------------------------------------------------------
@dataclass
class LinkCondition:
    """Feedback-link condition for one evaluation point or a training draw.

    snr_db:        link SNR 1/sigma_fb^2 in dB; None means error-free bits.
    erasure_prob:  probability pi_e that a segment is erased.
    snr_db_range / erasure_range: if given, a value is drawn uniformly *per sample*
                   (Stage II of Algorithm 1); they override snr_db / erasure_prob.
    """

    snr_db: float | None = None
    erasure_prob: float = 0.0
    snr_db_range: tuple[float, float] | None = None
    erasure_range: tuple[float, float] | None = None
    segment_len: int = 16
    crc_detect: bool = False  # if True, segments containing a bit error are also erased


def _per_sample(value, rng_range, n, device, generator):
    if rng_range is not None:
        lo, hi = rng_range
        return lo + (hi - lo) * torch.rand(n, 1, device=device, generator=generator)
    return torch.full((n, 1), float(value), device=device)


@torch.no_grad()
def transmit(
    s: torch.Tensor,
    bits: int,
    cond: LinkCondition,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Send a real codeword s in [0,1]^(B x M) through the impaired link.

    Returns
      s_hat : dequantised hard-decision codeword, erased entries zero-filled.
      j     : per-entry reliability in [0,1], Eq. (5).
    """
    n, m = s.shape
    dev = s.device
    levels = (1 << bits) - 1
    b = index_to_bits(quantise_index(s, bits), bits)  # (n, m, B)

    # --- bit errors: BPSK over AWGN, Eq. (4) ---
    if cond.snr_db is None and cond.snr_db_range is None:
        b_hat = b
        bit_rel = torch.ones(n, m, device=dev)
    else:
        snr_db = _per_sample(cond.snr_db, cond.snr_db_range, n, dev, generator)
        sigma2 = (10.0 ** (-snr_db / 10.0)).unsqueeze(-1)  # (n,1,1); 1/sigma^2 = SNR
        noise = torch.randn(b.shape, device=dev, generator=generator)
        r = (1.0 - 2.0 * b) + noise * sigma2.sqrt()
        llr = 2.0 * r / sigma2
        b_hat = (r < 0).float()
        bit_rel = torch.tanh(llr / 2.0).abs().prod(-1)  # product over the B bits

    s_hat = bits_to_index(b_hat) / levels

    # --- segment erasures ---
    n_seg = (m + cond.segment_len - 1) // cond.segment_len
    p_e = _per_sample(cond.erasure_prob, cond.erasure_range, n, dev, generator)
    seg_erased = torch.rand(n, n_seg, device=dev, generator=generator) < p_e
    if cond.crc_detect:
        err = (b_hat != b).any(-1).float()  # (n, m)
        pad = n_seg * cond.segment_len - m
        err = torch.nn.functional.pad(err, (0, pad)).view(n, n_seg, cond.segment_len)
        seg_erased = seg_erased | (err.sum(-1) > 0)
    e = seg_erased.repeat_interleave(cond.segment_len, dim=1)[:, :m].float()

    j = (1.0 - e) * bit_rel  # Eq. (5)
    s_hat = s_hat * (1.0 - e)  # erased entries are zero-filled
    return s_hat, j


def feedback(
    s: torch.Tensor,
    protocol: str,
    bits: int = 4,
    cond: LinkCondition | None = None,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply one of the three evaluation protocols of Section V-B.

    P1: unquantised, error-free     -> s_hat = s,  j = 1
    P2: B-bit quantised, error-free -> s_hat = q (STE), j = 1
    P3: quantised and impaired      -> s_hat, j from `transmit` (no gradient)
    """
    protocol = protocol.upper()
    ones = torch.ones_like(s)
    if protocol == "P1":
        return s, ones
    if protocol == "P2" or cond is None:
        return quantise_ste(s, bits), ones
    if protocol == "P3":
        s_hat, j = transmit(s.detach(), bits, cond, generator)
        # straight-through: identity gradient to the encoder (used only for joint fine-tuning)
        return s + (s_hat - s).detach(), j
    raise ValueError(f"unknown protocol {protocol}")
