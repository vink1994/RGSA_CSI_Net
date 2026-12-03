"""Quantised feedback over an unreliable link (manuscript Sections 3.3 and 5.2).

Implements
  * the B-bit uniform quantiser of Eq. (3) with a straight-through estimator,
  * natural-binary bit mapping, most significant bit first,
  * 16-entry segments, each carrying an 11-bit CRC with g(D) = D^11 + D^10 + D^9 + D^5 + 1,
  * uncoded BPSK over AWGN without retransmission, Eq. (4), LLRs and hard decisions,
  * scheduling erasures (independent, or Gilbert-Elliott bursts) and optional
    CRC-triggered erasure,
  * the entry reliability measures of Eqs. (5), (5a) and (5b),
  * LLR miscalibration (scaled LLRs) for the mismatch study of Section 6.7.

Codewords have shape (B, M). For paired evaluation, the Gaussian bit noise and the
erasure uniforms can be drawn once per test sample (`draw_link_noise`) and reused
for every model.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

CRC11_POLY = (1, 1, 1, 0, 0, 0, 1, 0, 0, 0, 0, 1)  # D^11 + D^10 + D^9 + D^5 + 1 (degree 11 .. 0)
REL_MEASURES = ("heuristic", "calibrated", "chance")


# ----------------------------------------------------------------------------
# Quantiser, Eq. (3), and bit mapping
# ----------------------------------------------------------------------------
def quantise_index(s: torch.Tensor, bits: int) -> torch.Tensor:
    """Integer index round((2^B - 1) s) of each codeword entry s in [0, 1]."""
    return torch.round(s.clamp(0.0, 1.0) * ((1 << bits) - 1))


def quantise_ste(s: torch.Tensor, bits: int) -> torch.Tensor:
    """q = round((2^B-1) s)/(2^B-1) with a straight-through gradient."""
    q = quantise_index(s, bits) / ((1 << bits) - 1)
    return s + (q - s).detach()


def index_to_bits(idx: torch.Tensor, bits: int) -> torch.Tensor:
    """(..., M) integer indices -> (..., M, bits) bits in {0,1}, MSB first."""
    shifts = torch.arange(bits - 1, -1, -1, device=idx.device)
    return ((idx.long().unsqueeze(-1) >> shifts) & 1).float()


def bits_to_index(b: torch.Tensor) -> torch.Tensor:
    """(..., M, bits) bits -> (..., M) integer indices (float)."""
    bits = b.shape[-1]
    weights = 2.0 ** torch.arange(bits - 1, -1, -1, device=b.device, dtype=b.dtype)
    return (b * weights).sum(-1)


# ----------------------------------------------------------------------------
# CRC-11
# ----------------------------------------------------------------------------
def crc11(payload: torch.Tensor) -> torch.Tensor:
    """CRC remainder of payload bits (..., K) in {0,1} -> (..., 11), MSB first."""
    g = torch.tensor(CRC11_POLY[1:], device=payload.device, dtype=torch.long)  # taps below D^11
    reg = torch.zeros(*payload.shape[:-1], 11, dtype=torch.long, device=payload.device)
    p = payload.long()
    for k in range(p.shape[-1]):
        fb = reg[..., 0] ^ p[..., k]  # bit shifted out XOR incoming bit
        reg = torch.cat([reg[..., 1:], torch.zeros_like(reg[..., :1])], -1)
        reg = reg ^ (fb.unsqueeze(-1) * g)
    return reg.float()


def frame_layout(m: int, bits: int, segment_len: int = 16, crc_bits: int = 11):
    """Number of segments and channel uses (BPSK symbols) for an M-entry codeword."""
    n_seg = (m + segment_len - 1) // segment_len
    seg_bits = segment_len * bits + crc_bits
    return n_seg, seg_bits, n_seg * seg_bits


# ----------------------------------------------------------------------------
# Link model
# ----------------------------------------------------------------------------
@dataclass
class LinkCondition:
    """Feedback-link condition for one evaluation point or for Stage II training draws.

    snr_db:         link SNR 1/sigma_fb^2 in dB; None = error-free bits.
    erasure_prob:   scheduling-erasure probability pi_e per segment (average rate for bursts).
    snr_db_range / erasure_range: drawn uniformly per sample (Stage II), override the scalars.
    burst_len:      mean burst length in segments for Gilbert-Elliott erasures; None = independent.
    crc_erase:      also erase segments whose CRC check fails (defined, not used for reported results).
    llr_scale:      LLR miscalibration factor (1 = calibrated receiver).
    rel_measure:    'heuristic' Eq. (5), 'calibrated' Eq. (5a) or 'chance' Eq. (5b).
    """

    snr_db: float | None = None
    erasure_prob: float = 0.0
    snr_db_range: tuple[float, float] | None = None
    erasure_range: tuple[float, float] | None = None
    burst_len: float | None = None
    crc_erase: bool = False
    llr_scale: float = 1.0
    rel_measure: str = "heuristic"
    segment_len: int = 16
    crc_bits: int = 11


@dataclass
class LinkNoise:
    """Pre-drawn link randomness for paired evaluation (one row per test sample)."""

    noise: torch.Tensor  # (N, n_seg, seg_bits) standard normal
    u_erase: torch.Tensor  # (N, n_seg) uniform

    def slice(self, idx):
        return LinkNoise(self.noise[idx], self.u_erase[idx])

    def to(self, device):
        return LinkNoise(self.noise.to(device), self.u_erase.to(device))


def draw_link_noise(n: int, m: int, bits: int, seed: int, segment_len: int = 16, crc_bits: int = 11) -> LinkNoise:
    g = torch.Generator().manual_seed(seed)
    n_seg, seg_bits, _ = frame_layout(m, bits, segment_len, crc_bits)
    return LinkNoise(torch.randn(n, n_seg, seg_bits, generator=g), torch.rand(n, n_seg, generator=g))


def _per_sample(value, rng_range, n, device, generator):
    if rng_range is not None:
        lo, hi = rng_range
        return lo + (hi - lo) * torch.rand(n, 1, device=device, generator=generator)
    return torch.full((n, 1), float(value), device=device)


def _erasures(u, p, burst_len):
    """Segment erasure flags (n, n_seg) from uniforms u and per-sample rate p (n, 1)."""
    if burst_len is None:
        return u < p
    # Gilbert-Elliott: bad state = erased; P(B->G) = 1/L, P(G->B) = p / (L (1 - p))
    r = 1.0 / burst_len
    q = (p * r / (1.0 - p).clamp_min(1e-6)).clamp(max=1.0)
    state = u[:, 0:1] < p  # stationary initial state
    out = [state]
    for t in range(1, u.shape[1]):
        ut = u[:, t:t + 1]
        state = torch.where(state, ut >= r, ut < q)
        out.append(state)
    return torch.cat(out, 1)


def reliability(t: torch.Tensor, erased: torch.Tensor, measure: str, bits: int) -> torch.Tensor:
    """Entry reliability from per-bit |tanh(lambda/2)| values t (n, M, B) and erasure flags (n, M)."""
    keep = 1.0 - erased
    if measure == "heuristic":  # Eq. (5)
        return keep * t.prod(-1)
    p = ((1.0 + t) / 2.0).prod(-1)  # Eq. (5a)
    if measure == "calibrated":
        return keep * p
    if measure == "chance":  # Eq. (5b)
        floor = 2.0 ** (-bits)
        return keep * ((p - floor) / (1.0 - floor)).clamp(0.0, 1.0)
    raise ValueError(measure)


@torch.no_grad()
def transmit(
    s: torch.Tensor,
    bits: int,
    cond: LinkCondition,
    generator: torch.Generator | None = None,
    noise: LinkNoise | None = None,
    return_info: bool = False,
):
    """Send a real codeword s in [0,1]^(n x M) through the impaired link.

    Returns s_hat (dequantised hard decisions, erased entries zero-filled) and the
    reliability j; with return_info=True also a dict with the clean quantised codeword
    'q', the entry-correctness mask 'correct' and the segment CRC failures 'crc_fail'.
    """
    n, m = s.shape
    dev = s.device
    levels = (1 << bits) - 1
    L = cond.segment_len
    n_seg, seg_bits, _ = frame_layout(m, bits, L, cond.crc_bits)
    pad = n_seg * L - m

    idx = quantise_index(s, bits)
    b = index_to_bits(torch.nn.functional.pad(idx, (0, pad)), bits)  # (n, n_seg*L, B)
    payload = b.view(n, n_seg, L * bits)
    frame = torch.cat([payload, crc11(payload)], -1)  # (n, n_seg, seg_bits)

    if noise is None:
        z = torch.randn(frame.shape, device=dev, generator=generator)
        u = torch.rand(n, n_seg, device=dev, generator=generator)
    else:
        z, u = noise.noise.to(dev), noise.u_erase.to(dev)

    error_free = cond.snr_db is None and cond.snr_db_range is None
    if error_free:
        rx_bits = frame
        t = torch.ones(n, n_seg * L, bits, device=dev)
    else:
        snr_db = _per_sample(cond.snr_db, cond.snr_db_range, n, dev, generator)
        sigma2 = (10.0 ** (-snr_db / 10.0)).unsqueeze(-1)  # (n,1,1)
        r = (1.0 - 2.0 * frame) + z * sigma2.sqrt()  # Eq. (4)
        llr = cond.llr_scale * 2.0 * r / sigma2
        rx_bits = (r < 0).float()
        t = torch.tanh(llr[..., : L * bits] / 2.0).abs().reshape(n, n_seg * L, bits)

    rx_payload = rx_bits[..., : L * bits]
    crc_fail = (crc11(rx_payload) != rx_bits[..., L * bits:]).any(-1)  # (n, n_seg)

    p_e = _per_sample(cond.erasure_prob, cond.erasure_range, n, dev, generator)
    seg_erased = _erasures(u, p_e, cond.burst_len)
    if cond.crc_erase:
        seg_erased = seg_erased | crc_fail
    erased = seg_erased.repeat_interleave(L, dim=1).float()  # (n, n_seg*L)

    b_hat = rx_payload.reshape(n, n_seg * L, bits)
    s_hat = (bits_to_index(b_hat) / levels) * (1.0 - erased)
    j = reliability(t, erased, cond.rel_measure, bits)
    s_hat, j = s_hat[:, :m], j[:, :m]
    if not return_info:
        return s_hat, j
    correct = ((b_hat == b).all(-1).float() * (1.0 - erased))[:, :m]
    return s_hat, j, {"q": idx / levels, "correct": correct, "crc_fail": crc_fail}


def feedback(
    s: torch.Tensor,
    protocol: str,
    bits: int = 4,
    cond: LinkCondition | None = None,
    generator: torch.Generator | None = None,
    noise: LinkNoise | None = None,
):
    """Apply one of the three evaluation protocols of Section 5.2.

    P1: unquantised, error-free     -> s_hat = s,  j = 1
    P2: B-bit quantised, error-free -> s_hat = q (STE), j = 1
    P3: quantised and impaired      -> s_hat, j from `transmit` (straight-through gradient)
    """
    protocol = protocol.upper()
    ones = torch.ones_like(s)
    if protocol == "P1":
        return s, ones
    if protocol == "P2" or cond is None:
        return quantise_ste(s, bits), ones
    if protocol == "P3":
        s_hat, j = transmit(s.detach(), bits, cond, generator, noise)
        return s + (s_hat - s).detach(), j
    raise ValueError(f"unknown protocol {protocol}")
