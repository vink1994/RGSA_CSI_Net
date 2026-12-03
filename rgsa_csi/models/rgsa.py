"""RGSA-CSI-Net encoder and reliability-aware decoder (manuscript Section 4)."""
from __future__ import annotations

import torch
import torch.nn as nn

from .layers import ConvBlock, TCSABlock, act

REL_MAPS = ("abs", "sq", "uni", "lrn")
REL_INPUTS = ("rgsa", "none", "concat", "film")


class LightweightEncoder(nn.Module):
    """UE encoder, Section 4.2: 2 x Conv3x3 (2->8->8), Conv1x1 (8->2), FC to M, sigmoid."""

    def __init__(self, m: int, n_t: int = 32, n_a: int = 32):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(2, 8, 3, padding=1), nn.BatchNorm2d(8), act(),
            nn.Conv2d(8, 8, 3, padding=1), nn.BatchNorm2d(8), act(),
            nn.Conv2d(8, 2, 1),
        )
        self.fc = nn.Linear(2 * n_t * n_a, m)

    def forward(self, x):
        return torch.sigmoid(self.fc(self.features(x).flatten(1)))


class ReliabilityBackProjection(nn.Module):
    """Maps codeword reliability j (B, M) to the feature grid, Eqs. (8)-(9).

    'abs' : |A_d| j / (|A_d| 1 + eps)           (default, Eq. 8, parameter-free)
    'sq'  : (A_d o A_d) j / ((A_d o A_d) 1 + eps)
    'uni' : mean(j) * 1
    'lrn' : sigma(R(A_r j + a_r))               (trainable layer of the same size as A_d)
    """

    def __init__(self, fc: nn.Linear, shape, mode: str = "abs", eps: float = 1e-6):
        super().__init__()
        assert mode in REL_MAPS, mode
        self.mode, self.shape, self.eps = mode, shape, eps
        self.fc = [fc]  # held by reference, not registered twice
        self.rel_fc = nn.Linear(fc.in_features, fc.out_features) if mode == "lrn" else None
        self.macs_extra = 0

    def forward(self, j):
        b = j.shape[0]
        if self.mode == "uni":
            return j.mean(1)[:, None, None, None].expand(b, *self.shape)
        if self.mode == "lrn":
            return torch.sigmoid(self.rel_fc(j)).view(b, *self.shape)
        w = self.fc[0].weight.detach()  # (2 N_t N_a, M)
        w = w.abs() if self.mode == "abs" else w * w
        num = j @ w.t()
        den = w.sum(1)  # |A_d| 1_M, precomputable
        self.macs_extra = w.numel()
        return (num / (den + self.eps)).clamp(0.0, 1.0).view(b, *self.shape)


def block_upsample(j: torch.Tensor, shape) -> torch.Tensor:
    """Parameter-free, structure-agnostic placement of j on the grid: entry m fills a
    contiguous block of 2 N_t N_a / M positions (used by the concatenation baseline)."""
    b, m = j.shape
    n = shape[0] * shape[1] * shape[2]
    return j.repeat_interleave(n // m, dim=1).view(b, *shape)


class FiLM(nn.Module):
    """Reliability by FiLM modulation (baseline of Section 5.3): j -> MLP -> (gamma, beta)."""

    def __init__(self, m: int, widths: list[int], hidden: int = 32):
        super().__init__()
        self.widths = widths
        self.mlp = nn.Sequential(nn.Linear(m, hidden), act(), nn.Linear(hidden, hidden), act(),
                                 nn.Linear(hidden, 2 * sum(widths)))

    def forward(self, j):
        out = self.mlp(j).split([2 * w for w in self.widths], dim=1)
        return [(o[:, :w, None, None], o[:, w:, None, None]) for o, w in zip(out, self.widths)]


def modulate(c, gb):
    g, b = gb
    return c * (1.0 + g) + b


class RGSADecoder(nn.Module):
    """BS decoder, stages (A)-(E) of Fig. 1.

    rel_input   'rgsa'   back-projection + RGFA + RPE (proposed)
                'none'   no reliability input: j := 1, no input plane, no gate      ('w/o RGFA')
                'concat' j concatenated as a block-upsampled input plane          (baseline)
                'film'   j injected by FiLM modulation of every stage               (baseline)
                The baselines have no back-projection, RGFA or RPE; an extra 3x3 fusion
                convolution (and the FiLM MLP) bring their cost close to the proposed decoder.
    rel_map     'abs' | 'sq' | 'uni' | 'lrn'      (Eqs. 8-9, rel_input='rgsa' only)
    use_rpe     reliability prior + calibration    (rel_input='rgsa' only)
    use_tcsa    TCSA blocks or Conv3x3 blocks of equal depth
    use_skip    U-Net skip connection
    """

    def __init__(
        self,
        m: int,
        n_t: int = 32,
        n_a: int = 32,
        rel_input: str = "rgsa",
        rel_map: str = "abs",
        use_rpe: bool = True,
        use_tcsa: bool = True,
        use_skip: bool = True,
        num_blocks: int = 2,
        heads: int = 2,
        affinity: str = "thr_cos",
        sparsify: str = "relu",
        width: int = 16,
        prior_dim: int = 32,
        dropout: float = 0.3,
    ):
        super().__init__()
        assert rel_input in REL_INPUTS, rel_input
        self.shape = (2, n_t, n_a)
        self.rel_input = rel_input
        self.use_rpe = use_rpe and rel_input == "rgsa"
        self.use_skip = use_skip
        self.last_gate = None  # T_g of the last forward pass (localisation study)

        # (A) coarse decoding, Eq. (7), and reliability back-projection, Eq. (8)
        self.fc = nn.Linear(m, 2 * n_t * n_a)  # {A_d, a_d}
        self.backproj = ReliabilityBackProjection(self.fc, self.shape, rel_map) if rel_input == "rgsa" else None

        # (B) RGFA, Eqs. (10)-(12)
        self.conv_in = nn.Conv2d(4 if rel_input in ("rgsa", "concat") else 2, 8, 3, padding=1)
        if rel_input == "rgsa":
            self.gate = nn.Sequential(nn.Conv2d(2, 8, 3, padding=1), act(), nn.Conv2d(8, 8, 1), nn.Sigmoid())
        if rel_input in ("concat", "film"):
            self.budget = nn.Sequential(nn.Conv2d(8, 8, 3, padding=1), act())
        if rel_input == "film":
            self.film = FiLM(m, [8] + [width] * num_blocks)

        # (C) down-sampling, Eq. (13), and reliability prior, Eq. (14)
        self.down = nn.Sequential(
            nn.MaxPool2d(2), nn.Conv2d(8, width, 3, padding=1), nn.BatchNorm2d(width), act()
        )
        if self.use_rpe:
            self.rpe_conv = nn.Sequential(nn.PixelUnshuffle(2), nn.Conv2d(8, 16, 3, padding=1), act())
            self.rpe_mlp = nn.Sequential(
                nn.Linear(width + 16, prior_dim), act(), nn.Linear(prior_dim, prior_dim)
            )

        # (D) TCSA bottleneck, Eqs. (17)-(24)
        block = TCSABlock if use_tcsa else ConvBlock
        z_prior = prior_dim if self.use_rpe else None
        self.blocks = nn.ModuleList(
            [block(width, z_prior, heads, affinity, sparsify) for _ in range(num_blocks)]
        )

        # (E) U-Net reconstruction, Eqs. (25)-(27)
        self.up = nn.ConvTranspose2d(width, 8, 2, stride=2)
        self.fuse = nn.Sequential(
            nn.Conv2d(16 if use_skip else 8, 8, 3, padding=1), nn.BatchNorm2d(8), act()
        )
        self.drop = nn.Dropout(dropout)
        self.final = nn.Conv2d(8, 2, 3, padding=1)

    # parameters frozen in Stage II (Section 4.9)
    def fc_parameters(self):
        return list(self.fc.parameters())

    def forward(self, s_hat, j):
        b = s_hat.shape[0]
        if self.rel_input == "none":
            j = torch.ones_like(s_hat)
        s_in = j * s_hat if self.rel_input == "rgsa" else s_hat
        x0 = self.fc(s_in).view(b, *self.shape)  # pre-activation coarse estimate X^(0), Eq. (7)

        film = self.film(j) if self.rel_input == "film" else None
        if self.rel_input == "rgsa":
            rel = self.backproj(j)  # J, Eq. (8)/(9)
            c_in = self.conv_in(torch.cat([x0, rel], 1))  # Eq. (10)
            t_g = self.gate(rel)  # Eq. (11)
            self.last_gate = t_g.detach()
            c_g = c_in * t_g  # Eq. (12)
        else:
            rel = torch.ones_like(x0)  # no reliability map for the loss weighting
            if self.rel_input == "concat":
                c_g = self.budget(self.conv_in(torch.cat([x0, block_upsample(j, self.shape)], 1)))
            elif self.rel_input == "film":
                c_g = self.budget(modulate(self.conv_in(x0), film[0]))
            else:
                c_g = self.conv_in(x0)

        c = self.down(c_g)  # Eq. (13)
        w_hat = None
        if self.use_rpe:
            pr = self.rpe_conv(rel).mean((2, 3))
            w_hat = self.rpe_mlp(torch.cat([c.mean((2, 3)), pr], 1))  # Eq. (14)

        for i, blk in enumerate(self.blocks):
            c = blk(c, w_hat)
            if film is not None:
                c = modulate(c, film[i + 1])

        up = self.up(c)  # Eq. (25)
        c_m = self.fuse(torch.cat([up, c_g], 1) if self.use_skip else up)  # Eq. (26)
        x_hat = torch.sigmoid(x0 + self.final(self.drop(c_m)))  # Eq. (27)
        return x_hat, rel
