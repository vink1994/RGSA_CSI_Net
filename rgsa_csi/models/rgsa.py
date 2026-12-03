"""RGSA-CSI-Net encoder and reliability-aware decoder (manuscript Section IV)."""
from __future__ import annotations

import torch
import torch.nn as nn

from .layers import ConvBlock, TCSABlock, act

REL_MAPS = ("abs", "sq", "uni", "lrn")


class LightweightEncoder(nn.Module):
    """UE encoder, Section IV-B: 2 x Conv3x3 (2->8->8), Conv1x1 (8->2), FC to M, sigmoid."""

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

    def __init__(self, fc: nn.Linear, shape, mode: str = "abs", eps: float = 1e-8):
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


class RGSADecoder(nn.Module):
    """BS decoder, stages (A)-(E) of Fig. 1.

    Ablation switches (Section VI-D):
      use_rgfa=False  -> no reliability input at all: j is replaced by 1, no input plane, no gate
      rel_map         -> 'abs' | 'sq' | 'uni' | 'lrn'
      use_rpe=False   -> no reliability prior / calibration
      use_tcsa=False  -> TCSA blocks replaced by Conv3x3 blocks of equal depth
      use_skip=False  -> U-Net skip connection removed
    """

    def __init__(
        self,
        m: int,
        n_t: int = 32,
        n_a: int = 32,
        rel_map: str = "abs",
        use_rgfa: bool = True,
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
        self.shape = (2, n_t, n_a)
        self.use_rgfa, self.use_rpe, self.use_skip = use_rgfa, use_rpe, use_skip

        # (A) coarse decoding, Eq. (7), and reliability back-projection, Eq. (8)
        self.fc = nn.Linear(m, 2 * n_t * n_a)  # {A_d, a_d}
        self.backproj = ReliabilityBackProjection(self.fc, self.shape, rel_map)

        # (B) RGFA, Eqs. (10)-(12)
        self.conv_in = nn.Conv2d(4 if use_rgfa else 2, 8, 3, padding=1)
        if use_rgfa:
            self.gate = nn.Sequential(nn.Conv2d(2, 8, 3, padding=1), act(), nn.Conv2d(8, 8, 1), nn.Sigmoid())

        # (C) down-sampling, Eq. (13), and reliability prior, Eq. (14)
        self.down = nn.Sequential(
            nn.MaxPool2d(2), nn.Conv2d(8, width, 3, padding=1), nn.BatchNorm2d(width), act()
        )
        if use_rpe:
            self.rpe_conv = nn.Sequential(nn.PixelUnshuffle(2), nn.Conv2d(8, 8, 3, padding=1), act())
            self.rpe_mlp = nn.Sequential(
                nn.Linear(width + 8, prior_dim), act(), nn.Linear(prior_dim, prior_dim)
            )

        # (D) TCSA bottleneck, Eqs. (17)-(24)
        block = TCSABlock if use_tcsa else ConvBlock
        self.blocks = nn.ModuleList(
            [block(width, prior_dim, heads, affinity, sparsify) for _ in range(num_blocks)]
        )

        # (E) U-Net reconstruction, Eqs. (25)-(27)
        self.up = nn.ConvTranspose2d(width, 8, 2, stride=2)
        self.fuse = nn.Sequential(
            nn.Conv2d(16 if use_skip else 8, 8, 3, padding=1), nn.BatchNorm2d(8), act()
        )
        self.drop = nn.Dropout(dropout)
        self.final = nn.Conv2d(8, 2, 3, padding=1)

    # parameters frozen in Stage II (Algorithm 1, step 3)
    def fc_parameters(self):
        return list(self.fc.parameters())

    def forward(self, s_hat, j):
        b = s_hat.shape[0]
        if not self.use_rgfa:
            j = torch.ones_like(s_hat)
        h0 = self.fc(j * s_hat).view(b, *self.shape)  # pre-activation coarse estimate, Eq. (7)
        rel = self.backproj(j) if self.use_rgfa else torch.ones_like(h0)  # J, Eq. (8)/(9)

        if self.use_rgfa:
            c_in = self.conv_in(torch.cat([h0, rel], 1))  # Eq. (10)
            c_g = c_in * self.gate(rel)  # Eqs. (11)-(12)
        else:
            c_g = self.conv_in(h0)

        c = self.down(c_g)  # Eq. (13)
        w_hat = None
        if self.use_rpe:
            pr = self.rpe_conv(rel).mean((2, 3))
            w_hat = self.rpe_mlp(torch.cat([c.mean((2, 3)), pr], 1))  # Eq. (14)

        for blk in self.blocks:
            c = blk(c, w_hat)

        up = self.up(c)  # Eq. (25)
        c_m = self.fuse(torch.cat([up, c_g], 1) if self.use_skip else up)  # Eq. (26)
        h_a = torch.sigmoid(h0 + self.final(self.drop(c_m)))  # Eq. (27)
        return h_a, rel
