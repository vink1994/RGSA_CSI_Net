"""Building blocks of the RGSA-CSI-Net decoder (manuscript Sections 4.5 and 4.6)."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

LEAK = 0.3  # LeakyReLU slope (delta in the manuscript)


def act() -> nn.Module:
    return nn.LeakyReLU(LEAK, inplace=True)


class ChannelLayerNorm(nn.Module):
    """LayerNorm over the channel dimension of a (B, C, H, W) tensor: LN(.) in Eq. (17)."""

    def __init__(self, c: int):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(c))
        self.bias = nn.Parameter(torch.zeros(c))

    def forward(self, x):
        mu = x.mean(1, keepdim=True)
        var = x.var(1, keepdim=True, unbiased=False)
        x = (x - mu) / torch.sqrt(var + 1e-5)
        return x * self.weight[:, None, None] + self.bias[:, None, None]


class ReliabilityCalibration(nn.Module):
    """Dynamic reliability calibration, Eqs. (15)-(16).

    W_hat = T_w w_hat (broadcast over space)
    D     = sigma(Conv_2(ReLU(Conv_1(GAP(C + W_hat)))))
    C_D   = C + D * W_hat
    """

    def __init__(self, z: int, z_prior: int, reduction: int = 4):
        super().__init__()
        self.t_w = nn.Linear(z_prior, z)
        self.conv1 = nn.Conv2d(z, reduction, 1)
        self.conv2 = nn.Conv2d(reduction, z, 1)

    def forward(self, c, w_hat):
        if w_hat is None:
            return c
        w = self.t_w(w_hat)[:, :, None, None]
        g = (c.mean((2, 3), keepdim=True) + w)  # GAP(C + W) = GAP(C) + W (W is constant in space)
        d = torch.sigmoid(self.conv2(F.relu(self.conv1(g))))
        return c + d * w


class ThresholdedChannelSparseAttention(nn.Module):
    """TCSA, Eqs. (18)-(23).

    affinity: 'thr_cos' (Eq. 20, default), 'cos' (threshold at cos>0),
              'dot' (raw dot product), 'energy' (Eq. 21 in the offset form 2s-1)
    sparsify: 'relu' (Eq. 22, default) or 'softmax'
    """

    def __init__(self, z: int, heads: int = 2, affinity: str = "thr_cos", sparsify: str = "relu"):
        super().__init__()
        assert z % heads == 0
        self.heads, self.affinity, self.sparsify = heads, affinity, sparsify
        self.qkv = nn.Conv2d(z, 3 * z, 1, bias=False)
        self.qkv_dw = nn.Conv2d(3 * z, 3 * z, 3, padding=1, groups=3 * z, bias=False)
        self.omega_raw = nn.Parameter(torch.zeros(heads, 1, 1))  # varpi; omega = softplus(varpi) + 1e-4
        self.proj = nn.Conv2d(z, z, 1, bias=False)  # T^L
        self.macs_extra = 0  # attention matrix products, filled at forward for the MAC counter
        self.last_zero_frac = None  # fraction of exactly-zero attention weights (Section 6.7)

    @property
    def omega(self):
        return F.softplus(self.omega_raw) + 1e-4

    def _affinity(self, n, g):
        eps = 1e-6
        if self.affinity in ("thr_cos", "cos"):
            nn_ = n / n.norm(dim=-1, keepdim=True).clamp_min(eps)  # n / max(||n||, eps)
            gg = g / g.norm(dim=-1, keepdim=True).clamp_min(eps)
            cos = nn_ @ gg.transpose(-2, -1)
            return 2.0 * cos - 1.0 if self.affinity == "thr_cos" else cos
        if self.affinity == "dot":
            return n @ g.transpose(-2, -1)
        if self.affinity == "energy":
            nn2 = (n * n).sum(-1, keepdim=True)
            gg2 = (g * g).sum(-1, keepdim=True).transpose(-2, -1)
            dist = nn2 + gg2 - 2.0 * n @ g.transpose(-2, -1)
            s = 1.0 - dist / (nn2 + gg2 + eps)
            return 2.0 * s - 1.0
        raise ValueError(self.affinity)

    def forward(self, x):
        b, c, h, w = x.shape
        k = h * w
        zk = c // self.heads
        q, kk, v = self.qkv_dw(self.qkv(x)).chunk(3, dim=1)
        q = q.reshape(b, self.heads, zk, k)
        kk = kk.reshape(b, self.heads, zk, k)
        v = v.reshape(b, self.heads, zk, k)
        p = self._affinity(q, kk)  # (b, heads, zk, zk), Eq. (19)
        omega = self.omega
        if self.sparsify == "relu":
            t = F.relu(p) / omega  # Eq. (22)
            self.last_zero_frac = (t == 0).float().mean().item()
        elif self.sparsify == "softmax":
            t = torch.softmax(p / omega, dim=-1)
        else:
            raise ValueError(self.sparsify)
        out = (t @ v).reshape(b, c, h, w)  # head_i = T_i S_i, Eq. (23)
        self.macs_extra = 2 * self.heads * k * zk * zk  # affinity + aggregation
        return self.proj(out)


class GatedFFN(nn.Module):
    """Gated depthwise feed-forward network, Eq. (24)."""

    def __init__(self, z: int, expansion: int = 2):
        super().__init__()
        hid = expansion * z
        self.inp = nn.Conv2d(z, 2 * hid, 1, bias=False)  # T_c1^a and T_c1^b (1x1)
        self.dw = nn.Conv2d(2 * hid, 2 * hid, 3, padding=1, groups=2 * hid, bias=False)
        self.out = nn.Conv2d(hid, z, 1, bias=False)  # T_c2

    def forward(self, x):
        a, b = self.dw(self.inp(x)).chunk(2, dim=1)
        return self.out(a * F.gelu(b))


class TCSABlock(nn.Module):
    """Pre-normalised residual block of Eq. (17) with reliability calibration."""

    def __init__(self, z, z_prior=None, heads=2, affinity="thr_cos", sparsify="relu"):
        super().__init__()
        self.ln1 = ChannelLayerNorm(z)
        self.attn = ThresholdedChannelSparseAttention(z, heads, affinity, sparsify)
        self.ln2 = ChannelLayerNorm(z)
        self.ffn = GatedFFN(z)
        # dynamic reliability calibration, Eqs. (15)-(16); absent when the model has no prior
        self.cal1 = ReliabilityCalibration(z, z_prior) if z_prior else None
        self.cal2 = ReliabilityCalibration(z, z_prior) if z_prior else None

    def forward(self, c, w_hat=None):
        x = self.ln1(c)
        c = c + self.attn(self.cal1(x, w_hat) if self.cal1 is not None else x)
        x = self.ln2(c)
        c = c + self.ffn(self.cal2(x, w_hat) if self.cal2 is not None else x)
        return c


class ConvBlock(nn.Module):
    """Replacement for a TCSA block in the 'w/o TCSA' ablation (Conv3x3 blocks of equal depth)."""

    def __init__(self, z, *_, **__):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(z, z, 3, padding=1), nn.BatchNorm2d(z), act(),
            nn.Conv2d(z, z, 3, padding=1), nn.BatchNorm2d(z),
        )

    def forward(self, c, w_hat=None):
        return F.leaky_relu(c + self.body(c), LEAK)
