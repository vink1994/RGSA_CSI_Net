"""Re-implementation of the WaveCSI-Net baseline (base paper for comparison).

Built from the published description (encoder: 1x1 conv to 4 channels + coordinate
attention + FC; decoder: Algorithm 1 of the WaveCSI-Net paper with Haar DWT, asymmetric LF/HF branches,
Coordinate-Cross Dilated (CCD) modules, bidirectional injection and an inverse
Haar transform with a residual connection).

Details not stated in the paper and chosen here (documented in docs/baseline.md):
  * the encoder returns to 2 channels with a 1x1 conv before the 2048-dim FC,
    consistent with the reported FLOP growth per codeword entry;
  * F_in has 2 channels so that IWT(F_out) + F_in yields the 2-channel CSI;
  * branch width c = 8 and N = 2 CCD modules in the HF branch;
  * coordinate-attention reduction to max(8, c // 8) channels.
Under protocols P2/P3 the decoder receives the dequantised hard-decision
codeword with erased entries zero-filled and no reliability input.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .layers import LEAK, act


def haar_dwt(x):
    a = x[..., 0::2, 0::2]
    b = x[..., 0::2, 1::2]
    c = x[..., 1::2, 0::2]
    d = x[..., 1::2, 1::2]
    ll = (a + b + c + d) / 2
    lh = (-a - b + c + d) / 2
    hl = (-a + b - c + d) / 2
    hh = (a - b - c + d) / 2
    return ll, torch.cat([lh, hl, hh], 1)


def haar_iwt(ll, hf):
    lh, hl, hh = hf.chunk(3, 1)
    a = (ll - lh - hl + hh) / 2
    b = (ll - lh + hl - hh) / 2
    c = (ll + lh - hl - hh) / 2
    d = (ll + lh + hl + hh) / 2
    n, ch, h, w = ll.shape
    out = ll.new_zeros(n, ch, 2 * h, 2 * w)
    out[..., 0::2, 0::2], out[..., 0::2, 1::2] = a, b
    out[..., 1::2, 0::2], out[..., 1::2, 1::2] = c, d
    return out


class CoordAttention(nn.Module):
    def __init__(self, c: int, reduction: int = 8):
        super().__init__()
        mip = max(8, c // reduction)
        self.conv1 = nn.Conv2d(c, mip, 1)
        self.bn = nn.BatchNorm2d(mip)
        self.conv_h = nn.Conv2d(mip, c, 1)
        self.conv_w = nn.Conv2d(mip, c, 1)

    def forward(self, x):
        _, _, h, w = x.shape
        zh = x.mean(3, keepdim=True)  # (n,c,h,1)
        zw = x.mean(2, keepdim=True).transpose(2, 3)  # (n,c,w,1)
        y = nn.functional.leaky_relu(self.bn(self.conv1(torch.cat([zh, zw], 2))), LEAK)
        yh, yw = torch.split(y, [h, w], 2)
        gh = torch.sigmoid(self.conv_h(yh))
        gw = torch.sigmoid(self.conv_w(yw.transpose(2, 3)))
        return x * gh * gw


class CCD(nn.Module):
    """Coordinate-Cross Dilated module (local cross extraction, CA, dilated fine-tuning)."""

    def __init__(self, c: int, a: int = 3):
        super().__init__()
        self.c1xa = nn.Conv2d(c, c, (1, a), padding=(0, a // 2))
        self.cax1 = nn.Conv2d(c, c, (a, 1), padding=(a // 2, 0))
        self.bn = nn.BatchNorm2d(c)
        self.ca = CoordAttention(c)
        self.d1 = nn.Conv2d(c, c, 3, padding=2, dilation=2)
        self.d2 = nn.Conv2d(c, c, 3, padding=4, dilation=4)
        self.fuse = nn.Conv2d(c, c, 3, padding=1)

    def forward(self, x):
        xc = self.bn(self.cax1(nn.functional.leaky_relu(self.c1xa(x), LEAK))) + x
        xg = self.ca(xc)
        y = nn.functional.leaky_relu(self.d1(xg), LEAK)
        y = nn.functional.leaky_relu(self.d2(y), LEAK)
        return self.fuse(y) + x


class WaveCSIEncoder(nn.Module):
    def __init__(self, m: int, n_t: int = 32, n_a: int = 32):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(2, 4, 1), nn.BatchNorm2d(4), act())
        self.ca = CoordAttention(4)
        self.out = nn.Conv2d(4, 2, 1)
        self.fc = nn.Linear(2 * n_t * n_a, m)

    def forward(self, x):
        y = self.out(self.ca(self.conv(x)))
        return torch.sigmoid(self.fc(y.flatten(1)))


class WaveCSIDecoder(nn.Module):
    def __init__(self, m: int, n_t: int = 32, n_a: int = 32, c: int = 8, n_ccd: int = 2):
        super().__init__()
        self.shape = (2, n_t, n_a)
        self.fc = nn.Linear(m, 2 * n_t * n_a)
        self.conv_in = nn.Conv2d(2, 2, 3, padding=1)
        self.lf = nn.Conv2d(2, c, 3, padding=1)
        self.hf = nn.Conv2d(6, c, 3, padding=1)
        self.hf_deep = nn.Sequential(*[CCD(c) for _ in range(n_ccd)])
        self.lf2hf = nn.Conv2d(c, c, 3, padding=1)
        self.hf2lf = nn.Conv2d(c, c, 3, padding=1)
        self.ccd_hf = CCD(c)
        self.ccd_lf = CCD(c)
        self.out = nn.Conv2d(2 * c, 8, 1)

    def fc_parameters(self):
        return list(self.fc.parameters())

    def forward(self, s_hat, j=None):
        b = s_hat.shape[0]
        f_in = self.conv_in(self.fc(s_hat).view(b, *self.shape))
        x_ll, x_hf = haar_dwt(f_in)
        f_lf = self.lf(x_ll)
        f_hf = self.hf_deep(self.hf(x_hf))
        f_hf2 = self.ccd_hf(f_hf + self.lf2hf(f_lf))
        f_lf2 = self.ccd_lf(f_lf + self.hf2lf(f_hf))
        f_out = self.out(torch.cat([f_hf2, f_lf2], 1))
        h_a = torch.sigmoid(haar_iwt(f_out[:, :2], f_out[:, 2:]) + f_in)
        return h_a, torch.ones_like(h_a)
