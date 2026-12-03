"""COST 2100 data loading (manuscript Section 5.1).

Expected layout (the public files released with CsiNet):

    data/
      DATA_Htrainin.mat   DATA_Hvalin.mat   DATA_Htestin.mat   DATA_HtestFin_all.mat   (indoor)
      DATA_Htrainout.mat  DATA_Hvalout.mat  DATA_Htestout.mat  DATA_HtestFout_all.mat  (outdoor)

Each H*.mat holds key 'HT' with shape (N, 2048) = (N, 2 x 32 x 32) in [0, 1];
HF*_all.mat holds 'HF_all' with shape (N, 32 x 125), the complex spatial-frequency
CSI used for the correlation metric.

`synthetic_cost2100_like` creates clustered random angular-delay channels in the same
format. It exists only for smoke tests and must never be used for reported results.
"""
from __future__ import annotations

import os

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset, TensorDataset

from .transforms import normalise

FILES = {
    "indoor": {"train": "DATA_Htrainin.mat", "val": "DATA_Hvalin.mat",
               "test": "DATA_Htestin.mat", "test_f": "DATA_HtestFin_all.mat"},
    "outdoor": {"train": "DATA_Htrainout.mat", "val": "DATA_Hvalout.mat",
                "test": "DATA_Htestout.mat", "test_f": "DATA_HtestFout_all.mat"},
}


def _load_mat(path: str, key: str) -> np.ndarray:
    try:
        from scipy.io import loadmat

        return np.asarray(loadmat(path)[key])
    except NotImplementedError:  # MATLAB v7.3 -> HDF5
        import h5py

        with h5py.File(path, "r") as f:
            arr = f[key][()]
        if arr.dtype.names and "real" in arr.dtype.names:
            arr = arr["real"] + 1j * arr["imag"]
        return np.asarray(arr).T


def load_split(root: str, scenario: str, split: str, n_t: int = 32, n_a: int = 32, alpha: float | None = None):
    """Returns (X, alpha). Normalised files (real, in [0,1]) are used as X with alpha = 1.
    Complex truncated angular-delay files (N, N_t, N_a) are normalised by Eq. (2a); alpha is
    the largest |Re|/|Im| value of the split (pass the training-split alpha for val/test)."""
    x = _load_mat(os.path.join(root, FILES[scenario][split]), "HT")
    if np.iscomplexobj(x):
        h = torch.from_numpy(x.astype(np.complex64).reshape(len(x), n_t, n_a))
        if alpha is None:
            alpha = float(max(h.real.abs().max(), h.imag.abs().max()))
        return normalise(h, alpha).float().clamp(0.0, 1.0), alpha
    x = x.astype(np.float32)
    return torch.from_numpy(x.reshape(len(x), 2, n_t, n_a)), 1.0


def load_test_freq(root: str, scenario: str, n_t: int = 32, n_sc: int = 125) -> torch.Tensor | None:
    path = os.path.join(root, FILES[scenario]["test_f"])
    if not os.path.exists(path):
        return None
    hf = _load_mat(path, "HF_all").astype(np.complex64)
    return torch.from_numpy(hf.reshape(len(hf), n_t, n_sc))


def synthetic_cost2100_like(n: int, n_t: int = 32, n_a: int = 32, clusters: int = 3, seed: int = 0) -> torch.Tensor:
    """Clustered random angular-delay channels in COST 2100 file format (smoke tests only).

    Each cluster has a random mean angle/delay (energy concentrated in the first delay
    taps), Gaussian angular and delay spread and a random complex gain per tap.
    """
    g = torch.Generator().manual_seed(seed)
    ang = torch.arange(n_t).float()[None, :, None]
    dly = torch.arange(n_a).float()[None, None, :]
    h = torch.zeros(n, n_t, n_a, dtype=torch.complex64)
    for _ in range(clusters):
        mu_a = torch.rand(n, 1, 1, generator=g) * n_t
        mu_d = torch.rand(n, 1, 1, generator=g) * (n_a / 4)
        sd_a = 0.8 + 1.5 * torch.rand(n, 1, 1, generator=g)
        sd_d = 0.5 + 1.0 * torch.rand(n, 1, 1, generator=g)
        da = torch.remainder(ang - mu_a + n_t / 2, n_t) - n_t / 2  # circular angular distance
        env = torch.exp(-0.5 * (da / sd_a) ** 2 - 0.5 * ((dly - mu_d) / sd_d) ** 2)
        gain = torch.complex(torch.randn(n, 1, 1, generator=g), torch.randn(n, 1, 1, generator=g))
        phase = torch.exp(1j * 2 * torch.pi * torch.rand(n, n_t, n_a, generator=g)) * 0.3 + 0.7
        h = h + gain * env * phase
    h = h / h.abs().flatten(1).amax(1)[:, None, None] * 0.45
    return torch.stack([h.real + 0.5, h.imag + 0.5], 1).float()


def make_loaders(args, scenario: str | None = None):
    """Returns train/val/test DataLoaders (test batches carry the sample index, and the
    HF_all CSI when available) and the normalisation scale alpha of the training split."""
    scenario = scenario or args.scenario
    if args.synthetic:
        n = args.synthetic
        off = 0 if scenario == "indoor" else 10
        tr = synthetic_cost2100_like(n, seed=1 + off)
        va = synthetic_cost2100_like(max(n // 5, 64), seed=2 + off)
        te = synthetic_cost2100_like(max(n // 5, 64), seed=3 + off)
        hf, alpha = None, 1.0
    else:
        tr, alpha = load_split(args.data_root, scenario, "train")
        va, _ = load_split(args.data_root, scenario, "val", alpha=alpha)
        te, _ = load_split(args.data_root, scenario, "test", alpha=alpha)
        hf = load_test_freq(args.data_root, scenario)

    train_ds = TensorDataset(tr)
    frac = getattr(args, "subset_frac", 1.0)
    if frac < 1.0:  # Stage II uses a random fraction of the training set
        g = torch.Generator().manual_seed(args.seed)
        idx = torch.randperm(len(train_ds), generator=g)[: int(frac * len(train_ds))]
        train_ds = Subset(train_ds, idx.tolist())

    kw = dict(num_workers=args.workers, pin_memory=torch.cuda.is_available())
    index = torch.arange(len(te))
    test_ds = TensorDataset(te, index, hf) if hf is not None else TensorDataset(te, index)
    g = torch.Generator().manual_seed(args.seed)  # seed sets the data order
    return (
        DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, generator=g,
                   drop_last=len(train_ds) > args.batch_size, **kw),
        DataLoader(TensorDataset(va), batch_size=args.eval_batch_size, shuffle=False, **kw),
        DataLoader(test_ds, batch_size=args.eval_batch_size, shuffle=False, **kw),
        alpha,
    )
