"""Localisation and sparsity analysis of a P3 checkpoint (manuscript Section 6.7).

  * AUROC with which the admission gate 1 - T_g, and the back-projected map 1 - J,
    identify the top 10 % positions of the true corruption map E = |R(A_d (s_hat - q))|;
  * Spearman correlation between 1 - T_g and E;
  * participation ratio of the columns of |A_d| (how many grid positions each codeword
    entry influences);
  * fraction of exactly-zero TCSA attention weights versus link SNR.

    python analyze.py --ckpt runs/indoor_cr16_rgsa_P3_s2_seed0/best.pth --snr_db 6 --sparsity_snr 20 6 3

Maps are averaged over their channels to the N_t x N_a grid; AUROC and Spearman are
computed per sample and averaged. Results go to <run dir>/analysis.json.
"""
from __future__ import annotations

import argparse
import os

import torch

from rgsa_csi.data import make_loaders
from rgsa_csi.link import LinkCondition, draw_link_noise, transmit
from rgsa_csi.models import build_model, codeword_length
from rgsa_csi.models.layers import ThresholdedChannelSparseAttention
from rgsa_csi.utils import load_checkpoint, pick_device, save_json


def _rank(x):
    """Average ranks along the last dimension (ties broken by order; continuous data)."""
    return x.argsort(-1).argsort(-1).float()


def auroc(score, label):
    """Per-row AUROC via the Mann-Whitney statistic. score/label: (n, P)."""
    r = _rank(score) + 1
    npos = label.sum(-1)
    nneg = label.shape[-1] - npos
    u = (r * label).sum(-1) - npos * (npos + 1) / 2
    return u / (npos * nneg)


def spearman(a, b):
    ra, rb = _rank(a), _rank(b)
    ra, rb = ra - ra.mean(-1, keepdim=True), rb - rb.mean(-1, keepdim=True)
    return (ra * rb).sum(-1) / (ra.norm(dim=-1) * rb.norm(dim=-1) + 1e-12)


def participation_ratio(w):
    a = w.abs()  # (P, M): column m = influence of codeword entry m on the P grid positions
    return ((a.sum(0) ** 2) / (a.pow(2).sum(0) + 1e-20)).mean().item()


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--data_root", default=None)
    p.add_argument("--snr_db", type=float, default=6.0)
    p.add_argument("--sparsity_snr", type=float, nargs="*", default=[20.0, 6.0, 3.0])
    p.add_argument("--top_frac", type=float, default=0.10)
    p.add_argument("--link_seed", type=int, default=2026)
    p.add_argument("--device", default="auto")
    a = p.parse_args()

    device = pick_device(a.device)
    ck = load_checkpoint(a.ckpt, device)
    cfg = dict(ck["config"])
    model = build_model(cfg).to(device).eval()
    model.load_state_dict(ck["state_dict"])
    dec = model.decoder
    if dec.rel_input != "rgsa":
        raise SystemExit("analysis needs the proposed decoder (rel_input='rgsa')")

    da = argparse.Namespace(**cfg)
    da.data_root = a.data_root or cfg["data_root"]
    da.subset_frac, da.eval_batch_size, da.workers = 1.0, 512, 0
    _, _, loader, _ = make_loaders(da, scenario=cfg.get("target_scenario") or cfg["scenario"])
    m = codeword_length(cfg["cr"])
    noise = draw_link_noise(len(loader.dataset), m, model.bits, a.link_seed, cfg.get("segment_len", 16))
    base = dict(segment_len=cfg.get("segment_len", 16), rel_measure=cfg.get("rel_measure", "heuristic"))

    attn = [mod for mod in dec.modules() if isinstance(mod, ThresholdedChannelSparseAttention)]
    w = dec.fc.weight.detach()
    out = {"participation_ratio": participation_ratio(w), "grid_positions": w.shape[0]}

    cond = LinkCondition(snr_db=a.snr_db, **base)
    au_g, au_j, rho_s = [], [], []
    for batch in loader:
        x, idx = batch[0].to(device), batch[1]
        s = model.encoder(x)
        s_hat, j, info = transmit(s, model.bits, cond, noise=noise.slice(idx).to(device), return_info=True)
        _, rel = dec(s_hat, j)
        n = x.shape[0]
        e_map = (dec.fc.weight @ (s_hat - info["q"]).t()).t().abs().view(n, *dec.shape).mean(1).flatten(1)
        g_score = (1.0 - dec.last_gate.mean(1)).flatten(1)
        j_score = (1.0 - rel.mean(1)).flatten(1)
        k = max(1, int(a.top_frac * e_map.shape[1]))
        thr = e_map.topk(k, dim=1).values[:, -1:]
        label = (e_map >= thr).float()
        valid = (label.sum(1) > 0) & (label.sum(1) < label.shape[1]) & (e_map.amax(1) > 0)
        if valid.any():
            au_g.append(auroc(g_score[valid], label[valid]))
            au_j.append(auroc(j_score[valid], label[valid]))
            rho_s.append(spearman(g_score[valid], e_map[valid]))
    if au_g:
        cat = lambda v: torch.cat(v)  # noqa: E731
        out.update(auroc_gate=cat(au_g).mean().item(), auroc_J=cat(au_j).mean().item(),
                   spearman_gate=cat(rho_s).mean().item(), n_samples=len(cat(au_g)))

    zero = {}
    for snr in a.sparsity_snr:
        c = LinkCondition(snr_db=snr, **base)
        fr = []
        for batch in loader:
            x, idx = batch[0].to(device), batch[1]
            s_hat, j = transmit(model.encoder(x), model.bits, c, noise=noise.slice(idx).to(device))
            dec(s_hat, j)
            fr += [mod.last_zero_frac for mod in attn if mod.last_zero_frac is not None]
        zero[f"{snr:g}dB"] = sum(fr) / max(len(fr), 1)
    out["zero_attention_fraction"] = zero

    for k_, v in out.items():
        print(f"{k_:28s} {v}")
    save_json(out, os.path.join(os.path.dirname(os.path.abspath(a.ckpt)), "analysis.json"))


if __name__ == "__main__":
    main()
