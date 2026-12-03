"""Test-set evaluation: NMSE (dB), correlation rho and MRT spectral efficiency.

Examples
  # ideal feedback under the checkpoint's own protocol (P1 or P2)
  python evaluate.py --ckpt runs/indoor_cr16_rgsa_P2_s1/best.pth

  # Table V grid: link SNRs and erasure probabilities under P3
  python evaluate.py --ckpt runs/indoor_cr16_rgsa_P3_s2/best.pth \
      --snr_db 15 10 6 3 --erasure 0.05 0.10 0.20

Results are written to <run dir>/eval_<tag>.json and appended to results/all_results.csv.
"""
from __future__ import annotations

import argparse
import csv
import os

import torch

from rgsa_csi.data import make_loaders
from rgsa_csi.link import LinkCondition
from rgsa_csi.metrics import MetricAccumulator
from rgsa_csi.models import build_model
from rgsa_csi.utils import load_checkpoint, pick_device, save_json, set_seed


def get_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--data_root", default=None, help="override the data root stored in the checkpoint")
    p.add_argument("--synthetic", type=int, default=None)
    p.add_argument("--ideal_protocol", default=None, choices=["P1", "P2"],
                   help="protocol for the 'ideal' column (default: P1 if trained under P1, else P2)")
    p.add_argument("--snr_db", type=float, nargs="*", default=[], help="P3 link SNRs (no erasures)")
    p.add_argument("--erasure", type=float, nargs="*", default=[], help="P3 erasure probs (error-free bits)")
    p.add_argument("--joint", type=float, nargs=2, action="append", default=[],
                   metavar=("SNR_DB", "PI_E"), help="P3 point with both impairments (repeatable)")
    p.add_argument("--se_snr_db", type=float, nargs="*", default=[10.0], help="downlink SNRs for Eq. (33)")
    p.add_argument("--no_ideal", action="store_true")
    p.add_argument("--tag", default="test")
    p.add_argument("--results_csv", default="results/all_results.csv")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--device", default="auto")
    p.add_argument("--eval_batch_size", type=int, default=512)
    return p.parse_args(argv)


@torch.no_grad()
def run_condition(model, loader, protocol, cond, device, se_snr, seed):
    model.eval()
    gen = torch.Generator(device=device).manual_seed(seed)
    acc = MetricAccumulator(se_snr_db=se_snr)
    for batch in loader:
        x = batch[0].to(device)
        hf = batch[1].to(device) if len(batch) > 1 else None
        h, _ = model(x, protocol, cond, gen)
        acc.update(h, x, hf)
    return acc.result()


def main(argv=None):
    a = get_args(argv)
    set_seed(a.seed)
    device = pick_device(a.device)
    ck = load_checkpoint(a.ckpt, device)
    cfg = dict(ck["config"])
    model = build_model(cfg).to(device)
    model.load_state_dict(ck["state_dict"])

    data_args = argparse.Namespace(**cfg)
    data_args.data_root = a.data_root or cfg["data_root"]
    data_args.synthetic = cfg.get("synthetic", 0) if a.synthetic is None else a.synthetic
    data_args.subset_frac, data_args.eval_batch_size, data_args.workers = 1.0, a.eval_batch_size, 0
    _, _, test_loader = make_loaders(data_args)

    ideal_p = a.ideal_protocol or ("P1" if cfg["protocol"] == "P1" else "P2")
    seg = cfg.get("segment_len", 16)
    points = []
    if not a.no_ideal:
        points.append(("ideal", ideal_p, None))
    points += [(f"snr{s:g}dB", "P3", LinkCondition(snr_db=s, segment_len=seg)) for s in a.snr_db]
    points += [(f"erase{e:g}", "P3", LinkCondition(snr_db=None, erasure_prob=e, segment_len=seg)) for e in a.erasure]
    points += [(f"snr{s:g}dB_erase{e:g}", "P3", LinkCondition(snr_db=s, erasure_prob=e, segment_len=seg))
               for s, e in a.joint]

    results = {}
    run = os.path.basename(os.path.dirname(os.path.abspath(a.ckpt)))
    for i, (label, proto, cond) in enumerate(points):
        r = run_condition(model, test_loader, proto, cond, device, a.se_snr_db, a.seed + i)
        r["protocol"] = proto
        results[label] = r
        se = " ".join(f"SE@{s:g}dB={r[f'se_{s:g}dB']:.3f}" for s in a.se_snr_db)
        print(f"{run:45s} {label:18s} {proto}  NMSE {r['nmse_db']:7.2f} dB  rho {r['rho']:.4f}  {se}")

    out = os.path.join(os.path.dirname(os.path.abspath(a.ckpt)), f"eval_{a.tag}.json")
    save_json({"ckpt": a.ckpt, "config": cfg, "results": results}, out)

    os.makedirs(os.path.dirname(a.results_csv) or ".", exist_ok=True)
    new = not os.path.exists(a.results_csv)
    with open(a.results_csv, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["run", "scenario", "cr", "model", "condition", "protocol", "nmse_db", "rho"]
                       + [f"se_{s:g}dB" for s in a.se_snr_db])
        for label, r in results.items():
            w.writerow([run, cfg["scenario"], cfg["cr"], cfg["model"], label, r["protocol"],
                        f"{r['nmse_db']:.3f}", f"{r['rho']:.5f}"] + [f"{r[f'se_{s:g}dB']:.4f}" for s in a.se_snr_db])
    return results


if __name__ == "__main__":
    main()
