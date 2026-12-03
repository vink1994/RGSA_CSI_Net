"""Test-set evaluation: NMSE (dB), rho, rho_w^2, MRT spectral efficiency and reliability ECE.

Test link realisations (bit noise and erasure uniforms) are drawn once per test sample
from a fixed seed (--link_seed) and reused for every model and condition, so all
comparisons are paired (Section 5.5).

Examples
  # ideal feedback under the checkpoint's own protocol (P1 or P2)
  python evaluate.py --ckpt runs/indoor_cr16_rgsa_P2_s1_seed0/best.pth

  # Table 4 grid: link SNRs (pi_e = 0) and erasure probabilities (error-free bits)
  python evaluate.py --ckpt runs/indoor_cr16_rgsa_P3_s2_seed0/best.pth \
      --snr_db 15 10 6 3 --erasure 0.05 0.10 0.20

  # Table 12: out-of-range and miscalibrated links
  python evaluate.py --ckpt ... --snr_db 0 -3 --erasure 0.30 --burst 0.20 \
      --cond snr=6,llr=0.5 --cond snr=6,llr=2 --no_ideal --tag mismatch

  # cross-environment test of an indoor model on outdoor data
  python evaluate.py --ckpt ... --scenario outdoor --snr_db 6 --tag cross

Generic conditions: --cond "snr=<dB>,erase=<pi_e>,burst=<mean length>,llr=<scale>,measure=<..>,crc=1"
Results go to <run dir>/eval_<tag>.json and are appended to results/all_results.csv.
"""
from __future__ import annotations

import argparse
import csv
import os

import torch

from rgsa_csi.data import make_loaders
from rgsa_csi.link import LinkCondition, draw_link_noise, feedback, transmit
from rgsa_csi.metrics import MetricAccumulator
from rgsa_csi.models import build_model, codeword_length
from rgsa_csi.utils import load_checkpoint, pick_device, save_json, set_seed

CSV_FIELDS = ["run", "base", "seed", "scenario", "cr", "model", "condition", "protocol",
              "nmse_db", "rho", "rho_w2", "ece"]


def get_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--data_root", default=None, help="override the data root stored in the checkpoint")
    p.add_argument("--synthetic", type=int, default=None)
    p.add_argument("--scenario", default=None, choices=["indoor", "outdoor"],
                   help="test scenario (default: the one the checkpoint was trained/adapted on)")
    p.add_argument("--ideal_protocol", default=None, choices=["P1", "P2"],
                   help="protocol of the 'ideal' column (default: P1 if trained under P1, else P2)")
    p.add_argument("--snr_db", type=float, nargs="*", default=[], help="P3 link SNRs (pi_e = 0)")
    p.add_argument("--erasure", type=float, nargs="*", default=[], help="P3 erasure probs (error-free bits)")
    p.add_argument("--burst", type=float, nargs="*", default=[],
                   help="P3 Gilbert-Elliott burst erasures at these average rates (error-free bits)")
    p.add_argument("--burst_len", type=float, default=4.0, help="mean burst length in segments")
    p.add_argument("--cond", action="append", default=[], help="generic P3 condition, see above")
    p.add_argument("--rel_measure", default=None, choices=["heuristic", "calibrated", "chance"],
                   help="override the reliability measure stored in the checkpoint")
    p.add_argument("--se_snr_db", type=float, nargs="*", default=[10.0], help="downlink SNRs for Eq. (32)")
    p.add_argument("--no_ideal", action="store_true")
    p.add_argument("--tag", default="test")
    p.add_argument("--results_csv", default="results/all_results.csv")
    p.add_argument("--link_seed", type=int, default=2026, help="fixed seed of the paired test link draws")
    p.add_argument("--device", default="auto")
    p.add_argument("--eval_batch_size", type=int, default=512)
    return p.parse_args(argv)


def parse_cond(spec: str, base: dict) -> tuple[str, LinkCondition]:
    kv = dict(item.split("=") for item in spec.split(","))
    c = dict(base)
    c["snr_db"] = float(kv["snr"]) if "snr" in kv else None
    c["erasure_prob"] = float(kv.get("erase", 0.0))
    if "burst" in kv:
        c["burst_len"] = float(kv["burst"])
    if "llr" in kv:
        c["llr_scale"] = float(kv["llr"])
    if "measure" in kv:
        c["rel_measure"] = kv["measure"]
    if "crc" in kv:
        c["crc_erase"] = kv["crc"] not in ("0", "false")
    label = spec.replace("=", "").replace(",", "_")
    return label, LinkCondition(**c)


@torch.no_grad()
def run_condition(model, loader, protocol, cond, device, se_snr, noise):
    model.eval()
    acc = MetricAccumulator(se_snr_db=se_snr)
    for batch in loader:
        x, idx = batch[0].to(device), batch[1]
        hf = batch[2].to(device) if len(batch) > 2 else None
        s = model.encoder(x)
        if protocol == "P3":
            s_hat, j, info = transmit(s, model.bits, cond, noise=noise.slice(idx).to(device), return_info=True)
            acc.update_reliability(j, info["correct"])
        else:
            s_hat, j = feedback(s, protocol, model.bits)
        h, _ = model.decoder(s_hat, j)
        acc.update(h, x, hf)
    return acc.result()


def main(argv=None):
    a = get_args(argv)
    set_seed(0)
    device = pick_device(a.device)
    ck = load_checkpoint(a.ckpt, device)
    cfg = dict(ck["config"])
    model = build_model(cfg).to(device)
    model.load_state_dict(ck["state_dict"])

    scenario = a.scenario or cfg.get("target_scenario") or cfg["scenario"]
    data_args = argparse.Namespace(**cfg)
    data_args.data_root = a.data_root or cfg["data_root"]
    data_args.synthetic = cfg.get("synthetic", 0) if a.synthetic is None else a.synthetic
    data_args.subset_frac, data_args.eval_batch_size, data_args.workers = 1.0, a.eval_batch_size, 0
    _, _, test_loader, _ = make_loaders(data_args, scenario=scenario)

    m = codeword_length(cfg["cr"])
    noise = draw_link_noise(len(test_loader.dataset), m, cfg.get("bits", 4), a.link_seed, cfg.get("segment_len", 16))

    base = dict(segment_len=cfg.get("segment_len", 16), crc_erase=cfg.get("crc_erase", False),
                rel_measure=a.rel_measure or cfg.get("rel_measure", "heuristic"))
    ideal_p = a.ideal_protocol or ("P1" if cfg["protocol"] == "P1" else "P2")
    points = []
    if not a.no_ideal:
        points.append(("ideal", ideal_p, None))
    points += [(f"snr{s:g}dB", "P3", LinkCondition(snr_db=s, **base)) for s in a.snr_db]
    points += [(f"erase{e:g}", "P3", LinkCondition(erasure_prob=e, **base)) for e in a.erasure]
    points += [(f"burst{e:g}", "P3", LinkCondition(erasure_prob=e, burst_len=a.burst_len, **base)) for e in a.burst]
    points += [(lbl, "P3", c) for lbl, c in (parse_cond(sp, base) for sp in a.cond)]

    run = os.path.basename(os.path.dirname(os.path.abspath(a.ckpt)))
    base_name, _, seed = run.rpartition("_seed")
    tag_scen = "" if scenario == (cfg.get("target_scenario") or cfg["scenario"]) else f"@{scenario}"
    results = {}
    for label, proto, cond in points:
        r = run_condition(model, test_loader, proto, cond, device, a.se_snr_db, noise)
        r["protocol"] = proto
        results[label] = r
        se = " ".join(f"SE@{s:g}dB={r[f'se_{s:g}dB']:.3f}" for s in a.se_snr_db)
        ece = f" ECE {r['ece']:.3f}" if "ece" in r else ""
        print(f"{run:50s} {label + tag_scen:22s} {proto}  NMSE {r['nmse_db']:7.2f} dB  rho {r['rho']:.4f}  "
              f"rho_w2 {r['rho_w2']:.4f}{ece}  {se}")

    out = os.path.join(os.path.dirname(os.path.abspath(a.ckpt)), f"eval_{a.tag}.json")
    save_json({"ckpt": a.ckpt, "config": cfg, "scenario": scenario, "results": results}, out)

    os.makedirs(os.path.dirname(a.results_csv) or ".", exist_ok=True)
    se_fields = [f"se_{s:g}dB" for s in a.se_snr_db] + [f"se_perfect_{s:g}dB" for s in a.se_snr_db]
    new = not os.path.exists(a.results_csv)
    with open(a.results_csv, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(CSV_FIELDS + ["se"])
        for label, r in results.items():
            se = ";".join(f"{k}={r[k]:.4f}" for k in se_fields)
            w.writerow([run, base_name, seed, scenario, cfg["cr"], cfg["model"], label + tag_scen, r["protocol"],
                        f"{r['nmse_db']:.3f}", f"{r['rho']:.5f}", f"{r['rho_w2']:.5f}",
                        f"{r['ece']:.4f}" if "ece" in r else "", se])
    return results


if __name__ == "__main__":
    main()
