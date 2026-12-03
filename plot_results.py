"""Draw Fig. 2 (NMSE vs feedback-link impairment) and Fig. 3 (SE loss vs downlink SNR)
from the evaluation JSON files written by experiments.py (tables 5 and 11).

    python plot_results.py --runs runs --out figures
"""
from __future__ import annotations

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

MODELS = [
    ("indoor_cr16_wavecsi_P3_s2", "WaveCSI-Net (re-impl.)", "s--"),
    ("indoor_cr16_rgsa_no_rgfa_P3_s2", "RGSA-CSI-Net w/o RGFA", "^-."),
    ("indoor_cr16_rgsa_P3_s2", "RGSA-CSI-Net", "o-"),
]


def load(runs, name, tag):
    path = os.path.join(runs, name, f"eval_{tag}.json")
    if not os.path.exists(path):
        print(f"missing {path}")
        return None
    with open(path) as f:
        return json.load(f)["results"]


def fig2(runs, out):
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    for name, label, style in MODELS:
        r = load(runs, name, "fig2")
        if r is None:
            continue
        snr = sorted((float(k[3:-2]), v["nmse_db"]) for k, v in r.items() if k.startswith("snr"))
        era = sorted((float(k[5:]), v["nmse_db"]) for k, v in r.items() if k.startswith("erase"))
        if snr:
            ax[0].plot(*zip(*snr), style, label=label)
        if era:
            ax[1].plot(*zip(*era), style, label=label)
    ax[0].set(xlabel="Feedback-link SNR (dB)", ylabel="NMSE (dB)", title="(a) bit errors")
    ax[1].set(xlabel="Segment erasure probability $\\pi_e$", ylabel="NMSE (dB)", title="(b) erasures")
    for a in ax:
        a.grid(alpha=0.3)
    if ax[0].get_legend_handles_labels()[0]:
        ax[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "Fig2_robustness.png"), dpi=300)


def fig3(runs, out):
    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    for name, label, style in MODELS:
        r = load(runs, name, "fig3")
        if r is None:
            continue
        res = next(iter(r.values()))
        snrs = sorted(float(k[3:-2]) for k in res if k.startswith("se_") and "perfect" not in k)
        loss = [res[f"se_perfect_{s:g}dB"] - res[f"se_{s:g}dB"] for s in snrs]
        ax.plot(snrs, loss, style, label=label)
    ax.set(xlabel="Downlink SNR (dB)", ylabel="SE loss vs perfect CSI (bit/s/Hz)")
    ax.grid(alpha=0.3)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "Fig3_SE_loss.png"), dpi=300)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default="runs")
    p.add_argument("--out", default="figures")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    fig2(a.runs, a.out)
    fig3(a.runs, a.out)
    print(f"figures written to {a.out}/")


if __name__ == "__main__":
    main()
