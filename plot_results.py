"""Supplementary plots (not figures of the manuscript): NMSE vs feedback-link impairment
and SE loss vs downlink SNR,
from the evaluation JSON files written by experiments.py (tables 4 and 10). Curves are
means over the available seeds (one seed, seed 0, for the reported runs), with +/- one standard
deviation shaded when more than one seed is available.

    python plot_results.py --runs runs --out figures
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import statistics as st

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

MODELS = [
    ("indoor_cr16_rgsa_no_rgfa_P3_s2", "No reliability input (w/o RGFA)", "s--"),
    ("indoor_cr16_rgsa_rel-concat_P3_s2", "Reliability by concatenation", "v:"),
    ("indoor_cr16_rgsa_rel-film_P3_s2", "Reliability by FiLM", "^-."),
    ("indoor_cr16_wavecsi_P3_s2", "WaveCSI-Net (matched payload)", "d:"),
    ("indoor_cr16_rgsa_P3_s2", "RGSA-CSI-Net", "o-"),
]


def load(runs, name, tag):
    """Results of every seed of run `name` for evaluation `tag`."""
    out = []
    for path in sorted(glob.glob(os.path.join(runs, f"{name}_seed*", f"eval_{tag}.json"))):
        with open(path) as f:
            out.append(json.load(f)["results"])
    if not out:
        print(f"missing {name}_seed*/eval_{tag}.json")
    return out


def curve(ax, xs, per_seed, style, label):
    mu = [st.mean(v) for v in per_seed]
    sd = [st.stdev(v) if len(v) > 1 else 0.0 for v in per_seed]
    ax.plot(xs, mu, style, label=label)
    ax.fill_between(xs, [m - d for m, d in zip(mu, sd)], [m + d for m, d in zip(mu, sd)], alpha=0.15)


def fig2(runs, out):
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    for name, label, style in MODELS:
        seeds = load(runs, name, "fig2")
        if not seeds:
            continue
        r0 = seeds[0]
        snr = sorted(float(k[3:-2]) for k in r0 if k.startswith("snr"))
        era = sorted(float(k[5:]) for k in r0 if k.startswith("erase"))
        if snr:
            curve(ax[0], snr, [[r[f"snr{x:g}dB"]["nmse_db"] for r in seeds] for x in snr], style, label)
        if era:
            curve(ax[1], era, [[r[f"erase{x:g}"]["nmse_db"] for r in seeds] for x in era], style, label)
    ax[0].set(xlabel="Feedback-link SNR (dB)", ylabel="NMSE (dB)", title="(a) bit errors")
    ax[1].set(xlabel="Segment erasure probability $\\pi_e$", ylabel="NMSE (dB)", title="(b) erasures")
    for a in ax:
        a.grid(alpha=0.3)
    if ax[0].get_legend_handles_labels()[0]:
        ax[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "S1_robustness.png"), dpi=300)


def fig3(runs, out):
    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    for name, label, style in MODELS:
        seeds = load(runs, name, "fig3")
        if not seeds:
            continue
        res = [next(iter(r.values())) for r in seeds]
        snrs = sorted(float(k[3:-2]) for k in res[0] if k.startswith("se_") and "perfect" not in k)
        curve(ax, snrs, [[r[f"se_perfect_{x:g}dB"] - r[f"se_{x:g}dB"] for r in res] for x in snrs], style, label)
    ax.set(xlabel="Downlink SNR (dB)", ylabel="SE loss vs perfect CSI (bit/s/Hz)")
    ax.grid(alpha=0.3)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "S2_SE_loss.png"), dpi=300)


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
