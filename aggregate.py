"""Collect results per run and condition; mean +/- standard deviation when several seeds are
available (the reported results of Tables 2-12 are single runs with seed 0, Section 5.5).

    python aggregate.py                                  # all rows of results/all_results.csv
    python aggregate.py --filter indoor_cr16 --metric nmse_db rho
    python aggregate.py --summaries                      # Stage II convergence epochs / hours

Groups results by run (without the _seed<k> suffix) and condition; the standard
deviation uses the sample (n-1) estimate. Output: results/summary.csv and a Markdown table.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import statistics as st
from collections import defaultdict


def fmt(vals, digits):
    if not vals:
        return ""
    mu = st.mean(vals)
    sd = st.stdev(vals) if len(vals) > 1 else 0.0
    return f"{mu:.{digits}f}±{sd:.{digits}f}"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv", default="results/all_results.csv")
    p.add_argument("--out", default="results/summary.csv")
    p.add_argument("--filter", default="", help="substring the run base name must contain")
    p.add_argument("--metric", nargs="*", default=["nmse_db", "rho", "rho_w2", "ece"])
    p.add_argument("--summaries", action="store_true", help="aggregate runs/*/summary.json instead")
    p.add_argument("--runs", default="runs")
    a = p.parse_args()

    if a.summaries:
        groups = defaultdict(list)
        for path in glob.glob(os.path.join(a.runs, "*", "summary.json")):
            run = os.path.basename(os.path.dirname(path))
            if a.filter in run:
                groups[run.rpartition("_seed")[0]].append(json.load(open(path)))
        print("| run | seeds | best val NMSE (dB) | converged epoch | hours to convergence |\n|---|---|---|---|---|")
        for base, rows in sorted(groups.items()):
            print(f"| {base} | {len(rows)} | {fmt([r['best_val_nmse_db'] for r in rows], 2)} | "
                  f"{fmt([r['converged_epoch'] for r in rows], 0)} | {fmt([r['hours_to_convergence'] for r in rows], 2)} |")
        return

    # keep the most recent row for each (run, condition): re-evaluations overwrite earlier ones
    latest = {}
    with open(a.csv) as f:
        for row in csv.DictReader(f):
            if a.filter in row["base"]:
                latest[(row["run"], row["condition"])] = row
    groups = defaultdict(lambda: defaultdict(list))
    seeds = defaultdict(set)
    for (run, cond), row in latest.items():
        key = (row["base"], cond)
        seeds[key].add(row["seed"])
        for mtr in a.metric:
            if row.get(mtr):
                groups[key][mtr].append(float(row[mtr]))

    digits = {"nmse_db": 2, "rho": 4, "rho_w2": 4, "ece": 3}
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run", "condition", "n_seeds"] + a.metric)
        print("| run | condition | seeds | " + " | ".join(a.metric) + " |")
        print("|---|---|---|" + "---|" * len(a.metric))
        for (base, cond) in sorted(groups):
            cells = [fmt(groups[(base, cond)][mtr], digits.get(mtr, 3)) for mtr in a.metric]
            n = len(seeds[(base, cond)])
            w.writerow([base, cond, n] + cells)
            print(f"| {base} | {cond} | {n} | " + " | ".join(cells) + " |")
    print(f"\nwritten {a.out}")


if __name__ == "__main__":
    main()
