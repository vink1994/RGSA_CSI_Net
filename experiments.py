"""Run the experiments behind each table and figure of the manuscript.

    python experiments.py --list                      # show what each table needs
    python experiments.py --table 3 --dry_run         # print the commands only
    python experiments.py --table 5 --data_root data  # train (if needed) + evaluate
    python experiments.py --table all

Finished runs (runs/<name>/best.pth present) are skipped, so the script can be
interrupted and resumed. Every evaluation appends to results/all_results.csv.
Use --quick for a fast pipeline check (few epochs) before the full schedule.
"""
from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys

import train as train_mod

CRS = [4, 8, 16, 32, 64]
SCEN = ["indoor", "outdoor"]
P3_GRID = ["--snr_db", "15", "10", "6", "3", "--erasure", "0.05", "0.10", "0.20"]

DESCRIPTION = {
    "3": "Table III/IV/XII: P1 (unquantised, error-free) NMSE and rho, all ratios, both scenarios",
    "5": "Table V + Fig. 2: robustness at eta=1/16 indoor, B=4 (P2 ideal, P3 impaired)",
    "6": "Table VI: component-removal ablation (P1 at 1/4,1/16,1/64; P3 at 6 dB)",
    "7": "Table VII: attention-affinity ablation",
    "8": "Table VIII: reliability-mapping ablation",
    "9": "Table IX: loss-function ablation",
    "10": "Table X: sensitivity (blocks, heads, kappa) and training strategy",
    "11": "Table XI + Fig. 3: MRT spectral efficiency under P3 at 10 dB feedback-link SNR",
}


class Job:
    def __init__(self, train_args, eval_args=None, init_from=None):
        self.train_args = train_args          # list[str]
        self.eval_args = eval_args or []      # list[list[str]]
        self.init_from = init_from            # Job whose best.pth initialises Stage II


def name_of(args, base):
    full = base + args
    return train_mod.run_name(train_mod.get_args(full + (["--init", "x"] if "--stage" in args and
                                                         args[args.index("--stage") + 1] == "2" else [])))


def chain(variant, scenario, cr, model="rgsa", s2_extra=None, s1_eval=None, s2_eval=None):
    """Stage I under P2 followed by Stage II under P3 for one variant."""
    base = ["--model", model, "--scenario", scenario, "--cr", str(cr)] + variant
    s1 = Job(base + ["--stage", "1", "--protocol", "P2"], s1_eval)
    s2 = Job(base + ["--stage", "2"] + (s2_extra or []), s2_eval or [P3_GRID], init_from=s1)
    return [s1, s2]


def p1(variant, scenario, cr, model="rgsa", evals=None):
    base = ["--model", model, "--scenario", scenario, "--cr", str(cr)] + variant
    return [Job(base + ["--stage", "1", "--protocol", "P1"], evals or [[]])]


def table_jobs(t):
    jobs = []
    if t == "3":
        for sc in SCEN:
            for cr in CRS:
                jobs += p1([], sc, cr) + p1([], sc, cr, model="wavecsi")
    elif t == "5":
        for v, m in [([], "rgsa"), (["--no_rgfa"], "rgsa"), ([], "wavecsi")]:
            fig2 = ["--snr_db", "0", "3", "6", "10", "15", "20", "--erasure", "0.05", "0.10", "0.15",
                    "0.20", "0.25", "--tag", "fig2"]
            jobs += chain(v, "indoor", 16, m, s2_eval=[P3_GRID, fig2])
    elif t == "6":
        variants = [[], ["--no_tcsa"], ["--sparsify", "softmax"], ["--affinity", "dot"], ["--no_rgfa"],
                    ["--rel_map", "uni"], ["--no_rpe"], ["--no_skip"]]
        for v in variants:
            for sc in SCEN:
                for cr in [4, 16, 64]:
                    jobs += p1(v, sc, cr)
            jobs += chain(v, "indoor", 16, s2_eval=[["--snr_db", "6"]])
    elif t == "7":
        for v in [["--affinity", "dot"], ["--affinity", "cos"], ["--sparsify", "softmax"],
                  ["--affinity", "energy"], []]:
            jobs += p1(v, "indoor", 16) + p1(v, "indoor", 64)
            jobs += chain(v, "indoor", 16, s2_eval=[["--snr_db", "6"]])
    elif t == "8":
        for v in [["--no_rgfa"], ["--rel_map", "uni"], ["--rel_map", "lrn"], ["--rel_map", "sq"], []]:
            jobs += p1(v, "indoor", 16)
            jobs += chain(v, "indoor", 16, s2_eval=[["--snr_db", "6", "3", "--erasure", "0.20"]])
    elif t == "9":
        for v in [["--kappa", "0", "--lambda1", "0", "--lambda2", "0"],
                  ["--lambda1", "0", "--lambda2", "0"],
                  ["--lambda2", "0"], ["--lambda1", "0"], []]:
            jobs += p1(v, "indoor", 16)
            jobs += chain(v, "indoor", 16, s2_eval=[["--snr_db", "6"]])
    elif t == "10":
        for v in [["--blocks", "1"], ["--blocks", "3"], ["--blocks", "4"], ["--heads", "1"],
                  ["--heads", "4"], ["--kappa", "0.5"], ["--kappa", "2"], []]:
            jobs += p1(v, "indoor", 16)
            jobs += chain(v, "indoor", 16, s1_eval=[["--snr_db", "6", "--tag", "stage1_only"]],
                          s2_eval=[["--snr_db", "6"]])
        for mode in ["reinit", "joint"]:
            jobs += chain([], "indoor", 16, s2_extra=["--stage2_mode", mode], s2_eval=[["--snr_db", "6"]])
    elif t == "11":
        se = ["--snr_db", "10", "--se_snr_db", "10", "--no_ideal", "--tag", "se"]
        fig3 = ["--snr_db", "10", "--se_snr_db", "-5", "0", "5", "10", "15", "20", "--no_ideal", "--tag", "fig3"]
        for sc in SCEN:
            for cr in [16, 64]:
                for v, m in [([], "rgsa"), (["--no_rgfa"], "rgsa"), ([], "wavecsi")]:
                    ev = [se] + ([fig3] if (sc, cr) == ("indoor", 16) else [])
                    jobs += chain(v, sc, cr, m, s2_eval=ev)
    else:
        raise ValueError(t)
    return jobs


def run(cmd, dry):
    print("$ " + " ".join(shlex.quote(c) for c in cmd), flush=True)
    if not dry:
        subprocess.run(cmd, check=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--table", default=None, help="3,5,6,7,8,9,10,11 or 'all'")
    p.add_argument("--list", action="store_true")
    p.add_argument("--dry_run", action="store_true")
    p.add_argument("--data_root", default="data")
    p.add_argument("--out", default="runs")
    p.add_argument("--device", default="auto")
    p.add_argument("--quick", action="store_true", help="3 epochs per stage, for a pipeline check")
    p.add_argument("--synthetic", type=int, default=0, help="use N synthetic samples (pipeline check only)")
    p.add_argument("--extra", default="", help="extra args passed to train.py, e.g. '--batch_size 200'")
    a = p.parse_args()

    if a.list or not a.table:
        for k, v in DESCRIPTION.items():
            print(f"  --table {k:3s} {v}")
        return

    common = ["--data_root", a.data_root, "--out", a.out, "--device", a.device]
    if a.synthetic:
        common += ["--synthetic", str(a.synthetic)]
    if a.quick:
        common += ["--epochs", "3"]
    common += shlex.split(a.extra)

    tables = list(DESCRIPTION) if a.table == "all" else a.table.split(",")
    seen = set()
    py = sys.executable
    for t in tables:
        print(f"\n===== {DESCRIPTION[t]} =====")
        for job in table_jobs(t):
            targs = job.train_args + common
            if job.init_from is not None:
                init = os.path.join(a.out, name_of(job.init_from.train_args, common), "best.pth")
                targs = targs + ["--init", init]
            name = name_of(job.train_args, common)
            ckpt = os.path.join(a.out, name, "best.pth")
            if name not in seen:
                seen.add(name)
                if os.path.exists(ckpt):
                    print(f"# skip training, found {ckpt}")
                else:
                    run([py, "train.py"] + targs, a.dry_run)
            for ev in job.eval_args:
                run([py, "evaluate.py", "--ckpt", ckpt] + ev, a.dry_run)


if __name__ == "__main__":
    main()
