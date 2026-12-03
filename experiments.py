"""Run the experiments behind each table and figure of the revised manuscript.

    python experiments.py --list                         # what each table needs
    python experiments.py --table 4 --dry_run            # print the commands only
    python experiments.py --table 4 --data_root data     # train (if needed) + evaluate, 5 seeds
    python experiments.py --table all --seeds 0 1 2 3 4
    python aggregate.py                                  # mean ± std over seeds

Every variant and seed is trained separately through both stages (Section 5.2,
"Checkpoint mapping"): P1/P2 results use Stage I models trained without/with the
quantiser; P3 results use the Stage II model adapted from the P2 model of the same
variant and seed. Finished runs (runs/<name>/best.pth) are skipped, so the runner can be
stopped and resumed. --quick (3 epochs) with --synthetic N checks the pipeline only.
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
FIG2 = ["--snr_db", "0", "3", "6", "10", "15", "20", "--erasure", "0.05", "0.10", "0.15", "0.20", "0.25",
        "--no_ideal", "--tag", "fig2"]
MISMATCH = ["--snr_db", "0", "-3", "--erasure", "0.30", "--burst", "0.20",
            "--cond", "snr=6,llr=0.5", "--cond", "snr=6,llr=2", "--no_ideal", "--tag", "mismatch"]

DESCRIPTION = {
    "1": "Table 1: per-module complexity (no training; runs complexity.py)",
    "2": "Tables 2-3: P1 NMSE, rho and rho_w^2, all ratios, both scenarios",
    "4": "Table 4: robustness at eta=1/16 indoor: w/o RGFA, concat, FiLM, WaveCSI-Net (matched payload), proposed",
    "5": "Table 5: component-removal ablation (P1 at 1/4, 1/16, 1/64; P3 at 6 dB)",
    "6": "Table 6: attention-affinity ablation",
    "7": "Table 7: reliability-mapping ablation",
    "8": "Table 8: loss-function ablation",
    "9": "Table 9: kappa sensitivity and training strategy (incl. Stage II convergence)",
    "9b": "Section 6.4(5): single-run sensitivity to TCSA blocks L and heads k_h",
    "10": "Table 10: MRT spectral efficiency (P3, 10 dB feedback link)",
    "11": "Table 11: reliability measures Eq. (5) / (5a) / (5b) with ECE",
    "12": "Table 12 + Section 6.7: mismatched links, localisation analysis, cross-environment transfer",
}


class Job:
    def __init__(self, train_args, evals=None, init_from=None, analyze=False):
        self.train_args = train_args  # list[str], without --seed
        self.evals = evals or []  # list[list[str]] of evaluate.py arguments
        self.init_from = init_from  # Job whose best.pth initialises Stage II
        self.analyze = analyze


def name_of(args):
    extra = ["--init", "x"] if "--stage" in args and args[args.index("--stage") + 1] == "2" else []
    return train_mod.run_name(train_mod.get_args(args + extra))


def stage1(variant, sc, cr, protocol, evals=None):
    return Job(["--scenario", sc, "--cr", str(cr)] + variant + ["--stage", "1", "--protocol", protocol], evals)


def chain(variant, sc="indoor", cr=16, s1_evals=None, s2_evals=None, s2_extra=None, analyze=False):
    """Stage I (P2) followed by Stage II (P3) for one variant."""
    s1 = stage1(variant, sc, cr, "P2", s1_evals)
    s2 = Job(["--scenario", sc, "--cr", str(cr)] + variant + ["--stage", "2"] + (s2_extra or []),
             s2_evals if s2_evals is not None else [P3_GRID], init_from=s1, analyze=analyze)
    return [s1, s2]


def p1(variant, sc, cr, evals=None):
    return [stage1(variant, sc, cr, "P1", evals or [[]])]


def table_jobs(t):
    jobs = []
    if t == "2":
        for sc in SCEN:
            for cr in CRS:
                jobs += p1([], sc, cr)
    elif t == "4":
        for v in (["--rel_input", "none"], ["--rel_input", "concat"], ["--rel_input", "film"],
                  ["--model", "wavecsi"], []):
            jobs += chain(v, s2_evals=[P3_GRID, FIG2])
    elif t == "5":
        for v in ([], ["--no_tcsa"], ["--sparsify", "softmax"], ["--affinity", "dot"], ["--rel_input", "none"],
                  ["--rel_map", "uni"], ["--no_rpe"], ["--no_skip"]):
            for sc in SCEN:
                for cr in (4, 16, 64):
                    jobs += p1(v, sc, cr)
            jobs += chain(v, s2_evals=[["--snr_db", "6"]])
    elif t == "6":
        for v in (["--affinity", "dot"], ["--affinity", "cos"], ["--sparsify", "softmax"],
                  ["--affinity", "energy"], []):
            jobs += p1(v, "indoor", 16) + p1(v, "indoor", 64)
            jobs += chain(v, s2_evals=[["--snr_db", "6"]])
    elif t == "7":
        for v in (["--rel_input", "none"], ["--rel_map", "uni"], ["--rel_map", "lrn"], ["--rel_map", "sq"], []):
            jobs += p1(v, "indoor", 16)
            jobs += chain(v, s2_evals=[["--snr_db", "6", "3", "--erasure", "0.20"]])
    elif t == "8":
        for v in (["--kappa", "0", "--lambda1", "0", "--lambda2", "0"], ["--lambda1", "0", "--lambda2", "0"],
                  ["--lambda2", "0"], ["--lambda1", "0"], []):
            jobs += p1(v, "indoor", 16)
            jobs += chain(v, s2_evals=[["--snr_db", "6"]])
    elif t == "9":
        for v in (["--kappa", "0.5"], ["--kappa", "2"], []):
            jobs += p1(v, "indoor", 16)
            jobs += chain(v, s1_evals=[["--snr_db", "6", "--tag", "stage1_only"]], s2_evals=[["--snr_db", "6"]])
        for mode, extra in (("reinit", []), ("joint", []), ("scratch", ["--epochs", "420"])):
            jobs += chain([], s2_extra=["--stage2_mode", mode] + extra, s2_evals=[["--snr_db", "6"]])
    elif t == "9b":
        for v in (["--blocks", "1"], ["--blocks", "3"], ["--blocks", "4"], ["--heads", "1"], ["--heads", "4"], []):
            jobs += p1(v, "indoor", 16)
            jobs += chain(v, s2_evals=[["--snr_db", "6"]])
    elif t == "10":
        se = ["--snr_db", "10", "--se_snr_db", "10", "--no_ideal", "--tag", "se"]
        fig3 = ["--snr_db", "10", "--se_snr_db", "-5", "0", "5", "10", "15", "20", "--no_ideal", "--tag", "fig3"]
        for sc in SCEN:
            for cr in (16, 64):
                for v in (["--rel_input", "none"], []):
                    jobs += chain(v, sc, cr, s2_evals=[se] + ([fig3] if (sc, cr) == ("indoor", 16) else []))
    elif t == "11":
        grid = ["--snr_db", "15", "10", "6", "3", "--erasure", "0.20", "--no_ideal", "--tag", "measure"]
        for meas in ("heuristic", "calibrated", "chance"):
            jobs += chain([], s2_extra=["--rel_measure", meas], s2_evals=[grid])
    elif t == "12":
        for v in (["--rel_input", "none"], ["--rel_map", "uni"]):
            jobs += chain(v, s2_evals=[MISMATCH])
        jobs += chain([], s2_evals=[MISMATCH], analyze=True)
        # cross-environment transfer at eta = 1/16
        for src, dst in (("indoor", "outdoor"), ("outdoor", "indoor")):
            jobs += p1([], src, 16, evals=[["--scenario", dst, "--tag", "cross"]])
            jobs += chain([], src, 16, s2_evals=[["--snr_db", "6", "--scenario", dst, "--tag", "cross"]])
            jobs += chain([], src, 16, s2_extra=["--target_scenario", dst], s2_evals=[["--snr_db", "6"]])
    else:
        raise ValueError(t)
    return jobs


def run(cmd, dry):
    print("$ " + " ".join(shlex.quote(c) for c in cmd), flush=True)
    if not dry:
        subprocess.run(cmd, check=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--table", default=None, help="1,2,4,5,6,7,8,9,9b,10,11,12 or 'all'")
    p.add_argument("--list", action="store_true")
    p.add_argument("--dry_run", action="store_true")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--data_root", default="data")
    p.add_argument("--out", default="runs")
    p.add_argument("--device", default="auto")
    p.add_argument("--quick", action="store_true", help="3 epochs per stage, for a pipeline check")
    p.add_argument("--synthetic", type=int, default=0, help="N synthetic samples (pipeline check only)")
    p.add_argument("--extra", default="", help="extra args for train.py, e.g. '--batch_size 200'")
    a = p.parse_args()

    if a.list or not a.table:
        for k, v in DESCRIPTION.items():
            print(f"  --table {k:3s} {v}")
        return

    common = ["--data_root", a.data_root, "--out", a.out, "--device", a.device]
    if a.synthetic:
        common += ["--synthetic", str(a.synthetic)]
    quick = ["--epochs", "3"] if a.quick else []
    common += shlex.split(a.extra)
    py = sys.executable

    tables = list(DESCRIPTION) if a.table == "all" else a.table.split(",")
    done = set()
    for t in tables:
        print(f"\n===== {DESCRIPTION[t]} =====")
        if t == "1":
            run([py, "complexity.py", "--breakdown", "--baselines"], a.dry_run)
            continue
        seeds = a.seeds[:1] if t == "9b" else a.seeds
        for seed in seeds:
            sd = ["--seed", str(seed)]
            for job in table_jobs(t):
                targs = job.train_args + sd + common
                if quick:  # --quick overrides any --epochs of the job
                    targs = [x for i, x in enumerate(targs) if not (x == "--epochs" or
                             (i > 0 and targs[i - 1] == "--epochs"))] + quick
                if job.init_from is not None:
                    init = os.path.join(a.out, name_of(job.init_from.train_args + sd + common), "best.pth")
                    targs = targs + ["--init", init]
                name = name_of(job.train_args + sd + common)
                ckpt = os.path.join(a.out, name, "best.pth")
                if name not in done:
                    done.add(name)
                    if os.path.exists(ckpt):
                        print(f"# skip training, found {ckpt}")
                    else:
                        run([py, "train.py"] + targs, a.dry_run)
                for ev in job.evals:
                    run([py, "evaluate.py", "--ckpt", ckpt] + ev, a.dry_run)
                if job.analyze:
                    run([py, "analyze.py", "--ckpt", ckpt], a.dry_run)
    print("\nAggregate with: python aggregate.py")


if __name__ == "__main__":
    main()
