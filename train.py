"""Two-stage training of RGSA-CSI-Net (manuscript Section 4.9) and of the baselines.

Stage I  (ideal link):    python train.py --stage 1 --protocol P2 --scenario indoor --cr 16 --seed 0
Stage II (impaired link): python train.py --stage 2 --init runs/<stage1>/best.pth

Protocols (Section 5.2): P1 unquantised error-free, P2 quantised error-free,
P3 quantised + BPSK/AWGN bit errors + segment erasures (Stage II).
The seed sets the initialisation, data order, Stage II subset and training link draws.
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import time

import torch

from rgsa_csi.data import make_loaders
from rgsa_csi.link import LinkCondition
from rgsa_csi.losses import CompositeLoss
from rgsa_csi.metrics import nmse_per_sample
from rgsa_csi.models import build_model
from rgsa_csi.utils import load_checkpoint, pick_device, save_json, set_seed

ARCH_KEYS = ["model", "cr", "bits", "rel_input", "rel_map", "no_rgfa", "no_rpe", "no_tcsa", "no_skip",
             "blocks", "heads", "affinity", "sparsify", "dropout"]


def get_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # data
    p.add_argument("--data_root", default="data")
    p.add_argument("--scenario", default="indoor", choices=["indoor", "outdoor"])
    p.add_argument("--synthetic", type=int, default=0, help="N synthetic samples (smoke test only)")
    # model
    p.add_argument("--model", default="rgsa", choices=["rgsa", "wavecsi"])
    p.add_argument("--cr", type=int, default=16, help="compression ratio 1/eta (4, 8, 16, 32, 64)")
    p.add_argument("--bits", type=int, default=4)
    p.add_argument("--rel_input", default="rgsa", choices=["rgsa", "none", "concat", "film"],
                   help="how the decoder receives j: proposed (rgsa), none (= w/o RGFA), "
                        "concatenation or FiLM baselines")
    p.add_argument("--rel_map", default="abs", choices=["abs", "sq", "uni", "lrn"])
    p.add_argument("--no_rgfa", action="store_true", help="ablation: no reliability input (= --rel_input none)")
    p.add_argument("--no_rpe", action="store_true", help="ablation: no reliability prior")
    p.add_argument("--no_tcsa", action="store_true", help="ablation: Conv3x3 blocks instead of TCSA")
    p.add_argument("--no_skip", action="store_true", help="ablation: no U-Net skip connection")
    p.add_argument("--blocks", type=int, default=2)
    p.add_argument("--heads", type=int, default=2)
    p.add_argument("--affinity", default="thr_cos", choices=["thr_cos", "cos", "dot", "energy"])
    p.add_argument("--sparsify", default="relu", choices=["relu", "softmax"])
    p.add_argument("--dropout", type=float, default=0.3)
    # loss
    p.add_argument("--loss", default="auto", choices=["auto", "composite", "mse"],
                   help="auto: composite for rgsa, mse for wavecsi")
    p.add_argument("--kappa", type=float, default=1.0)
    p.add_argument("--lambda1", type=float, default=0.1)
    p.add_argument("--lambda2", type=float, default=0.05)
    # training schedule
    p.add_argument("--stage", type=int, default=1, choices=[1, 2])
    p.add_argument("--protocol", default=None, choices=["P1", "P2", "P3"],
                   help="default: P2 for stage 1, P3 for stage 2")
    p.add_argument("--init", default=None, help="Stage I checkpoint for Stage II")
    p.add_argument("--stage2_mode", default="transfer", choices=["transfer", "reinit", "scratch", "joint"],
                   help="transfer: frozen encoder+FC (default); reinit: decoder re-initialised except FC; "
                        "scratch: whole decoder trained from scratch (encoder frozen); "
                        "joint: encoder and decoder fine-tuned")
    p.add_argument("--target_scenario", default=None, choices=["indoor", "outdoor"],
                   help="Stage II on another scenario (cross-environment transfer, Section 6.7)")
    p.add_argument("--epochs", type=int, default=None, help="default 600 (stage 1) / 150 (stage 2)")
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--eval_batch_size", type=int, default=512)
    p.add_argument("--lr", type=float, default=None, help="default 1e-3 (stage 1) / 1e-4 (stage 2)")
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--sched", default="step", choices=["step", "cosine"])
    p.add_argument("--step_size", type=int, default=150)
    p.add_argument("--gamma", type=float, default=0.5)
    p.add_argument("--subset_frac", type=float, default=None, help="default 1.0 (stage 1) / 0.2 (stage 2)")
    p.add_argument("--snr_range", type=float, nargs=2, default=[0.0, 20.0], help="Stage II link SNR (dB)")
    p.add_argument("--erasure_range", type=float, nargs=2, default=[0.0, 0.25])
    p.add_argument("--segment_len", type=int, default=16)
    p.add_argument("--rel_measure", default="heuristic", choices=["heuristic", "calibrated", "chance"],
                   help="entry reliability: Eq. (5), (5a) or (5b)")
    p.add_argument("--crc_erase", action="store_true", help="also erase segments whose CRC fails")
    p.add_argument("--val_snr_db", type=float, default=6.0, help="Stage II validation link SNR")
    p.add_argument("--val_erasure", type=float, default=0.10)
    # misc
    p.add_argument("--out", default="runs")
    p.add_argument("--name", default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--log_every", type=int, default=1)
    a = p.parse_args(argv)

    s1 = a.stage == 1
    a.protocol = a.protocol or ("P2" if s1 else "P3")
    a.epochs = a.epochs if a.epochs is not None else (600 if s1 else 150)
    a.lr = a.lr if a.lr is not None else (1e-3 if s1 else 1e-4)
    a.subset_frac = a.subset_frac if a.subset_frac is not None else (1.0 if s1 else 0.2)
    if a.loss == "auto":
        a.loss = "composite" if a.model == "rgsa" else "mse"
    if a.no_rgfa:
        a.rel_input = "none"
    if a.stage == 2 and a.init is None:
        p.error("--stage 2 requires --init <stage-1 checkpoint>")
    return a


def run_name(a):
    tags = []
    if a.rel_input != "rgsa":
        tags.append("no_rgfa" if a.rel_input == "none" else f"rel-{a.rel_input}")
    for k in ["no_rpe", "no_tcsa", "no_skip"]:
        if getattr(a, k):
            tags.append(k)
    if a.rel_map != "abs":
        tags.append(f"rel-{a.rel_map}")
    if a.affinity != "thr_cos":
        tags.append(f"aff-{a.affinity}")
    if a.sparsify != "relu":
        tags.append(a.sparsify)
    if a.blocks != 2:
        tags.append(f"L{a.blocks}")
    if a.heads != 2:
        tags.append(f"h{a.heads}")
    if a.loss == "composite" and (a.kappa, a.lambda1, a.lambda2) != (1.0, 0.1, 0.05):
        tags.append(f"k{a.kappa:g}_l1{a.lambda1:g}_l2{a.lambda2:g}")
    if a.rel_measure != "heuristic":
        tags.append(f"j-{a.rel_measure}")
    if a.crc_erase:
        tags.append("crc")
    if a.stage == 2 and a.stage2_mode != "transfer":
        tags.append(a.stage2_mode)
    tag = ("_" + "-".join(tags)) if tags else ""
    scen = a.scenario
    if a.stage == 2 and a.target_scenario and a.target_scenario != a.scenario:
        scen = f"{a.scenario}-to-{a.target_scenario}"
    return f"{scen}_cr{a.cr}_{a.model}{tag}_{a.protocol}_s{a.stage}_seed{a.seed}"


def link_condition(a, train: bool):
    if a.protocol != "P3":
        return None
    common = dict(segment_len=a.segment_len, rel_measure=a.rel_measure, crc_erase=a.crc_erase)
    if train:
        return LinkCondition(snr_db_range=tuple(a.snr_range), erasure_range=tuple(a.erasure_range), **common)
    return LinkCondition(snr_db=a.val_snr_db, erasure_prob=a.val_erasure, **common)


@torch.no_grad()
def validate(model, loader, a, device):
    model.eval()
    gen = torch.Generator(device=device).manual_seed(1234)  # identical link draws every epoch
    cond = link_condition(a, train=False)
    acc = []
    for (x,) in loader:
        x = x.to(device)
        h, _ = model(x, a.protocol, cond, gen)
        acc.append(nmse_per_sample(h, x).cpu())
    nmse = torch.cat(acc).mean().item()
    return 10 * math.log10(max(nmse, 1e-30))


def prepare_stage2(model, a, device):
    ck = load_checkpoint(a.init, device)
    model.load_state_dict(ck["state_dict"])
    if a.stage2_mode in ("reinit", "scratch"):
        torch.manual_seed(a.seed + 1)
        fresh = build_model(ck["config"]).to(device)
        fc_state = {k: v.clone() for k, v in model.decoder.fc.state_dict().items()}
        model.decoder = fresh.decoder
        if a.stage2_mode == "reinit":
            model.decoder.fc.load_state_dict(fc_state)
    frozen = []
    if a.stage2_mode in ("transfer", "reinit"):
        frozen = list(model.encoder.parameters()) + model.decoder.fc_parameters()
    elif a.stage2_mode == "scratch":
        frozen = list(model.encoder.parameters())
    if frozen:
        for prm in frozen:
            prm.requires_grad_(False)
    return frozen


def main(argv=None):
    a = get_args(argv)
    set_seed(a.seed)
    device = pick_device(a.device)

    if a.stage == 2:  # architecture comes from the Stage I checkpoint
        cfg = load_checkpoint(a.init, "cpu")["config"]
        for k in ARCH_KEYS:
            if k in cfg:
                setattr(a, k, cfg[k])
        a.scenario = cfg.get("scenario", a.scenario)
        a.init_seed = cfg.get("seed")

    a.name = a.name or run_name(a)
    out_dir = os.path.join(a.out, a.name)
    os.makedirs(out_dir, exist_ok=True)
    cfg = vars(a).copy()
    save_json(cfg, os.path.join(out_dir, "config.json"))

    model = build_model(cfg).to(device)
    frozen = prepare_stage2(model, a, device) if a.stage == 2 else []
    freeze_encoder = a.stage == 2 and a.stage2_mode != "joint"

    train_loader, val_loader, _, alpha = make_loaders(a, scenario=a.target_scenario or a.scenario)
    cfg["alpha"] = alpha
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=a.lr, weight_decay=a.weight_decay)
    if a.sched == "step":
        sched = torch.optim.lr_scheduler.StepLR(opt, a.step_size, a.gamma)
    else:
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs, eta_min=1e-6)
    crit = CompositeLoss(a.kappa, a.lambda1, a.lambda2, kind=a.loss)
    train_cond = link_condition(a, train=True)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"[{a.name}] device={device} params={n_params:,} trainable={sum(p.numel() for p in params):,} "
          f"frozen={sum(p.numel() for p in frozen):,} train_batches={len(train_loader)}")

    log_path = os.path.join(out_dir, "log.csv")
    with open(log_path, "w", newline="") as f:
        csv.writer(f).writerow(["epoch", "lr", "train_loss", "val_nmse_db", "seconds"])

    gen = torch.Generator(device=device).manual_seed(a.seed + 99)  # training link draws
    best, history, t_start = float("inf"), [], time.time()
    for ep in range(1, a.epochs + 1):
        model.train()
        if freeze_encoder:
            model.encoder.eval()  # keep Stage I BatchNorm statistics of the UE encoder
        t0, tot, nb = time.time(), 0.0, 0
        for (x,) in train_loader:
            x = x.to(device, non_blocking=True)
            h, rel = model(x, a.protocol, train_cond, gen)
            loss, _ = crit(h, x, rel)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot, nb = tot + loss.item(), nb + 1
        sched.step()
        val = validate(model, val_loader, a, device)
        history.append(val)
        ckpt = {"config": cfg, "state_dict": model.state_dict(), "epoch": ep, "val_nmse_db": val}
        if val < best:
            best = val
            torch.save(ckpt, os.path.join(out_dir, "best.pth"))
        torch.save(ckpt, os.path.join(out_dir, "last.pth"))
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow([ep, opt.param_groups[0]["lr"], tot / max(nb, 1), val, time.time() - t0])
        if ep % a.log_every == 0 or ep == a.epochs:
            print(f"epoch {ep:4d}/{a.epochs} loss {tot / max(nb, 1):.5f} val NMSE {val:7.2f} dB "
                  f"(best {best:7.2f}) {time.time() - t0:.1f}s")
    # convergence: first epoch within 0.1 dB of the best validation NMSE
    conv = next(i + 1 for i, v in enumerate(history) if v <= best + 0.1)
    hours = (time.time() - t_start) / 3600
    save_json({"best_val_nmse_db": best, "epochs": a.epochs, "converged_epoch": conv,
               "hours_total": hours, "hours_to_convergence": hours * conv / a.epochs,
               "device": str(device)}, os.path.join(out_dir, "summary.json"))
    print(f"done: best val NMSE {best:.2f} dB (converged at epoch {conv}) -> {os.path.join(out_dir, 'best.pth')}")
    return os.path.join(out_dir, "best.pth")


if __name__ == "__main__":
    main()
