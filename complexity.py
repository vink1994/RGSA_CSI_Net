"""Print parameter and MAC counts (manuscript Table 1 and Sections 4.10 / 6.6).

    python complexity.py               # all compression ratios
    python complexity.py --breakdown   # per-module breakdown at eta = 1/16 (Table 1)
    python complexity.py --baselines   # decoders without / with concatenated / FiLM reliability input
"""
from __future__ import annotations

import argparse

from rgsa_csi.complexity import system_complexity
from rgsa_csi.models import build_model

MODULES = [
    ("fc", "FC decoding (7)"),
    ("backproj", "Reliability back-projection (8)"),
    (("conv_in", "gate"), "RGFA (10)-(12)"),
    ("down", "Down-sampling (13)"),
    (("rpe_conv", "rpe_mlp"), "RPE (14)"),
    ("blocks", "TCSA blocks with calibration (17)-(24)"),
    (("up", "fuse", "final"), "U-Net up-sampling and fusion (25)-(27)"),
]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--breakdown", action="store_true")
    p.add_argument("--baselines", action="store_true")
    p.add_argument("--wavecsi", action="store_true", help="also list the WaveCSI-Net re-implementation")
    p.add_argument("--cr", type=int, nargs="*", default=[4, 8, 16, 32, 64])
    a = p.parse_args()

    print("| Model | 1/eta | Encoder MACs | Decoder MACs | Total MACs | Params |")
    print("|---|---|---|---|---|---|")
    for model in ["rgsa"] + (["wavecsi"] if a.wavecsi else []):
        for cr in a.cr:
            c = system_complexity(build_model({"model": model, "cr": cr}))
            print(f"| {model} | {cr} | {c['encoder_macs']/1e6:.2f}M | {c['decoder_macs']/1e6:.2f}M | "
                  f"{c['total_macs']/1e6:.2f}M | {c['total_params']/1e6:.3f}M |")

    if a.baselines:
        print("\n| Decoder (eta = 1/16) | Decoder MACs | Decoder params |\n|---|---|---|")
        for ri, label in (("rgsa", "RGSA-CSI-Net (proposed)"), ("none", "No reliability input (w/o RGFA)"),
                          ("concat", "Reliability by concatenation"), ("film", "Reliability by FiLM")):
            c = system_complexity(build_model({"model": "rgsa", "cr": 16, "rel_input": ri}))
            print(f"| {label} | {c['decoder_macs']/1e6:.2f}M | {c['decoder_params']/1e3:.2f}K |")

    if a.breakdown:
        s = build_model({"model": "rgsa", "cr": 16})
        c = system_complexity(s)
        bd = c["decoder_breakdown"]
        dec = s.decoder
        print("\n| Module | MACs (M) | Params (K) |\n|---|---|---|")
        print(f"| Encoder conv front end | {c['encoder_breakdown']['features']/1e6:.2f} | "
              f"{sum(p.numel() for p in s.encoder.features.parameters())/1e3:.2f} |")
        print(f"| Encoder FC | {c['encoder_breakdown']['fc']/1e6:.2f} | "
              f"{sum(p.numel() for p in s.encoder.fc.parameters())/1e3:.2f} |")
        for keys, label in MODULES:
            keys = keys if isinstance(keys, tuple) else (keys,)
            macs = sum(bd.get(k, 0) for k in keys)
            prm = sum(p.numel() for k in keys for p in getattr(dec, k).parameters()
                      if not (k == "backproj"))
            print(f"| {label} | {macs/1e6:.2f} | {prm/1e3:.2f} |")
        print(f"| Total | {c['total_macs']/1e6:.2f} | {c['total_params']/1e3:.2f} |")


if __name__ == "__main__":
    main()
