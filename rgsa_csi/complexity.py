"""Parameter and MAC counting (manuscript Section IV-J).

MACs are counted for convolutions, transposed convolutions, fully connected layers
and attention matrix products; normalisation, activations, pooling and other
element-wise operations are excluded. Counts are per CSI sample.
"""
from __future__ import annotations

import torch
import torch.nn as nn


def _conv_macs(m: nn.Conv2d, out: torch.Tensor) -> int:
    k = m.kernel_size[0] * m.kernel_size[1]
    return out[0].numel() * (m.in_channels // m.groups) * k


def _convt_macs(m: nn.ConvTranspose2d, inp: torch.Tensor) -> int:
    k = m.kernel_size[0] * m.kernel_size[1]
    return inp[0].numel() * (m.out_channels // m.groups) * k


@torch.no_grad()
def count_macs(module: nn.Module, *inputs) -> dict[str, int]:
    """Returns MACs per top-level named child of `module` (and 'total')."""
    counts: dict[str, int] = {}
    handles = []

    def owner(name: str) -> str:
        return name.split(".")[0] if name else "self"

    for name, m in module.named_modules():
        key = owner(name)
        if isinstance(m, nn.Conv2d):
            handles.append(m.register_forward_hook(
                lambda mod, i, o, k=key: counts.__setitem__(k, counts.get(k, 0) + _conv_macs(mod, o))))
        elif isinstance(m, nn.ConvTranspose2d):
            handles.append(m.register_forward_hook(
                lambda mod, i, o, k=key: counts.__setitem__(k, counts.get(k, 0) + _convt_macs(mod, i[0]))))
        elif isinstance(m, nn.Linear):
            handles.append(m.register_forward_hook(
                lambda mod, i, o, k=key: counts.__setitem__(k, counts.get(k, 0) + mod.in_features * mod.out_features)))
        if hasattr(m, "macs_extra"):
            handles.append(m.register_forward_hook(
                lambda mod, i, o, k=key: counts.__setitem__(k, counts.get(k, 0) + mod.macs_extra)))
    was_training = module.training
    module.eval()
    module(*inputs)
    module.train(was_training)
    for h in handles:
        h.remove()
    counts["total"] = sum(v for k, v in counts.items())
    return counts


def count_params(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def system_complexity(system) -> dict:
    """Encoder / decoder parameters and MACs of a CSIFeedbackSystem."""
    x = torch.rand(1, 2, 32, 32)
    s = system.encoder(x)
    enc = count_macs(system.encoder, x)
    dec = count_macs(system.decoder, s, torch.full_like(s, 0.9))
    return {
        "encoder_params": count_params(system.encoder),
        "decoder_params": count_params(system.decoder),
        "encoder_macs": enc["total"],
        "decoder_macs": dec["total"],
        "decoder_breakdown": {k: v for k, v in dec.items() if k != "total"},
        "encoder_breakdown": {k: v for k, v in enc.items() if k != "total"},
        "total_params": count_params(system),
        "total_macs": enc["total"] + dec["total"],
    }
