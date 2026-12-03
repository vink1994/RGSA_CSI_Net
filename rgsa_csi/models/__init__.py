"""Model factory: encoder + feedback link + decoder as one end-to-end system."""
from __future__ import annotations

import torch.nn as nn

from ..link import LinkCondition, LinkNoise, feedback
from .rgsa import LightweightEncoder, RGSADecoder
from .wavecsi import WaveCSIDecoder, WaveCSIEncoder


def codeword_length(cr: int, n_t: int = 32, n_a: int = 32) -> int:
    """M = 2 N_a N_t eta, with eta = 1/cr."""
    return 2 * n_t * n_a // cr


class CSIFeedbackSystem(nn.Module):
    def __init__(self, encoder: nn.Module, decoder: nn.Module, bits: int = 4):
        super().__init__()
        self.encoder, self.decoder, self.bits = encoder, decoder, bits

    def forward(self, x, protocol="P1", cond: LinkCondition | None = None, generator=None,
                noise: LinkNoise | None = None):
        s = self.encoder(x)
        s_hat, j = feedback(s, protocol, self.bits, cond, generator, noise)
        h_a, rel = self.decoder(s_hat, j)
        return h_a, rel


def build_model(cfg: dict) -> CSIFeedbackSystem:
    """cfg keys: model, cr, bits, n_t, n_a and the ablation switches of RGSADecoder."""
    n_t, n_a = cfg.get("n_t", 32), cfg.get("n_a", 32)
    m = codeword_length(cfg["cr"], n_t, n_a)
    if cfg["model"] == "rgsa":
        enc = LightweightEncoder(m, n_t, n_a)
        rel_input = cfg.get("rel_input", "rgsa")
        if cfg.get("no_rgfa", False):
            rel_input = "none"
        dec = RGSADecoder(
            m, n_t, n_a,
            rel_input=rel_input,
            rel_map=cfg.get("rel_map", "abs"),
            use_rpe=not cfg.get("no_rpe", False),
            use_tcsa=not cfg.get("no_tcsa", False),
            use_skip=not cfg.get("no_skip", False),
            num_blocks=cfg.get("blocks", 2),
            heads=cfg.get("heads", 2),
            affinity=cfg.get("affinity", "thr_cos"),
            sparsify=cfg.get("sparsify", "relu"),
            dropout=cfg.get("dropout", 0.3),
        )
    elif cfg["model"] == "wavecsi":
        enc = WaveCSIEncoder(m, n_t, n_a)
        dec = WaveCSIDecoder(m, n_t, n_a)
    else:
        raise ValueError(cfg["model"])
    return CSIFeedbackSystem(enc, dec, cfg.get("bits", 4))


__all__ = ["CSIFeedbackSystem", "build_model", "codeword_length"]
