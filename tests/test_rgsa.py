import math

import pytest
import torch

from rgsa_csi.complexity import system_complexity
from rgsa_csi.data import synthetic_cost2100_like
from rgsa_csi.link import LinkCondition, bits_to_index, feedback, index_to_bits, quantise_index, transmit
from rgsa_csi.losses import CompositeLoss
from rgsa_csi.metrics import MetricAccumulator
from rgsa_csi.models import build_model
from rgsa_csi.models.wavecsi import haar_dwt, haar_iwt

# Table II / XII of the manuscript (MACs in M, params in M)
EXPECTED = {4: (8.27, 2.12), 8: (6.70, 1.07), 16: (5.91, 0.54), 32: (5.52, 0.28), 64: (5.32, 0.15)}


@pytest.mark.parametrize("cr", sorted(EXPECTED))
def test_complexity_matches_manuscript(cr):
    c = system_complexity(build_model({"model": "rgsa", "cr": cr}))
    macs, params = EXPECTED[cr]
    assert round(c["total_macs"] / 1e6, 2) == macs
    assert round(c["total_params"] / 1e6, 2) == params


def test_bit_mapping_roundtrip():
    idx = torch.randint(0, 16, (5, 64)).float()
    assert torch.equal(bits_to_index(index_to_bits(idx, 4)), idx)


def test_error_free_link_equals_quantiser():
    s = torch.rand(8, 128)
    s_hat, j = transmit(s, 4, LinkCondition(snr_db=None))
    assert torch.allclose(s_hat, quantise_index(s, 4) / 15)
    assert torch.all(j == 1)


def test_reliability_properties():
    s = torch.rand(64, 128)
    g = torch.Generator().manual_seed(0)
    _, j_hi = transmit(s, 4, LinkCondition(snr_db=20.0), g)
    _, j_lo = transmit(s, 4, LinkCondition(snr_db=3.0), g)
    assert j_hi.mean() > j_lo.mean()
    assert 0.0 <= j_lo.min() and j_lo.max() <= 1.0
    s_hat, j = transmit(s, 4, LinkCondition(snr_db=None, erasure_prob=1.0), g)
    assert torch.all(j == 0) and torch.all(s_hat == 0)


def test_erasure_rate():
    s = torch.rand(400, 128)
    _, j = transmit(s, 4, LinkCondition(erasure_prob=0.2), torch.Generator().manual_seed(1))
    assert abs((j == 0).float().mean().item() - 0.2) < 0.02


def test_haar_perfect_reconstruction():
    x = torch.randn(2, 2, 32, 32)
    ll, hf = haar_dwt(x)
    assert torch.allclose(haar_iwt(ll, hf), x, atol=1e-6)


@pytest.mark.parametrize("cfg", [
    {"model": "rgsa"}, {"model": "wavecsi"}, {"model": "rgsa", "no_rgfa": True},
    {"model": "rgsa", "rel_map": "sq"}, {"model": "rgsa", "rel_map": "uni"}, {"model": "rgsa", "rel_map": "lrn"},
    {"model": "rgsa", "no_tcsa": True}, {"model": "rgsa", "no_rpe": True}, {"model": "rgsa", "no_skip": True},
    {"model": "rgsa", "affinity": "energy"}, {"model": "rgsa", "affinity": "dot", "sparsify": "softmax"},
    {"model": "rgsa", "heads": 4, "blocks": 3},
])
@pytest.mark.parametrize("protocol", ["P1", "P2", "P3"])
def test_forward_backward(cfg, protocol):
    model = build_model({"cr": 16, **cfg})
    x = synthetic_cost2100_like(4)
    cond = LinkCondition(snr_db_range=(0, 20), erasure_range=(0, 0.25)) if protocol == "P3" else None
    h, rel = model(x, protocol, cond)
    assert h.shape == x.shape and rel.shape == x.shape
    loss, _ = CompositeLoss()(h, x, rel)
    loss.backward()
    assert math.isfinite(loss.item())


def test_ideal_reliability_map_is_one():
    model = build_model({"model": "rgsa", "cr": 16}).eval()
    _, rel = model(synthetic_cost2100_like(2), "P2")
    assert torch.allclose(rel, torch.ones_like(rel))


def test_metrics_perfect_reconstruction():
    x = synthetic_cost2100_like(8)
    acc = MetricAccumulator()
    acc.update(x.clone(), x)
    r = acc.result()
    assert r["nmse_db"] < -100 and abs(r["rho"] - 1) < 1e-5
    assert abs(r["se_10dB"] - r["se_perfect_10dB"]) < 1e-4
    # per-sample normalisation E||h_n||^2 = N_t  ->  close to log2(1 + 10 * 32)
    assert r["se_perfect_10dB"] < math.log2(1 + 10 * 32) + 1e-6


def test_feedback_protocol_p1_identity():
    s = torch.rand(3, 128)
    s_hat, j = feedback(s, "P1")
    assert torch.equal(s_hat, s) and torch.all(j == 1)
