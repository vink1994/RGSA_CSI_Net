import math

import pytest
import torch

from rgsa_csi.complexity import system_complexity
from rgsa_csi.data import synthetic_cost2100_like
from rgsa_csi.link import (LinkCondition, bits_to_index, crc11, draw_link_noise, feedback, frame_layout,
                           index_to_bits, quantise_index, reliability, transmit)
from rgsa_csi.losses import CompositeLoss
from rgsa_csi.metrics import MetricAccumulator, expected_calibration_error
from rgsa_csi.models import build_model
from rgsa_csi.models.wavecsi import haar_dwt, haar_iwt

# Section 4.10 of the revised manuscript (MACs in M, params in M); 1/8 is 6.845 M exactly
EXPECTED = {4: (8.42, 2.12), 8: (6.84, 1.07), 16: (6.06, 0.54), 32: (5.67, 0.28), 64: (5.47, 0.15)}


def test_table1_breakdown():
    s = build_model({"model": "rgsa", "cr": 16})
    c = system_complexity(s)
    assert c["total_params"] == 544064 and c["decoder_params"] == 281006
    d = s.decoder
    assert sum(p.numel() for p in d.rpe_conv.parameters()) + sum(p.numel() for p in d.rpe_mlp.parameters()) == 3280
    assert sum(p.numel() for p in d.blocks.parameters()) == 9972
    assert round(c["decoder_macs"] / 1e6, 2) == 5.04


@pytest.mark.parametrize("cr", sorted(EXPECTED))
def test_complexity_matches_manuscript(cr):
    c = system_complexity(build_model({"model": "rgsa", "cr": cr}))
    macs, params = EXPECTED[cr]
    assert round(c["total_macs"] / 1e6, 2) == macs
    assert round(c["total_params"] / 1e6, 2) == params


def test_bit_mapping_roundtrip():
    idx = torch.randint(0, 16, (5, 64)).float()
    assert torch.equal(bits_to_index(index_to_bits(idx, 4)), idx)


def test_crc11_detects_errors_and_frame_layout():
    payload = torch.randint(0, 2, (50, 64)).float()
    crc = crc11(payload)
    assert crc.shape == (50, 11)
    # appending the CRC gives a zero remainder (codeword divisible by g(D))
    assert torch.all(crc11(torch.cat([payload, crc], -1)) == 0)
    flipped = payload.clone()
    flipped[:, 5] = 1 - flipped[:, 5]
    assert torch.all((crc11(flipped) != crc).any(-1))
    # 2400, 1200, 600, 300, 150 channel uses for eta = 1/4 .. 1/64 (Section 5.2)
    assert [frame_layout(2048 // cr, 4)[2] for cr in (4, 8, 16, 32, 64)] == [2400, 1200, 600, 300, 150]


def test_reliability_measures():
    t = torch.full((1, 1, 4), 0.0)  # uninformative bits
    e = torch.zeros(1, 1)
    assert reliability(t, e, "heuristic", 4).item() == 0.0
    assert abs(reliability(t, e, "calibrated", 4).item() - 2 ** -4) < 1e-7  # Eq. (5a) at zero LLR
    assert reliability(t, e, "chance", 4).item() == 0.0  # Eq. (5b)
    t1 = torch.ones(1, 1, 4)
    for meas in ("heuristic", "calibrated", "chance"):
        assert reliability(t1, e, meas, 4).item() == 1.0
        assert reliability(t1, torch.ones(1, 1), meas, 4).item() == 0.0


def test_burst_erasure_rate_and_burstiness():
    s = torch.rand(2000, 128)
    cond = LinkCondition(erasure_prob=0.2, burst_len=4.0)
    _, j = transmit(s, 4, cond, torch.Generator().manual_seed(3))
    seg = (j[:, ::16] == 0).float()
    assert abs(seg.mean().item() - 0.2) < 0.03
    # P(erased | previous erased) ~ 1 - 1/L = 0.75 for bursts, ~0.2 if independent
    prev, nxt = seg[:, :-1], seg[:, 1:]
    assert (nxt * prev).sum() / prev.sum() > 0.6


def test_paired_noise_reproducible():
    s = torch.rand(16, 128)
    nz = draw_link_noise(16, 128, 4, seed=5)
    c = LinkCondition(snr_db=3.0, erasure_prob=0.1)
    a1 = transmit(s, 4, c, noise=nz)
    a2 = transmit(s, 4, c, noise=nz)
    assert torch.equal(a1[0], a2[0]) and torch.equal(a1[1], a2[1])
    # a lower LLR scale (over-estimated noise variance) gives lower confidence
    lo = transmit(s, 4, LinkCondition(snr_db=6.0, llr_scale=0.5), noise=nz)[1]
    hi = transmit(s, 4, LinkCondition(snr_db=6.0, llr_scale=2.0), noise=nz)[1]
    assert lo.mean() < hi.mean()


def test_ece():
    conf = torch.tensor([0.9] * 10 + [0.1] * 10)
    corr = torch.tensor([1.0] * 9 + [0.0] + [0.0] * 9 + [1.0])
    assert expected_calibration_error(conf, corr) < 1e-6
    assert abs(expected_calibration_error(torch.ones(4), torch.zeros(4)) - 1.0) < 1e-9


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
    {"model": "rgsa", "rel_input": "concat"}, {"model": "rgsa", "rel_input": "film"},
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
    assert r["nmse_db"] < -100 and abs(r["rho"] - 1) < 1e-5 and abs(r["rho_w2"] - 1) < 1e-5
    assert abs(r["se_10dB"] - r["se_perfect_10dB"]) < 1e-4
    # per-sample normalisation E||h_n||^2 = N_t  ->  close to log2(1 + 10 * 32)
    assert r["se_perfect_10dB"] < math.log2(1 + 10 * 32) + 1e-6


def test_feedback_protocol_p1_identity():
    s = torch.rand(3, 128)
    s_hat, j = feedback(s, "P1")
    assert torch.equal(s_hat, s) and torch.all(j == 1)
