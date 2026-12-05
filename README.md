# RGSA-CSI-Net

**Reliability-Guided Sparse-Attention Network for CSI feedback in FDD massive MIMO over imperfect feedback links.**

PyTorch implementation of the methods in the manuscript *"RGSA-CSI-Net: Reliability-Guided Sparse-Attention
Reconstruction of Quantised CSI Feedback over Imperfect Links in FDD Massive MIMO Systems"*
.

The UE compresses the angular-delay CSI with a lightweight CNN encoder and a 4-bit quantiser. The bits
cross a noisy, erasure-prone feedback link. The BS decoder uses the receiver's soft reliability
(LLRs and erasure flags) to decide which features to trust.

![RGSA-CSI-Net methodology](docs/figures/Fig1_RGSA-CSI-Net_methodology.png)

*Fig. 1. Proposed RGSA-CSI-Net methodology: UE encoder, imperfect feedback link, and the BS decoder with
coarse decoding and reliability back-projection, RGFA, RPE, TCSA and U-Net reconstruction.*

## Repository layout

| Path | Contents | Manuscript |
|---|---|---|
| `rgsa_csi/transforms.py` | normalisation with the global scale α, angular-delay ↔ subcarrier transforms | Sec. 3.2, Eqs. (2)–(2b) |
| `rgsa_csi/link.py` | quantiser + STE, bit mapping, 16-entry segments with CRC-11, BPSK/AWGN, LLRs, scheduling / burst / CRC erasures, reliability measures, LLR miscalibration | Sec. 3.3, 5.2, Eqs. (3)–(5b) |
| `rgsa_csi/models/rgsa.py` | UE encoder, reliability back-projection, RGFA, RPE, U-Net decoder; concatenation and FiLM reliability baselines | Sec. 4.2–4.5, 4.7, 5.3, Eqs. (7)–(16), (25)–(27) |
| `rgsa_csi/models/layers.py` | dynamic calibration, TCSA attention, gated FFN | Sec. 4.5–4.6, Eqs. (15)–(24) |
| `rgsa_csi/losses.py` | reliability-weighted NMSE + correlation + spectral loss | Sec. 4.8, Eqs. (28)–(31) |
| `rgsa_csi/metrics.py` | NMSE, ρ, ρw², MRT spectral efficiency, expected calibration error | Sec. 5.4, 6.7, Eqs. (29), (32), (32a) |
| `rgsa_csi/complexity.py` | parameter and MAC counter | Sec. 4.10, Table 1 |
| `train.py` | two-stage training (Stage I ideal link, Stage II impaired link) | Sec. 4.9 |
| `evaluate.py` | paired test-set evaluation over link-SNR, erasure, burst and miscalibration conditions | Sec. 6 |
| `analyze.py` | localisation (AUROC, Spearman), participation ratio, attention sparsity | Sec. 6.7 |
| `aggregate.py` | collects results per run and condition (mean ± std when several seeds or link realisations are run) | Sec. 5.5, 6.8 |
| `experiments.py` | one command per table / figure (Tables 1–12, supplementary plots) | Sec. 6 |
| `complexity.py` | prints Table 1 and the per-ratio complexity | Sec. 4.10, 6.6 |
| `plot_results.py` | supplementary robustness and SE-loss plots | Sec. 6 |
| `results/` | per-realisation results of Table 13 (see [`results/README.md`](results/README.md)) | Sec. 6.8 |
| `tests/` | unit tests (link model, CRC, reliability measures, shapes, counts vs. Table 1) | |

## Installation

```bash
git clone https://github.com/vink1994/RGSA_CSI_Net.git
cd RGSA_CSI_Net
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt                           # install the CUDA build of torch for GPU training
pytest -q                                                 # 61 tests
```

## Data

The experiments use the COST 2100 datasets released with CsiNet (indoor 5.3 GHz and outdoor 300 MHz;
N_t = 32, N_c = 1024, first N_a = 32 delay rows; 100k / 30k / 20k train / validation / test samples).
Place the files in `data/` (see [`data/README.md`](data/README.md)). The public files are already the
normalised tensor X of Eq. (2a); complex angular-delay files are also accepted and are normalised with α
taken from the training split.

## Quick start

```bash
# Stage I: end-to-end over an ideal link with 4-bit quantisation (protocol P2)
python train.py --stage 1 --protocol P2 --scenario indoor --cr 16 --seed 0

# Stage II: freeze the encoder and the FC decoding layer, adapt the decoder to link impairments (P3)
python train.py --stage 2 --init runs/indoor_cr16_rgsa_P2_s1_seed0/best.pth

# Table 4 grid on the Stage II model
python evaluate.py --ckpt runs/indoor_cr16_rgsa_P3_s2_seed0/best.pth \
    --snr_db 15 10 6 3 --erasure 0.05 0.10 0.20

# complexity (Table 1)
python complexity.py --breakdown --baselines
```

### Evaluation protocols (Sec. 5.2)

| Protocol | Codeword at the BS | Reliability | Used for |
|---|---|---|---|
| P1 | unquantised `s`, error-free | `j = 1` | comparison with published values (Tables 2, 3) |
| P2 | 4-bit quantised (STE in training), error-free | `j = 1` | Stage I; "Ideal" column of Table 4 |
| P3 | quantised, BPSK/AWGN bit errors, segment erasures | Eq. (5) (or 5a / 5b) | Stage II; robustness tables |

**Link protocol.** Natural-binary mapping (MSB first); 16-entry segments (64 payload bits) with an 11-bit CRC,
g(D) = D¹¹ + D¹⁰ + D⁹ + D⁵ + 1; uncoded BPSK without retransmission (2400 / 1200 / 600 / 300 / 150 channel uses
for η = 1/4 … 1/64). Scheduling erasures drop segments independently with probability π_e, or in
Gilbert–Elliott bursts (`--burst`). CRC-triggered erasure is implemented (`--crc_erase`) but, as in the
manuscript, is not used for the reported results. Stage II draws γ ~ U[0, 20] dB and π_e ~ U[0, 0.25] per sample.

**Reliability measures** (`--rel_measure`): `heuristic` Eq. (5), the default for all results;
`calibrated` Eq. (5a); `chance` Eq. (5b).

**Seeds and pairing (Sec. 5.5).** Every network behind Tables 2–12 was trained once, with a fixed seed
(`--seed 0`), which sets the initialisation, data order, Stage II subset and training link draws. All reported
values are from these single runs, so run-to-run variation is not quantified; other `--seed` values can be used
to train further runs. The test link noise and erasure draws
come from a fixed seed (`evaluate.py --link_seed`, default 2026). They are drawn once per test sample and
reused for every model and condition, so all comparisons are paired. For Table 13 (Sec. 6.8), each decoder was
trained once with a shortened training schedule and evaluated with fixed weights over five independent test-link
realisations; the per-realisation results are in `results/`.

## Reproducing the manuscript

```bash
python experiments.py --list                       # what each table needs
python experiments.py --table 4 --dry_run          # print the commands
python experiments.py --table all                  # everything, seed 0 (long)
python aggregate.py                                # results per run and condition -> results/summary.csv
python aggregate.py --summaries --filter P3_s2     # Stage II convergence epochs and hours (Table 9)
python plot_results.py                             # supplementary plots -> figures/
```

| Table / figure | `--table` | What runs |
|---|---|---|
| 1 | `1` | `complexity.py` (no training) |
| 2, 3 | `2` | P1, η ∈ {1/4 … 1/64}, indoor + outdoor; NMSE, ρ |
| 4 | `4` | w/o RGFA, concatenation, FiLM, proposed; Stage I (P2) → Stage II (P3) |
| 5 | `5` | `--no_tcsa`, `--sparsify softmax`, `--affinity dot`, `--rel_input none`, `--rel_map uni`, `--no_rpe`, `--no_skip` |
| 6 | `6` | `--affinity {dot,cos,energy,thr_cos}`, `--sparsify softmax` |
| 7 | `7` | `--rel_map {uni,lrn,sq,abs}`, `--rel_input none` |
| 8 | `8` | `--kappa`, `--lambda1`, `--lambda2` |
| 9 | `9` | κ ∈ {0.5, 1, 2}; Stage I only, `--stage2_mode {transfer,reinit,joint,scratch}` |
| Sec. 6.4(5) | `9b` | single-run `--blocks`, `--heads` |
| 10 | `10` | MRT spectral efficiency at 10 dB feedback-link SNR |
| 11 | `11` | `--rel_measure {heuristic,calibrated,chance}` with ECE (15 bins) |
| 12, Sec. 6.7 | `12` | SNR 0 / −3 dB, π_e = 0.30, bursts, LLR × 0.5 / × 2; `analyze.py`; cross-environment transfer (`--target_scenario`) |

`--quick` (3 epochs) with `--synthetic 300` runs any table end to end in minutes without the dataset. It only
checks the pipeline. The synthetic channels must never be used for reported numbers.

## Default hyper-parameters (Sec. 5.5)

Adam, weight decay 10⁻⁴. Stage I: 600 epochs, batch 128, lr 10⁻³ halved every 150 epochs. Stage II: 150 epochs
on 20 % of the training set, lr 10⁻⁴, encoder and FC decoding layer frozen. Dropout 0.3 in the decoder.
κ = 1, λ₁ = 0.1, λ₂ = 0.05. B = 4 bits, L = 2 TCSA blocks, k_h = 2 heads, z = 16, z′ = 32,
ω = softplus(ϖ) + 10⁻⁴ with ϖ initialised to 0.

## Complexity check

`python complexity.py` reproduces the analytical counts of Sec. 4.10 and Table 1 (MACs per sample):

| η | Encoder MACs | Decoder MACs | Total MACs | Params |
|---|---|---|---|---|
| 1/4 | 1.80M | 6.62M | 8.42M | 2.12M |
| 1/8 | 1.28M | 5.57M | 6.84M* | 1.07M |
| 1/16 | 1.02M | 5.04M | 6.06M | 0.54M |
| 1/32 | 0.88M | 4.78M | 5.67M | 0.28M |
| 1/64 | 0.82M | 4.65M | 5.47M | 0.15M |

\* 6.845M exactly. At η = 1/16 the decoder variants of Table 4 cost: proposed 5.04M MACs / 281.01K params,
concatenation 4.86M / 275.38K, FiLM 4.72M / 283.06K, no reliability input 4.12M / 274.65K.

## Baselines

* **Reliability by concatenation / FiLM** (`--rel_input concat|film`). These share the encoder, payload and
  schedule of RGSA-CSI-Net and receive j without back-projection, RGFA or RPE. Concatenation places j on the grid
  with a parameter-free block upsampling and stacks it with X̂⁽⁰⁾. FiLM maps j through an MLP to per-channel
  scales and shifts of every stage. An extra 3×3 fusion convolution brings their cost close to the proposed decoder.
* **No reliability input** (`--rel_input none`, also `--no_rgfa`).
* **WaveCSI-Net** (`--model wavecsi`): re-implementation of an existing CSI-feedback method, run under the same
  protocol as RGSA-CSI-Net (see [`docs/baseline.md`](docs/baseline.md)). Under P2/P3 it uses the same 4-bit
  quantiser, payload BM, bit mapping, CRC-11 segments, channel uses, link draws and two-stage schedule; its
  decoder receives the zero-filled hard-decision codeword without reliability input. It is compared in Table 13
  (Sec. 6.8). Under P1, Table 2 lists the values published in its paper.
