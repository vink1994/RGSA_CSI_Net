# RGSA-CSI-Net

**Reliability-Guided Sparse-Attention Network for CSI feedback in FDD massive MIMO over imperfect feedback links.**

PyTorch implementation of the methods in the manuscript *"RGSA-CSI-Net: Reliability-Aware Deep Learning
CSI Feedback with Adaptive Feature Gating and Sparse-Attention Reconstruction for FDD Massive MIMO"*.
The UE compresses the angular-delay CSI with a lightweight CNN encoder and a B-bit quantiser. The bits
cross a noisy, erasure-prone feedback link. The BS decoder uses the link's soft reliability (LLRs and CRC
erasure flags) to decide which features to trust.

```
UE:  H ─2D-DFT─► H_a ─► CNN encoder ─► s ─► B-bit quantiser ─► bits
link:                        BPSK / AWGN bit errors + segment erasures ─► ŝ, LLRs, erasure flags
BS:  ŝ, j ─► (A) FC decoding + reliability back-projection J
          ─► (B) RGFA: reliability-guided feature admission
          ─► (C) RPE: reliability prior + dynamic calibration
          ─► (D) TCSA: thresholded channel-wise sparse attention (×L)
          ─► (E) U-Net reconstruction with admitted skip features ─► Ĥ_a
```

## Repository layout

| Path | Contents | Manuscript |
|---|---|---|
| `rgsa_csi/link.py` | quantiser + STE, bit mapping, BPSK/AWGN link, LLRs, segment erasures, reliability `j` | Sec. III-C, Eqs. (3)–(5) |
| `rgsa_csi/models/rgsa.py` | UE encoder, reliability back-projection, RGFA, RPE, U-Net decoder | Sec. IV-B–IV-E, IV-G, Eqs. (7)–(16), (25)–(27) |
| `rgsa_csi/models/layers.py` | dynamic calibration, TCSA attention, gated FFN | Sec. IV-E–IV-F, Eqs. (15)–(24) |
| `rgsa_csi/models/wavecsi.py` | WaveCSI-Net baseline re-implementation | Sec. V-C |
| `rgsa_csi/losses.py` | reliability-weighted NMSE + correlation + spectral loss | Sec. IV-H, Eqs. (28)–(31) |
| `rgsa_csi/metrics.py` | NMSE, correlation ρ, MRT spectral efficiency | Sec. V-D, Eqs. (29), (32), (33) |
| `rgsa_csi/complexity.py` | parameter and MAC counter | Sec. IV-J |
| `train.py` | two-stage training (Stage I ideal link, Stage II impaired link) | Algorithm 1 |
| `evaluate.py` | test-set evaluation over link-SNR / erasure grids | Sec. VI |
| `experiments.py` | one command per table/figure (III–XI, Figs. 2–3) | Sec. VI |
| `complexity.py` | prints Tables II and XII | Sec. IV-J, VI-F |
| `plot_results.py` | draws Figs. 2 and 3 from evaluation outputs | Sec. VI |
| `tests/` | unit tests (link model, shapes, MAC/param counts vs. Table II) | |

## Installation

```bash
git clone https://github.com/vink1994/RGSA_CSI_Net.git
cd RGSA_CSI_Net
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt                           # install the CUDA build of torch for GPU training
pytest -q                                                 # 49 tests
```

## Data

The experiments use the public COST 2100 datasets released with CsiNet (indoor 5.3 GHz, outdoor 300 MHz,
N_t = 32, N_a = 32 retained delay rows; 100k / 30k / 20k train / val / test samples). Place the files in
`data/` (see [`data/README.md`](data/README.md)):

```
data/DATA_Htrainin.mat   DATA_Hvalin.mat   DATA_Htestin.mat   DATA_HtestFin_all.mat
data/DATA_Htrainout.mat  DATA_Hvalout.mat  DATA_Htestout.mat  DATA_HtestFout_all.mat
```

## Quick start

```bash
# Stage I: end-to-end training over an ideal link with 4-bit quantisation (protocol P2)
python train.py --stage 1 --protocol P2 --scenario indoor --cr 16

# Stage II: freeze encoder + FC layer, adapt the decoder to link impairments (protocol P3)
python train.py --stage 2 --init runs/indoor_cr16_rgsa_P2_s1/best.pth

# Evaluate the Table V grid
python evaluate.py --ckpt runs/indoor_cr16_rgsa_P3_s2/best.pth \
    --snr_db 15 10 6 3 --erasure 0.05 0.10 0.20

# Complexity (Tables II and XII)
python complexity.py --breakdown
```

### Evaluation protocols

| Protocol | Codeword at the BS | Reliability | Used for |
|---|---|---|---|
| P1 | unquantised `s`, error-free | `j = 1` | comparison with published baselines (Tables III, IV) |
| P2 | B-bit quantised (STE in training), error-free | `j = 1` | Stage I; "Ideal" column of Table V |
| P3 | quantised, BPSK/AWGN bit errors, 16-entry segment erasures | Eq. (5) | Stage II; robustness tables |

Stage II draws a link SNR γ ~ U[0, 20] dB and an erasure probability π_e ~ U[0, 0.25] per sample.

## Reproducing the manuscript

```bash
python experiments.py --list                 # what each table needs
python experiments.py --table 3 --dry_run    # print the commands
python experiments.py --table all            # everything (long: many 600-epoch runs)
python plot_results.py                       # Figs. 2 and 3 -> figures/
```

Every evaluation is appended to `results/all_results.csv`. Completed runs are skipped, so the runner can be
stopped and resumed. `--quick` (3 epochs) with `--synthetic 2000` checks the whole pipeline in minutes
without the dataset. The synthetic data is only for pipeline checks and must not be used for reported numbers.

| Table / figure | `--table` | Runs |
|---|---|---|
| III, IV, XII | `3` | RGSA-CSI-Net and WaveCSI-Net, P1, η ∈ {1/4 … 1/64}, indoor + outdoor |
| V, Fig. 2 | `5` | full model, w/o RGFA, WaveCSI-Net; Stage I (P2) → Stage II (P3) |
| VI | `6` | component removal: `--no_tcsa`, `--sparsify softmax`, `--affinity dot`, `--no_rgfa`, `--rel_map uni`, `--no_rpe`, `--no_skip` |
| VII | `7` | `--affinity {dot,cos,energy,thr_cos}`, `--sparsify softmax` |
| VIII | `8` | `--rel_map {uni,lrn,sq,abs}`, `--no_rgfa` |
| IX | `9` | `--kappa`, `--lambda1`, `--lambda2` |
| X | `10` | `--blocks`, `--heads`, `--kappa`, `--stage2_mode {transfer,reinit,joint}`, Stage I only |
| XI, Fig. 3 | `11` | MRT spectral efficiency at 10 dB feedback-link SNR |

## Default hyper-parameters (Sec. V-E)

Adam, weight decay 1e-4. Stage I: 600 epochs, batch 128, lr 1e-3 halved every 150 epochs.
Stage II: 150 epochs on 20 % of the training set, lr 1e-4. Dropout 0.3 in the decoder.
Loss weights κ = 1, λ₁ = 0.1, λ₂ = 0.05. B = 4 bits, L = 2 TCSA blocks, k_h = 2 heads, z = 16, z′ = 32.

## Complexity check

`complexity.py` reproduces the analytical counts of the manuscript exactly:

| η | Encoder MACs | Decoder MACs | Total MACs | Params |
|---|---|---|---|---|
| 1/4 | 1.80M | 6.47M | 8.27M | 2.12M |
| 1/8 | 1.28M | 5.42M | 6.70M | 1.07M |
| 1/16 | 1.02M | 4.89M | 5.91M | 0.54M |
| 1/32 | 0.88M | 4.63M | 5.52M | 0.28M |
| 1/64 | 0.82M | 4.50M | 5.32M | 0.15M |

## Notes on the WaveCSI-Net baseline

The baseline is re-implemented from its published description. Choices that the paper does not specify are
listed in [`docs/baseline.md`](docs/baseline.md). Under P2/P3 it gets identical treatment: the same quantiser,
STE, bit mapping, link model and two-stage schedule with a frozen encoder in Stage II. Its decoder receives
the zero-filled hard-decision codeword and no reliability input.
