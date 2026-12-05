# WaveCSI-Net re-implementation

Implemented in `rgsa_csi/models/wavecsi.py` from the published description:

- **Encoder:** 1×1 convolution to 4 channels, coordinate attention, FC compression to M, sigmoid.
- **Decoder (Algorithm 1 of the paper):** FC decoding → conv → Haar DWT into LL and HF (LH‖HL‖HH) branches.
  The LF branch gets a single convolution. The HF branch gets a convolution and N CCD modules. Bidirectional
  injection with one CCD per branch, then concatenation, 1×1 fusion, inverse Haar transform, a residual to
  F_in, and a sigmoid.
- **CCD module:** cascaded 1×3 / 3×1 convolutions with BN and a residual, coordinate attention, dilated 3×3
  convolutions (rates 2 and 4), a 3×3 fusion convolution, and a residual.
- **Loss:** MSE.

Choices not stated in the paper:

| Item | Choice | Reason |
|---|---|---|
| Channels before the encoder FC | 1×1 conv back to 2 channels (2048-dim FC input) | The reported complexity grows by ≈ 4096 MACs per codeword entry, i.e. 2048 (encoder) + 2048 (decoder) |
| Channels of F_in | 2 | `IWT(F_out) + F_in` must give the 2-channel CSI |
| Branch width / number of HF CCD modules | c = 8, N = 2 | Total 3.24M MACs at η = 1/16, close to the 3.39M reported |
| Coordinate-attention reduction | max(8, c/8) hidden channels | Standard coordinate-attention setting |

## Matched-payload protocol (Table 13, Section 6.8)

WaveCSI-Net is run under exactly the protocol of RGSA-CSI-Net, so that the comparison under quantised and
impaired feedback uses the same payload and the same channel uses:

* the encoder output s (sigmoid, length M = 2048η) is quantised with the same 4-bit uniform quantiser and
  straight-through estimator, mapped to bits MSB first and sent in 16-entry segments with an 11-bit CRC each
  (BM = 512 payload bits and 600 channel uses at η = 1/16);
* the link model, the training link draws and the paired test link draws are identical;
* Stage I trains the full network under P2; Stage II freezes the encoder and the first (FC) decoding layer and
  adapts the rest of the decoder under P3, with the same shortened training schedule as the other decoders of
  Table 13;
* the decoder receives the zero-filled hard-decision codeword and no reliability input, as in the original method;
* one training run, evaluated with fixed weights over five independent test-link realisations on the grid of
  Table 13 (ideal link; 15, 10, 6 and 3 dB; π_e = 0.05, 0.10 and 0.20).

The per-realisation results are in [`results/`](../results/README.md). The values reported under P1 in Table 2
are those published in the WaveCSI-Net paper.
