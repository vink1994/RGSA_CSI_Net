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

The revised manuscript compares with WaveCSI-Net only through the values published in its paper (Table 2,
protocol P1). The re-implementation is kept as an optional extra (`--model wavecsi`) and is not part of
`experiments.py`. Under P2/P3, robustness is assessed against decoders that share the RGSA-CSI-Net encoder
(`--rel_input none|concat|film`).
