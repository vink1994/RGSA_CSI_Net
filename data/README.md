# Data

Place the COST 2100 `.mat` files released with CsiNet here (they are git-ignored because of their size):

| Scenario | Train | Validation | Test | Test, spatial-frequency (for ρ) |
|---|---|---|---|---|
| Indoor 5.3 GHz | `DATA_Htrainin.mat` | `DATA_Hvalin.mat` | `DATA_Htestin.mat` | `DATA_HtestFin_all.mat` |
| Outdoor 300 MHz | `DATA_Htrainout.mat` | `DATA_Hvalout.mat` | `DATA_Htestout.mat` | `DATA_HtestFout_all.mat` |

- `H*.mat` → key `HT`, shape (N, 2048) = (N, 2, 32, 32), values in [0, 1].
- `HF*_all.mat` → key `HF_all`, shape (N, 32 × 125), complex.

If the `HF*_all` files are missing, ρ is computed from the truncated angular-delay test matrices.
A different location can be given with `--data_root`.
