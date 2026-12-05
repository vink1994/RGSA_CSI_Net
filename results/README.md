# Table 13: repeated link realisations

Per-realisation results for Section 6.8 / Table 13 of the revised manuscript (IJIES 20267371).

* Setting: indoor COST 2100, compression ratio 1/16, B = 4 bits, 512 feedback bits.
* Each decoder was trained once with a shortened training schedule and evaluated with fixed weights
  over five independent test-link realisations (`seed` = link realisation 0-4).
* `ideal` is protocol P2; all other conditions are protocol P3 (`snrXXdB` = BPSK/AWGN link SNR,
  `eraseX` = segment erasure probability).
* Decoders: `wavecsi` (WaveCSI-Net, no reliability input), `rgsa_no_reliability`, `rgsa_gate_only`,
  `rgsa_rel_concat`, `rgsa_rel_film`, `rgsa` (proposed).

Files: `table13_all_results.csv` (one row per decoder x realisation x condition, 240 rows) and
`table13_summary.csv` (mean and standard deviation over the five realisations).
