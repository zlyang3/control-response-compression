# Reproducing the GaussianAvatars results

Run `python -B reproduce_ga.py` in the reviewer code directory. The replay uses only the four files in `examples/gaussianavatars/`. It was checked on Windows with Python 3.11.5 and NumPy 1.26.4.

## Computation and reference measurements

1. Three calibration identities, six attribute groups and six perturbations per group give 108 trials. For each criterion, divide the measured MAE by the realised perturbation norm before averaging across trials and identities.
2. The same sensitivities guide both encoders. Each solver receives its own candidate errors and budget. The program derives Draco byte limits from the measured reference costs, including fixed payloads.
3. Only after solving all cases does the script read `reference_allocations.csv`. A mismatch in a selected depth, budget or Draco byte count stops the replay and identifies the case.
4. The script uses the verified allocations for the Fig. 5c budget shifts. It uses the archived image and response MAEs for the fidelity comparison. The MAEs are measurements of the original decoded files and cannot be obtained from the allocation objective alone.

## Expected results

Both encoders match all 63 expected policies. The 126 checks include repeated allocations and are not independent observations. For the GSCodec-based encoder, the median shares reassigned at 472, 590 and 708 bits per Gaussian are 9.5%, 7.6% and 6.4%, respectively.

| Supplementary Table 2 | Encoder | Comparison | Image MAE reduction (%) [95% CI] | Response MAE reduction (%) [95% CI] |
|---|---|---|---:|---:|
| a | GSCodec-based | R vs S | 52.29 [35.00, 63.46] | 60.19 [41.40, 71.24] |
| a | Draco | R vs S | 27.67 [8.56, 47.19] | 33.85 [14.57, 52.95] |
| b | GSCodec-based | R vs Sw | 52.21 [34.93, 63.25] | 60.27 [41.44, 71.31] |
| b | Draco | R vs Sw | 27.67 [8.56, 47.19] | 33.85 [14.57, 52.95] |

For each metric, calculate 100 × (1 − MAE of R / MAE of the image-guided file) for each pair. Average the three budgets per identity, retaining ties. Average the seven identity means with equal weight. The bootstrap resamples these seven means with replacement, using the same draws for both metrics. Intervals use the 2.5th and 97.5th percentiles. The GSCodec-based comparison uses 20,000 draws with seed 1711 and Draco uses 100,000 with seed 20261209. S and Sw select identical policies for all 21 Draco cases.

## Independent checks

The reviewer package was checked against the GaussianAvatars entries in the source workbooks. The four comparisons account for 84 paired rows. Both file sizes, both image errors and both response errors were compared in each row. The six Fig. 5b sensitivity ratios and the 21 Fig. 5c allocation changes were also checked.

The six automated tests cover response scoring, perturbation and pooling, deformation and joint normalisation, budget constraints, bit reassignment and the response estimates in Supplementary Table 2. The separate synthetic demo produces 498-byte streams for all four criteria. Its numerical values are specific to that example.

Recreating the original renders, measuring candidate costs from raw assets and rerunning external codecs require the models and software described in [Inputs](INPUTS.md).
