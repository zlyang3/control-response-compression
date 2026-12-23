# ENCORE | Reviewer code

**Coding for control responses in 3D Gaussian models**

Run the GaussianAvatars experiment on a CPU to recover the bit depths selected for Fig. 5 and Supplementary Table 2. The replay starts from measured calibration errors, perturbation norms and encoder cost tables. No GPU, fitted avatar or renderer is needed.

## System requirements and installation

We tested the review code on Windows 11 (build 26300, x64) with Python 3.11.5 and NumPy 1.26.4. NumPy is the only dependency outside the Python standard library. Both examples run on a standard CPU without a GPU or other specialised hardware. The [MIT License](LICENSE) covers the ENCORE review code.

Run the commands below from `06_Review_Code` in a Python 3.11 environment. If NumPy 1.26.4 is already installed, skip installation.

```sh
python -m pip install -r requirements.txt
```

For offline installation, place a NumPy 1.26.4 wheel matching your Python version and platform in a local directory named `wheels`, then run `python -m pip install --no-index --find-links wheels -r requirements.txt`. On the test desktop, creating a Python environment took about 13 seconds and installing NumPy from the local wheel took about 15 seconds. Download time depends on the connection.

## GaussianAvatars replay

```sh
python -B reproduce_ga.py
```

Allow about 2 seconds on the test desktop. Expect 63 of 63 allocations to match for each encoder. The median shares of the static bit budget reassigned in Fig. 5c are 9.5%, 7.6% and 6.4%. The mean reductions in animation response MAE relative to S are 60.19% for GSCodec-based encoding and 33.85% for Draco.

The replay runs offline and writes no files. It computes the shared sensitivities from 108 calibration trials, then selects bit depths for seven held-out identities. Each identity has three budgets and three calibration criteria. Each encoder therefore has 63 allocations to check.

| Criterion | Calibration objective |
|---|---|
| S | Mean error over the four individual images |
| Sw | Image error weighted by each image's frequency as a pair endpoint |
| R | Error in signed changes between the anchor and each other expression |

In this replay, **S** corresponds to the image-guided baseline **I** in the manuscript and source data (Supplementary Table 2a). **Sw** denotes image guidance with matched endpoint weights (Supplementary Table 2b). **R** denotes response guidance in both comparisons.

**How to read the output.** The six rows of sensitivities correspond to the static attribute groups in Fig. 5b. The allocation checks compare all six selected depths with each archived policy. The GSCodec-based solver must meet the exact nominal budget. The Draco solver must match the recorded byte count and stay within the file size limit. The Fig. 5c output gives the median fraction of bits reassigned when switching from S to R.

The final four rows report mean reductions in image and response MAE with 95% confidence intervals. Positive values favour R. The script uses measured errors from the original decoded renders after checking the allocations. It does not re-encode files or render images. See [Validation](VALIDATION.md) for expected results and [Inputs](INPUTS.md) for the data layout.

## Connections to the paper

| Result | Implementation | Numerical source |
|---|---|---|
| Fig. 5a and Supplementary Table 2a,b | `reproduce_ga.py` compares R with S and Sw | Supplementary Tables workbook, `S2 Paired errors` and `S2 Fidelity` |
| Fig. 5b | `encore/sensitivity.py` averages normalised perturbation errors across calibration identities | Fig. 5 workbook, `5bc Attributes` |
| Fig. 5c | `encore/allocation.py` selects nominal depths and `reproduce_ga.py` sums positive shifts | Fig. 5 workbook, `5c Reassignment` and `5c Medians` |
| Supplementary Algorithm 1, lines 1–10 | [review.py](review.py) calls [sensitivity.py](encore/sensitivity.py) to pool sensitivities from measured trials | [Calibration inputs](INPUTS.md#1-calibration) |
| Supplementary Algorithm 1, lines 11–17 | [allocation.py](encore/allocation.py) selects depths at an exact bit budget. [delivery.py](encore/delivery.py) selects depths under a byte limit. | [Encoder errors and storage costs](INPUTS.md#2-allocation) |
| Supplementary Algorithm 1, lines 18–20 | An external encoder writes the file. With variable headers, `delivery.select` can call `measure` to check the complete file size and reselect depths. | [External software](INPUTS.md#4-what-requires-external-software) |
| Methods, equations (1)–(4) | `encore/metrics.py`, `domains.py`, `sensitivity.py`, `allocation.py` and `delivery.py` | [Input conventions](INPUTS.md) |

The replay covers GaussianAvatars animation. To recalculate results across the three representations, keep the [Source Data](../05_Source_Data/README.md) directory next to this one and run `python -B ../05_Source_Data/reproduce.py`. It reads the nine supplied workbooks, including the measurements for Fig. 5d and the shared identities in Supplementary Note 4. It took about 2 seconds on the test desktop.

## Synthetic example and tests

```sh
python -B demo.py
python -B -m unittest -v test_core
```

The synthetic example creates RGB arrays in which a shared offset cancels from a signed change. It calibrates sensitivities, allocates bits, packs and decodes a simple scalar stream, and measures image and response errors. The tests cover the core routines and the GaussianAvatars replay.

The demo took about 2 seconds on the test desktop. It prints four 498-byte streams. Response guidance selects 6 bits for the offset and 14 for the gain, with a response MAE of approximately 6.43 × 10⁻⁶. All six tests should pass.

## Individual operations

These commands illustrate the JSON inputs for calibration and allocation using small synthetic examples.

```sh
python -B review.py replay examples/synthetic/runs.json
python -B review.py allocate examples/synthetic/nominal.json
python -B review.py allocate examples/synthetic/bytes.json
```

## Using your own data

Save the original and decoded RGB renders as aligned floating-point NumPy arrays with the same shape and the control index first. The following command compares controls 1, 2 and 3 with control 0 and reports image, endpoint-weighted image and signed-response MAE.

```sh
python -B review.py score teacher.npy decoded.npy 0:1 0:2 0:3
```

For calibration and allocation on a new asset, follow the [input conventions](INPUTS.md) and supply the measured perturbation norms, errors and encoder costs in the example JSON formats. The [validation notes](VALIDATION.md) document the statistical calculations and expected output.
