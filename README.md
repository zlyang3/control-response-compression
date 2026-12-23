# ENCORE

**Coding for control responses in 3D Gaussian models**  
Zhulun Yang, Qiong Liu and You Yang  
Huazhong University of Science and Technology

ENCORE allocates bits to preserve how a 3D Gaussian model responds when someone changes the lighting, facial expression or viewpoint. A common colour offset can affect two images equally and cancel in their difference. ENCORE measures how each attribute group affects that difference, then combines the sensitivities with the quantisation errors and storage costs of each encoder.

## Reproduce the current manuscript

The review package includes two complementary CPU workflows. The [manuscript guide](docs/paper_map.md) links figures and tables to their data and scripts. For a walkthrough of calibration and bit allocation, see [Supplementary Algorithm 1](docs/paper_map.md#supplementary-algorithm-1).

| Goal | Start here |
| --- | --- |
| Recompute the GaussianAvatars bit allocations from measured calibration and encoder costs | [Review code](06_Review_Code/README.md) |
| Recalculate statistics across HRAvatar, GaussianAvatars and Relightable 3D Gaussians | [Source data and workbook guide](05_Source_Data/README.md) |
| Try a synthetic example or score new aligned RGB renders | [Demo and usage](06_Review_Code/README.md#synthetic-example-and-tests) and [input formats](06_Review_Code/INPUTS.md) |

From the repository root, use Python 3.11 in a fresh environment. NumPy 1.26.4 is the only additional dependency. After installation, the following scripts run offline without a GPU, fitted avatars or a renderer.

```sh
python -m pip install -r 06_Review_Code/requirements.txt
python -B 06_Review_Code/demo.py
python -B 06_Review_Code/reproduce_ga.py
python -B 05_Source_Data/reproduce.py
python -B -m unittest discover -s 06_Review_Code -p test_core.py -v
```

The GaussianAvatars replay computes sensitivities from 108 trials. It solves 63 allocations per encoder across seven test identities, three budgets and three calibration criteria. It then checks the selected bit depths against the recorded allocations and uses the measured render errors to calculate fidelity gains. [Expected results and confidence intervals](06_Review_Code/VALIDATION.md) describe the comparison.

The source data script reads nine Excel workbooks directly. It checks the complete Draco file limits for the R3DG scenes and recalculates the relighting and shared-identity comparisons in Supplementary Note 4. To rerun rendering and external codecs, see [external software and data requirements](06_Review_Code/INPUTS.md#4-what-requires-external-software).

## Earlier experiments

The original `crc/` implementation, experiment drivers, `results/` and `reproduce.sh` remain available for the [earlier experimental protocol](README_experiments.md). Its figure numbers, comparisons and environments differ from the current manuscript. The review implementation lives in [06_Review_Code/encore](06_Review_Code/encore).

## Licence and data

The [MIT licence](LICENSE) covers the ENCORE code. The [review code licence](06_Review_Code/LICENSE) is included with the standalone examples. The FC-GS patch follows the upstream Apache 2.0 licence. The licence for the code does not grant rights to third-party datasets or fitted assets. See the [upstream dependencies](third_party/README.md) and [data preparation notes](preprocessing/README.md) for the earlier experiments.
