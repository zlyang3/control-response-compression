# ENCORE experiment archive

This guide records the earlier experimental protocol. Its paper title, figure references and reproduction claims refer to that version. For the current manuscript and CPU workflows, see the [repository overview](README.md).

Code for the paper *Control responses, not parameter fidelity, should guide the compression of controllable 3D assets*.
ENCORE is the response-guided allocation of the paper (designs R_id and R_sh). A controllable 3D asset (a relightable or re-expressible head avatar, a relightable scene)
is compressed by an unchanged scalar codec; only the bit depth of each attribute group changes. Bits are allocated
by an exact integer optimization that weights each group's quantization error by its measured sensitivity, here
the sensitivity of the asset's *control response*: how its render changes when the light or the expression changes.

```
calibrate   perturb each attribute group on a few calibration controls  ->  sensitivity s_g
predict     quantization-error table of the codec e_g(b), b = 6..16       ->  predicted distortion s_g e_g(b)
allocate    exact integer optimization at fixed storage                   ->  bit depths b_g
encode      unchanged codec, unchanged bitstream                          ->  compressed asset
```

## Layout

| Path | Contents |
|---|---|
| `crc/allocation.py` | exact dynamic-programming allocation; the designs compared in the paper (U, H, P, P_L1, S, R; own and shared) |
| `crc/sensitivity.py` | perturbation calibration of image (S) and control-response (R) sensitivities |
| `crc/domains.py` | error domains of the three asset families (what the renderer consumes) |
| `crc/metrics.py` | image and response errors against the uncompressed asset |
| `crc/stats.py` | per-unit ratios, identity-level bootstrap intervals |
| `crc/protocol.py` | groups, rates, identity splits and control sets used in the paper |
| `crc/config.py` | paths (`configs/paths.json` or `CRC_*` environment variables) |
| `crc/codecs/gscodec.py` | GSCodec Studio's scalar quantizer (used unchanged) and PNG channel packets |
| `crc/assets/` | per-asset back-ends: HRAvatar (export, complete packets, renders), GaussianAvatars, R3DG |
| `experiments/` | drivers: calibrate, design, evaluate (and headroom / retrace) for each asset family; P_L1 completion and the S_2 control experiment |
| `preprocessing/` | INSTA → GaussianAvatars conversion, HRAvatar environment maps, teacher training notes |
| `results/` | results archive: the per-unit evaluations, schedules, sensitivities and error tables behind every number of the paper (JSON, 4 MB) |
| `reproduce.sh` | recomputes every statistic, data table and data figure of the paper from `results/`, without a GPU |
| `analysis/` | collect per-unit results, compute the paper's statistics, sensitivity stability, signal disagreement |
| `tables/`, `figures/` | Supplementary and Extended Data tables, data figures |
| `verify/` | checks of schedules and statistics against the published values, and GPU re-runs of the back-ends |
| `tools/export_results.py` | writes `results/` from the full experiment outputs |
| `third_party/` | pinned upstream repositories and the one patch applied (FC-GS) |
| `environment/` | conda / pip specifications for the avatar and the R3DG environments |
| `docs/paper_map.md` | which experiment, output and script produce each figure and table |

## Setup

1. Clone the upstream repositories at the pinned commits (`third_party/README.md`) and build their extensions.
2. Create the environments in `environment/` (avatars: Python 3.10, PyTorch 2.2, CUDA 11.8; R3DG: Python 3.8, PyTorch 1.12).
3. Obtain the data: INSTA sequences from their authors, Synthetic4Relight and NeRF-Synthetic from their public releases.
4. Copy `configs/paths.example.json` to `configs/paths.json` and fill in the four folders.

## Reproducing the paper's numbers

The results archive in `results/` holds what the paper's numbers are computed from. With Python, NumPy and Matplotlib
(the avatar environment suffices; no GPU, no data, no upstream code):

```bash
bash reproduce.sh results out          # PYTHON=<interpreter> to choose the interpreter
```

This recomputes every bit schedule and sensitivity and checks them against the published ones
(`verify/reproduce_designs.py`), recomputes every pooled statistic of Figs. 3–5 and Extended Data Table 1 and checks
it against the published values (`verify/reproduce_statistics.py`), and writes the Supplementary and Extended Data
tables and the data figures (Figs. 3–6, Extended Data Figs. 2, 3, 5, 6 and 7, Supplementary Fig. S1) to `out/`. It takes a few minutes.

The archive does not contain renders, compressed packets, trained assets or visibility tensors. The example figures
(Figs. 1b and 2, Extended Data Figs. 1 and 4) show renders of the avatars and need the trained assets. The test PSNR of the R3DG scenes (Supplementary Table S11) comes
from training the scenes (`preprocessing/README.md`). Running the experiments below regenerates the archive
(`tools/export_results.py`).

## Running the experiments

Each asset family has one driver script with stages run in order. Run the R3DG driver in the R3DG environment and the
others in the avatar environment. Which stage produces which figure or table is listed in `docs/paper_map.md`; data
preparation and teacher training are described in `preprocessing/README.md`.

**HRAvatar** (relightable head avatars)

```bash
DEV="justin nf_02 person_0004"
EVAL="biden marcel nf_01 nf_03 obama person_0000 yufeng"

python experiments/hravatar.py calibrate $DEV $EVAL
python experiments/hravatar.py design $EVAL
python experiments/hravatar.py evaluate $EVAL --rate t176
python experiments/hravatar.py headroom biden marcel nf_01
```

`evaluate` also takes `--rate t144`, `t152` and `t208`, and `--dynamic-bits 8` or `12` for the low and high
FC-GS storage levels.

**GaussianAvatars** (expression-driven head avatars)

```bash
DEV="biden justin marcel"
EVAL="nf_01 nf_02 nf_03 obama person_0000 person_0004 yufeng"

python experiments/gaussianavatars.py calibrate $DEV $EVAL
python experiments/gaussianavatars.py design $EVAL
python experiments/gaussianavatars.py evaluate $EVAL --rate b10
```

`evaluate` also takes `--rate b8`, `bH` and `b12`.

**Relightable 3D Gaussians** (relightable scenes, R3DG environment)

```bash
SCENES="hotdog air_baloons chair jugs lego ficus ship drums"

python experiments/r3dg.py calibrate $SCENES
python experiments/r3dg.py design
python experiments/r3dg.py evaluate $SCENES
python experiments/r3dg.py retrace hotdog air_baloons chair --grouping merged
```

The first three stages use the stored attribute tensors as groups; add `--grouping merged` to each for the variant
that merges the two indirect-light tensors (Supplementary Fig. S1).

**FC-GS reference** (HRAvatar, FC-GS environment for encoding)

```bash
export CRC_FCGS_PYTHON=/path/to/fcgs-env/bin/python

python experiments/fcgs.py sweep justin nf_02 person_0004
python experiments/fcgs.py encode $EVAL
python experiments/fcgs.py evaluate $EVAL --level middle
```

`evaluate` also takes `--level low` and `--level high`.

**Completions and controls** (read the stored results under `<outputs>`)

```bash
OUT=/path/to/outputs

python experiments/pl1_fill.py $OUT hravatar $EVAL
python experiments/both_controls_image.py $OUT hravatar $EVAL
python experiments/both_controls_image.py $OUT r3dg $SCENES
python experiments/hr_expression_rates.py $OUT $EVAL
for r in b8 b10 b12; do python experiments/geometry_swap.py $OUT --rate $r $GA_EVAL; done
```

`pl1_fill.py` evaluates the P_L1 design at the first-stage rates; `both_controls_image.py` evaluates the image design
that sees both calibration controls (S_2). `hr_expression_rates.py` compares the expression-response design with the
image design on HRAvatar at 144 and 208 bits, and `geometry_swap.py` sets groups of the GaussianAvatars image design
to the response design's bit depths (`$GA_EVAL`: GaussianAvatars evaluation identities). For GaussianAvatars, run `pl1_fill.py` with `gaussianavatars` and that
family's evaluation identities.

## Status

- From `results/`, `reproduce.sh` reproduces all 847 schedules, 1,064 sensitivities and 99 pooled statistics exactly,
  and regenerates the Supplementary and Extended Data tables identical to the published ones.
- The three asset back-ends were re-run on the GPU against stored results: error tables and rendered evaluation
  metrics are bit-identical for HRAvatar, GaussianAvatars and R3DG (`verify/rerender_*.py`).
- The FC-GS comparison (Fig. 5a,b; Supplementary Section S11) is in `experiments/fcgs.py` (FC-GS geometry, uniform material and
  dynamic attributes in FC-GS decoder order); see `verify/rerender_fcgs.py`.

## Citation

To be added on publication.

## Licence

The MIT licence (`LICENSE`) covers the code written for this work, which is everything in this repository except:

- `third_party/patches/fcgs.patch`, a modification of FC-GS, distributed under FC-GS's Apache 2.0 licence;
- `results/`, which holds error measurements computed from the INSTA, Synthetic4Relight and NeRF-Synthetic data;
  its use is subject to the terms of those datasets.

The upstream repositories are not distributed here and keep their own licences, which apply when the experiments are
run: HRAvatar, GSCodec Studio and FC-GS (Apache 2.0), GaussianAvatars (CC BY-NC-SA 4.0 and the Gaussian-Splatting
licence), Relightable 3D Gaussians (Gaussian-Splatting licence, non-commercial research) and mpeg-pcc-tmc13 (BSD).
The FLAME model and the INSTA sequences must be obtained from their providers under their own licences
(`third_party/README.md`, `preprocessing/README.md`).
