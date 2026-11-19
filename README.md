# Control responses, not parameter fidelity, should guide the compression of controllable 3D assets

Code for the paper. A controllable 3D asset (a relightable or re-expressible head avatar, a relightable scene)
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
| `analysis/` | collect per-unit results, compute the paper's statistics, sensitivity stability |
| `figures/`, `tables/` | figure and supplementary-table scripts |
| `verify/` | checks that recompute the paper's schedules and statistics from stored results |
| `third_party/` | pinned upstream repositories and the one patch applied (FC-GS) |
| `environment/` | conda / pip specifications for the avatar and the R3DG environments |
| `docs/paper_map.md` | which experiment, output and script produce each figure and table |

## Setup

1. Clone the upstream repositories at the pinned commits (`third_party/README.md`) and build their extensions.
2. Create the environments in `environment/` (avatars: Python 3.10, PyTorch 2.2, CUDA 11.8; R3DG: Python 3.8, PyTorch 1.12).
3. Obtain the data: INSTA sequences from their authors, Synthetic4Relight and NeRF-Synthetic from their public releases.
4. Copy `configs/paths.example.json` to `configs/paths.json` and fill in the four folders.

## Checking the published numbers

From the stored per-identity results, without a GPU:

```bash
python verify/reproduce_designs.py <outputs>                 # every bit schedule and sensitivity of the paper
python analysis/collect.py <outputs> collected
python analysis/paper_statistics.py collected statistics.json
python verify/reproduce_statistics.py statistics.json        # every pooled mean and interval in Figs. 3-5 and Table S13
```

## Status

The allocation, calibration, metrics and statistics code and the verification scripts are complete and reproduce the
paper exactly from stored results. The asset back-ends (encoding, decoding and rendering for HRAvatar,
GaussianAvatars and R3DG, and the FC-GS comparison) and the preprocessing scripts are being ported into `crc/assets/`
and `preprocessing/`; until then the end-to-end experiment drivers are not included.

## Citation

To be added on publication.
