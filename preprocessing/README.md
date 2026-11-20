# Data preparation

All experiments read from the `data` folder in `configs/paths.json`.

| Folder under `data/` | Contents | How to obtain |
|---|---|---|
| `INSTA/<identity>/` | INSTA monocular sequences in the layout HRAvatar's `TrackedData` reads (images, `flame_params.json`, `tracked_params.json`, …) | request from the INSTA authors (https://github.com/Zielon/INSTA); prepare as HRAvatar's README describes for INSTA |
| `GaussianAvatars_INSTA/<identity>_128f_v5143_formal128/` | the same sequences in GaussianAvatars' DynamicNeRF format (128 frames: 96 train / 16 val / 16 test) | `python preprocessing/insta_to_gaussianavatars.py --subject-dir data/INSTA/<identity> --out-dir data/GaussianAvatars_INSTA/<identity>_128f_v5143_formal128 --max-frames 128` |
| `hravatar_envmaps/<light>/` | prefiltered environment maps for HRAvatar relighting (`diffuse.tga`, `specular_*.tga`) | download the six Poly Haven HDRs listed in `hravatar_envmaps_assets.json`, then `python preprocessing/hravatar_envmaps.py --cmft <cmftRelease> --hdr-dir <hdr folder> --out-root data/hravatar_envmaps` ([cmft](https://github.com/dariomanesku/cmft)) |
| `Synthetic4Relight/<scene>/`, `nerf_synthetic/<scene>/` | camera files of the R3DG scenes | public releases of Synthetic4Relight (InvRender) and NeRF-Synthetic |

## Training the uncompressed assets (teachers)

Teachers are trained with the official code at the pinned commits (`third_party/README.md`) and placed under
`teachers/` (or listed in `configs/teachers.json`).

- **HRAvatar.** Train on `data/INSTA/<identity>` for 15 epochs with deferred environment-BRDF shading, as in HRAvatar's
  INSTA configuration. Use `teachers/hravatar/<identity>/` as the output folder.
- **GaussianAvatars.** Train on `data/GaussianAvatars_INSTA/<identity>_128f_v5143_formal128` with FLAME 2020 for 600,000
  iterations. Use the resulting `point_cloud/iteration_600000/point_cloud.ply` (with `flame_param.npz` beside it).
- **R3DG.** Train with the Synthetic4Relight recipe: 30,000 geometry iterations followed by 50,000 relighting iterations.
  Use `neilf/chkpnt50000.pth` and `neilf/env_light_chkpnt50000.pth`. Two scenes (hotdog, air_baloons) used existing
  checkpoints trained with the same recipe.

Identity splits, frames, lights and views are fixed in `crc/protocol.py`.
