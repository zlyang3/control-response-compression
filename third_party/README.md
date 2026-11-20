# Third-party code

The experiments run the official implementations of the assets and codecs. They are not vendored; clone them
at the commits below into one folder and point `third_party` in `configs/paths.json` at it.

| Folder name | Repository | Commit | Local changes |
|---|---|---|---|
| `HRAvatar` | https://github.com/Pixel-Talk/HRAvatar | `2230ce1` | none (needs `assets/flame_model/flame2020.pkl`, see below) |
| `GaussianAvatars` | https://github.com/ShenhanQian/GaussianAvatars | `29b0021` | none |
| `GSCodec_Studio` | https://github.com/JasonLSC/GSCodec_Studio | `810ee4a` | none |
| `FCGS` | https://github.com/YihangChen-ee/FCGS | `31e59a4` | `patches/fcgs.patch` |
| `Relightable3DGaussian` | https://github.com/NJU-3DV/Relightable3DGaussian | `a102f14` | none |
| `INSTA` | https://github.com/Zielon/INSTA | `3982701` | none (data only) |
| `mpeg-pcc-tmc13` | https://github.com/MPEGGroup/mpeg-pcc-tmc13 | `a3d15c5` | none (G-PCC geometry codec used by FC-GS; build `build/tmc3/tmc3`) |

```bash
git clone https://github.com/Pixel-Talk/HRAvatar && git -C HRAvatar checkout 2230ce1
git clone https://github.com/ShenhanQian/GaussianAvatars && git -C GaussianAvatars checkout 29b0021
git clone https://github.com/JasonLSC/GSCodec_Studio && git -C GSCodec_Studio checkout 810ee4a
git clone https://github.com/YihangChen-ee/FCGS && git -C FCGS checkout 31e59a4 && git -C FCGS apply ../control-response-compression/third_party/patches/fcgs.patch
git clone --recursive https://github.com/NJU-3DV/Relightable3DGaussian && git -C Relightable3DGaussian checkout a102f14
git clone https://github.com/MPEGGroup/mpeg-pcc-tmc13 && git -C mpeg-pcc-tmc13 checkout a3d15c5
```

Build each repository's CUDA extensions as its own README describes. FC-GS runs in its own environment (Python 3.7, PyTorch 1.12, as in its README, with the official checkpoints in `FCGS/checkpoints/`); point `CRC_FCGS_PYTHON` at that environment's python.

## Patches

`fcgs.patch` changes two things in FC-GS.
- FC-GS reorders Gaussians before coding. The patch saves the final order (`fcgs_final_order.npy`), so decoded geometry can be matched to the material and dynamic attributes that are coded separately.
- It removes hard-coded compute capabilities from the extension build scripts.

It does not change how FC-GS codes anything.

## Model files under licence

- **FLAME 2020** (`generic_model.pkl` renamed `flame2020.pkl`). Both avatar families use it. Obtain it from https://flame.is.tue.mpg.de under its licence and place it at `HRAvatar/assets/flame_model/flame2020.pkl`.
- **INSTA sequences.** Request them from the INSTA authors (see the INSTA repository); `preprocessing/` converts them to each avatar format.
