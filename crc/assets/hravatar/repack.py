"""Write decoded HRAvatar geometry back into the PLY layout HRAvatar loads."""
from __future__ import annotations

from pathlib import Path

import numpy as np

SH_C0 = 0.28209479177387814


def stack_or_empty(arrays: dict, key: str, cols: int) -> np.ndarray:
    arr = arrays.get(key)
    if arr is None:
        return np.zeros((0, cols), dtype=np.float32)
    arr = np.asarray(arr, dtype=np.float32)
    return arr[:, None] if arr.ndim == 1 else arr


def reconstruct_f_dc_from_raw_albedo(raw_albedo: np.ndarray) -> np.ndarray:
    """HRAvatar's colour DC field is derived from albedo: RGB2SH(sigmoid(albedo)); it is not coded."""
    raw = np.asarray(raw_albedo, dtype=np.float32)
    if raw.ndim != 2 or raw.shape[1] != 3:
        raise ValueError(f'decoded albedo has shape {raw.shape}; expected (N, 3)')
    rgb = 1.0 / (1.0 + np.exp(-np.clip(raw, -80.0, 80.0)))
    return ((rgb - 0.5) / SH_C0).astype(np.float32, copy=False)


def write_geometry_ply(path: Path, geometry: dict) -> None:
    from plyfile import PlyData, PlyElement
    xyz = stack_or_empty(geometry, 'xyz', 3)
    if xyz.size == 0:
        raise ValueError('decoded geometry is missing xyz')
    n = xyz.shape[0]
    normals = np.zeros((n, 3), dtype=np.float32)
    f_dc, opacity = stack_or_empty(geometry, 'f_dc', 3), stack_or_empty(geometry, 'opacity', 1)
    scaling, rotation = stack_or_empty(geometry, 'scaling', 3), stack_or_empty(geometry, 'rotation', 4)
    for name, arr, cols in (('f_dc', f_dc, 3), ('opacity', opacity, 1), ('scaling', scaling, 3), ('rotation', rotation, 4)):
        if arr.shape != (n, cols):
            raise ValueError(f'decoded geometry {name} has shape {arr.shape}, expected {(n, cols)}')
    dtype = [('x', 'f4'), ('y', 'f4'), ('z', 'f4'), ('nx', 'f4'), ('ny', 'f4'), ('nz', 'f4')]
    dtype += [(f'f_dc_{i}', 'f4') for i in range(3)] + [('opacity', 'f4')]
    dtype += [(f'scale_{i}', 'f4') for i in range(3)] + [(f'rot_{i}', 'f4') for i in range(4)]
    values = np.concatenate([xyz, normals, f_dc, opacity, scaling, rotation], axis=1).astype(np.float32, copy=False)
    elements = np.empty(n, dtype=dtype)
    elements[:] = list(map(tuple, values))
    path.parent.mkdir(parents=True, exist_ok=True)
    PlyData([PlyElement.describe(elements, 'vertex')]).write(path)
