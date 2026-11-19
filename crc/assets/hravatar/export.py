"""Export a trained HRAvatar model into codec inputs.

    python -m crc.assets.hravatar.export --model-path <HRAvatar output folder> --out-dir <export folder> [--epoch 15]

Writes gaussians_geometry.npz (PLY attributes), material_attrs_raw.npz (albedo, roughness, reflectance),
dynamic_attrs_raw.npz (expression-dependent attributes), the FLAME parameter network, and metadata.json.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from .codec_io import (DYNAMIC_GROUP, LIGHTING_GROUP, MATERIAL_GROUP, atomic_write_json, classify_attribute_key,
                       copy_if_exists, load_attributes, read_ply_geometry, resolve_saved_model_dir, save_npz)


def split_attributes(attrs: dict):
    material, dynamic, lighting, metadata = {}, {}, {}, {}
    for key, value in attrs.items():
        group = classify_attribute_key(key)
        if group == MATERIAL_GROUP and hasattr(value, 'detach'):
            material[key] = value
        elif group == LIGHTING_GROUP and hasattr(value, 'detach'):
            lighting[key] = value
        elif group == DYNAMIC_GROUP and hasattr(value, 'detach'):
            dynamic[key] = value
        else:
            metadata[key] = str(value) if not isinstance(value, (int, float, str, bool, type(None))) else value
    return material, dynamic, lighting, metadata


def export_model(model_path: Path, out_dir: Path, epoch: int | None = None) -> dict:
    saved = resolve_saved_model_dir(model_path, epoch)
    out_dir.mkdir(parents=True, exist_ok=True)
    geometry = read_ply_geometry(saved / 'point_cloud.ply')
    material, dynamic, lighting, scalars = split_attributes(load_attributes(saved))
    save_npz(out_dir / 'gaussians_geometry.npz', geometry)
    save_npz(out_dir / 'material_attrs_raw.npz', material)
    if dynamic:
        save_npz(out_dir / 'dynamic_attrs_raw.npz', dynamic)
    if lighting:
        save_npz(out_dir / 'lighting_attrs_raw.npz', lighting)
    network = copy_if_exists(saved / 'flame_params_net.pth', out_dir / 'network' / 'flame_params_net.pth')
    meta = {'format': 'hravatar-codec-neutral-v0', 'source_saved_model_dir': str(saved),
            'files': {'geometry': 'gaussians_geometry.npz', 'material': 'material_attrs_raw.npz',
                      'dynamic': 'dynamic_attrs_raw.npz' if dynamic else None, 'lighting': 'lighting_attrs_raw.npz' if lighting else None,
                      'network': 'network/flame_params_net.pth' if network else None},
            'attribute_metadata': scalars}
    atomic_write_json(out_dir / 'metadata.json', meta)
    return meta


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model-path', required=True, type=Path); p.add_argument('--out-dir', required=True, type=Path)
    p.add_argument('--epoch', type=int, default=None)
    a = p.parse_args(); export_model(a.model_path, a.out_dir, a.epoch); print('exported', a.out_dir)
