"""GSCodec Studio's post-training scalar quantizer, used unchanged by every design.

The quantizer is per-channel min-max uniform quantization (GSCodec Studio,
gsplat/compression/post_training/components/quant/scalar.py). Positions are coded after a signed log1p transform,
rotations as unit quaternions. Integer codes are stored as one lossless grayscale PNG per channel (8-bit PNG for
depths up to 8, 16-bit above).

`quantize_dequantize` returns decoded values without writing files (used where only decoded attributes matter);
`write_static_packet` / `read_static_packet` serialize the static HRAvatar attributes.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import os
import shutil
import sys
import types
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import numpy as np
import torch
import torch.nn.functional as F

_QUANTIZER = {}


def load_quantizer(upstream: Path):
    """Import quantize_tensor and QuantFieldConfig from a GSCodec Studio checkout without installing gsplat."""
    upstream = Path(upstream)
    key = str(upstream.resolve())
    if key in _QUANTIZER:
        return _QUANTIZER[key]
    if not (upstream / 'gsplat/compression/post_training/components/quant/scalar.py').is_file():
        raise FileNotFoundError(f'GSCodec Studio scalar quantizer not found under {upstream}')
    for name, path in (('gsplat', upstream / 'gsplat'), ('gsplat.compression', upstream / 'gsplat/compression'),
                       ('gsplat.compression.post_training', upstream / 'gsplat/compression/post_training')):
        current = sys.modules.get(name)
        if current is not None:
            if str(path) not in list(getattr(current, '__path__', [])):
                raise RuntimeError(f'another {name} package is already imported')
            continue
        pkg = types.ModuleType(name); pkg.__path__ = [str(path)]; pkg.__package__ = name; sys.modules[name] = pkg
    from gsplat.compression.post_training.components.quant.scalar import quantize_tensor
    from gsplat.compression.post_training.configs import QuantFieldConfig
    _QUANTIZER[key] = (quantize_tensor, QuantFieldConfig)
    return _QUANTIZER[key]


def transform(name: str, tensor: torch.Tensor) -> torch.Tensor:
    if name == 'xyz':
        return torch.sign(tensor) * torch.log1p(torch.abs(tensor))
    if name == 'rotation':
        return F.normalize(tensor, dim=-1)
    return tensor


def inverse_transform(name: str, values: np.ndarray) -> np.ndarray:
    if name == 'xyz':
        return np.sign(values) * np.expm1(np.abs(values))
    return values


def quantize(upstream: Path, name: str, values: np.ndarray, bits: int):
    """Run the GSCodec quantizer; returns (integer codes (N, C), per-channel minima, per-channel maxima)."""
    quantize_tensor, config = load_quantizer(upstream)
    t = transform(name, torch.from_numpy(np.ascontiguousarray(values, np.float32)))
    _, stats, codes, _ = quantize_tensor(t, config(bitwidth=int(bits), method='scalar', store_as_int=True))
    if codes is None:
        raise AssertionError(f'GSCodec returned no integer codes for {name}')
    return codes.detach().cpu().numpy().reshape(values.shape[0], -1), np.asarray(stats.min_vals, np.float32), np.asarray(stats.max_vals, np.float32)


def quantize_dequantize(upstream: Path, name: str, values: np.ndarray, bits: int) -> np.ndarray:
    """Decoded values after quantization at `bits` (positions/rotations transformed as above, others raw)."""
    codes, lo, hi = quantize(upstream, name, values, bits)
    dec = codes.reshape(values.shape).astype(np.float32) / ((1 << int(bits)) - 1) * (hi - lo) + lo
    return inverse_transform(name, dec).astype(np.float32)


def image_shape(rows: int) -> tuple[int, int]:
    width = int(math.ceil(math.sqrt(rows)))
    return int(math.ceil(rows / width)), width


def write_channel(path: Path, codes: np.ndarray, rows: int, bits: int) -> None:
    h, w = image_shape(rows)
    dtype = np.uint8 if bits <= 8 else np.uint16
    img = np.zeros(h * w, dtype=dtype); img[:rows] = np.asarray(codes, dtype=dtype)
    imageio.imwrite(path, img.reshape(h, w), optimize=True)


# ---------------------------------------------------------------- HRAvatar static attributes
@dataclass(frozen=True)
class Carrier:
    name: str
    group: str        # 'geometry' (PLY) or 'material' (attribute tensor file)
    channels: int


HRAVATAR_CARRIERS = (Carrier('xyz', 'geometry', 3), Carrier('rotation', 'geometry', 4), Carrier('scaling', 'geometry', 3),
                     Carrier('opacity', 'geometry', 1), Carrier('albedo', 'material', 3), Carrier('roughness', 'material', 1),
                     Carrier('reflectance', 'material', 1))
SCHEMA, METADATA, PAYLOAD = 'hravatar-gscodec-ptq-packet-v1', 'gscodec_ptq_metadata.json', 'gscodec_ptq_payload.zip'
FIELD_NAMES = {'xyz': 'means', 'rotation': 'quats', 'scaling': 'scales', 'opacity': 'opacities',
               'albedo': 'albedo', 'roughness': 'roughness', 'reflectance': 'reflectance'}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def load_static_arrays(geometry_npz: Path, material_npz: Path) -> tuple[int, dict]:
    """Static carriers from an exported HRAvatar model (see crc.assets.hravatar.export)."""
    src = {}
    for p in (geometry_npz, material_npz):
        with np.load(p, allow_pickle=False) as d:
            src.update({k: np.asarray(d[k]) for k in d.files})
    arrays, rows = {}, None
    for c in HRAVATAR_CARRIERS:
        a = np.asarray(src[c.name])
        if a.ndim == 1 and c.channels == 1:
            a = a[:, None]
        if a.ndim != 2 or a.shape[1] != c.channels or a.dtype != np.float32 or not np.isfinite(a).all():
            raise ValueError(f'bad static carrier {c.name}: {a.shape} {a.dtype}')
        rows = a.shape[0] if rows is None else rows
        if a.shape[0] != rows:
            raise ValueError(f'row count mismatch for {c.name}')
        arrays[c.name] = np.ascontiguousarray(a)
    return int(rows), arrays


def write_static_packet(geometry_npz: Path, material_npz: Path, packet_dir: Path, policy: dict, upstream: Path) -> dict:
    """Quantize the seven static HRAvatar carriers at the given bit depths and store them as PNG channels in one ZIP."""
    rows, arrays = load_static_arrays(geometry_npz, material_npz)
    if set(policy) != {c.name for c in HRAVATAR_CARRIERS}:
        raise ValueError(f'policy must cover {[c.name for c in HRAVATAR_CARRIERS]}')
    if packet_dir.exists():
        raise FileExistsError(packet_dir)
    packet_dir.mkdir(parents=True)
    records, files = [], []
    for c in HRAVATAR_CARRIERS:
        bits = int(policy[c.name])
        codes, lo, hi = quantize(upstream, c.name, arrays[c.name], bits)
        names = []
        for ch in range(c.channels):
            f = packet_dir / f'{c.name}_c{ch:02d}.png'; write_channel(f, codes[:, ch], rows, bits); names.append({'file': f.name}); files.append(f)
        records.append(dict(name=c.name, upstream_field=FIELD_NAMES[c.name], group=c.group, rows=rows, channels=c.channels, bits=bits,
                            min=[float(v) for v in lo], max=[float(v) for v in hi],
                            preprocess='signed_log1p' if c.name == 'xyz' else 'unit_normalize' if c.name == 'rotation' else 'none',
                            channel_files=names))
    payload = packet_dir / PAYLOAD
    with zipfile.ZipFile(payload, 'w', compression=zipfile.ZIP_STORED) as z:
        for f in files:
            z.write(f, arcname=f.name)
    for f in files:
        f.unlink()
    meta = dict(schema=SCHEMA, version=1, rows=rows, quantizer='GSCodec Studio post-training scalar per-channel min-max',
                payload=dict(file=PAYLOAD, bytes=payload.stat().st_size, sha256=_sha256(payload)),
                upstream=dict(path=Path(upstream).name), policy={k: int(v) for k, v in policy.items()}, records=records)
    tmp = packet_dir / (METADATA + '.tmp')
    tmp.write_text(json.dumps(meta, sort_keys=True, separators=(',', ':')) + '\n'); os.replace(tmp, packet_dir / METADATA)
    read_static_packet(packet_dir)   # self-decode check
    return static_packet_summary(packet_dir)


def read_static_packet(packet_dir: Path):
    """Decoded (geometry, material, metadata). Packets written by the original experiment code read identically."""
    meta = json.loads((packet_dir / METADATA).read_text())
    if meta.get('schema') != SCHEMA:
        raise ValueError('not a GSCodec PTQ packet')
    rows = int(meta['rows']); geometry, material = {}, {}
    payload = packet_dir / meta['payload']['file']
    if _sha256(payload) != meta['payload']['sha256']:
        raise ValueError(f'payload checksum mismatch: {payload}')
    with zipfile.ZipFile(payload) as z:
        for r in meta['records']:
            bits, ch = int(r['bits']), int(r['channels'])
            vals = np.empty((rows, ch), np.float32)
            for c, fr in enumerate(r['channel_files']):
                idx = np.asarray(imageio.imread(io.BytesIO(z.read(fr['file'])))).reshape(-1)[:rows].astype(np.float32)
                lo, hi = float(r['min'][c]), float(r['max'][c]); span = hi - lo
                vals[:, c] = idx / float((1 << bits) - 1) * (span if span >= 1e-8 else 1.0) + lo
                if span < 1e-8:
                    vals[:, c] = lo
            vals = np.ascontiguousarray(inverse_transform(r['name'], vals).astype(np.float32))
            (geometry if r['group'] == 'geometry' else material)[r['name']] = vals
    return geometry, material, meta


def static_packet_summary(packet_dir: Path) -> dict:
    meta = json.loads((packet_dir / METADATA).read_text())
    m, p = (packet_dir / METADATA).stat().st_size, (packet_dir / PAYLOAD).stat().st_size
    return dict(schema=SCHEMA, rows=int(meta['rows']), payload_bytes=p, metadata_bytes=m, packet_bytes=p + m, policy=meta['policy'])
