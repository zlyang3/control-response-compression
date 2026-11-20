"""FC-GS on HRAvatar: FC-GS codes the 3DGS geometry; HRAvatar's material attributes are coded with uniform bits.

FC-GS (feed-forward Gaussian compression) takes a vanilla 3DGS PLY. HRAvatar stores colour DC only, so the input gets
zero SH-rest fields (`prepare_input`). FC-GS reorders Gaussians internally; the patched encoder saves that order
(third_party/patches/fcgs.patch), and material and dynamic attributes are permuted the same way so every carrier
shares the decoder's row order. The order itself is not transmitted.

FC-GS runs in its own environment: set CRC_FCGS_PYTHON to that environment's python executable. Geometry decoding also
needs the MPEG G-PCC reference codec (tmc3) under third_party/mpeg-pcc-tmc13/build/tmc3.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

import numpy as np

from .codec_io import read_ply_geometry
from .dynamic_packet import decoded_tensor, encoded_tensor, load_npz, source_array_sha256

SCHEMA = 'hravatar-fcgs-uniform-sidecar-packet-v1'
METADATA_NAME = 'fcgs_transfer_metadata.json'
GEOMETRY_PAYLOAD_NAME = 'fcgs_geometry_payload.zip'
MATERIAL_PAYLOAD_NAME = 'fcgs_material_payload.bin'
ORDER_NAME = 'fcgs_final_order.npy'
MATERIAL_KEYS = ('albedo', 'reflectance', 'roughness')
GEOMETRY_KEYS = ('f_dc', 'opacity', 'rotation', 'scaling', 'xyz')
RUNTIME = {'upstream': None, 'tmc3_dir': None, 'gpu': None}   # set by configure()
_CACHE: dict = {}


def configure(third_party: Path, gpu: str | None = None) -> None:
    RUNTIME['upstream'] = Path(third_party) / 'FCGS'
    RUNTIME['tmc3_dir'] = Path(third_party) / 'mpeg-pcc-tmc13/build/tmc3'
    RUNTIME['gpu'] = gpu if gpu is not None else os.environ.get('CUDA_VISIBLE_DEVICES', '0')


def _python() -> str:
    p = os.environ.get('CRC_FCGS_PYTHON')
    if not p:
        raise EnvironmentError('set CRC_FCGS_PYTHON to the python executable of the FC-GS environment')
    return p


def _env():
    env = os.environ.copy(); env['CUDA_VISIBLE_DEVICES'] = RUNTIME['gpu']
    env['PATH'] = f"{RUNTIME['tmc3_dir']}:{env.get('PATH', '')}"
    grid = RUNTIME['upstream'] / 'submodules/gridencoder/build'
    libs = [str(p) for p in grid.glob('lib.*')] if grid.exists() else []
    env['PYTHONPATH'] = ':'.join(libs + [env.get('PYTHONPATH', '')])
    return env


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------- encoder side
def prepare_input(in_ply: Path, out_ply: Path) -> None:
    """HRAvatar PLY -> FC-GS input PLY (zero-valued f_rest_0..44 inserted after f_dc_2)."""
    from plyfile import PlyData, PlyElement
    ply = PlyData.read(in_ply); v = ply['vertex'].data; names = v.dtype.names
    dtype = []
    for n in names:
        dtype.append((n, v.dtype.fields[n][0]))
        if n == 'f_dc_2':
            dtype += [(f'f_rest_{i}', 'f4') for i in range(45) if f'f_rest_{i}' not in names]
    out = np.empty(len(v), dtype=dtype)
    for n in out.dtype.names:
        out[n] = v[n] if n in names else 0.0
    out_ply.parent.mkdir(parents=True, exist_ok=True)
    PlyData([PlyElement.describe(out, 'vertex')], text=ply.text).write(out_ply)


def encode_geometry(input_ply: Path, out_root: Path, lmd: str) -> Path:
    """Run the FC-GS encoder (deterministic mode); returns the bitstream folder containing fcgs_final_order.npy."""
    subprocess.run([_python(), 'encode_single_scene.py', '--lmd', lmd, '--ply_path_from', str(input_ply), '--bit_path_to', str(out_root),
                    '--determ', '1'], cwd=RUNTIME['upstream'], env=_env(), check=True)
    return out_root / lmd / '0'


def validate_order(order, rows: int) -> np.ndarray:
    order = np.asarray(order)
    if order.shape != (rows,) or not np.issubdtype(order.dtype, np.integer) or np.unique(order).size != rows:
        raise ValueError('FC-GS order is not a permutation of the rows')
    return order.astype(np.int64, copy=False)


def reorder_dynamic(source_npz: Path, order_npy: Path, out_npz: Path, row_keys) -> None:
    """Permute row-aligned dynamic attributes into FC-GS decoder order (exactly invertible)."""
    arrays = load_npz(source_npz); rows = int(np.asarray(arrays[row_keys[0]]).shape[0])
    order = validate_order(np.load(order_npy, allow_pickle=False), rows)
    inv = np.empty(rows, np.int64); inv[order] = np.arange(rows)
    out = {}
    for k, v in arrays.items():
        v = np.asarray(v)
        if k in row_keys:
            r = np.ascontiguousarray(v[order]); assert np.array_equal(r[inv], v); out[k] = r
        else:
            out[k] = np.ascontiguousarray(v)
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_npz.with_suffix(out_npz.suffix + '.tmp'); np.savez(tmp, **out); os.replace(str(tmp) + '.npz', out_npz)


def write_packet(geometry_npz: Path, material_npz: Path, bitstream: Path, order_npy: Path, packet_dir: Path, material_bits: int, lmd: str) -> dict:
    """Static packet: FC-GS geometry bitstreams (ZIP) + material attributes with uniform per-channel min-max bits."""
    up = RUNTIME['upstream']
    material = {k: np.ascontiguousarray(np.asarray(v)) for k, v in load_npz(material_npz).items()}
    rows = int(material[MATERIAL_KEYS[0]].shape[0])
    order = validate_order(np.load(order_npy, allow_pickle=False), rows)
    if packet_dir.exists():
        raise FileExistsError(packet_dir)
    packet_dir.mkdir(parents=True)
    files = sorted(p for p in bitstream.iterdir() if p.is_file() and (p.suffix == '.b' or p.name == 'xyz_gpcc.bin'))
    assert (bitstream / 'xyz_gpcc.bin').is_file() and (bitstream / ORDER_NAME) not in files
    geo = packet_dir / GEOMETRY_PAYLOAD_NAME
    with zipfile.ZipFile(geo, 'w', compression=zipfile.ZIP_STORED) as z:
        for f in files:
            info = zipfile.ZipInfo(f.name, date_time=(1980, 1, 1, 0, 0, 0)); info.compress_type = zipfile.ZIP_STORED
            info.external_attr = 0o100644 << 16; z.writestr(info, f.read_bytes())
    mat = packet_dir / MATERIAL_PAYLOAD_NAME; entries = []; offset = 0
    inv = np.empty(rows, np.int64); inv[order] = np.arange(rows)
    with open(mat, 'wb') as f:
        for k in MATERIAL_KEYS:
            src = material[k]; enc = np.ascontiguousarray(src[order]); assert np.array_equal(enc[inv], src)
            data, coding = encoded_tensor(enc, mode='int', bits=int(material_bits), scheme='per_channel_minmax')
            f.write(data)
            entries.append(dict(name=k, shape=list(enc.shape), source_dtype=np.dtype(enc.dtype).str, source_nbytes=int(enc.nbytes),
                                source_sha256_decoder_order=source_array_sha256(enc), offset=offset, nbytes=len(data), **coding))
            offset += len(data)
    ckpt = up / 'checkpoints' / f'checkpoint_{lmd}.pkl'
    meta = dict(schema=SCHEMA, version=1, rows=rows, order_stream=dict(transmitted=False), **{'lambda': str(lmd)},
                material_bits=int(material_bits), material_scheme='per_channel_minmax',
                geometry_payload=dict(file=GEOMETRY_PAYLOAD_NAME, bytes=geo.stat().st_size, sha256=_sha256(geo),
                                      members=[dict(name=p.name, bytes=p.stat().st_size, sha256=_sha256(p)) for p in files]),
                material_payload=dict(file=MATERIAL_PAYLOAD_NAME, bytes=mat.stat().st_size, sha256=_sha256(mat), entries=entries),
                upstream=dict(checkpoint=f'checkpoints/{ckpt.name}', checkpoint_sha256=_sha256(ckpt)))
    tmp = packet_dir / (METADATA_NAME + '.tmp'); tmp.write_text(json.dumps(meta, sort_keys=True, separators=(',', ':')) + '\n')
    os.replace(tmp, packet_dir / METADATA_NAME)
    return packet_summary(packet_dir, meta)


# ---------------------------------------------------------------- decoder side
def read_metadata(packet_dir: Path) -> dict:
    meta = json.loads((packet_dir / METADATA_NAME).read_text())
    if meta.get('schema') != SCHEMA or meta.get('order_stream', {}).get('transmitted') is not False:
        raise ValueError('not an FC-GS transfer packet')
    return meta


def packet_files(packet_dir: Path, metadata=None):
    return [packet_dir / METADATA_NAME, packet_dir / GEOMETRY_PAYLOAD_NAME, packet_dir / MATERIAL_PAYLOAD_NAME]


def _decode_geometry(packet_dir: Path, meta: dict) -> dict:
    up = RUNTIME['upstream']
    if _sha256(up / meta['upstream']['checkpoint']) != meta['upstream']['checkpoint_sha256']:
        raise ValueError('FC-GS checkpoint differs from the one used to encode')
    key = (meta['geometry_payload']['sha256'], meta['upstream']['checkpoint_sha256'])
    if key in _CACHE:
        return {k: v.copy() for k, v in _CACHE[key].items()}
    with tempfile.TemporaryDirectory(prefix='crc_fcgs_') as tmp:
        tmp = Path(tmp); bit = tmp / meta['lambda'] / '0'; bit.mkdir(parents=True)
        expected = {m['name']: m for m in meta['geometry_payload']['members']}
        with zipfile.ZipFile(packet_dir / meta['geometry_payload']['file']) as z:
            assert set(z.namelist()) == set(expected)
            for n in z.namelist():
                data = z.read(n); assert hashlib.sha256(data).hexdigest() == expected[n]['sha256']; (bit / Path(n).name).write_bytes(data)
        subprocess.run([_python(), 'decode_single_scene.py', '--lmd', meta['lambda'], '--bit_path_from', str(tmp), '--ply_path_to', str(tmp / 'decoded.ply')],
                       cwd=up, env=_env(), check=True)
        geometry = read_ply_geometry(tmp / 'decoded.ply')
    assert set(geometry) == set(GEOMETRY_KEYS) and all(v.shape[0] == meta['rows'] for v in geometry.values())
    _CACHE[key] = {k: v.copy() for k, v in geometry.items()}
    return geometry


def _decode_material(packet_dir: Path, meta: dict) -> dict:
    rec = meta['material_payload']; payload = (packet_dir / rec['file']).read_bytes()
    assert hashlib.sha256(payload).hexdigest() == rec['sha256']
    out, off = {}, 0
    for e in rec['entries']:
        assert int(e['offset']) == off
        out[e['name']] = decoded_tensor(memoryview(payload)[off:off + int(e['nbytes'])], e); off += int(e['nbytes'])
    assert off == len(payload) and set(out) == set(MATERIAL_KEYS)
    return out


def read_packet(packet_dir: Path):
    meta = read_metadata(packet_dir)
    return _decode_geometry(packet_dir, meta), _decode_material(packet_dir, meta), meta


def packet_summary(packet_dir: Path, metadata=None) -> dict:
    meta = metadata if metadata is not None else read_metadata(packet_dir)
    g, m, j = [(packet_dir / n).stat().st_size for n in (GEOMETRY_PAYLOAD_NAME, MATERIAL_PAYLOAD_NAME, METADATA_NAME)]
    return dict(schema=SCHEMA, rows=int(meta['rows']), source_active_bytes=int(meta['rows']) * 19 * 4, payload_bytes=g + m,
                metadata_bytes=j, packet_bytes=g + m + j, geometry_payload_bytes=g, material_payload_bytes=m)
