"""GaussianAvatars back-end: teacher access, GSCodec channel packets, decoding and expression renders.

Layout under the configured folders (crc.config):
  teachers/gaussianavatars/<identity>/point_cloud.ply (+ flame_param.npz)   trained avatar (600k iterations)
  data/GaussianAvatars_INSTA/<identity>_128f_v5143_formal128/             INSTA sequence in GaussianAvatars format
                                                                         (preprocessing/insta_to_gaussianavatars.py)
  data/INSTA/<identity>/tracked_params.json                              INSTA intrinsics (camera calibration below)
configs/teachers.json may map identities to other point clouds under the key "gaussianavatars".

Three details of the paper's runs are reproduced here:
  * FLAME 2020 is used (third_party/HRAvatar/assets/flame_model/flame2020.pkl);
  * the camera uses the INSTA tracked intrinsics (focal length and principal point) instead of a centred pinhole;
  * log-scales of -inf (seven Gaussians in one identity) are floored to -104, which exp() rounds to the same 0.
"""
from __future__ import annotations

import json
import math
import os
import shutil
import sys
from pathlib import Path

import numpy as np

from crc import config
from crc.codecs import gscodec
from crc.protocol import GAUSSIANAVATARS as P

REPO = Path(__file__).resolve().parents[3]
FLOAT_GROUPS = ('xyz', 'features_dc', 'features_rest', 'opacity', 'scaling', 'rotation')
IDENTITY_FLAME_KEYS = {'shape', 'static_offset'}
FROZEN = ['rotation', 'neck_pose', 'eyes_pose', 'translation', 'dynamic_offset']   # held at the anchor frame; only expression and jaw change
SEQUENCE = '{}_128f_v5143_formal128'


def _np_aliases():
    for name, value in {'bool': bool, 'int': int, 'float': float, 'complex': complex, 'object': object, 'unicode': str, 'str': str}.items():
        if not hasattr(np, name):
            setattr(np, name, value)


# ---------------------------------------------------------------- PLY / FLAME files
def read_ply(path: Path) -> dict:
    from plyfile import PlyData
    v = PlyData.read(path).elements[0]; names = [p.name for p in v.properties]
    st = lambda ns, dt=np.float32: np.stack([np.asarray(v[n]) for n in ns], 1).astype(dt, copy=False)
    srt = lambda pre: sorted([n for n in names if n.startswith(pre)], key=lambda n: int(n.split('_')[-1]))
    a = dict(xyz=st(['x', 'y', 'z']), features_dc=st(srt('f_dc_')), features_rest=st(srt('f_rest_')),
             opacity=np.asarray(v['opacity'], np.float32)[:, None], scaling=st(srt('scale_')), rotation=st(srt('rot_')))
    if srt('binding_'):
        a['binding'] = st(srt('binding_'), np.int32)
    return a


def write_ply(path: Path, a: dict) -> None:
    from plyfile import PlyData, PlyElement
    n = a['xyz'].shape[0]
    binding = a.get('binding')
    if binding is not None:
        binding = np.asarray(binding, np.int32); binding = binding[:, None] if binding.ndim == 1 else binding
    cols = [np.asarray(a['xyz'], np.float32), np.zeros((n, 3), np.float32)] + [np.asarray(a[k], np.float32) for k in FLOAT_GROUPS[1:]]
    dtype = [('x', 'f4'), ('y', 'f4'), ('z', 'f4'), ('nx', 'f4'), ('ny', 'f4'), ('nz', 'f4')]
    dtype += [(f'f_dc_{i}', 'f4') for i in range(a['features_dc'].shape[1])] + [(f'f_rest_{i}', 'f4') for i in range(a['features_rest'].shape[1])]
    dtype += [('opacity', 'f4')] + [(f'scale_{i}', 'f4') for i in range(3)] + [(f'rot_{i}', 'f4') for i in range(4)]
    if binding is not None:
        dtype += [(f'binding_{i}', 'i4') for i in range(binding.shape[1])]; cols.append(binding)
    el = np.empty(n, dtype=dtype); el[:] = list(map(tuple, np.concatenate(cols, 1)))
    path.parent.mkdir(parents=True, exist_ok=True); PlyData([PlyElement.describe(el, 'vertex')]).write(path)


def floor_scales(a: dict) -> dict:
    sc = np.asarray(a['scaling'], np.float32)
    assert not np.isnan(sc).any() and not np.isposinf(sc).any()
    a['scaling'] = np.where(np.isneginf(sc), np.float32(-104), sc).astype(np.float32)
    return a


def load_npz(p):
    with np.load(p, allow_pickle=False) as d:
        return {k: d[k] for k in d.files}


class GaussianAvatars:
    def __init__(self, paths: config.Paths | None = None):
        self.paths = paths or config.load()
        reg = REPO / 'configs' / 'teachers.json'
        self.registry = json.loads(reg.read_text()).get('gaussianavatars', {}) if reg.exists() else {}
        self.upstream = self.paths.third_party / 'GSCodec_Studio'
        self._ready = False

    def teacher(self, s: str) -> Path:
        return Path(self.registry.get(s, self.paths.teachers / 'gaussianavatars' / s / 'point_cloud.ply'))

    # ------------------------------------------------------------ GaussianAvatars imports
    def setup(self):
        if self._ready:
            return
        ga = self.paths.third_party / 'GaussianAvatars'
        sys.path[:0] = [str(ga), str(self.paths.third_party / 'HRAvatar/submodules/simple-knn')]
        _np_aliases(); os.chdir(ga)
        global torch
        import torch
        torch.set_num_threads(1)
        from flame_model.flame import FlameHead
        d = list(FlameHead.__init__.__defaults__); d[0] = str(self.paths.third_party / 'HRAvatar/assets/flame_model/flame2020.pkl')
        FlameHead.__init__.__defaults__ = tuple(d)
        self._ready = True

    # ------------------------------------------------------------ teacher arrays
    def raw_arrays(self, s: str) -> dict:
        a = floor_scales(read_ply(self.teacher(s)))
        return {k: np.asarray(a[k], np.float32).reshape(len(a[k]), -1) for k in FLOAT_GROUPS}

    # ------------------------------------------------------------ cameras and renders
    def camera(self, s: str, yaw: float = 0.0, anchor: int | None = None):
        """Dataset camera of the anchor frame, orbited by `yaw` degrees, with the INSTA tracked intrinsics."""
        self.setup()
        from utils.graphics_utils import focal2fov, fov2focal, getProjectionMatrix, getWorld2View2
        root = self.paths.data / 'GaussianAvatars_INSTA' / SEQUENCE.format(s)
        frame = next(f for f in json.loads((root / 'transforms_train.json').read_text())['frames']
                     if int(f['timestep_index']) == (P['evaluation_controls']['anchor'] if anchor is None else anchor))
        c2w = np.asarray(frame['transform_matrix'], np.float32).copy(); t = math.radians(float(yaw)); c, si = math.cos(t), math.sin(t)
        orbit = np.array([[c, 0, si], [0, 1, 0], [-si, 0, c]], np.float32)
        c2w[:3, :3] = orbit @ c2w[:3, :3]; c2w[:3, 3] = orbit @ c2w[:3, 3]; c2w[:3, 1:3] *= -1.0
        w2c = np.linalg.inv(c2w); R = np.transpose(w2c[:3, :3]).astype(np.float32); T = w2c[:3, 3].astype(np.float32)
        fovx = float(frame.get('camera_angle_x')); fovy = focal2fov(fov2focal(fovx, 512), 512)
        wv = torch.tensor(getWorld2View2(R, T)).transpose(0, 1).float().cuda()

        class Camera:
            pass
        cam = Camera(); cam.FoVx, cam.image_width, cam.image_height = fovx, 512, 512
        cam.world_view_transform = wv; cam.camera_center = wv.inverse()[3, :3]; cam.timestep = int(frame['timestep_index'])
        intr = json.loads((self.paths.data / 'INSTA' / s / 'tracked_params.json').read_text())['intrinsics']
        cam.FoVy = 2 * math.atan(512 / (2 * intr[1]))
        proj = getProjectionMatrix(.01, 100, cam.FoVx, cam.FoVy).T.cuda()
        proj[2, 0] = (2 * intr[2] + 1) / 512 - 1; proj[2, 1] = (2 * intr[3] + 1) / 512 - 1
        cam.full_proj_transform = cam.world_view_transform @ proj
        return cam

    def sequence(self, point: Path, cam, anchor: int, frames) -> np.ndarray:
        """Renders [anchor, frames...] with all FLAME parameters except expression and jaw held at the anchor."""
        self.setup()
        from scene import FlameGaussianModel
        from gaussian_renderer import render

        class Pipe:
            debug = False; compute_cov3D_python = False; convert_SHs_python = False
        model = FlameGaussianModel(3); model.load_ply(str(Path(point).resolve()), has_target=False)
        ts = [anchor] + list(frames)
        for k in FROZEN:
            a = model.flame_param[k][anchor].clone()
            for t in ts:
                model.flame_param[k][t].copy_(a)
        bg = torch.tensor([1.0, 1.0, 1.0], dtype=torch.float32, device='cuda'); out = []
        for t in ts:
            model.select_mesh_by_timestep(t)
            img = render(cam, model, Pipe(), bg)['render']; torch.cuda.synchronize()
            out.append(img.detach().float().clamp(0.0, 1.0).cpu().numpy())
        del model; torch.cuda.empty_cache()
        return np.stack(out).astype(np.float64)

    def write_variant(self, folder: Path, s: str, arrays: dict) -> Path:
        """Point cloud with replaced attributes next to the teacher's FLAME parameters."""
        folder.mkdir(parents=True)
        full = floor_scales(read_ply(self.teacher(s))); full.update(arrays)
        write_ply(folder / 'point_cloud.ply', full); shutil.copy2(self.teacher(s).parent / 'flame_param.npz', folder / 'flame_param.npz')
        return folder / 'point_cloud.ply'

    # ------------------------------------------------------------ codec
    def encode(self, s: str, schedule: dict, root: Path):
        """GSCodec channel packet + per-frame controls; returns (decoded point cloud, packet bytes)."""
        a = floor_scales(read_ply(self.teacher(s))); n = len(a['xyz'])
        packet = root / 'packet'; packet.mkdir(parents=True, exist_ok=False); records = []
        for k in FLOAT_GROUPS:
            bits = int(schedule[k]); codes, lo, hi = gscodec.quantize(self.upstream, k, a[k], bits); files = []
            for c in range(codes.shape[1]):
                name = f'{k}_{c}.png'; gscodec.write_channel(packet / name, codes[:, c], n, bits); files.append(name)
            records.append(dict(name=k, bits=bits, files=files, kind='linear', minimum=lo.tolist(), maximum=hi.tolist()))
        np.save(packet / 'binding.npy', a['binding'])
        fl = load_npz(self.teacher(s).parent / 'flame_param.npz')
        np.savez(packet / 'identity_flame.npz', **{k: fl[k] for k in fl if k in IDENTITY_FLAME_KEYS})
        np.savez(root / 'controls.npz', **{k: fl[k] for k in fl if k not in IDENTITY_FLAME_KEYS})
        (packet / 'metadata.json').write_text(json.dumps(dict(rows=n, fields=records, transforms='signed_log1p_xyz_unit_rotation')))
        nbytes = sum(f.stat().st_size for f in packet.iterdir() if f.is_file()) + (root / 'controls.npz').stat().st_size
        return self.decode(packet, root / 'controls.npz', root / 'decoded'), nbytes

    @staticmethod
    def decode(packet: Path, controls: Path, out: Path) -> Path:
        from PIL import Image
        meta = json.loads((packet / 'metadata.json').read_text()); n = meta['rows']; arrays = {}
        for rec in meta['fields']:
            codes = np.stack([np.asarray(Image.open(packet / f)).reshape(-1)[:n] for f in rec['files']], axis=1)
            lo = np.asarray(rec['minimum'], np.float32); span = np.asarray(rec['maximum'], np.float32) - lo
            v = gscodec.inverse_transform(rec['name'], codes.astype(np.float32) / ((1 << rec['bits']) - 1) * span + lo)
            assert np.isfinite(v).all(); arrays[rec['name']] = v.astype(np.float32)
        arrays['binding'] = np.load(packet / 'binding.npy'); out.mkdir(parents=True, exist_ok=False)
        write_ply(out / 'point_cloud.ply', arrays)
        np.savez(out / 'flame_param.npz', **{**load_npz(controls), **load_npz(packet / 'identity_flame.npz')})
        return out / 'point_cloud.ply'
