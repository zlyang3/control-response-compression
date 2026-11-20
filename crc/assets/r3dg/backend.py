"""Relightable 3D Gaussians back-end: load a trained scene, replace attributes, render under learned and new lights.

Runs in the R3DG environment (Python 3.8, PyTorch 1.12) with the Relightable3DGaussian checkout importable.
Layout under the configured folders (crc.config):
  teachers/r3dg/<scene>/neilf/chkpnt50000.pth   trained scene (+ env_light_chkpnt50000.pth next to it)
  data/Synthetic4Relight/<scene>, data/nerf_synthetic/<scene>   camera files (transforms_*.json)
configs/teachers.json may map scenes to other checkpoints under the key "r3dg".

Visibility: R3DG ray-traces per-Gaussian visibility. The evaluation keeps the teacher's traced visibility fixed for
every design (deterministic renders); `trace()` re-traces it from the current (decoded) geometry.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

from crc import config
from crc.codecs import gscodec
from crc.protocol import R3DG as P

REPO = Path(__file__).resolve().parents[3]
DATASET_FOLDER = {'Synthetic4Relight': 'Synthetic4Relight', 'NeRF-Synthetic': 'nerf_synthetic'}


class R3DGScene:
    def __init__(self, name: str, grouping: str = 'stored', paths: config.Paths | None = None):
        self.paths = paths or config.load(); self.name = name
        self.groups = P['groups'] if grouping == 'stored' else P['merged_groups']
        root = self.paths.third_party / 'Relightable3DGaussian'
        sys.path.insert(0, str(root)); os.chdir(root)          # R3DG resolves its CUDA extensions and env maps relative to its checkout
        global torch
        import torch
        from gaussian_renderer import render_fn_dict
        from scene import GaussianModel
        from scene.cameras import Camera
        from scene.envmap import EnvLight
        from scene.direct_light_map import DirectLightMap
        from utils.graphics_utils import focal2fov, fov2focal
        self._Camera, self._EnvLight, self._focal2fov, self._fov2focal = Camera, EnvLight, focal2fov, fov2focal
        reg = REPO / 'configs' / 'teachers.json'
        registry = json.loads(reg.read_text()).get('r3dg', {}) if reg.exists() else {}
        ckpt = Path(registry.get(name, self.paths.teachers / 'r3dg' / name / 'neilf' / 'chkpnt50000.pth'))
        self.src = self.paths.data / DATASET_FOLDER[P['scenes'][name]] / name
        self.g = GaussianModel(3, render_type='neilf'); self.g.create_from_ckpt(str(ckpt), restore_optimizer=False)
        self.learned = DirectLightMap(16)
        self.learned.create_from_ckpt(str(ckpt.parent / ('env_light_' + ckpt.name)), restore_optimizer=False)
        self.env, self.n = {}, self.g._xyz.shape[0]
        self.render_fn = render_fn_dict['neilf']; self.bg = torch.zeros(3, device='cuda')

        class Pipe:
            compute_SHs_python = False; compute_cov3D_python = False; debug = False
        self.pipe = Pipe(); self.teacher = self.read()
        self.upstream = self.paths.third_party / 'GSCodec_Studio'

    # ------------------------------------------------------------ attributes
    def read(self) -> dict:
        g = self.g; a = {k: getattr(g, '_' + k).detach().cpu().numpy().astype(np.float32).reshape(self.n, -1) for k in self.groups if k != 'incidents'}
        if 'incidents' in self.groups:   # one merged group: direct (3) and higher-order (45) indirect-light coefficients
            a['incidents'] = torch.cat([g._incidents_dc, g._incidents_rest], 1).detach().cpu().numpy().astype(np.float32).reshape(self.n, -1)
        return a

    def write(self, arrs: dict) -> None:
        g = self.g
        for k in self.groups:
            if k == 'incidents':
                x = torch.from_numpy(arrs[k].reshape(self.n, 16, 3)).cuda()
                g._incidents_dc = torch.nn.Parameter(x[:, :1].contiguous(), requires_grad=False)
                g._incidents_rest = torch.nn.Parameter(x[:, 1:].contiguous(), requires_grad=False)
            else:
                ref = getattr(g, '_' + k)
                setattr(g, '_' + k, torch.nn.Parameter(torch.from_numpy(arrs[k].reshape(tuple(ref.shape))).cuda(), requires_grad=False))

    def quantized(self, schedule: dict) -> dict:
        """Teacher attributes after GSCodec scalar quantization at the given bit depths."""
        return {g: gscodec.quantize_dequantize(self.upstream, g, self.teacher[g], schedule[g]) for g in self.groups}

    # ------------------------------------------------------------ visibility
    def trace(self):
        self.g.update_visibility(P['sample_num'])
        return (self.g._visibility_tracing.clone(), self.g._incident_dirs.clone(), self.g._incident_areas.clone())

    def set_visibility(self, v):
        self.g._visibility_tracing, self.g._incident_dirs, self.g._incident_areas = v

    # ------------------------------------------------------------ rendering
    def cameras(self, split, views):
        c = json.loads((self.src / f'transforms_{split}.json').read_text()); fovx = c['camera_angle_x']; out = []
        for idx in views:
            c2w = np.array(c['frames'][idx]['transform_matrix']); c2w[:3, 1:3] *= -1; w2c = np.linalg.inv(c2w); H = W = 800
            out.append(self._Camera(colmap_id=0, R=np.transpose(w2c[:3, :3]), T=w2c[:3, 3], FoVx=fovx, FoVy=self._focal2fov(self._fov2focal(fovx, W), H),
                                    fx=None, fy=None, cx=None, cy=None, image=torch.zeros(3, H, W), image_name=None, uid=0))
        return out

    def light(self, key, path):
        if key not in self.env:
            self.env[key] = self._EnvLight(path=path, scale=1)
        return self.env[key]

    def render(self, spec: dict) -> dict:
        """{'original': renders under the learned light, <light>: renders under each environment map}, float32 (V, 3, H, W)."""
        cams = self.cameras(spec['split'], spec['views']); out = {}
        self.g.base_color_scale = torch.ones(3, device='cuda')
        with torch.no_grad():
            for lk, env in [('original', self.learned)] + [(k, self.light(k, p)) for k, p in spec['lights'].items()]:
                out[lk] = np.stack([self.render_fn(viewpoint_camera=c, pc=self.g, pipe=self.pipe, bg_color=self.bg, is_training=False,
                                                   dict_params={'env_light': env, 'sample_num': P['sample_num']})['pbr'].float().cpu().numpy()
                                    for c in cams]).astype(np.float32)
        torch.cuda.empty_cache()
        return out
