"""HRAvatar back-end: teacher access, attribute perturbation, GSCodec packets, decoding and rendering.

Layout expected under the configured folders (crc.config):
  teachers/hravatar/<identity>/            HRAvatar output folder (cfg_args, saved_model/epoch_15/...)
  data/INSTA/<identity>/                   prepared INSTA sequence used by HRAvatar's TrackedData
  data/hravatar_envmaps/<light>/           prefiltered environment maps (preprocessing/hravatar_envmaps.py)
  outputs/hravatar/exports/<identity>/     codec inputs written by export_teacher()
A teachers.json file in configs/ may map identities to other teacher folders.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from plyfile import PlyData, PlyElement

from crc import config
from crc.codecs import gscodec
from crc.domains import HRAvatarDomain
from crc.protocol import HRAVATAR as P
from . import complete_packet, dynamic_packet
from .export import export_model

PLY_GROUPS = {'xyz': ['x', 'y', 'z'], 'rotation': [f'rot_{i}' for i in range(4)], 'scaling': [f'scale_{i}' for i in range(3)], 'opacity': ['opacity']}
PTH_GROUPS = ['albedo', 'roughness', 'reflectance']
EPOCH = 15
DOMAIN = HRAvatarDomain()
REPO = Path(__file__).resolve().parents[3]


class HRAvatar:
    def __init__(self, paths: config.Paths | None = None, teachers: dict | None = None):
        self.paths = paths or config.load()
        reg = REPO / 'configs' / 'teachers.json'
        self.registry = teachers if teachers is not None else (json.loads(reg.read_text()).get('hravatar', {}) if reg.exists() else {})
        self.upstream = self.paths.third_party / 'GSCodec_Studio'

    # ------------------------------------------------------------ locations
    def teacher(self, s: str) -> Path:
        return Path(self.registry.get(s, self.paths.teachers / 'hravatar' / s))

    def source(self, s: str) -> Path:
        return self.paths.data / 'INSTA' / s

    def export(self, s: str) -> Path:
        d = self.paths.outputs / 'hravatar' / 'exports' / s
        if not (d / 'metadata.json').exists():
            export_model(self.teacher(s), d, EPOCH)
        return d

    # ------------------------------------------------------------ attributes
    @staticmethod
    def read_model(mdir: Path) -> dict:
        e = Path(mdir) / f'saved_model/epoch_{EPOCH}'
        v = PlyData.read(str(e / 'point_cloud.ply'))['vertex']
        a = torch.load(e / 'attributes_params.pth', map_location='cpu')
        arr = {g: np.stack([np.asarray(v[f], np.float32) for f in fs], 1) for g, fs in PLY_GROUPS.items()}
        arr.update({g: a[g].detach().cpu().numpy().astype(np.float32).reshape(len(v), -1) for g in PTH_GROUPS})
        return arr

    @staticmethod
    def write_perturbed(src: Path, dst: Path, group: str, values: np.ndarray) -> None:
        """Copy of a model folder with one attribute group replaced (other files linked)."""
        src, dst = Path(src), Path(dst); (dst / f'saved_model/epoch_{EPOCH}').mkdir(parents=True)
        (dst / 'cfg_args').write_text(complete_packet.patched_cfg_args((src / 'cfg_args').read_text(), dst))
        e = src / f'saved_model/epoch_{EPOCH}'
        for f in os.listdir(e):
            if f not in ('point_cloud.ply', 'attributes_params.pth'):
                os.symlink(e / f, dst / f'saved_model/epoch_{EPOCH}' / f)
        ply = PlyData.read(str(e / 'point_cloud.ply')); v = ply['vertex'].data.copy()
        a = torch.load(e / 'attributes_params.pth', map_location='cpu')
        if group in PLY_GROUPS:
            for j, f in enumerate(PLY_GROUPS[group]):
                v[f] = values[:, j]
        else:
            a[group] = torch.from_numpy(values.reshape(tuple(a[group].shape))).to(a[group].dtype)
        PlyData([PlyElement.describe(v, 'vertex')], text=ply.text).write(str(dst / f'saved_model/epoch_{EPOCH}/point_cloud.ply'))
        torch.save(a, dst / f'saved_model/epoch_{EPOCH}/attributes_params.pth')

    # ------------------------------------------------------------ rendering
    def render(self, s: str, model_dir: Path, dest: Path, spec: dict, opacity_raw: np.ndarray) -> Path:
        """Render a model folder under a control spec in a separate process (HRAvatar changes the working directory)."""
        dest = Path(dest); dest.parent.mkdir(parents=True, exist_ok=True)
        spec_path = dest.parent / (dest.name + '_controls.json'); spec_path.write_text(json.dumps(spec))
        ov = dest.parent / (dest.name + '_opacity.npy'); np.save(ov, opacity_raw)
        env = dict(os.environ, PYTHONPATH=str(REPO) + os.pathsep + os.environ.get('PYTHONPATH', ''))
        subprocess.run([sys.executable, '-m', 'crc.assets.hravatar.render_controls', '--hravatar', str(self.paths.third_party / 'HRAvatar'),
                        '--envmaps', str(self.paths.data / 'hravatar_envmaps'), '--model-path', str(model_dir), '--output', str(dest),
                        '--control-spec', str(spec_path), '--opacity-override', str(ov), '--source-path', str(self.source(s))],
                       check=True, env=env, cwd=REPO)
        ov.unlink(); spec_path.unlink()
        return dest

    # ------------------------------------------------------------ codec
    def static_decode(self, s: str, policy: dict, scratch: Path) -> dict:
        ex = self.export(s)
        gscodec.write_static_packet(ex / 'gaussians_geometry.npz', ex / 'material_attrs_raw.npz', scratch, policy, self.upstream)
        geo, mat, _ = gscodec.read_static_packet(scratch); shutil.rmtree(scratch)
        return {**geo, **mat}

    def error_table(self, s: str, scratch: Path, teacher: dict) -> dict:
        """e_g(b) (L2 error in the rendering domain) and normalized MSE for b = 6..16, each group quantized alone."""
        tab = {}
        for b in range(6, 17):
            d = self.static_decode(s, {g: b for g in P['groups']}, scratch / f'b{b}')
            dd = {g: np.asarray(d[g], np.float32).reshape(teacher[g].shape) for g in P['groups']}
            tab[b] = dict(e={g: DOMAIN.err(g, dd[g], teacher[g]) for g in P['groups']},
                          param={g: DOMAIN.pnorm(g, dd[g], teacher[g]) for g in P['groups']},
                          l1={g: float(np.abs(dd[g].astype(np.float64) - teacher[g].astype(np.float64)).sum()) for g in P['groups']})
        return tab

    def dynamic(self, s: str, dest: Path, bits: int) -> Path:
        dynamic_packet.write_packet(self.export(s) / 'dynamic_attrs_raw.npz', dest, mode='int', bits=bits)
        return dest

    def encode(self, s: str, policy: dict, base: Path, dynamic_dir: Path) -> int:
        """Complete packet (static GSCodec attributes + dynamic packet + decoder config); returns its size in bytes."""
        ex = self.export(s)
        gscodec.write_static_packet(ex / 'gaussians_geometry.npz', ex / 'material_attrs_raw.npz', base / 'static', policy, self.upstream)
        complete_packet.build_packet(ex, dynamic_dir, self.teacher(s), base / 'complete', static_packet_dir=base / 'static', include_rate_padding=True)
        return complete_packet.packet_summary(base / 'complete')['packet_bytes']

    @staticmethod
    def pad(base: Path, target: int) -> None:
        complete_packet.pad_packet_to_size(base / 'complete', target)

    @staticmethod
    def size(base: Path) -> int:
        return complete_packet.packet_summary(base / 'complete')['packet_bytes']

    def decode(self, base: Path):
        """Decode a complete packet into a model folder HRAvatar can load; returns (folder, decoded attributes)."""
        runtime = base / 'runtime'
        rep = complete_packet.reconstruct_packet(base / 'complete', runtime, EPOCH)
        assert not rep['source_checkpoint_read']
        return runtime, self.read_model(runtime)
