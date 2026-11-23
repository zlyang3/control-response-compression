"""Renders for the Extended Data FC-GS figure: HRAvatar identity at the low (144 bits, dynamic 8) and middle (176, dynamic 10)
levels: GSCodec uniform bits, GSCodec + shared response allocation, and FC-GS (stored bitstream, uniform sidecars), all
evaluation frames and lights at yaw 0. Needs the trained assets and the stored FC-GS bitstreams; set CRC_FCGS_PYTHON.
    python figures/selection/render_fcgs_example.py <identity> <stored results root> <FC-GS bitstream root> <out dir>"""
import json, shutil, sys
from pathlib import Path
import numpy as np
REPO = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(REPO), str(REPO / 'experiments')]
from crc.assets.hravatar.backend import HRAvatar
from crc.assets.hravatar import fcgs_packet
from crc.protocol import HRAVATAR as P
import fcgs as F

s, root, legacy, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]); out.mkdir(parents=True, exist_ok=False)
hr = HRAvatar(); fcgs_packet.configure(hr.paths.third_party)
spec = dict(P['evaluation_controls'], yaw_degrees=[0]); FR, LI = spec['frames'], spec['lights']
bits = legacy / 'rebuild_external_eval_20261110_comparable/packets' / s / 'fcgs_transfer/bits/0.0001/0'
des176 = json.loads((root / 'allocation_headroom_h2_20261118/hravatar/eval' / s / 'design.json').read_text())['designs']
des144 = json.loads((root / 'rate_tiers_h3_20261118/hravatar' / s / 'design.json').read_text())['designs']['t144']
t = hr.read_model(hr.teacher(s)); arr = {}; sizes = {}


def grab(name, d):
    for i in range(len(FR)):
        arr[f'{name}_cap_{i}'] = np.load(d / 'yaw_0/expression_fixed_light' / f'{i:03d}.npy').transpose(1, 2, 0)
        for L in LI:
            arr[f'{name}_{L}_{i}'] = np.load(d / 'yaw_0' / f'light_{L}' / f'{i:03d}.npy').transpose(1, 2, 0)
    shutil.rmtree(d)


grab('teacher', hr.render(s, hr.teacher(s), out / 'r_teacher', spec, t['opacity']))
for level, rate, dbits, des in [('low', 't144', 8, des144), ('middle', 't176', 10, des176)]:
    dyn = hr.dynamic(s, out / f'dyn_{level}', dbits)
    for n in ['U', 'R_sh']:
        base = out / f'{level}_{n}'; sizes[f'{level}_{n}'] = hr.encode(s, des[n], base, dyn)
        rt, d = hr.decode(base); grab(f'{level}_{n}', hr.render(s, rt, out / f'r_{level}_{n}', spec, d['opacity'])); shutil.rmtree(base)
    base = out / f'{level}_fcgs'; sizes[f'{level}_FCGS'] = F.build(hr, s, bits, dbits, '0.0001', base)
    rt, d = hr.decode(base); grab(f'{level}_FCGS', hr.render(s, rt, out / f'r_{level}_fcgs', spec, d['opacity'])); shutil.rmtree(base)
    shutil.rmtree(dyn)
np.savez_compressed(out / 'renders.npz', **{k: v.astype(np.float32) for k, v in arr.items()})
json.dump(dict(identity=s, frames=FR, lights=LI, bytes=sizes), open(out / 'meta.json', 'w'), indent=1)
print('QFCGS_DONE', sizes)
