"""GPU check of the FC-GS comparison against stored results.

    CRC_FCGS_PYTHON=<FC-GS env python> python verify/rerender_fcgs.py <stored results root> <legacy artifacts root> <identity> [--encode]

Uses the stored FC-GS geometry bitstream of the identity, rebuilds the low / middle / high packets, decodes, renders on
the evaluation controls (five yaws) and compares every per-yaw metric with the stored evaluation. With --encode it
also re-runs the FC-GS encoder and compares the bitstream bytes and Gaussian order with the stored ones.
"""
import filecmp
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'experiments'))
from crc.assets.hravatar import fcgs_packet  # noqa: E402
from crc.assets.hravatar.backend import HRAvatar  # noqa: E402
import fcgs as X  # noqa: E402

root, legacy, s = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
hr = HRAvatar(); fcgs_packet.configure(hr.paths.third_party)
stored_bits = legacy / 'rebuild_external_eval_20261110_comparable/packets' / s / 'fcgs_transfer/bits/0.0001/0'
stored = {'middle': root / 'hr_fcgs_multiview_mid_20261112' / s / 'metrics.json',
          'low': root / 'hr_fcgs_endpoints_20261112/low/evaluation' / s / 'metrics.json',
          'high': root / 'hr_fcgs_endpoints_20261112/high/evaluation' / s / 'metrics.json'}
work = hr.paths.outputs / 'verify_fcgs' / s
if '--encode' in sys.argv:
    root_e = work / 'encode'
    fcgs_packet.prepare_input(hr.teacher(s) / 'saved_model/epoch_15/point_cloud.ply', root_e / 'input.ply')
    new_bits = fcgs_packet.encode_geometry(root_e / 'input.ply', root_e / 'bits', '0.0001')
    same = all(filecmp.cmp(p, new_bits / p.name, shallow=False) for p in stored_bits.iterdir() if p.is_file())
    print('FC-GS encoder: bitstreams and order identical to stored:', same, flush=True)
worst = 0.0
for level, path in stored.items():
    res = X.evaluate(hr, s, level, '0.0001', out=work / level, bits_dir=stored_bits)
    old = json.loads(path.read_text())
    for y, row in old.items():
        for k, v in row.items():
            n = res['metrics']['per_yaw'][y][k]['mae']; r = abs(n - v) / v; worst = max(worst, r)
    print(level, 'relighting response (mean over yaws) new', res['metrics']['mv_relight_delta']['mae'],
          'stored', float(np.mean([row['relight_delta'] for row in old.values()])), flush=True)
print('rendered metrics, all levels and yaws: worst relative difference', worst, flush=True)
