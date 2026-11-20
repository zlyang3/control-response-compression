"""GPU check of the R3DG back-end against stored results (run in the R3DG environment).

    python verify/rerender_r3dg.py <stored results root> <scene> [tier] [design ...]

Uses the stored teacher visibility and stored designs, so renders are deterministic: compares the error table and the
evaluation metrics of the given designs (default b10: U, R_sh) with the stored values.
"""
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'experiments'))
from crc import config  # noqa: E402

root, s = Path(sys.argv[1]), sys.argv[2]
tier = sys.argv[3] if len(sys.argv) > 3 else 'b10'
names = sys.argv[4:] or ['U', 'R_sh']
H4B, H4 = root / 'r3dg_allocation_h4b_20261119', root / 'r3dg_allocation_h4_20261118'
out_root = config.load().out('verify_r3dg_stored')
cal = out_root / 'calibration' / s; cal.mkdir(parents=True, exist_ok=True)
shutil.copy2(H4 / 'sens' / s / 'teacher_visibility.pt', cal / 'teacher_visibility.pt')   # visibility used by the paper's evaluation
d = out_root / 'designs'; d.mkdir(parents=True, exist_ok=True)
(d / f'{s}.json').write_text(json.dumps({'designs': json.loads((H4B / 'eval' / s / 'design.json').read_text())['designs']}))
shutil.rmtree(out_root / 'evaluation' / s, ignore_errors=True)

import numpy as np  # noqa: E402
import r3dg as X  # noqa: E402
from crc.assets.r3dg.backend import R3DGScene  # noqa: E402
from crc.codecs import gscodec  # noqa: E402

stored_tab = json.loads((H4B / 'sens' / s / 'table.json').read_text())
res = X.evaluate(out_root, s, 'stored', False, tiers=[tier], names=names)
sc = R3DGScene(s, 'stored'); worst = 0.0
for b in (6, 10, 16):
    for g in sc.groups:
        dq = gscodec.quantize_dequantize(sc.upstream, g, sc.teacher[g], b)
        new, old = X.DOMAIN.err(g, dq, sc.teacher[g]), stored_tab[str(b)]['e'][g]
        worst = max(worst, abs(new - old) / max(abs(old), 1e-30))
print('error table (b = 6, 10, 16): worst relative difference', worst, flush=True)
old = json.loads((H4B / 'eval' / s / 'results.json').read_text())[tier]
wm = 0.0
for n in names:
    for k, v in res[tier][n]['metrics'].items():
        o = old[n]['metrics'][k]; r = abs(v - o) / abs(o); wm = max(wm, r)
        print(f'{n:6s} {k:16s} new {v:.9e} stored {o:.9e} rel {r:.2e}', flush=True)
print('rendered metrics: worst relative difference', wm, flush=True)
