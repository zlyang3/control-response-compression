"""GPU check of the GaussianAvatars back-end against stored results.

    python verify/rerender_gaussianavatars.py <stored results root> <identity> [rate] [design ...]

Re-encodes and re-renders the stored designs (default b10: U, R_sh) on the evaluation controls and compares the
per-yaw image and expression-response errors with the stored evaluation; also checks the 10-bit error-table row.
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'experiments'))
from crc.assets.gaussianavatars.backend import GaussianAvatars, read_ply  # noqa: E402
import gaussianavatars as X  # noqa: E402

root, s = Path(sys.argv[1]), sys.argv[2]
rate = sys.argv[3] if len(sys.argv) > 3 else 'b10'
names = sys.argv[4:] or ['U', 'R_sh']
H2 = root / 'allocation_headroom_h2_20261118/ga/eval' / s
stored_design = json.loads((H2 / 'design.json').read_text())
ga = GaussianAvatars(); work = ga.paths.outputs / 'verify_gaussianavatars' / s
shutil.rmtree(work, ignore_errors=True); work.mkdir(parents=True)

raw = ga.raw_arrays(s); decp, _ = ga.encode(s, {k: 10 for k in X.G}, work / 'b10'); dec = read_ply(decp); worst = 0.0
for k in X.G:
    e = X.DOMAIN.err(k, np.asarray(dec[k], np.float32).reshape(raw[k].shape), raw[k]); o = stored_design['table']['10']['e'][k]
    worst = max(worst, abs(e - o) / o)
print('error table (10 bits): worst relative difference', worst, flush=True)

allocs = {n: stored_design['designs'][f'{rate}_{n}'] for n in names}
res = X.evaluate(ga, s, rate, None, allocs=allocs, rdir=work / 'eval')
old = json.loads((H2 / 'judge/results.json').read_text())
wm = 0.0
for n in names:
    k = f'{rate}_{n}'; o = old[k]; o = old[o['same_as']] if 'same_as' in o else o
    for key in ['mv_image', 'mv_expression_delta', 'view_delta']:
        r = abs(res[n][key] - o[key]) / o[key]; wm = max(wm, r)
        print(f'{n:6s} {key:20s} new {res[n][key]:.9e} stored {o[key]:.9e} rel {r:.2e}', flush=True)
print('rendered metrics: worst relative difference', wm, flush=True)
