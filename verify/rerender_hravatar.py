"""GPU check of the HRAvatar back-end against stored results of the paper's runs.

    python verify/rerender_hravatar.py <stored results root> <identity> [design ...]

1. Recomputes the quantization-error table (e, normalized MSE, L1) and compares it with the stored table.
2. Re-encodes, pads, decodes and re-renders the given 176-bit designs (default U and R_sh) on the evaluation
   controls and compares every metric with the stored evaluation.
"""
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'experiments'))
from crc.assets.hravatar.backend import HRAvatar  # noqa: E402
from crc.protocol import HRAVATAR as P  # noqa: E402
import hravatar as X  # noqa: E402

root, s = Path(sys.argv[1]), sys.argv[2]
names = sys.argv[3:] or ['U', 'R_sh']
hr = HRAvatar()
stored_design = json.loads((root / 'allocation_headroom_h2_20261118/hravatar/eval' / s / 'design.json').read_text())
stored_l1 = json.loads((root / 'rate_tiers_h3_20261118/hravatar' / s / 'design.json').read_text())['l1_table']
work = hr.paths.outputs / 'verify_hravatar' / s
shutil.rmtree(work, ignore_errors=True); work.mkdir(parents=True)

t = hr.read_model(hr.teacher(s))
tab = hr.error_table(s, work / 'table', t)
worst = 0.0
for b, row in tab.items():
    for g in P['groups']:
        for new, old in [(row['e'][g], stored_design['table'][str(b)]['e'][g]), (row['param'][g], stored_design['table'][str(b)]['param'][g]),
                         (row['l1'][g], stored_l1[str(b)][g])]:
            worst = max(worst, abs(new - old) / max(abs(old), 1e-30))
print('error table: worst relative difference', worst)

allocs = {n: stored_design['designs'][n] for n in names}
res = X.render_set(hr, s, allocs, work / 'eval', P['evaluation_controls'], P['dynamic_bits'])
old = json.loads((root / 'allocation_headroom_h2_20261118/hravatar/eval' / s / 'judge/results.json').read_text())
alias = old.get('_alias', {})
worst_m = 0.0
for n in names:
    o = old[alias.get(n, n)]['metrics']; m = res[n]['metrics']
    for k in ['mv_captured', 'mv_expression_delta', 'mv_relight_image', 'mv_relight_delta']:
        d = abs(m[k]['mae'] - o[k]['mae']) / o[k]['mae']; worst_m = max(worst_m, d)
        print(f'{n:6s} {k:22s} new {m[k]["mae"]:.9e} stored {o[k]["mae"]:.9e} rel {d:.2e}')
print('rendered metrics: worst relative difference', worst_m)
