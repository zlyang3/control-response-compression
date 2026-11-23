"""HRAvatar under expression at fixed light: expression-response design (Rx) against captured-view image design (S) at the
two uniform-budget rates of the rate-tier stage (144 and 208 bits); 176 bits was evaluated in the headroom stage.

    python experiments/hr_expression_rates.py <stored results root> <identities...>        (avatar environment)

On HRAvatar, S already averages image error over both calibration expression frames under the captured light, so it is
the image design that sees the same expressions as Rx. Rx schedules are solved with the same exact solver from the stored
expression-response sensitivities (own and shared) and the identity's stored quantization-error table; no calibration is
rendered. S and R schedules solved the same way are asserted to equal the stored rate-tier schedules, and S_sh is
rendered again and compared with its stored result as a check of the back-end.

Outputs: <outputs>/hr_expression_rates/<rate>/<identity>/results.json and summary.json (archived as hr_expression_rates_20261123/).
"""
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import hravatar as X  # noqa: E402
from crc import allocation as A  # noqa: E402
from crc.assets.hravatar.backend import HRAvatar  # noqa: E402
from crc.protocol import HRAVATAR as P  # noqa: E402

root, ids = Path(sys.argv[1]).resolve(), sys.argv[2:]
H2, H3 = root / 'allocation_headroom_h2_20261118' / 'hravatar' / 'eval', root / 'rate_tiers_h3_20261118' / 'hravatar'
hr = HRAvatar()

for s in ids:
    d = json.loads((H2 / s / 'design.json').read_text())
    table = {int(b): v for b, v in d['table'].items()}
    stored_designs = json.loads((H3 / s / 'design.json').read_text())['designs']
    for rate in ['t144', 't208']:
        rdir = hr.paths.outputs / 'hr_expression_rates' / rate / s
        if (rdir / 'summary.json').exists():
            print('done already', s, rate, flush=True); continue
        shutil.rmtree(rdir, ignore_errors=True); rdir.parent.mkdir(parents=True, exist_ok=True)
        budget = P['rates'][rate][0]
        des = A.designs_at_budget(table, P['channels'], budget, d['sens_id'], d['sens_shared'], signals=('S', 'R', 'Rx'),
                                  groups=P['groups'])
        for n in ['S_id', 'S_sh', 'R_id', 'R_sh']:
            assert des[n] == stored_designs[rate][n], (s, rate, n, des[n], stored_designs[rate][n])
        allocs = {'S_sh': des['S_sh'], 'Rx_sh': des['Rx_sh'], 'Rx_id': des['Rx_id']}
        res = X.render_set(hr, s, allocs, rdir, P['evaluation_controls'], P['dynamic_bits'])
        oj = json.loads((H3 / s / rate / 'results.json').read_text())
        old = {n: oj['res'][oj['alias'][n]] for n in oj['alias']}  # identical schedules were rendered once
        m = lambda r, k: r['metrics']['mv_' + k]['mae']
        summ = {n: dict(schedule=allocs[n], expr=m(res[n], 'expression_delta'), relight=m(res[n], 'relight_delta'),
                        captured=m(res[n], 'captured')) for n in allocs}
        for n in ['S_id', 'S_sh', 'R_sh', 'U']:
            summ[n + '_stored'] = dict(schedule=old[n]['policy'], expr=m(old[n], 'expression_delta'),
                                       relight=m(old[n], 'relight_delta'), captured=m(old[n], 'captured'))
        summ['_check'] = dict(S_sh_rel_diff=abs(summ['S_sh']['expr'] - summ['S_sh_stored']['expr']) / summ['S_sh_stored']['expr'])
        (rdir / 'summary.json').write_text(json.dumps(summ, indent=1)); print('summary', s, rate, json.dumps(summ['_check']), flush=True)
