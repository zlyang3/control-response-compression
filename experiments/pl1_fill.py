"""Raw-L1 parameter-fidelity design (P_L1) at the rates of the first evaluation stage.

    python experiments/pl1_fill.py <stored results root> hravatar        <identities...>   176 bits
    python experiments/pl1_fill.py <stored results root> gaussianavatars <identities...>   590 and 708 bits

P_L1 entered the protocol with the rate-tier stage (HRAvatar 144 / 152 / 208, GaussianAvatars 472 / 496 bits), after the
first stage (HRAvatar 176, GaussianAvatars 590 / 708 bits) had been evaluated. This script completes it at those rates:
the schedule is solved from the identity's stored L1 table with the same exact solver, and evaluated on the same
controls together with uniform bits; the uniform result is compared with the stored one as a check of the back-end.

Outputs: <outputs>/pl1_fill/<asset>/<rate>/<identity>/results.json (and summary.json with schedules and checks).
"""
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from crc import allocation as A  # noqa: E402

root, asset, ids = Path(sys.argv[1]), sys.argv[2], sys.argv[3:]
H2, H3 = root / 'allocation_headroom_h2_20261118', root / 'rate_tiers_h3_20261118'


def l1_schedule(l1_table, groups, channels, budget):
    return A.allocate({g: {b: l1_table[str(b)][g] for b in A.BITS} for g in groups}, channels, budget, groups)


if asset == 'hravatar':
    import hravatar as X
    from crc.assets.hravatar.backend import HRAvatar
    from crc.protocol import HRAVATAR as P
    hr = HRAvatar()
    for s in ids:
        l1 = json.loads((H3 / 'hravatar' / s / 'design.json').read_text())['l1_table']
        allocs = {'U': A.uniform(P['groups'], 11), 'P_L1': l1_schedule(l1, P['groups'], P['channels'], 176)}
        rdir = hr.paths.outputs / 'pl1_fill' / 'hravatar' / 't176' / s
        shutil.rmtree(rdir, ignore_errors=True); rdir.parent.mkdir(parents=True, exist_ok=True)
        res = X.render_set(hr, s, allocs, rdir, P['evaluation_controls'], P['dynamic_bits'])
        old = json.loads((H2 / 'hravatar' / 'eval' / s / 'judge' / 'results.json').read_text())
        ou = old[old.get('_alias', {}).get('U', 'U')]['metrics']['mv_relight_delta']['mae']
        nu = res['U']['metrics']['mv_relight_delta']['mae']
        summ = dict(schedule=allocs['P_L1'], U_new=nu, U_stored=ou, U_rel_diff=abs(nu - ou) / ou,
                    P_L1=res['P_L1']['metrics']['mv_relight_delta']['mae'], P_L1_over_U=res['P_L1']['metrics']['mv_relight_delta']['mae'] / nu)
        (rdir / 'summary.json').write_text(json.dumps(summ, indent=1)); print('summary', s, summ, flush=True)
elif asset == 'gaussianavatars':
    import gaussianavatars as X
    from crc.assets.gaussianavatars.backend import GaussianAvatars
    from crc.protocol import GAUSSIANAVATARS as P
    ga = GaussianAvatars()
    for s in ids:
        l1 = json.loads((H3 / 'ga' / s / 'design.json').read_text())['l1_table']
        old = json.loads((H2 / 'ga' / 'eval' / s / 'judge' / 'results.json').read_text())
        for rate, ub, budget in [('b10', 10, 590), ('b12', 12, 708)]:
            allocs = {'U': A.uniform(P['groups'], ub), 'P_L1': l1_schedule(l1, P['groups'], P['channels'], budget)}
            rdir = ga.paths.outputs / 'pl1_fill' / 'gaussianavatars' / rate / s
            shutil.rmtree(rdir, ignore_errors=True); rdir.parent.mkdir(parents=True, exist_ok=True)
            res = X.evaluate(ga, s, rate, None, allocs=allocs, rdir=rdir)
            o = old[f'{rate}_U']; o = old[o['same_as']] if 'same_as' in o else o
            nu = res['U']['mv_expression_delta']
            summ = dict(schedule=allocs['P_L1'], U_new=nu, U_stored=o['mv_expression_delta'],
                        U_rel_diff=abs(nu - o['mv_expression_delta']) / o['mv_expression_delta'],
                        P_L1=res['P_L1']['mv_expression_delta'], P_L1_over_U=res['P_L1']['mv_expression_delta'] / nu,
                        bytes_U=res['U']['bytes'], bytes_P_L1=res['P_L1']['bytes'])
            (rdir / 'summary.json').write_text(json.dumps(summ, indent=1)); print('summary', s, rate, summ, flush=True)
else:
    raise SystemExit('asset must be hravatar or gaussianavatars')
