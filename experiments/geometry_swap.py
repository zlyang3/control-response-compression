"""Single-group swap test on GaussianAvatars (shared designs): does the response design's advantage over the image design
come from the image design leaving geometry groups, rotation above all, at low bit depths?

    python experiments/geometry_swap.py <stored results root> [--rate b8|b10|b12] <identities...>   (avatar environment)

b10 (590 bits, the default) and b12 (708) use the headroom-stage designs, b8 (472) the rate-tier designs.
Starting from the stored shared image (S) and response (R) schedules of each identity, evaluates on the held-out
expression controls:
  S, R          the stored schedules, re-rendered (S is also compared with its stored result as a back-end check)
  S+rot         S with rotation at R's depth            (+4 bits per Gaussian per extra bit of rotation)
  S+xyz         S with position at R's depth
  S+geo         S with position, rotation, scale and opacity at R's depths (colour groups as in S)
  S+dc          S with the same number of extra bits as S+rot spent on DC colour instead (budget control for S+rot)
  R-rot         R with rotation back at S's depth
Schedules that coincide are rendered once.

Outputs: <outputs>/geometry_swap/<rate>/<identity>/results.json and summary.json (archived as geometry_swap_20261123/).
"""
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import gaussianavatars as X  # noqa: E402
from crc.assets.gaussianavatars.backend import GaussianAvatars  # noqa: E402
from crc.protocol import GAUSSIANAVATARS as P  # noqa: E402

args = sys.argv[1:]
rate = 'b10'
if '--rate' in args:
    i = args.index('--rate'); rate = args[i + 1]; del args[i:i + 2]
assert rate in ('b8', 'b10', 'b12'), rate
root, ids = Path(args[0]).resolve(), args[1:]
H2 = root / 'allocation_headroom_h2_20261118' / 'ga' / 'eval'
H3 = root / 'rate_tiers_h3_20261118' / 'ga'
CH = P['channels']
bits = lambda sch: sum(CH[g] * b for g, b in sch.items())
ga = GaussianAvatars()


def stored(s):
    """Stored shared S and R schedules and the stored S result at this rate."""
    if rate == 'b8':
        d = json.loads((H3 / s / 'design.json').read_text())['designs']['b8']
        old = json.loads((H3 / s / 'b8' / 'results.json').read_text())
        return dict(d['S_sh']), dict(d['R_sh']), old['res'][old['alias']['S_sh']]
    d = json.loads((H2 / s / 'design.json').read_text())['designs']
    old = json.loads((H2 / s / 'judge' / 'results.json').read_text())
    S = d[f'{rate}_S_sh']
    if f'{rate}_S_sh' in old:
        o = old[f'{rate}_S_sh']; o = old[o['same_as']] if 'same_as' in o else o
    else:  # identical schedules were rendered once under another design's name
        o = next(v for k, v in old.items() if k.startswith(rate + '_') and v.get('schedule') == S)
    return dict(S), dict(d[f'{rate}_R_sh']), o


for s in ids:
    S, R, o = stored(s)
    sw = lambda base, src, gs: {**base, **{g: src[g] for g in gs}}
    extra = bits(sw(S, R, ['rotation'])) - bits(S)
    dc = dict(S); dc['features_dc'] = min(16, S['features_dc'] + round(extra / CH['features_dc']))
    allocs = {'S': S, 'R': R, 'S+rot': sw(S, R, ['rotation']), 'S+xyz': sw(S, R, ['xyz']),
              'S+geo': sw(S, R, ['xyz', 'rotation', 'scaling', 'opacity']), 'S+dc': dc, 'R-rot': sw(R, S, ['rotation'])}
    rdir = ga.paths.outputs / 'geometry_swap' / rate / s
    if (rdir / 'summary.json').exists():
        print('done already', s, flush=True); continue
    shutil.rmtree(rdir, ignore_errors=True); rdir.parent.mkdir(parents=True, exist_ok=True)
    res = X.evaluate(ga, s, rate, None, allocs=allocs, rdir=rdir)
    summ = {n: dict(schedule=allocs[n], bits=bits(allocs[n]), expr=res[n]['mv_expression_delta'], image=res[n]['mv_image'],
                    bytes=res[n]['bytes']) for n in allocs}
    summ['_check'] = dict(S_stored=o['mv_expression_delta'], S_new=res['S']['mv_expression_delta'],
                          rel_diff=abs(res['S']['mv_expression_delta'] - o['mv_expression_delta']) / o['mv_expression_delta'])
    (rdir / 'summary.json').write_text(json.dumps(summ, indent=1)); print('summary', s, json.dumps(summ), flush=True)
