"""Compare analysis/paper_statistics.py output with the values reported in the paper (verify/reference/*.json).

    python verify/reproduce_statistics.py <paper_statistics.json>
"""
import json
import sys
from pathlib import Path

ref = Path(__file__).resolve().parent / 'reference'
new = json.loads(Path(sys.argv[1]).read_text())
t1 = json.loads((ref / 'table_s13_vs_uniform.json').read_text())
f4 = json.loads((ref / 'fig4_signal.json').read_text())
f5 = json.loads((ref / 'fig5c_heuristic.json').read_text())
pairs = []
for k, v in t1.items():                       # 'HRAvatar|R_sh_vs_U'
    a, d = k.split('|'); d = d[:-5]
    pairs.append((k, v['mean'], new['vs_uniform'][f'{a}|{d}']['mean'])); pairs += [(k + ' ci', x, y) for x, y in zip(v['ci'], new['vs_uniform'][f'{a}|{d}']['ci'])]
for k, v in f4.items():
    a, d = k.split('|')
    if d.startswith('R_vs_S_'):
        n = new['r_vs_s'][f'{a}|{d[-2:]}']; pairs.append((k, v['mean_reduction'], n['mean_reduction']))
        pairs += [(k + ' ci', x, y) for x, y in zip(v['ci_identity_level'], n['ci_identity_level'])]
    else:
        n = new['shared_cost'][f'{a}|{d[0]}']; pairs.append((k, v['mean_change'], n['mean_change']))
        pairs += [(k + ' ci', x, y) for x, y in zip(v['ci_identity_level'], n['ci_identity_level'])]
for k, v in f5.items():
    n = new['heuristic'][k.replace('_vs_H', '')]; pairs.append((k, v['mean_reduction'], n['mean_reduction'])); pairs += [(k + ' ci', x, y) for x, y in zip(v['ci'], n['ci'])]
bad = [(k, a, b) for k, a, b in pairs if abs(a - b) > 1e-9]
print(f'{len(pairs)} reported values compared, {len(bad)} differ')
for b in bad[:20]:
    print('DIFF', b)
sys.exit(1 if bad else 0)
