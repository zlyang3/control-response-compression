"""Extended Data figure of the multi-control objective on HRAvatar (replaces the former multi-control table).

    python figures/ed_multi_control.py <results root> <out stem>

At 176 bits, ENCORE calibrated on the relighting response (R), on the expression response (X), or on both with each
normalized by its predicted distortion under uniform bits (M). Regret of a design for one control is its response error
relative to the better of R and X for that identity, minus 1. Each panel plots relighting regret against expression
regret: large markers are means over the seven evaluation identities, small markers the identities. (a) shared
sensitivities, (b) the identity's own sensitivities.
"""
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from crc.protocol import HRAVATAR  # noqa: E402

R, out = Path(sys.argv[1]), sys.argv[2]
H2, H6 = R / 'allocation_headroom_h2_20261118/hravatar/eval', R / 'multicontrol_h6_20261118/hravatar'
plt.rcParams.update({'font.family': 'Liberation Sans', 'font.size': 7, 'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
                     'xtick.major.size': 2.5, 'ytick.major.size': 2.5, 'axes.edgecolor': '#52514e', 'xtick.color': '#52514e', 'ytick.color': '#52514e',
                     'pdf.fonttype': 42})
INK, INK2, GRID = '#0b0b0b', '#52514e', '#e6e5e1'


def resolve(path):
    j = json.loads(Path(path).read_text())
    if 'res' in j:
        return {n: j['res'][j['alias'][n]] for n in j['alias']}
    al = j.get('_alias', {k: k for k in j if not k.startswith('_')})
    return {n: j[al[n]] for n in al}


E = {}
for s in HRAVATAR['evaluation']:
    E[s] = resolve(H2 / s / 'judge/results.json')
    E[s].update({n: e for n, e in resolve(H6 / s / 'judge/results.json').items() if n.startswith('M_')})
err = lambda e, k: e['metrics'][k]['mae']
KR, KX = 'mv_relight_delta', 'mv_expression_delta'
# design key suffix, label, colour, marker; the mixed design is the one the text recommends, so it carries the method colour
STY = [('R', 'ENCORE, relighting only', '#52514e', '^'), ('Rx', 'ENCORE, expression only', '#8a8984', 's'), ('M', 'ENCORE, both controls (mixed)', '#2a78d6', 'o')]

stats = {}
fig = plt.figure(figsize=(183 / 25.4, 70 / 25.4))
G = [fig.add_gridspec(1, 1, left=l, right=r, top=0.80, bottom=0.27) for l, r in [(0.07, 0.42), (0.57, 0.92)]]
for pi, (suf, title) in enumerate([('sh', 'Shared sensitivities'), ('id', 'Own sensitivities')]):
    ax = fig.add_subplot(G[pi][0, 0])
    r, x = f'R_{suf}', f'Rx_{suf}'
    for d, lab, col, mk in STY:
        k = f'{d}_{suf}'
        reg = {c: np.array([100 * (err(E[s][k], c) / min(err(E[s][r], c), err(E[s][x], c)) - 1) for s in E]) for c in (KR, KX)}
        stats[f'{suf}|{d}'] = dict(relight=reg[KR].tolist(), expression=reg[KX].tolist(), mean_relight=float(reg[KR].mean()), mean_expression=float(reg[KX].mean()))
        ax.scatter(reg[KR], reg[KX], s=9, color=col, alpha=0.35, marker=mk, linewidths=0, zorder=2)
        hi = d == 'M'
        ax.scatter([reg[KR].mean()], [reg[KX].mean()], s=60 if hi else 42, color=col, marker=mk, edgecolors='#fcfcfb', linewidths=1.0, zorder=4)
        # labels sit next to their markers; the mixed design's label goes below the axis, where the plot is empty
        # the mixed design's label is led into the empty upper area; the expression-only label sits below the axis
        lead = d == 'M'
        off = {'R': (7, 0), 'Rx': (6, -11), 'M': (60, 22)}[d]
        ax.annotate(f'{reg[KR].mean():+.1f}%, {reg[KX].mean():+.1f}%'.replace('-', '−'), (reg[KR].mean(), reg[KX].mean()), xytext=off,
                    textcoords='offset points', fontsize=6.2, color=INK, fontweight='bold' if hi else 'normal', zorder=6, va='center', ha='left',
                    bbox=dict(boxstyle='round,pad=0.12', fc='white', ec='none', alpha=0.9),
                    arrowprops=dict(arrowstyle='-', color=col, lw=0.6, shrinkA=0, shrinkB=4) if lead else None)
    ax.axhline(0, color=INK2, lw=0.7, zorder=1); ax.axvline(0, color=INK2, lw=0.7, zorder=1)
    ax.set_xlim(-3, 27); ax.set_ylim(-4.5, 17)
    for v in [5, 10, 15, 20, 25]:
        ax.axvline(v, color=GRID, lw=0.5, zorder=0)
        if v < 17: ax.axhline(v, color=GRID, lw=0.5, zorder=0)
    for s_ in ['top', 'right']: ax.spines[s_].set_visible(False)
    ax.set_xlabel('Relighting regret (%)', color=INK2); ax.set_ylabel('Expression regret (%)', color=INK2)
    ax.annotate('better', xy=(0.80, 0.70), xytext=(0.90, 0.80), xycoords='axes fraction', textcoords='axes fraction', fontsize=6.3,
                color=INK2, ha='left', va='bottom', zorder=6, arrowprops=dict(arrowstyle='->', color=INK2, lw=0.7))
    ax.set_title(title, fontsize=7.5, loc='left', color=INK, fontweight='bold', pad=6)
    fig.text(0.005 if pi == 0 else 0.50, 0.93, 'ab'[pi], fontsize=9, fontweight='bold', color=INK)
h = [Line2D([], [], ls='none', marker=mk, ms=5, color=col, mec='#fcfcfb') for _, _, col, mk in STY]
leg = fig.legend(h, [lab for _, lab, _, _ in STY], loc='lower center', bbox_to_anchor=(0.5, 0.0), ncol=3, frameon=False, fontsize=6.5,
                 handletextpad=0.3, columnspacing=1.6)
[t.set_fontweight('bold') for t in leg.get_texts() if 'mixed' in t.get_text()]
fig.savefig(out + '.pdf'); fig.savefig(out + '.png', dpi=300); json.dump(stats, open(out + '_summary.json', 'w'), indent=1)
for k, v in stats.items(): print(k, round(v['mean_relight'], 1), round(v['mean_expression'], 1), 'max', round(max(v['relight']), 1), round(max(v['expression']), 1))
