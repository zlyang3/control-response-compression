"""Fig. 6 (relightable scenes): (a) R_sh relative to the baseline under one merged and one-per-tensor grouping, per rate; (b) R_sh/S_sh per scene under both groupings; (c) re-traced visibility check.

    python figures/fig6_r3dg.py <collect dir> <out stem>
"""
import csv, json, sys
from collections import defaultdict
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator
coll, out = sys.argv[1], sys.argv[2]
data = f'{coll}/r3dg.csv'
plt.rcParams.update({'font.family': 'Liberation Sans', 'font.size': 7, 'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'xtick.major.size': 2.5, 'ytick.major.size': 0,
                     'axes.edgecolor': '#52514e', 'xtick.color': '#52514e', 'ytick.color': '#0b0b0b', 'pdf.fonttype': 42})
INK, INK2, MUTED, GRID, SH = '#0b0b0b', '#52514e', '#8a8984', '#e6e5e1', '#f3f2ee'


def better(ax, where='left', text='better'):
    """Grey cue for the favourable direction, inside the axes along the bottom edge."""
    kw = dict(transform=ax.transAxes, fontsize=6.3, color='#52514e', va='bottom', zorder=6)
    if where == 'left':
        ax.text(0.015, 0.02, '← ' + text, ha='left', **kw)
    elif where == 'right':
        ax.text(0.985, 0.02, text + ' →', ha='right', **kw)
    elif where == 'down-left':
        ax.annotate(text, xy=(0.04, 0.05), xytext=(0.17, 0.17), xycoords='axes fraction', textcoords='axes fraction', fontsize=6.3,
                    color='#52514e', ha='left', va='bottom', zorder=6, arrowprops=dict(arrowstyle='->', color='#52514e', lw=0.7))
C = {'R': '#2a78d6', 'S': '#1baf7a'}
v = defaultdict(dict)
for r in csv.DictReader(open(data)): v[(r['set'], r['unit'], r['tier'])][r['design']] = float(r['resp'])
scenes = sorted({k[1] for k in v if k[0] == 'native'})
def boot(x):
    rng = np.random.default_rng(1711); b = np.array([rng.choice(x, len(x)).mean() for _ in range(20000)]); return np.percentile(b, [2.5, 97.5]).tolist()
def style(ax):
    ax.set_yticks([])
    for s in ['top', 'right', 'left']: ax.spines[s].set_visible(False)
stats = {}
fig = plt.figure(figsize=(183 / 25.4, 64 / 25.4))
G = [fig.add_gridspec(1, 1, left=l, right=r, top=0.72, bottom=0.21) for l, r in [(0.085, 0.33), (0.47, 0.66), (0.80, 0.985)]]
# a
ax = fig.add_subplot(G[0][0, 0]); rows = [('b8', 'U', '528 bits'), ('b10', 'U', '660'), ('b12', 'U', '792'), ('bH', 'H', '552')]
for yi, (t, base, lab) in enumerate(rows):
    y = len(rows) - 1 - yi
    for gi, (g, filled, dy) in enumerate([('merged', False, 0.17), ('native', True, -0.17)]):
        r = np.array([v[(g, s, t)]['R_sh'] / v[(g, s, t)][base] for s in scenes]); m = r.mean(); ci = boot(r)
        stats[f'a|{g}|{t}|R_sh_vs_{base}'] = dict(mean_ratio=float(m), ci=ci, better=int((r < 1).sum()), n=len(r))
        ax.scatter(r, np.full(len(r), y + dy), s=6, color=C['R'], alpha=0.3, linewidths=0, zorder=2)
        ax.plot(ci, [y + dy] * 2, color=INK2, lw=0.9, zorder=3)
        ax.scatter([m], [y + dy], s=24, color=C['R'] if filled else '#fcfcfb', edgecolors=C['R'], linewidths=1.0, zorder=4)
        ax.text(9.5, y + dy, f'{(m - 1) * 100:+.0f}%'.replace('-', '−'), va='center', ha='right', fontsize=6, color=INK)
    ax.text(-0.02, y, t if base == 'U' else 'bH', va='center', ha='right', fontsize=6.5, color=INK, fontweight='bold', transform=ax.get_yaxis_transform())
    ax.text(-0.02, y - 0.32, lab, va='center', ha='right', fontsize=5.5, color=INK2, transform=ax.get_yaxis_transform())
ax.set_xscale('log'); ax.set_xlim(0.02, 10); ax.set_ylim(-0.95, 3.6); ax.axvline(1, color=INK2, lw=0.8); ax.axvspan(1, 10, color=SH, lw=0, zorder=0); better(ax, 'left')
ax.xaxis.set_major_locator(FixedLocator([0.03, 0.1, 0.3, 1, 3])); ax.xaxis.set_major_formatter(FixedFormatter(['0.03', '0.1', '0.3', '1', '3'])); ax.xaxis.set_minor_locator(NullLocator())
for x in [0.03, 0.1, 0.3, 3]: ax.axvline(x, color=GRID, lw=0.5, zorder=0)
style(ax); ax.set_xlabel('R design / baseline (log)', color=INK2)
ax.set_title('Grouping decides the gain', fontsize=7.5, loc='left', color=INK, fontweight='bold', pad=24)
ax.text(0, 1.03, 'open: indirect light as one group (48 ch.)\nfilled: stored tensors (DC 3 + rest 45)', transform=ax.transAxes, fontsize=5.8, color=INK2, va='bottom')
fig.text(0.005, 0.93, 'a', fontsize=9, fontweight='bold', color=INK)
# b
bx = fig.add_subplot(G[1][0, 0])
for yi, (g, filled, lab) in enumerate([('merged', False, 'one group'), ('native', True, 'stored tensors')]):
    y = 1 - yi; per = []
    for s in scenes:
        rr = [v[(g, s, t)]['R_sh'] / v[(g, s, t)]['S_sh'] for t in ['b8', 'b10', 'b12']]; per.append(np.mean(rr))
        bx.scatter(rr, y + np.random.default_rng(len(s) + yi).uniform(-0.12, 0.12, 3), s=7, color=C['R'], alpha=0.35, linewidths=0, zorder=2)
    per = np.array(per); red = 1 - per; m = red.mean(); ci = boot(red)
    stats[f'b|{g}|R_sh_vs_S_sh'] = dict(mean_reduction=float(m), ci_identity_level=ci, n=len(per))
    bx.plot([1 - ci[1], 1 - ci[0]], [y, y], color=INK2, lw=0.9, zorder=3)
    bx.scatter([1 - m], [y], s=26, color=C['R'] if filled else '#fcfcfb', edgecolors=C['R'], linewidths=1.0, zorder=4)
    bx.text(1.95, y, f'{-m * 100:+.0f}%'.replace('-', '−'), va='center', ha='right', fontsize=6, color=INK)
    bx.text(-0.02, y, lab, va='center', ha='right', fontsize=6, color=INK2, transform=bx.get_yaxis_transform())
bx.set_xscale('log'); bx.set_xlim(0.45, 2.0); bx.set_ylim(-0.95, 1.6); bx.axvline(1, color=INK2, lw=0.8); bx.axvspan(1, 2.0, color=SH, lw=0, zorder=0); better(bx, 'left', 'favours R'); better(bx, 'right', 'favours S')
bx.xaxis.set_major_locator(FixedLocator([0.5, 1, 1.5])); bx.xaxis.set_major_formatter(FixedFormatter(['0.5', '1', '1.5'])); bx.xaxis.set_minor_locator(NullLocator())
style(bx); bx.set_xlabel('R design / S design (log)', color=INK2)
bx.set_title('Response vs image', fontsize=7.5, loc='left', color=INK, fontweight='bold', pad=24)
bx.text(0, 1.03, '8 scenes × 3 rates; mean,\n95% CI over scenes', transform=bx.transAxes, fontsize=5.8, color=INK2, va='bottom')
fig.text(0.37, 0.93, 'b', fontsize=9, fontweight='bold', color=INK)
# c
cx = fig.add_subplot(G[2][0, 0]); rsc = sorted({k[1] for k in v if k[0] == 'retrace'}); rows = [(s, q) for s in rsc for q in ['S', 'R']]
for yi, (s, q) in enumerate(rows):
    y = len(rows) - 1 - yi - (yi // 2) * 0.5
    fz = v[('merged', s, 'b10')][f'{q}_sh'] / v[('merged', s, 'b10')]['U']
    rt = np.mean([v[('retrace', s, f'rep{i}')][f'{q}_sh'] / v[('retrace', s, f'rep{i}')]['U'] for i in range(3)])
    stats[f'c|{s}|{q}_sh_vs_U'] = dict(frozen=float(fz), retraced=float(rt))
    cx.plot([fz, rt], [y, y], color=GRID, lw=1.5, zorder=1)
    cx.scatter([fz], [y], s=22, color=C[q], zorder=3, edgecolors='#fcfcfb', linewidths=0.8)
    cx.scatter([rt], [y], s=22, color='#fcfcfb', edgecolors=C[q], linewidths=1.0, zorder=3)
    cx.text(-0.02, y, {'S': 'image (S)', 'R': 'response (R)'}[q], va='center', ha='right', fontsize=6, color=INK2, transform=cx.get_yaxis_transform())
    if q == 'S': cx.text(-0.02, y + 0.55, s.replace('_', ' '), va='center', ha='right', fontsize=6.5, color=INK, fontweight='bold', transform=cx.get_yaxis_transform())
cx.set_xscale('log'); cx.set_xlim(0.03, 1.05); cx.set_ylim(-1.6, 5.9); cx.axvline(1, color=INK2, lw=0.8); better(cx, 'left')
cx.xaxis.set_major_locator(FixedLocator([0.03, 0.1, 0.3, 1])); cx.xaxis.set_major_formatter(FixedFormatter(['0.03', '0.1', '0.3', '1'])); cx.xaxis.set_minor_locator(NullLocator())
for x in [0.1, 0.3]: cx.axvline(x, color=GRID, lw=0.5, zorder=0)
style(cx); cx.set_xlabel('Design / uniform bits (log)', color=INK2)
cx.set_title('Re-traced visibility', fontsize=7.5, loc='left', color=INK, fontweight='bold', pad=24)
cx.text(0, 1.03, 'filled: frozen teacher visibility\nopen: re-traced from decoded geometry', transform=cx.transAxes, fontsize=5.8, color=INK2, va='bottom')
fig.text(0.70, 0.93, 'c', fontsize=9, fontweight='bold', color=INK)
fig.savefig(out + '.pdf'); fig.savefig(out + '.png', dpi=300); json.dump(stats, open(out + '_summary.json', 'w'), indent=1)
for k, x in stats.items(): print(k, x)
