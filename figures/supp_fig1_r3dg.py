"""Supplementary Fig. S1 (relightable scenes): (a) the shared response design relative to uniform bits (three rates) and to
the codec's default rule, with indirect light coded as one group or one group per stored tensor; (b) response design
relative to image design under both groupings; (c) the advantage over uniform bits with visibility kept from the teacher
or re-traced from the decoded geometry.

    python figures/supp_fig1_r3dg.py <collect dir> <out stem>
"""
import csv, json, sys
from collections import defaultdict
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator
coll, out = sys.argv[1], sys.argv[2]
data = f'{coll}/r3dg.csv'
plt.rcParams.update({'font.family': 'Liberation Sans', 'font.size': 7, 'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'xtick.major.size': 2.5, 'ytick.major.size': 0,
                     'axes.edgecolor': '#52514e', 'xtick.color': '#52514e', 'ytick.color': '#0b0b0b', 'pdf.fonttype': 42})
INK, INK2, MUTED, GRID, SH = '#0b0b0b', '#52514e', '#8a8984', '#e6e5e1', '#f3f2ee'
C = {'R': '#2a78d6', 'S': '#1baf7a'}


def better(ax, where='left', text='better'):
    """Grey cue for the favourable direction, inside the axes along the bottom edge."""
    kw = dict(transform=ax.transAxes, fontsize=6.3, color=INK2, va='bottom', zorder=6)
    if where == 'left':
        ax.text(0.015, 0.02, '← ' + text, ha='left', **kw)
    else:
        ax.text(0.985, 0.02, text + ' →', ha='right', **kw)


def style(ax):
    ax.set_yticks([])
    for s in ['top', 'right', 'left']: ax.spines[s].set_visible(False)


def key(ax, items, y=1.03):
    """Marker key above the axes: list of (label, filled, colour)."""
    h = [Line2D([], [], ls='none', marker='o', ms=4.2, mfc=c if f else '#fcfcfb', mec=c, mew=1.0) for _, f, c in items]
    ax.legend(h, [t for t, _, _ in items], loc='lower left', bbox_to_anchor=(-0.02, y), ncol=len(items), frameon=False, fontsize=6,
              handletextpad=0.2, columnspacing=1.0, borderaxespad=0)


v = defaultdict(dict)
for r in csv.DictReader(open(data)): v[(r['set'], r['unit'], r['tier'])][r['design']] = float(r['resp'])
scenes = sorted({k[1] for k in v if k[0] == 'native'})
def boot(x):
    rng = np.random.default_rng(1711); b = np.array([rng.choice(x, len(x)).mean() for _ in range(20000)]); return np.percentile(b, [2.5, 97.5]).tolist()
stats = {}
fig = plt.figure(figsize=(183 / 25.4, 70 / 25.4))
G = [fig.add_gridspec(1, 1, left=l, right=r, top=0.70, bottom=0.19) for l, r in [(0.085, 0.34), (0.47, 0.65), (0.80, 0.985)]]
GROUPS = [('merged', False, 0.17, 'one group'), ('native', True, -0.17, 'stored tensors')]

# a: grouping, against uniform bits (three rates) and against the default rule
ax = fig.add_subplot(G[0][0, 0])
rows = [('b8', 'U', '528 bits', 4.0), ('b10', 'U', '660 bits', 3.0), ('b12', 'U', '792 bits', 2.0), ('bH', 'H', '552 bits', 0.0)]
for t, base, lab, y in rows:
    for g, filled, dy, _ in GROUPS:
        r = np.array([v[(g, s, t)]['R_sh'] / v[(g, s, t)][base] for s in scenes]); m = r.mean(); ci = boot(r)
        stats[f'a|{g}|{t}|R_sh_vs_{base}'] = dict(mean_ratio=float(m), ci=ci, better=int((r < 1).sum()), n=len(r))
        ax.scatter(r, np.full(len(r), y + dy), s=6, color=C['R'], alpha=0.3, linewidths=0, zorder=2)
        ax.plot(ci, [y + dy] * 2, color=INK2, lw=0.9, zorder=3)
        ax.scatter([m], [y + dy], s=24, color=C['R'] if filled else '#fcfcfb', edgecolors=C['R'], linewidths=1.0, zorder=4)
        ax.text(9.5, y + dy, f'{(m - 1) * 100:+.0f}%'.replace('-', '−'), va='center', ha='right', fontsize=6, color=INK)
    ax.text(-0.02, y, lab, va='center', ha='right', fontsize=6, color=INK2, transform=ax.get_yaxis_transform())
for y, txt in [(4.62, 'against uniform bits'), (0.62, 'against the default rule')]:
    ax.text(0.015, y, txt, va='center', ha='left', fontsize=6, color=INK, fontstyle='italic', transform=ax.get_yaxis_transform())
ax.axhline(1.0, color=GRID, lw=0.8)
ax.set_xscale('log'); ax.set_xlim(0.02, 10); ax.set_ylim(-0.75, 4.9); ax.axvline(1, color=INK2, lw=0.8); ax.axvspan(1, 10, color=SH, lw=0, zorder=0); better(ax, 'left')
ax.xaxis.set_major_locator(FixedLocator([0.03, 0.1, 0.3, 1, 3])); ax.xaxis.set_major_formatter(FixedFormatter(['0.03', '0.1', '0.3', '1', '3'])); ax.xaxis.set_minor_locator(NullLocator())
for x in [0.03, 0.1, 0.3, 3]: ax.axvline(x, color=GRID, lw=0.5, zorder=0)
style(ax); ax.set_xlabel('ENCORE / baseline (log)', color=INK2)
ax.set_title('Groups must follow stored tensors', fontsize=7.5, loc='left', color=INK, fontweight='bold', pad=20)
key(ax, [('indirect light as one group', False, C['R']), ('one group per stored tensor', True, C['R'])])
fig.text(0.005, 0.93, 'a', fontsize=9, fontweight='bold', color=INK)

# b: response design relative to image design under both groupings
bx = fig.add_subplot(G[1][0, 0])
for yi, (g, filled, _, lab) in enumerate(GROUPS):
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
bx.set_xscale('log'); bx.set_xlim(0.45, 2.0); bx.set_ylim(-0.95, 1.6); bx.axvline(1, color=INK2, lw=0.8); bx.axvspan(1, 2.0, color=SH, lw=0, zorder=0)
better(bx, 'left', 'favours R'); better(bx, 'right', 'favours S')
bx.xaxis.set_major_locator(FixedLocator([0.5, 1, 1.5])); bx.xaxis.set_major_formatter(FixedFormatter(['0.5', '1', '1.5'])); bx.xaxis.set_minor_locator(NullLocator())
style(bx); bx.set_xlabel('ENCORE / image-guided (log)', color=INK2)
bx.set_title('Response matches image', fontsize=7.5, loc='left', color=INK, fontweight='bold', pad=20)
bx.text(0, 1.03, 'both groupings; 8 scenes × 3 rates,\nmean and 95% CI over scenes', transform=bx.transAxes, fontsize=6, color=INK2, va='bottom')
fig.text(0.37, 0.93, 'b', fontsize=9, fontweight='bold', color=INK)

# c: visibility kept from the teacher or re-traced from the decoded geometry (one-group variant, 660 bits)
cx = fig.add_subplot(G[2][0, 0]); rsc = sorted({k[1] for k in v if k[0] == 'retrace'}); rows = [(s, q) for s in rsc for q in ['S', 'R']]
for yi, (s, q) in enumerate(rows):
    y = len(rows) - 1 - yi - (yi // 2) * 0.5
    fz = v[('merged', s, 'b10')][f'{q}_sh'] / v[('merged', s, 'b10')]['U']
    rt = np.mean([v[('retrace', s, f'rep{i}')][f'{q}_sh'] / v[('retrace', s, f'rep{i}')]['U'] for i in range(3)])
    stats[f'c|{s}|{q}_sh_vs_U'] = dict(frozen=float(fz), retraced=float(rt))
    cx.annotate('', xy=(rt, y), xytext=(fz, y), arrowprops=dict(arrowstyle='-|>', color=MUTED, lw=0.8, mutation_scale=6, shrinkA=3, shrinkB=3), zorder=1)
    cx.scatter([fz], [y], s=22, color=C[q], zorder=3, edgecolors='#fcfcfb', linewidths=0.8)
    cx.scatter([rt], [y], s=22, color='#fcfcfb', edgecolors=C[q], linewidths=1.0, zorder=3)
    cx.text(-0.02, y, {'S': 'image (S)', 'R': 'ENCORE (R)'}[q], va='center', ha='right', fontsize=6, color=INK if q == 'R' else INK2, fontweight='bold' if q == 'R' else 'normal', transform=cx.get_yaxis_transform())
    if q == 'S': cx.text(-0.02, y + 0.55, s.replace('_', ' '), va='center', ha='right', fontsize=6.5, color=INK, transform=cx.get_yaxis_transform())
cx.set_xscale('log'); cx.set_xlim(0.03, 1.6); cx.set_ylim(-1.6, 5.9); cx.axvline(1, color=INK2, lw=0.8); cx.axvspan(1, 1.6, color=SH, lw=0, zorder=0); better(cx, 'left')
cx.text(0.95, 5.75, 'uniform bits', va='top', ha='right', fontsize=5.8, color=INK2)
cx.xaxis.set_major_locator(FixedLocator([0.03, 0.1, 0.3, 1])); cx.xaxis.set_major_formatter(FixedFormatter(['0.03', '0.1', '0.3', '1'])); cx.xaxis.set_minor_locator(NullLocator())
for x in [0.1, 0.3]: cx.axvline(x, color=GRID, lw=0.5, zorder=0)
style(cx); cx.set_xlabel('Design / uniform bits (log)', color=INK2)
cx.set_title('Gains survive re-tracing', fontsize=7.5, loc='left', color=INK, fontweight='bold', pad=20)
key(cx, [('frozen (teacher)', True, INK2), ('re-traced', False, INK2)])
fig.text(0.70, 0.93, 'c', fontsize=9, fontweight='bold', color=INK)
fig.savefig(out + '.pdf'); fig.savefig(out + '.png', dpi=300); json.dump(stats, open(out + '_summary.json', 'w'), indent=1)
for k, x in stats.items(): print(k, x)
