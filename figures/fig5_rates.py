"""Fig. 4 draft: (a,b) HRAvatar rate-distortion vs FC-GS at the manuscript's three tiers; (c) response allocation vs the codec heuristic at its own rate."""
import csv, json, sys
from collections import defaultdict
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator
cdata, out = sys.argv[1], sys.argv[2]
plt.rcParams.update({'font.family': 'Liberation Sans', 'font.size': 7, 'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
                     'axes.edgecolor': '#52514e', 'xtick.color': '#52514e', 'ytick.color': '#52514e', 'pdf.fonttype': 42, 'mathtext.fontset': 'custom', 'mathtext.rm': 'Liberation Sans', 'mathtext.it': 'Liberation Sans:italic', 'mathtext.bf': 'Liberation Sans:bold'})
INK, INK2, MUTED, GRID = '#0b0b0b', '#52514e', '#8a8984', '#e6e5e1'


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
C = {'R': '#2a78d6', 'S': '#1baf7a', 'U': '#8a8984', 'F': '#0b0b0b'}
APOS = '’'
# MAE x1e3 (expression response, relighting response). Low/high: H5 (manuscript tier settings); middle: H2' (= manuscript middle GSCodec row). FC-GS: manuscript rows.
MB = {'low': 46.125, 'middle': 57.485, 'high': 68.737}; FMB = {'low': 46.089, 'middle': 57.206, 'high': 68.323}
T = {'U':    {'low': (1.3623, 0.6429), 'middle': (0.4290, 0.2060), 'high': (0.1374, 0.0637)},
     'S_sh': {'low': (0.6188, 0.4159), 'middle': (0.2023, 0.1316), 'high': (0.0622, 0.0376)},
     'R_sh': {'low': (0.6111, 0.3834), 'middle': (0.2031, 0.1081), 'high': (0.0628, 0.0341)},
     'R_id': {'low': (0.6253, 0.3682), 'middle': (0.1959, 0.1051), 'high': (0.0601, 0.0332)},
     'FCGS': {'low': (0.8949, 0.5790), 'middle': (0.4803, 0.4730), 'high': (0.4131, 0.4572)}}
STY = {'U': ('GSCodec, uniform bits', C['U'], 'o', '-', True), 'S_sh': ('+ image allocation (S, shared)', C['S'], 'o', '-', True),
       'R_sh': ('+ response allocation (R, shared)', C['R'], 'o', '-', True), 'R_id': ('+ response allocation (R, own)', C['R'], 'o', (0, (2, 1.5)), False),
       'FCGS': ('FC-GS (feed-forward codec)', C['F'], '^', (0, (1, 1.5)), True)}
TIERS = ['low', 'middle', 'high']
fig = plt.figure(figsize=(183 / 25.4, 66 / 25.4))
gs = fig.add_gridspec(1, 2, left=0.065, right=0.50, top=0.80, bottom=0.24, wspace=0.32)
gc = fig.add_gridspec(1, 1, left=0.66, right=0.985, top=0.80, bottom=0.24)
for pi, (mi, ttl) in enumerate([(1, 'Relighting response'), (0, 'Expression response')]):
    ax = fig.add_subplot(gs[0, pi])
    for n, (lab, col, mk, ls, filled) in STY.items():
        xs = [FMB[t] if n == 'FCGS' else MB[t] for t in TIERS]; ys = [T[n][t][mi] for t in TIERS]
        ax.plot(xs, ys, color=col, lw=1.2 if n != 'R_id' else 1.0, ls=ls, zorder=3)
        ax.scatter(xs, ys, s=18, marker=mk, color=col if filled else '#fcfcfb', edgecolors='#fcfcfb' if filled else col, linewidths=0.8 if filled else 1.0, zorder=4)
    ax.set_yscale('log'); ax.set_ylim(0.025, 1.8); ax.set_xlim(43, 71); better(ax, 'down-left')
    ax.yaxis.set_major_locator(FixedLocator([0.03, 0.1, 0.3, 1])); ax.yaxis.set_major_formatter(FixedFormatter(['0.03', '0.1', '0.3', '1'])); ax.yaxis.set_minor_locator(NullLocator())
    ax.set_xticks([46, 57, 69])
    for yv in [0.03, 0.1, 0.3, 1]: ax.axhline(yv, color=GRID, lw=0.5, zorder=0)
    for s in ['top', 'right']: ax.spines[s].set_visible(False)
    ax.set_xlabel('Complete storage (MB)', color=INK2); ax.set_ylabel('MAE (×10$^{-3}$, log)' if pi == 0 else '', color=INK2)
    ax.set_title(ttl, fontsize=7.5, loc='left', color=INK, fontweight='bold', pad=12)
    ax.text(0, 1.03, 'HRAvatar, 7 identities', transform=ax.transAxes, fontsize=6, color=INK2, va='bottom')
    fig.text(0.005 if pi == 0 else 0.275, 0.93, 'ab'[pi], fontsize=9, fontweight='bold', color=INK)
h = [plt.Line2D([], [], color=c, ls=ls, marker=mk, ms=4, mfc=c if f else '#fcfcfb', mec=c, lw=1.1) for (_, c, mk, ls, f) in STY.values()]
fig.legend(h, [s[0] for s in STY.values()], loc='lower left', bbox_to_anchor=(0.05, -0.01), ncol=3, frameon=False, fontsize=6, handlelength=2.6, columnspacing=1.2)
# c: vs heuristic at its own rate (one rate per asset; unit = identity/scene)
v = defaultdict(dict)
for r in csv.DictReader(open(cdata)): v[(r['asset'], r['unit'])][r['design']] = float(r['resp'])
def boot(x):
    rng = np.random.default_rng(1711); b = np.array([rng.choice(x, len(x)).mean() for _ in range(20000)]); return np.percentile(b, [2.5, 97.5]).tolist()
cx = fig.add_subplot(gc[0, 0]); stats = {}
rows = [(a, q) for a in ['HRAvatar', 'GaussianAvatars', 'R3DG'] for q in ['S', 'R']]
for yi, (a, q) in enumerate(rows):
    y = len(rows) - 1 - yi - (yi // 2) * 0.5
    r = np.array([e[f'{q}_sh'] / e['H'] for k, e in v.items() if k[0] == a]); red = 1 - r; m = red.mean(); ci = boot(red)
    stats[f'{a}|{q}_sh_vs_H'] = dict(n=int(len(r)), mean_reduction=float(m), ci=ci, better=int((r < 1).sum()))
    cx.scatter(r, y + np.random.default_rng(5 + yi).uniform(-0.15, 0.15, len(r)), s=8, color=C[q], alpha=0.4, linewidths=0, zorder=2)
    cx.plot([1 - ci[1], 1 - ci[0]], [y, y], color=INK2, lw=1.0, zorder=3)
    cx.scatter([1 - m], [y], s=30, color=C[q], edgecolors='#fcfcfb', linewidths=1.0, zorder=4)
    cx.text(3.6, y, f'{-m * 100:+.0f}%'.replace('-', '−'), va='center', ha='right', fontsize=6.5, color=INK)
    cx.text(-0.02, y, {'S': 'image (S)', 'R': 'response (R)'}[q], va='center', ha='right', fontsize=6, color=INK2, transform=cx.get_yaxis_transform())
    if q == 'S':
        cx.text(-0.02, y + 0.55, 'Relightable scenes' if a == 'R3DG' else a, va='center', ha='right', fontsize=6.5, color=INK, fontweight='bold', transform=cx.get_yaxis_transform())
cx.set_ylim(-2.1, 5.9); cx.set_xscale('log'); cx.set_xlim(0.15, 3.7); cx.axvline(1, color=INK2, lw=0.8); cx.axvspan(1, 3.7, color='#f3f2ee', lw=0, zorder=0); better(cx, 'left')
cx.xaxis.set_major_locator(FixedLocator([0.2, 0.5, 1, 2])); cx.xaxis.set_major_formatter(FixedFormatter(['0.2', '0.5', '1', '2'])); cx.xaxis.set_minor_locator(NullLocator())
for xv in [0.2, 0.5, 2]: cx.axvline(xv, color=GRID, lw=0.5, zorder=0)
cx.set_yticks([])
for s in ['top', 'right', 'left']: cx.spines[s].set_visible(False)
cx.set_xlabel('Response error / codec default rule (log)', color=INK2)
cx.set_title(f'Against the codec{APOS}s default rule', fontsize=7.5, loc='left', color=INK, fontweight='bold', pad=12)
cx.text(0, 1.03, f'at the default rule{APOS}s storage, shared sensitivities, 95% CI', transform=cx.transAxes, fontsize=6, color=INK2, va='bottom')
fig.text(0.545, 0.93, 'c', fontsize=9, fontweight='bold', color=INK)
fig.savefig(out + '.pdf'); fig.savefig(out + '.png', dpi=300); json.dump(stats, open(out + '_summary.json', 'w'), indent=1)
for k, x in stats.items(): print(k, x)
