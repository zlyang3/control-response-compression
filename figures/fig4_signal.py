"""Fig. 4: (a) response relative to image sensitivity, per unit, own and shared; (b) cost of shared instead of own sensitivities for S and R;
(c) the response gain split into seeing the calibration control (S_2 vs S) and measuring its change (R vs S_2). Pooled over uniform-budget rates.

    python figures/fig4_signal.py <collect dir> <out stem> <both_controls.json> <expression_followup.json>

The last two files are written by analysis/both_controls_stats.py and analysis/expression_followup_stats.py.
"""
import csv, json, sys
from collections import defaultdict
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator
coll, out, bc_path, ef_path = sys.argv[1:5]
data = f'{coll}/units.csv'
plt.rcParams.update({'font.family': 'Liberation Sans', 'font.size': 7, 'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'xtick.major.size': 2.5, 'ytick.major.size': 0,
                     'axes.edgecolor': '#52514e', 'xtick.color': '#52514e', 'ytick.color': '#0b0b0b', 'pdf.fonttype': 42})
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
C = {'R': '#2a78d6', 'S': '#1baf7a'}
v = defaultdict(dict)
for r in csv.DictReader(open(data)): v[(r['asset'], r['unit'], r['rate'])][r['design']] = float(r['resp'])
ASSETS = [('HRAvatar', 'HRAvatar', 'relighting'), ('GaussianAvatars', 'GaussianAvatars', 'expression'), ('R3DG', 'Relightable scenes', 'relighting')]
def unit_means(a, f):
    """identity-level: average the per-rate values within each identity/scene (balanced design: 3 rates each)."""
    g = defaultdict(list)
    for kk, e in v.items():
        if kk[0] == a: g[kk[1]].append(f(e))
    return np.array([np.mean(x) for x in g.values()]), len(g)
def boot(x):
    rng = np.random.default_rng(1711); b = np.array([rng.choice(x, len(x)).mean() for _ in range(20000)]); return np.percentile(b, [2.5, 97.5]).tolist()
stats = {}
H = 118   # mm; panels a and b keep their former 62 mm layout in the upper part; panel c below
fig = plt.figure(figsize=(183 / 25.4, H / 25.4))
ty = lambda f: ((H - 62) + f * 62) / H   # former vertical figure fraction -> new one
ga = fig.add_gridspec(1, 1, left=0.17, right=0.49, top=ty(0.74), bottom=ty(0.22)); gb = fig.add_gridspec(1, 1, left=0.69, right=0.985, top=ty(0.74), bottom=ty(0.22))
# a: R/S per unit
ax = fig.add_subplot(ga[0, 0]); rows = []
for ai, (a, name, ctrl) in enumerate(ASSETS):
    for k, lab in [('id', 'own'), ('sh', 'shared')]:
        rows.append((a, name, ctrl, k, lab))
for yi, (a, name, ctrl, k, lab) in enumerate(rows):
    y = len(rows) - 1 - yi - (yi // 2) * 0.5
    r = np.array([e[f'R_{k}'] / e[f'S_{k}'] for kk, e in v.items() if kk[0] == a])
    um, nu = unit_means(a, lambda e: 1 - e[f'R_{k}'] / e[f'S_{k}']); m = um.mean(); ci = boot(um)   # identity-level bootstrap
    stats[f'{a}|R_vs_S_{k}'] = dict(n_units=nu, n_unit_rate=len(r), mean_reduction=float(m), ci_identity_level=ci, units_better=int((um > 1e-12).sum()),
                                    strict_wins_unit_rate=int((r < 1 - 1e-12).sum()), ties_unit_rate=int((np.abs(r - 1) <= 1e-12).sum()))
    jit = np.random.default_rng(11 + yi).uniform(-0.16, 0.16, len(r))
    ax.scatter(r, y + jit, s=7, color=C['R'], alpha=0.35, linewidths=0, zorder=2, marker='o' if k == 'sh' else 'o')
    ax.plot([1 - ci[1], 1 - ci[0]], [y, y], color=INK2, lw=1.0, zorder=3)
    hi = k == 'sh'
    ax.scatter([1 - m], [y], s=40 if hi else 30, color=C['R'] if k == 'sh' else '#fcfcfb', edgecolors=C['R'], linewidths=1.1, zorder=4)
    ax.text(2.45, y, f'{m * 100:+.0f}%'.replace('+', '\u2212') if m > 0 else f'+{-m * 100:.0f}%', va='center', ha='right', fontsize=6.5, color=INK, fontweight='bold' if hi else 'normal')
    ax.text(-0.02, y, lab, va='center', ha='right', fontsize=6, color=INK if hi else INK2, fontweight='bold' if hi else 'normal', transform=ax.get_yaxis_transform())
    if k == 'id': ax.text(-0.02, y + 0.55, name, va='center', ha='right', fontsize=6.5, color=INK, fontweight='normal', transform=ax.get_yaxis_transform())
    if k == 'id' and a == 'R3DG': ax_ = ax; ax_.text(0.015, y + 0.55, '≈ similar on average: source views already lit', va='center', ha='left', fontsize=5.6, color=INK2, fontstyle='italic', bbox=dict(boxstyle='square,pad=0.1', fc='white', ec='none', alpha=0.85), zorder=7, transform=ax_.get_yaxis_transform())
ax.set_ylim(-2.1, 5.9); ax.set_xscale('log'); ax.set_xlim(0.2, 2.5); ax.axvline(1, color=INK2, lw=0.8, zorder=1); ax.axvspan(1, 2.5, color='#f3f2ee', lw=0, zorder=0); better(ax, 'left', 'favours R'); better(ax, 'right', 'favours S')
ax.xaxis.set_major_locator(FixedLocator([0.3, 0.5, 1, 1.5])); ax.xaxis.set_major_formatter(FixedFormatter(['0.3', '0.5', '1', '1.5'])); ax.xaxis.set_minor_locator(NullLocator())
for x in [0.3, 0.5, 1.5]: ax.axvline(x, color=GRID, lw=0.5, zorder=0)
ax.set_yticks([]); [ax.spines[s].set_visible(False) for s in ['top', 'right', 'left']]
ax.set_xlabel('Response error, R design / S design (log)', color=INK2)
ax.set_title('Response vs image sensitivity', fontsize=7.5, loc='left', color=INK, fontweight='bold', pad=16)
ax.text(0, 1.03, 'dots: identity or scene × rate; marker: mean; bar: 95% CI over identities or scenes', transform=ax.transAxes, fontsize=6, color=INK2, va='bottom')
fig.text(0.005, ty(0.93), 'a', fontsize=9, fontweight='bold', color=INK)
# b: transfer cost shared / own
bx = fig.add_subplot(gb[0, 0]); rows = []
for a, name, ctrl in ASSETS:
    for q in ['S', 'R']: rows.append((a, name, q))
for yi, (a, name, q) in enumerate(rows):
    y = len(rows) - 1 - yi - (yi // 2) * 0.5
    r = np.array([e[f'{q}_sh'] / e[f'{q}_id'] for kk, e in v.items() if kk[0] == a])
    um, nu = unit_means(a, lambda e: e[f'{q}_sh'] / e[f'{q}_id'] - 1); m = um.mean(); ci = boot(um)   # identity-level bootstrap
    stats[f'{a}|{q}_shared_vs_own'] = dict(n_units=nu, mean_change=float(m), ci_identity_level=ci, units_worse=int((um > 1e-12).sum()))
    jit = np.random.default_rng(31 + yi).uniform(-0.16, 0.16, len(r))
    bx.scatter(r, y + jit, s=7, color=C[q], alpha=0.35, linewidths=0, zorder=2)
    bx.plot([1 + ci[0], 1 + ci[1]], [y, y], color=INK2, lw=1.0, zorder=3)
    bx.scatter([1 + m], [y], s=40 if q == 'R' else 30, color=C[q], edgecolors='#fcfcfb', linewidths=1.0, zorder=4)
    bx.text(5.3, y, f'{m * 100:+.0f}%'.replace('-', '\u2212'), va='center', ha='right', fontsize=6.5, color=INK, fontweight='bold' if q == 'R' else 'normal')
    bx.text(-0.02, y, {'S': 'image (S)', 'R': 'ENCORE (R)'}[q], va='center', ha='right', fontsize=6, color=INK if q == 'R' else INK2, fontweight='bold' if q == 'R' else 'normal', transform=bx.get_yaxis_transform())
    if q == 'S' and a == 'R3DG': ax_ = bx; ax_.text(0.015, y + 0.55, '≈ similar on average: source views already lit', va='center', ha='left', fontsize=5.6, color=INK2, fontstyle='italic', bbox=dict(boxstyle='square,pad=0.1', fc='white', ec='none', alpha=0.85), zorder=7, transform=ax_.get_yaxis_transform())
    if q == 'S': bx.text(-0.02, y + 0.55, name, va='center', ha='right', fontsize=6.5, color=INK, fontweight='normal', transform=bx.get_yaxis_transform())
bx.set_ylim(-2.1, 5.9); bx.set_xscale('log'); bx.set_xlim(0.4, 5.4); bx.axvline(1, color=INK2, lw=0.8, zorder=1); bx.axvspan(1, 5.4, color='#f3f2ee', lw=0, zorder=0); better(bx, 'left')
bx.xaxis.set_major_locator(FixedLocator([0.5, 1, 2, 3])); bx.xaxis.set_major_formatter(FixedFormatter(['0.5', '1', '2', '3'])); bx.xaxis.set_minor_locator(NullLocator())
for x in [0.5, 2, 3]: bx.axvline(x, color=GRID, lw=0.5, zorder=0)
bx.set_yticks([]); [bx.spines[s].set_visible(False) for s in ['top', 'right', 'left']]
bx.set_xlabel('Response error, shared design / own design (log)', color=INK2)
bx.set_title('Cost of transferring sensitivities', fontsize=7.5, loc='left', color=INK, fontweight='bold', pad=16)
bx.text(0, 1.03, 'shared: sensitivities measured on other identities or scenes', transform=bx.transAxes, fontsize=6, color=INK2, va='bottom')
fig.text(0.55, ty(0.93), 'b', fontsize=9, fontweight='bold', color=INK)

# c: seeing the control (S_2 vs S) and measuring its change (R vs S_2), shared designs, pooled over rates
bc, ef = json.load(open(bc_path)), json.load(open(ef_path))
hx = ef['hravatar_expression']['pooled']
CROWS = [('HRAvatar', 'relighting', bc['HRAvatar']['response'].get('S2_sh/S_sh'), bc['HRAvatar']['response']['R_sh/S2_sh']),
         ('GaussianAvatars', 'expression', None, bc['GaussianAvatars']['response']['R_sh/S2_sh']),
         ('HRAvatar', 'expression*', None, hx['Rx_sh_vs_S_sh|expr']),
         ('Relightable scenes', 'relighting', bc['R3DG']['response']['S2_sh/S_sh'], bc['R3DG']['response']['R_sh/S2_sh'])]
gc = fig.add_gridspec(1, 2, left=0.215, right=0.985, top=0.36, bottom=0.11, wspace=0.34)
for ci_, (title, sub, col, xlim, ticks) in enumerate([('Seeing the control', 'S$_2$ vs S: image error under source and calibration control', '#1baf7a', (-30, 16), [-20, -10, 0, 10]),
                                                      ('Measuring the change', 'R vs S$_2$: response vs image under the same controls', C['R'], (-80, 26), [-60, -40, -20, 0])]):
    cx = fig.add_subplot(gc[0, ci_])
    for yi, (name, ctrl, d1, d2) in enumerate(CROWS):
        y = len(CROWS) - 1 - yi
        d = d1 if ci_ == 0 else d2
        if ci_ == 0:
            cx.text(-0.02, y, f'{name}, {ctrl}', va='center', ha='right', fontsize=7, color=INK, transform=cx.get_yaxis_transform())
        if d is None:
            cx.text(0, y, 'S$_2$ = S', va='center', ha='center', fontsize=7, color=INK2, fontstyle='italic',
                    bbox=dict(boxstyle='square,pad=0.15', fc='white', ec='none'), zorder=5)
            stats[f'c|{name}|{ctrl}|{"S2_vs_S" if ci_ == 0 else "R_vs_S2"}'] = 'S2 = S'
            continue
        m, lo, hi = 100 * d['mean'], 100 * d['ci'][0], 100 * d['ci'][1]
        stats[f'c|{name}|{ctrl}|{"S2_vs_S" if ci_ == 0 else "R_vs_S2"}'] = dict(mean=m, ci=[lo, hi])
        cx.plot([lo, hi], [y, y], color=INK2, lw=1.4, zorder=3)
        cx.scatter([m], [y], s=62, color=col, edgecolors='#fcfcfb', linewidths=1.2, zorder=4)
        cx.text(xlim[1], y + 0.02, (f'{m:+.1f}%' if abs(m) >= 0.05 else '0.0%').replace('-', '−'), va='center', ha='right', fontsize=8, color=INK,
                fontweight='bold' if ci_ == 1 else 'normal')
    cx.set_ylim(-0.6, len(CROWS) - 0.4); cx.set_xlim(*xlim); cx.axvline(0, color=INK2, lw=0.8, zorder=1)
    cx.axvspan(0, xlim[1], color='#f3f2ee', lw=0, zorder=0); better(cx, 'left')
    cx.set_xticks(ticks); cx.set_xticklabels([f'{t:+d}%'.replace('-', '−').replace('+0%', '0') for t in ticks])
    for t in ticks:
        if t: cx.axvline(t, color=GRID, lw=0.5, zorder=0)
    cx.set_yticks([]); [cx.spines[k].set_visible(False) for k in ['top', 'right', 'left']]
    cx.set_xlabel('Change in response error', color=INK2)
    cx.set_title(title, fontsize=9, loc='left', color=INK, fontweight='bold', pad=16)
    cx.text(0, 1.04, sub, transform=cx.transAxes, fontsize=6.8, color=INK2, va='bottom')
fig.text(0.005, 0.44, 'c', fontsize=9, fontweight='bold', color=INK)
fig.text(0.215, 0.008, '* allocation calibrated on the expression response; ENCORE on HRAvatar is calibrated on relighting', fontsize=6.3, color=INK2, fontstyle='italic')
fig.savefig(out + '.pdf'); fig.savefig(out + '.png', dpi=300); json.dump(stats, open(out + '_summary.json', 'w'), indent=1)
for k, x in stats.items(): print(k, x)
