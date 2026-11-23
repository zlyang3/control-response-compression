"""Fig. 1 v4: (a) what each criterion compares, as one strip of renders; (b) equal-storage error maps, large, with the key
comparison marked on the panels; (c) the allocation pipeline as one horizontal flow.
Example chosen from all rendered HRAvatar evaluation controls to show the concept clearly (pair_scores.json): identity marcel,
frame 211, relit to quadrangle_cloudy, 176 bits, yaw 0 (renders: qualitative_fig_20261119/hr2_marcel).
Usage: python figures/fig1_concept.py <out_stem> <results root>"""
import sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.colors import PowerNorm, LinearSegmentedColormap
out, RESULTS = sys.argv[1], sys.argv[2]   # usage: fig1_concept.py <out stem> <results root>
O = Path(RESULTS) / 'qualitative_fig_20261119/hr2_marcel'
plt.rcParams.update({'font.family': 'Liberation Sans', 'font.size': 7, 'pdf.fonttype': 42, 'mathtext.fontset': 'custom',
                     'mathtext.rm': 'Liberation Sans', 'mathtext.it': 'Liberation Sans:italic', 'mathtext.cal': 'Liberation Sans'})
INK, INK2, LINE, FILL, BG = '#0b0b0b', '#52514e', '#c9c8c2', '#f3f2ee', '#ffffff'
C = {'R': '#2a78d6', 'S': '#1baf7a', 'P': '#eb6834', 'U': '#8a8984'}
MINUS = '−'
LIGHT, IDX = 'quadrangle_cloudy', 4
z = np.load(O / 'renders.npz'); ld = lambda k: z[k].astype(np.float64)
tc, tl = ld(f'teacher_cap_{IDX}'), ld(f'teacher_{LIGHT}_{IDX}')
NAMES = ['U', 'S_sh', 'R_sh']; cap, resp = {}, {}
for n in NAMES:
    pc, pl = ld(f'{n}_cap_{IDX}'), ld(f'{n}_{LIGHT}_{IDX}')
    cap[n] = np.abs(pc - tc).mean(-1); resp[n] = np.abs((pl - pc) - (tl - tc)).mean(-1)
vmax = np.percentile(np.concatenate([v.ravel() for v in list(cap.values()) + list(resp.values())]), 99.5)
H, W = tc.shape[:2]; ys, xs = np.nonzero(tc.sum(-1) > 0.02); pad = 8
crop = (slice(max(ys.min() - pad, 0), min(ys.max() + pad, H)), slice(max(xs.min() - pad, 0), min(xs.max() + pad, W)))
ar = (crop[0].stop - crop[0].start) / (crop[1].stop - crop[1].start)
dI = (tl - tc).mean(-1); dmax = np.percentile(np.abs(dI[crop]), 99)
DIV = LinearSegmentedColormap.from_list('div', ['#2a78d6', '#ffffff', '#d4582a'])

FW, FH = 183 / 25.4, 104 / 25.4
fig = plt.figure(figsize=(FW, FH), facecolor='white')
D = fig.add_axes([0, 0, 1, 1]); D.set_xlim(0, 1); D.set_ylim(0, 1); D.axis('off')        # drawing layer in figure units
th = lambda w: w * FW * ar / FH                                                           # tile height for a tile width
def rbox(x, y, w, h, ec=LINE, fc=FILL, lw=0.7, ax=D):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.0,rounding_size=0.008', fc=fc, ec=ec, lw=lw, zorder=1))
def arrow(p, q, col=INK2, lw=0.8):
    D.add_patch(FancyArrowPatch(p, q, arrowstyle='-|>', mutation_scale=7, color=col, lw=lw, shrinkA=0, shrinkB=0, zorder=3))
def head(x, y, letter, text):
    fig.text(x, y, letter, fontsize=9, fontweight='bold', color=INK, va='top'); fig.text(x + 0.022, y - 0.004, text, fontsize=8, fontweight='bold', color=INK, va='top')
def tile(x, y, w, img, **kw):
    ax = fig.add_axes([x, y, w, th(w)]); ax.imshow(img, interpolation='lanczos', **kw); ax.set_xticks([]); ax.set_yticks([])
    for s_ in ax.spines.values(): s_.set_visible(False)
    return ax

# ---------------- a: one strip, three yardsticks ----------------
head(0.006, 0.995, 'a', 'Three ways to judge a compressed controllable asset')
tw = 0.088; ty = 0.62; thh = th(tw)
xs_ = [0.012, 0.155, 0.27, 0.385]
rbox(xs_[0], ty, tw, thh); D.text(xs_[0] + tw / 2, ty + thh / 2, 'stored\nattributes\n$\\theta$', ha='center', va='center', fontsize=7.5, color=INK, linespacing=1.3)
tile(xs_[1], ty, tw, np.clip(tc, 0, 1)[crop]); tile(xs_[2], ty, tw, np.clip(tl, 0, 1)[crop])
tile(xs_[3], ty, tw, dI[crop], cmap=DIV, vmin=-dmax, vmax=dmax)
for x, s_ in zip(xs_, ['', '$I(c_0)$\ncaptured light', '$I(c_1)$\nnew light', '$\\Delta I$\n$=I(c_1)-I(c_0)$']):
    if s_: D.text(x + tw / 2, ty + thh + 0.012, s_, ha='center', va='bottom', fontsize=7, color=INK, linespacing=1.15)
arrow((xs_[0] + tw + 0.006, ty + thh / 2), (xs_[1] - 0.006, ty + thh / 2)); D.text((xs_[0] + tw + xs_[1]) / 2, ty + thh / 2 + 0.02, 'render', ha='center', fontsize=6.5, color=INK2)
arrow((xs_[1] + tw + 0.004, ty + thh / 2), (xs_[2] - 0.004, ty + thh / 2))
crit = [(xs_[0], C['P'], 'Parameter fidelity', '$\\|\\hat\\theta-\\theta\\|$', 'size-aware codecs'),
        (xs_[1], C['S'], 'Captured-view fidelity', '$|\\hat I(c_0)-I(c_0)|$', 'sensitivity-aware codecs'),
        (xs_[3], C['R'], 'Control response', '$|\\Delta\\hat I-\\Delta I|$', 'this work')]
cy = 0.50; ch = 0.13; BX = [(0.008, 0.132), (0.148, 0.17), (0.34, 0.142)]
for (x, col, name, f, who), (bx, cw) in zip(crit, BX):
    rbox(bx, cy - ch, cw, ch, ec=col, fc=BG, lw=1.0)
    D.plot([x + tw / 2, x + tw / 2], [ty - 0.006, cy + 0.002], color=col, lw=1.0, zorder=2)
    D.text(bx + 0.007, cy - 0.026, name, fontsize=7, fontweight='bold', color=col, va='center')
    D.text(bx + 0.007, cy - 0.065, f, fontsize=7, color=INK, va='center'); D.text(bx + 0.007, cy - 0.103, who, fontsize=6.5, color=INK2, va='center')

# ---------------- b: equal storage, error maps ----------------
head(0.515, 0.995, 'b', 'Same storage, different allocation (relit HRAvatar)')
L = {'U': ('Uniform bits', C['U']), 'S_sh': ('Image-guided', C['S']), 'R_sh': ('ENCORE', C['R'])}
bw_ = 0.118; gx = 0.012; bx0 = 0.615; by_top = 0.915 - th(bw_)
norm = PowerNorm(0.5, vmin=0, vmax=vmax)
r_cap = cap['R_sh'].mean() / cap['S_sh'].mean() - 1; r_res = resp['R_sh'].mean() / resp['S_sh'].mean() - 1
for r, (M, lab) in enumerate([(cap, 'captured-view\nerror'), (resp, 'response\nerror')]):
    y = by_top - r * (th(bw_) + 0.03)
    for j, n in enumerate(NAMES):
        ax = tile(bx0 + j * (bw_ + gx), y, bw_, M[n][crop], cmap='magma', norm=norm)
        ax.text(0.04, 0.04, f'{M[n].mean() * 1e4:.2f}', transform=ax.transAxes, color='white', fontsize=7, fontweight='bold', va='bottom',
                bbox=dict(boxstyle='round,pad=0.18,rounding_size=0.15', fc='black', ec='none', alpha=0.55))
        if r == 0: ax.set_title(L[n][0], fontsize=7.2, color=L[n][1], fontweight='bold', pad=3)
        if n == 'R_sh':
            v = r_cap if r == 0 else r_res; bold = r == 1
            ax.text(0.96, 0.96, f'{v * 100:+.0f}% vs image'.replace('-', MINUS), transform=ax.transAxes, ha='right', va='top', color='white',
                    fontsize=7 if bold else 6.5, fontweight='bold' if bold else 'normal',
                    bbox=dict(boxstyle='round,pad=0.2,rounding_size=0.15', fc=C['R'] if bold else 'black', ec='none', alpha=0.9 if bold else 0.55))
    D.text(bx0 - 0.012, y + th(bw_) / 2, lab, ha='right', va='center', fontsize=7, color=INK2, linespacing=1.25)
cb = fig.add_axes([bx0 + 3 * bw_ + 2 * gx + 0.01, by_top - th(bw_) - 0.03, 0.006, 2 * th(bw_) + 0.03])
cbar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap='magma'), cax=cb); cbar.outline.set_visible(False)
cbar.ax.tick_params(labelsize=6, length=2, colors=INK2); cbar.set_label('per-pixel error (square-root scale)', fontsize=6.5, color=INK2)

# ---------------- c: pipeline ----------------
head(0.006, 0.235, 'c', 'ENCORE: response-guided allocation inside an unchanged codec')
steps = [('1  Calibrate', 'perturb each group\non a few controls', 'sensitivity $s_g$'),
         ('2  Predict', 'weight the codec’s error\ntable $e_g(b)$ by $s_g$', '$s_g\\,e_g(b)$'),
         ('3  Allocate', 'exact integer optimization\nat a fixed bit budget', 'bits $b_g$'),
         ('4  Encode', 'unchanged scalar codec,\nsame bitstream format', 'packet')]
sw, sg, sy, sh = 0.205, 0.033, 0.02, 0.165
for k, (t, d, o) in enumerate(steps):
    x = 0.02 + k * (sw + sg); col = C['R'] if k == 0 else LINE
    rbox(x, sy, sw, sh, ec=col, lw=1.0 if k == 0 else 0.7)
    D.text(x + 0.01, sy + sh - 0.032, t, fontsize=7.8, fontweight='bold', color=C['R'] if k == 0 else INK, va='center')
    D.text(x + 0.01, sy + 0.062, d, fontsize=7, color=INK2, va='center', linespacing=1.25)
    D.text(x + sw - 0.01, sy + sh - 0.032, o, fontsize=7, color=INK, va='center', ha='right')
    if k < 3: arrow((x + sw + 0.004, sy + sh / 2), (x + sw + sg - 0.004, sy + sh / 2))
fig.savefig(out + '.pdf'); fig.savefig(out + '.png', dpi=300)
print('R vs S captured', r_cap, 'response', r_res)
