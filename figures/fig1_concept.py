"""Fig. 1 v3: (a) where each criterion measures error; (b) equal-storage example; (c) allocation pipeline.
Example chosen from all rendered HRAvatar evaluation controls to show the concept clearly (pair_scores.json): identity marcel,
frame 211, relit to quadrangle_cloudy, 176 bits, yaw 0 (renders: qualitative_fig_20261119/hr2_marcel)."""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.colors import PowerNorm
out, RESULTS = sys.argv[1], sys.argv[2]   # usage: fig1_concept.py <out stem> <results root>
O = Path(RESULTS) / 'qualitative_fig_20261119/hr2_marcel'
plt.rcParams.update({'font.family': 'Liberation Sans', 'font.size': 7, 'pdf.fonttype': 42, 'mathtext.fontset': 'custom',
                     'mathtext.rm': 'Liberation Sans', 'mathtext.it': 'Liberation Sans:italic', 'mathtext.cal': 'Liberation Sans'})
INK, INK2, MUTED, LINE, FILL, BG = '#0b0b0b', '#52514e', '#8a8984', '#c9c8c2', '#f3f2ee', '#fcfcfb'
C = {'R': '#2a78d6', 'S': '#1baf7a', 'P': '#eb6834', 'U': '#8a8984'}
MINUS = '−'
LIGHT, IDX, FRAME, IDENT = 'quadrangle_cloudy', 4, 211, 'marcel'
z = np.load(O / 'renders.npz'); ld = lambda k: z[k].astype(np.float64)
tc, tl = ld(f'teacher_cap_{IDX}'), ld(f'teacher_{LIGHT}_{IDX}')
NAMES = ['U', 'S_sh', 'R_sh']; cap, resp = {}, {}
for n in NAMES:
    pc, pl = ld(f'{n}_cap_{IDX}'), ld(f'{n}_{LIGHT}_{IDX}')
    cap[n] = np.abs(pc - tc).mean(-1); resp[n] = np.abs((pl - pc) - (tl - tc)).mean(-1)
vmax = np.percentile(np.concatenate([v.ravel() for v in list(cap.values()) + list(resp.values())]), 99.5)
H, W = tc.shape[:2]; ys, xs = np.nonzero(tc.sum(-1) > 0.02); pad = 10
crop = (slice(max(ys.min() - pad, 0), min(ys.max() + pad, H)), slice(max(xs.min() - pad, 0), min(xs.max() + pad, W)))
FW, FH = 183 / 25.4, 118 / 25.4
fig = plt.figure(figsize=(FW, FH))
def rbox(ax, x, y, w, h, ec=LINE, fc=FILL, lw=0.7):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.0,rounding_size=0.02', fc=fc, ec=ec, lw=lw))
def arrow(ax, p, q, col=INK2, lw=0.8):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle='-|>', mutation_scale=7, color=col, lw=lw, shrinkA=0, shrinkB=0))
def label(x, y, s): fig.text(x, y, s, fontsize=9, fontweight='bold', color=INK, va='top')
# ---------- a ----------
label(0.006, 0.995, 'a'); fig.text(0.035, 0.99, 'Where each criterion measures compression error', fontsize=7.5, fontweight='bold', color=INK, va='top')
A = fig.add_axes([0.02, 0.50, 0.54, 0.43]); A.set_xlim(0, 1); A.set_ylim(0, 1); A.axis('off')
# One row per criterion: what it compares on the left, one straight arrow, the criterion on the right. No crossing lines.
ROWS_Y = [0.88, 0.545, 0.17]; bx0, bw, bh = 0.58, 0.405, 0.22
ih = 0.245; ar = (crop[0].stop - crop[0].start) / (crop[1].stop - crop[1].start)
iw = ih * (0.43 * FH) / (0.54 * FW) / ar                         # thumbnail width in A-axes units (true aspect)
xa = 0.08; xb = xa + iw + 0.10                                  # c0 column, c1 column
def thumb(x, y, img, cap_):
    ax_im = A.inset_axes([x, y - ih / 2, iw, ih]); ax_im.imshow(np.clip(img, 0, 1)[crop]); ax_im.axis('off')
    A.text(x + iw / 2, y - ih / 2 - 0.02, cap_, ha='center', va='top', fontsize=5.8, color=INK2)
# row 1: stored attributes
y1, y2, y3 = ROWS_Y
rbox(A, xa, y1 - 0.075, xb + iw - xa, 0.15); A.text((xa + xb + iw) / 2, y1, 'stored attributes $\\theta$', ha='center', va='center', fontsize=6.5, color=INK)
# row 2: render under the captured control
thumb(xa, y2, tc, 'captured control $c_0$')
arrow(A, (xa + iw / 2, y1 - 0.075), (xa + iw / 2, y2 + ih / 2 + 0.005)); A.text(xa + iw / 2 + 0.012, (y1 - 0.075 + y2 + ih / 2) / 2, 'render', fontsize=5.6, color=INK2, va='center')
# row 3: change of the render from c0 to c1
thumb(xa, y3, tc, '$c_0$'); thumb(xb, y3, tl, 'new control $c_1$')
arrow(A, (xa + iw + 0.012, y3), (xb - 0.012, y3))
crit = [(y1, C['P'], 'Parameter fidelity', '$\\|\\hat\\theta-\\theta\\|$', 'size-aware codecs', xb + iw),
        (y2, C['S'], 'Captured-view fidelity', '$|I(\\hat\\theta,c_0)-I(\\theta,c_0)|$', 'sensitivity-aware codecs', xa + iw),
        (y3, C['R'], 'Control response', '$|\\Delta\\hat I-\\Delta I|,\\ \\ \\Delta I=I(c_1)-I(c_0)$', 'this work', xb + iw)]
for y, col, name, f, who, x_from in crit:
    rbox(A, bx0, y - bh / 2, bw, bh, ec=col, fc=BG, lw=1.0)
    A.text(bx0 + 0.02, y + 0.06, name, fontsize=6.5, color=INK, fontweight='bold', va='center')
    A.text(bx0 + 0.02, y - 0.005, f, fontsize=6.3, color=INK, va='center'); A.text(bx0 + 0.02, y - 0.065, who, fontsize=5.6, color=INK2, va='center')
    arrow(A, (x_from + 0.012, y), (bx0 - 0.006, y), col=col, lw=1.0)
# ---------- c ----------
label(0.585, 0.995, 'c'); fig.text(0.612, 0.99, 'Response-guided allocation in an unchanged codec', fontsize=7.5, fontweight='bold', color=INK, va='top')
Cx = fig.add_axes([0.60, 0.50, 0.39, 0.43]); Cx.set_xlim(0, 1); Cx.set_ylim(0, 1); Cx.axis('off')
steps = [('Calibrate', 'perturb each attribute group on a few controls', 'response sensitivity $s_g$'),
         ('Predict', 'codec error table $e_g(b)$, $b = 6\\ldots16$', 'distortion $s_g\\,e_g(b)$'),
         ('Allocate', 'exact integer optimization at fixed storage', 'bit depths $b_g^\\star$'),
         ('Encode', 'unchanged scalar codec, same bitstream format', 'compressed asset')]
bh, gap = 0.17, 0.065
for k, (t, d, o) in enumerate(steps):
    y = 1 - (k + 1) * bh - k * gap
    rbox(Cx, 0.0, y, 1.0, bh, ec=C['R'] if k == 0 else LINE)
    Cx.text(0.025, y + bh * 0.66, f'{k + 1}  {t}', fontsize=6.6, fontweight='bold', color=C['R'] if k == 0 else INK, va='center')
    Cx.text(0.025, y + bh * 0.27, d, fontsize=5.9, color=INK2, va='center')
    Cx.text(0.975, y + bh * 0.66, o, fontsize=6.3, color=INK, va='center', ha='right')
    if k < 3: arrow(Cx, (0.5, y - 0.004), (0.5, y - gap + 0.004))
Cx.text(0.0, -0.03, 'Shared design: $s_g$ is averaged over other identities or scenes,\nso the new asset is never rendered for the design.\nGroups follow the asset’s stored attribute tensors.',
        fontsize=5.6, color=INK2, va='top', linespacing=1.35)
# ---------- b ----------
label(0.006, 0.445, 'b'); fig.text(0.035, 0.44, 'Same storage, different allocation: error maps on one HRAvatar identity', fontsize=7.5, fontweight='bold', color=INK, va='top')
L = {'U': ('Uniform bits', C['U']), 'S_sh': ('Image-guided (S)', C['S']), 'R_sh': ('Response-guided (R)', C['R'])}
ar = (crop[0].stop - crop[0].start) / (crop[1].stop - crop[1].start)
h = 0.165; w = h * FH / FW / ar; x0, gx = 0.12, 0.055
for j, n in enumerate(NAMES):
    for r, (M, lab) in enumerate([(cap, 'captured-view\nerror'), (resp, 'response\nerror')]):
        ax = fig.add_axes([x0 + j * (w + gx), 0.215 - r * (h + 0.02), w, h]); im = ax.imshow(M[n][crop], cmap='magma', norm=PowerNorm(0.5, vmin=0, vmax=vmax)); ax.axis('off')
        ax.text(0.04, 0.04, f'{M[n].mean() * 1e4:.2f}', transform=ax.transAxes, color='white', fontsize=6.4, fontweight='bold', va='bottom',
                bbox=dict(boxstyle='round,pad=0.18,rounding_size=0.15', fc='black', ec='none', alpha=0.55))
        if r == 0: ax.set_title(L[n][0], fontsize=6.6, color=L[n][1], fontweight='bold', pad=3)
        if j == 0: ax.text(-0.08, 0.5, lab, transform=ax.transAxes, ha='right', va='center', fontsize=6.2, color=INK2, linespacing=1.25)
xe = x0 + 3 * (w + gx) - gx + 0.012
cb = fig.add_axes([xe, 0.03, 0.007, 0.35]); cbar = fig.colorbar(im, cax=cb); cbar.outline.set_visible(False); cbar.ax.tick_params(labelsize=5.5, length=2, colors=INK2)
cbar.set_label('per-pixel MAE (square-root scale)', fontsize=5.8, color=INK2)
r_cap = cap['R_sh'].mean() / cap['S_sh'].mean() - 1; r_res = resp['R_sh'].mean() / resp['S_sh'].mean() - 1
tx = xe + 0.085
fig.text(tx, 0.31, 'R relative to S', fontsize=6.6, color=INK, fontweight='bold', va='center')
fig.text(tx, 0.255, 'captured view', fontsize=6.4, color=INK, va='center'); fig.text(tx + 0.13, 0.255, f'{r_cap * 100:+.1f}%'.replace('-', MINUS), fontsize=6.4, color=INK, va='center', ha='right')
fig.text(tx, 0.215, 'response', fontsize=6.4, color=C['R'], va='center', fontweight='bold'); fig.text(tx + 0.13, 0.215, f'{r_res * 100:+.1f}%'.replace('-', MINUS), fontsize=6.4, color=C['R'], va='center', ha='right', fontweight='bold')
fig.text(tx, 0.12, 'Numbers: mean MAE ×10$^{-4}$. One HRAvatar identity,\nrelit to a new environment light, 176 bits per\nGaussian. All three designs have equal storage.', fontsize=5.6, color=INK2, va='center', linespacing=1.4)
fig.savefig(out + '.pdf'); fig.savefig(out + '.png', dpi=300)
print('R vs S captured', r_cap, 'response', r_res)
