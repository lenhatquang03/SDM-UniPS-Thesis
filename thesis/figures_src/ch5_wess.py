"""Chapter 5 (B2, wavelet-energy saliency sampling) figures.

Usage:  python ch5_wess.py WESS_DATA_DIR RUNS_DIR OUT_DIR

  fig_b2iw.pdf         Figure 5.7: paired MAE difference against B1 on DiLiGenT at K = 4, 8, 16 for
                       B2 (run modelB2_wess) and B2-IW (run modelB2_iw), +- paired SE over the
                       100 trials (ddof 1), +-0.08 deg band.
  fig_b2_deciles.pdf   Figure 5.6: MAE difference against B1 per curvature decile on DiLiGenT at K = 16,
                       for B2 and the noise reference, +- paired SE, from the pre-registered
                       curvature-bucket probe (RUNS_DIR/curvature_compare_master.log, the output
                       of sdm_unips/probes/curvature_buckets.py compare; branch modelC-wess).
  fig_b2_objects.pdf   Figure 5.5: per-object paired MAE difference against B1 on DiLiGenT at K = 16,
                       for B2 (tau = 1, lambda = 0.25; run modelB2_wess) and B2 (tau = 1,
                       lambda = 1; run modelB2_ctrl_lam1, the noise reference), +- paired SE over
                       the 10 trials (ddof 1, as Figure 4.3), +-0.08 deg band. RUNS_DIR holds
                       modelB1_wtconv/, modelB2_wess/, modelB2_ctrl_lam1/ with
                       diligent_eval/diligent_eval.jsonl.

  fig_wess_integration.pdf  Figure 5.2: where WESS sits in B2, shapes per training sample: the raw
                       level-1 sub-bands of the first WTConv layer of stage 1 are copied by a
                       forward pre-hook (spatial-splitting path, 4K sub-tensors), turned into
                       the 2048 indices, which replace the uniform draw of the decoder's
                       sampling-and-interpolation step (marker 2 of Figure 3.5).
                       Sources: Net._install_wess_hook, Net.forward, Net.sample_train_pixels
                       (model.py) and wess.py on branch modelC-wess.
  fig_wess_cells.pdf   Figure 5.3: why a cell of the merged 64 x 64 energy map, nominally 8 x 8 image
                       pixels, describes a 16 x 16 region: a sub-tensor keeps every other pixel
                       (divide_tensor_spatial, 'tile_stride'), the stem cell is 4 x 4 sub-tensor
                       pixels (Conv2d 4x4 stride 4), the level-1 Haar block is 2 x 2 stem cells,
                       and merge_tensor_spatial puts cell (u, v) of sub-tensor (i, j) at
                       (2u + i, 2v + j). Drawn for one 16 x 16 block of the image.
  fig_wess_sites.png   Figure 5.3: three tap sites of the screen (Table 5.1) on one hdlong object and
                       two DiLiGenT objects, with B1's trained stem: (a) input image, (b) GT
                       curvature kappa, (c) image gradient G, energy at (d) stage 1 level 1,
                       (e) input images level 3, (f) stage 1 level 2. Data: <object>_sites.npz
                       from ch5_wess_sites_data.py. Per-pixel maps and energies shown up to their
                       99th percentile inside the mask.
  fig_wess_steps.png   Figure 5.1: the steps of WESS on DiLiGenT objects, one row per object:
                       (a) one of the K = 10 input images, (b) the combined energy map E,
                       (c) rim and interior, (d) the probabilities p_i, (e) the m = 2048 drawn
                       pixels.

WESS_DATA_DIR holds <object>.npz written by ch5_wess_data.py (B2's trained stem and the shipped
sampler code of branch modelC-wess; see that script for the sources). Display choices, which do
not change any value: images tone-mapped as in dataset_examples.py; E shown cell by cell (nearest
upsampling of the 64 x 64 map) on a grey scale up to its 99.5th percentile; p_i on a logarithmic
grey scale between its 0.5th and 99.5th percentiles inside the mask; rim in orange and interior
in green (style.SERIES[1] and [0]); drawn pixels as 5 x 5 pixel squares.
"""
import os
import sys

import numpy as np
from matplotlib.colors import to_rgb

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import style  # noqa: E402
from dataset_examples import grid, tonemap  # noqa: E402
from diagram import *  # noqa: E402,F401,F403

OBJECTS = [('bear', 'Bear'), ('pot2', 'Pot2'), ('ball', 'Ball')]
INTERIOR, RIM = np.array(to_rgb(style.SERIES[0])), np.array(to_rgb(style.SERIES[1]))


def scale(a, lo, hi):
    return np.clip((a - lo) / (hi - lo + 1e-12), 0, 1)


def panels(d):
    m = d['mask'] > 0.5
    R = m.shape[0]
    img = tonemap(d['image'], d['mask'])
    grey = img.mean(2)

    E = d['E']
    E_up = np.kron(E, np.ones((R // E.shape[0], R // E.shape[1]), np.float32))
    e_show = scale(E_up, 0, np.percentile(E, 99.5))

    inter = d['interior'] > 0.5
    split = np.repeat((0.45 * grey)[..., None], 3, 2)
    for region, col in ((inter, INTERIOR), (m & ~inter, RIM)):
        split[region] = 0.45 * split[region] + 0.55 * col
    split[~m] = 0

    lp = np.log10(d['p'])
    vals = lp[m]
    p_show = np.where(m, scale(lp, np.percentile(vals, 0.5), np.percentile(vals, 99.5)), 0)

    dots = np.repeat((0.35 * grey)[..., None], 3, 2)
    for idx, is_int in zip(d['drawn'], d['drawn_interior']):
        r, c = divmod(int(idx), R)
        dots[max(r - 2, 0):r + 3, max(c - 2, 0):c + 3] = INTERIOR if is_int else RIM
    return [img, e_show, split, p_show, dots]


SITE_OBJECTS = [('mannequin', 'Mannequin'), ('cow', 'Cow'), ('pot2', 'Pot2')]


def site_panels(d):
    m = d['mask'] > 0.5
    R = m.shape[0]
    img = tonemap(d['image'], d['mask'])

    def ref(a):                                   # per-pixel references, 99th percentile
        return np.where(m, scale(a, 0, np.percentile(a[m], 99)), 0)

    def energy(E):                                # cell by cell, 99th percentile in the mask
        up = np.kron(E, np.ones((R // E.shape[0], R // E.shape[1]), np.float32))
        return scale(up, 0, np.percentile(up[m], 99))
    return [img, ref(d['kappa']), ref(d['G']), energy(d['S0']), energy(d['S3']), energy(d['S5'])]


def fig_sites(data_dir, out, objects=None):
    objects = objects or SITE_OBJECTS
    rows = [site_panels(np.load(os.path.join(data_dir, f'{key}_sites.npz'))) for key, _ in objects]
    cols = ['(a) Input image', '(b) Curvature $\\kappa$', '(c) Image gradient $G$',
            '(d) Level 1 (B2)', '(e) Images, level 3', '(f) Level 2']
    grid(rows, cols, [name for _, name in objects], out)


def fig_steps(data_dir, out):
    rows = [panels(np.load(os.path.join(data_dir, f'{key}.npz'))) for key, _ in OBJECTS]
    cols = ['(a) Input image', '(b) Energy map $E$', '(c) Rim and interior',
            '(d) Probabilities $p_i$', '(e) Drawn pixels']
    grid(rows, cols, [name for _, name in OBJECTS], out)


def fig_integration(out):
    W, H = 15.0, 4.45
    fig, ax = canvas(W, H)
    panel(ax, 0, 0, W, H, BLUE_BG)
    h = 0.62

    # top: the spatial-splitting path of the encoder, one training sample
    y1 = 3.6
    feature(ax, 0.3, y1 - h / 2, 1.65, h, 'Sub-tensors')
    label(ax, 0.3 + 1.65 / 2, y1 + h / 2 + 0.1, '(4K, 4, 256, 256)', va='bottom')
    arrow(ax, 1.95, y1, 2.3, y1)
    module(ax, 2.3, y1 - h / 2, 0.8, h, 'stem')
    arrow(ax, 3.1, y1, 3.45, y1)
    module(ax, 3.45, y1 - h / 2, 1.75, h, 'first WTConv:\nHaar, level 1')
    arrow(ax, 5.2, y1, 5.55, y1)
    sx = 5.55 + 1.5 / 2
    feature(ax, 5.55, y1 - h / 2, 1.5, h, 'Sub-bands')
    label(ax, sx, y1 + h / 2 + 0.1, '(4K, 96, 4, 32, 32)', va='bottom')
    arrow(ax, 7.05, y1, 7.4, y1)
    module(ax, 7.4, y1 - h / 2, 1.45, h, 'rest of the\nencoder')
    dx = 12.55 + 1.8 / 2                      # centre of the decoder step and of the GLC
    arrow(ax, 8.85, y1, dx - 0.45, y1)
    feature(ax, dx - 0.45, y1 - h / 2, 0.9, h, 'GLC')
    label(ax, dx, y1 + h / 2 + 0.1, '(K, 256, 128, 128)', va='bottom')

    # bottom: the sampler, fed by a detached copy of the sub-bands
    y2, gx, gy, gtop = 1.9, 0.25, 0.95, 2.45
    group(ax, gx, gy, 12.35 - gx, gtop - gy, 'WESS sampler, training only', n=2)
    ym = gtop + 0.6
    line(ax, [sx, sx, 0.12, 0.12], [y1 - h / 2, ym, ym, y2])
    arrow(ax, 0.12, y2, 0.4, y2)
    label(ax, 5.0, ym - 0.08, 'detached copy')
    steps = [('Energy\nEq. (5.1)', 1.25, '(4K, 32, 32)'), ('Merge\nsub-tensors', 1.6, '(K, 64, 64)'),
             ('Top-2 over\nK images', 1.45, '(64, 64)'), ('Upsample,\ngather', 1.45, '(N)'),
             ('Rim and\ninterior', 1.2, None), ('Probabilities\nEq. (5.3)', 1.65, '(N)'),
             ('Draw m\npixels', 1.1, '(2048)')]
    x, xs = 0.4, {}
    for i, (name, w, shape) in enumerate(steps):
        if i:
            arrow(ax, x, y2, x + 0.35, y2)
            x += 0.35
        module(ax, x, y2 - h / 2, w, h, name)
        if shape:
            label(ax, x + w / 2, y2 - h / 2 - 0.1, shape)
        xs[name.split('\n')[0]] = (x, x + w)
        x += w
    arrow(ax, x, y2, 12.55, y2)
    module(ax, 12.55, y2 - h / 2, 1.8, h, 'Sampling and\ninterpolation')
    label(ax, dx, y2 - h / 2 - 0.1, '(2048, K, 259)')
    arrow(ax, dx, y1 - h / 2, dx, y2 + h / 2)

    # the mask enters the gather and the rim/interior split
    mx = (xs['Upsample,'][1] + xs['Rim and'][0]) / 2
    feature(ax, mx - 0.425, 0.2, 0.85, 0.4, 'Mask')
    label(ax, mx + 0.525, 0.4, '(1, 512, 512)', ha='left', va='center')
    arrow(ax, xs['Upsample,'][1] - 0.2, 0.6, xs['Upsample,'][1] - 0.2, y2 - h / 2)
    arrow(ax, xs['Rim and'][0] + 0.15, 0.6, xs['Rim and'][0] + 0.15, y2 - h / 2)
    style.save(fig, out)


def fig_cells(out):
    W, H = 15.0, 4.6
    fig, ax = canvas(W, H)
    panel(ax, 0, 0, W, H, BLUE_BG)
    px, y0 = 0.18, 0.65                         # one image pixel (cm), bottom of the grids
    cols = [style.SERIES[0], style.SERIES[1], style.SERIES[2], style.SERIES[4]]
    offs = [(0, 0), (0, 1), (1, 0), (1, 1)]     # sub-tensor (i, j): row and column offset

    def pixel_grid(x0, n):
        ax.add_patch(Rectangle((x0, y0), n * px, n * px, fc='white', ec='none', zorder=1))
        for k in range(n + 1):
            ax.plot([x0, x0 + n * px], [y0 + k * px] * 2, color=GREY, lw=0.25, zorder=3)
            ax.plot([x0 + k * px] * 2, [y0, y0 + n * px], color=GREY, lw=0.25, zorder=3)

    def box(x, y, w, h, col, lw=1.0):
        ax.add_patch(Rectangle((x, y), w, h, fc='none', ec=col, lw=lw, zorder=4))

    # (a) the pixels of sub-tensor (0, 0) inside one 16 x 16 block, in 2 x 2 stem cells
    xa = 2.6 - 8 * px
    for r in range(0, 16, 2):
        for c in range(0, 16, 2):
            ax.add_patch(Rectangle((xa + c * px, y0 + (15 - r) * px), px, px, fc=cols[0],
                                   ec='none', zorder=2))
    pixel_grid(xa, 16)
    for r in range(2):
        for c in range(2):
            box(xa + c * 8 * px, y0 + (1 - r) * 8 * px, 8 * px, 8 * px, ARROW, lw=1.4)
    label(ax, 2.6, y0 + 16 * px + 0.12, 'green: pixels of sub-tensor (0, 0)\nsquares: its 2 × 2 stem cells',
          va='bottom')
    label(ax, 2.6, y0 - 0.15, '(a) One cell of sub-tensor (0, 0)')

    # (b) cell (u, v) of the four sub-tensors: the same block, shifted by one pixel
    xb = 7.5 - 8.5 * px
    pixel_grid(xb, 17)
    for (dr, dc), col in zip(offs, cols):
        ax.add_patch(Rectangle((xb + dc * px, y0 + (1 - dr) * px), 16 * px, 16 * px, fc=col,
                               ec='none', alpha=0.22, zorder=2))
        box(xb + dc * px, y0 + (1 - dr) * px, 16 * px, 16 * px, col, lw=1.2)
    label(ax, 7.5, y0 + 17 * px + 0.12, 'the four cells cover almost\nthe same 16 × 16 pixels', va='bottom')
    label(ax, 7.5, y0 - 0.15, '(b) Cell (u, v) of the four sub-tensors')

    # (c) after merging: four cells of 8 x 8 pixels side by side
    xc = 12.4 - 8 * px
    for (dr, dc), col in zip(offs, cols):
        x, y = xc + dc * 8 * px, y0 + (1 - dr) * 8 * px
        ax.add_patch(Rectangle((x, y), 8 * px, 8 * px, fc=col, ec='white', lw=0.8, zorder=2))
        ax.text(x + 4 * px, y + 4 * px, f'({dr}, {dc})', ha='center', va='center',
                fontsize=FS_LABEL, color='white', zorder=3)
    label(ax, 12.4, y0 + 16 * px + 0.12, 'merged cells (2u + i, 2v + j),\n8 × 8 pixels each', va='bottom')
    label(ax, 12.4, y0 - 0.15, '(c) The four cells after merging')

    ym = y0 + 8 * px
    arrow(ax, xa + 16 * px + 0.25, ym, xb - 0.25, ym)
    arrow(ax, xb + 17 * px + 0.25, ym, xc - 0.25, ym)
    style.save(fig, out)


def fig_b2_objects(runs, out):
    import matplotlib.pyplot as plt
    from ch4_wtconv import load_diligent, OBJECTS as DOBJ, DELTA
    b1 = load_diligent(runs, 'modelB1_wtconv')
    arms = [('B2 − B1', load_diligent(runs, 'modelB2_wess'), style.MODEL_COLORS['B2'], 1.0),
            ('B2 ($\\tau$ = 1, $\\lambda$ = 1) − B1, noise reference',
             load_diligent(runs, 'modelB2_ctrl_lam1'), style.MODEL_COLORS['B1'], 0.6)]
    fig, ax = plt.subplots(figsize=(style.FULL_W, 5.6 * style.CM), constrained_layout=True)
    x = np.arange(len(DOBJ))
    w = 0.38
    ax.axhspan(-DELTA, DELTA, color=style.SERIES[4], alpha=0.18, lw=0, label='noise threshold ±0.08°')
    ax.axhline(0, color=style.TEXT_GREY, lw=0.6)
    for i, (name, d, col, alpha) in enumerate(arms):
        m, se = [], []
        for o in DOBJ:
            diff = [d[(16, o, t)] - b1[(16, o, t)] for t in range(10)]
            m.append(np.mean(diff))
            se.append(np.std(diff, ddof=1) / np.sqrt(len(diff)))
        ax.bar(x + (i - 0.5) * w, m, w, yerr=se, color=col, alpha=alpha, label=name,
               error_kw=dict(lw=0.6, capsize=1.5, ecolor=style.TEXT_GREY))
    ax.set_xticks(x)
    ax.set_xticklabels([o.capitalize() for o in DOBJ])
    ax.set_ylabel('MAE difference (°)')
    ax.xaxis.grid(False)
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, ncol=3, loc='lower center', bbox_to_anchor=(0.5, 1.0))
    style.save(fig, out)


def load_deciles(runs):
    """Rows of curvature_compare_master.log: decile, B1, B2, ctrl MAE, B2-B1 +- SE, ctrl-B1 +- SE."""
    rows = []
    for line in open(os.path.join(runs, 'curvature_compare_master.log')):
        f = line.split()
        if f and f[0].isdigit() and len(f) >= 6 and '+-' in line:
            pm = [x for x in f if '+-' in x]
            split = [tuple(float(v) for v in x.split('+-')) for x in pm]
            rows.append((int(f[0]), split[0], split[1]))
    return rows


def fig_b2_deciles(runs, out):
    import matplotlib.pyplot as plt
    rows = load_deciles(runs)
    x = np.array([r[0] for r in rows])
    fig, ax = plt.subplots(figsize=(style.FULL_W, 5.2 * style.CM), constrained_layout=True)
    ax.axhline(0, color=style.TEXT_GREY, lw=0.6)
    w = 0.38
    for i, (name, k, col, alpha) in enumerate([
            ('B2 − B1', 1, style.MODEL_COLORS['B2'], 1.0),
            ('B2 ($\\tau$ = 1, $\\lambda$ = 1) − B1, noise reference', 2, style.MODEL_COLORS['B1'], 0.6)]):
        m = [r[k][0] for r in rows]
        se = [r[k][1] for r in rows]
        ax.bar(x + (i - 0.5) * w, m, w, yerr=se, color=col, alpha=alpha, label=name,
               error_kw=dict(lw=0.6, capsize=1.5, ecolor=style.TEXT_GREY))
    ax.set_xticks(x)
    ax.set_xticklabels(['1\n(flattest)'] + [str(d + 1) for d in x[1:-1]] + ['10\n(most curved)'])
    ax.set_xlabel('decile of the curvature $\\kappa$ within each object')
    ax.set_ylabel('MAE difference (°)')
    ax.xaxis.grid(False)
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, ncol=2, loc='lower center', bbox_to_anchor=(0.5, 1.0))
    style.save(fig, out)


def fig_b2iw(runs, out):
    import matplotlib.pyplot as plt
    from ch4_wtconv import load_diligent, OBJECTS as DOBJ, DELTA
    b1 = load_diligent(runs, 'modelB1_wtconv')
    arms = [('B2 − B1', load_diligent(runs, 'modelB2_wess'), None),
            ('B2-IW − B1', load_diligent(runs, 'modelB2_iw'), '////')]
    Ks = [4, 8, 16]
    fig, ax = plt.subplots(figsize=(style.FULL_W, 5.0 * style.CM), constrained_layout=True)
    x = np.arange(len(Ks))
    w = 0.32
    ax.axhspan(-DELTA, DELTA, color=style.SERIES[4], alpha=0.18, lw=0, label='noise threshold ±0.08°')
    ax.axhline(0, color=style.TEXT_GREY, lw=0.6)
    col = style.MODEL_COLORS['B2']
    for i, (name, d, hatch) in enumerate(arms):
        m, se = [], []
        for K in Ks:
            diff = [d[(K, o, t)] - b1[(K, o, t)] for o in DOBJ for t in range(10)]
            m.append(np.mean(diff))
            se.append(np.std(diff, ddof=1) / np.sqrt(len(diff)))
        ax.bar(x + (i - 0.5) * w, m, w, yerr=se, label=name,
               color='white' if hatch else col, edgecolor=col, hatch=hatch, lw=0.8,
               error_kw=dict(lw=0.6, capsize=1.5, ecolor=style.TEXT_GREY))
    ax.set_xticks(x)
    ax.set_xticklabels([f'$K$ = {K}' for K in Ks])
    ax.set_ylabel('MAE difference (°)')
    ax.xaxis.grid(False)
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, ncol=3, loc='lower center', bbox_to_anchor=(0.5, 1.0))
    style.save(fig, out)


if __name__ == '__main__':
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    out = sys.argv[3]
    fig_steps(sys.argv[1], os.path.join(out, 'fig_wess_steps.png'))
    fig_integration(os.path.join(out, 'fig_wess_integration.pdf'))
    fig_cells(os.path.join(out, 'fig_wess_cells.pdf'))
    fig_sites(sys.argv[1], os.path.join(out, 'fig_wess_sites.png'))
    fig_b2_objects(sys.argv[2], os.path.join(out, 'fig_b2_objects.pdf'))
    fig_b2_deciles(sys.argv[2], os.path.join(out, 'fig_b2_deciles.pdf'))
    fig_b2iw(sys.argv[2], os.path.join(out, 'fig_b2iw.pdf'))
    sys.exit(style.finish())
