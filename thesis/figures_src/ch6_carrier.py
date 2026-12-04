"""Chapter 6 (Model C, carrier tokens and deformable attention) figures.

Usage:  python ch6_carrier.py WESS_DATA_DIR RUNS_DIR OUT_DIR

  fig_c_deformable.pdf  Figure 6.1: deformable pixel attention for one drawn pixel and one image,
                        symbols only (thesis/drafts/REVISION_RULES.md 3a.3: real shapes go in
                        Decoder Integration); drawn with G = 2 groups of P = 3 points (the model
                        uses G = 4, P = 4) and a reach of s = 3 cells on a 9 x 9 patch of the map.
  fig_c_carriers.pdf    Figure 6.2: (a) the 8 x 8 grid of windows on DiLiGenT Bear, the carriers
                        at the foreground-pixel centroid of every window that holds foreground pixels,
                        and the m = 2048 pixels of one WESS draw (the draw of Figure 5.1, from
                        WESS_DATA_DIR/bear.npz written by ch5_wess_data.py); (b) how the carriers
                        are built and one layer of the hierarchical attention.
  fig_c_decoder.pdf     Figure 6.3: the pixel-sampling Transformer of Model C (marker 3) with the
                        real shapes of one training sample (Decoder Integration); new blocks
                        dashed red, as in Figure 4.2.
  fig_c_objects.pdf     Figure 6.4: per-object DiLiGenT MAE difference at K = 16, Model C - B1 and
                        B2 (tau 1, lam 1) - B1, +- one paired SE over 10 trials (RUNS_DIR/<run>/
                        diligent_eval/diligent_eval.jsonl), as Figures 4.3 and 5.5.

Sources: sdm_unips/modules/model/carrier_dat.py and model.py on branch modelD-carrier-dat
(DeformablePixelAttention: offset net 5x5 depthwise -> GELU -> 1x1 without bias, s * tanh,
per-group bilinear reads, query W_q LN([o, f]), relative position bias per head, residual + MLP;
CarrierInit: 3x3 conv, mask-weighted adaptive average over an 8 x 8 grid, empty windows dropped,
position = centroid of the window's foreground pixels; Net._scene_context: carriers through
glc_upsample + glc_aggregation, + PositionMLP; CarrierRegressor: per layer carrier SAB, joint SAB,
split; last layer pixel queries only).
"""
import os
import sys

import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.patches import Circle

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import style  # noqa: E402
from dataset_examples import tonemap  # noqa: E402
from diagram import *  # noqa: E402,F401,F403

H_ROW = 0.62           # height of a one- or two-line box


def dot(ax, x, y, fc, r=0.075):
    ax.add_patch(Circle((x, y), r, fc=fc, ec=ARROW, lw=0.5, zorder=5))


def fig_deformable(out):
    W, H = 15.0, 5.7
    fig, ax = canvas(W, H)
    panel(ax, 0, 0, W, H, BLUE_BG)
    h = H_ROW

    # ---- left: a 9 x 9 patch of the GLC map F_k around the drawn pixel
    n, cs, x0, y0 = 9, 0.42, 0.35, 0.85
    S = n * cs
    ax.add_patch(Rectangle((x0, y0), S, S, fc=FEAT, ec='none', zorder=1))
    for k in range(1, n):
        ax.plot([x0, x0 + S], [y0 + k * cs] * 2, color='white', lw=0.3, zorder=2)
        ax.plot([x0 + k * cs] * 2, [y0, y0 + S], color='white', lw=0.3, zorder=2)
    px, py = x0 + 4.5 * cs, y0 + 4.5 * cs
    s = 3
    ax.add_patch(Rectangle((px - s * cs, py - s * cs), 2 * s * cs, 2 * s * cs, fc='none',
                           ec=ARROW, lw=0.6, ls=(0, (3, 2)), zorder=3))
    pts = {TOKEN_AFTER: [(1.6, 2.1), (-2.3, 0.8), (0.7, -2.6)],
           'white': [(-1.4, -1.9), (2.5, -0.6), (-0.6, 2.7)]}
    for col, offs in pts.items():
        for dx, dy in offs:
            qx, qy = px + dx * cs, py + dy * cs
            arrow(ax, px, py, qx, qy)
            dot(ax, qx, qy, col)
    ax.add_patch(Rectangle((px - 0.09, py - 0.09), 0.18, 0.18, fc=TOKEN_HL, ec=ARROW, lw=0.5,
                           zorder=6))
    label(ax, x0 + S / 2, y0 - 0.1, 'GLC map $F_k$   (C, H, W)')
    # legend above the map
    ly1, ly2 = 5.3, 4.95
    ax.add_patch(Rectangle((0.35 - 0.09, ly1 - 0.09), 0.18, 0.18, fc=TOKEN_HL, ec=ARROW, lw=0.5))
    label(ax, 0.6, ly1, 'drawn pixel at $p_i$', ha='left', va='center')
    ax.plot([2.55, 2.95], [ly1, ly1], color=ARROW, lw=0.6, ls=(0, (3, 2)))
    label(ax, 3.05, ly1, 'reach $s$', ha='left', va='center')
    dot(ax, 0.35, ly2, TOKEN_AFTER)
    label(ax, 0.6, ly2, 'points of group 1', ha='left', va='center')
    dot(ax, 2.85, ly2, 'white')
    label(ax, 3.1, ly2, 'group 2', ha='left', va='center')

    # ---- row A: the offsets (shapes above the boxes)
    ya = 4.45
    xr = x0 + S                                   # right edge of the map
    module(ax, 4.7, ya - h / 2, 1.5, h, 'Offset\nnetwork')
    arrow(ax, xr, ya, 4.7, ya)
    feature(ax, 6.55, ya - h / 2, 1.5, h, 'Offset field')
    label(ax, 6.55 + 1.5 / 2, ya + h / 2 + 0.1, '(2GP, H, W)', va='bottom')
    arrow(ax, 6.2, ya, 6.55, ya)
    module(ax, 8.4, ya - 0.46, 1.65, 0.92, 'Read at $p_i$,\nbound by $s$')
    arrow(ax, 8.05, ya, 8.4, ya)
    xo = 10.4
    feature(ax, xo, ya - h / 2, 1.35, h, 'Offsets $\\Delta$')
    label(ax, xo + 0.675, ya + h / 2 + 0.1, '(G, P, 2)', va='bottom')
    arrow(ax, 10.05, ya, xo, ya)

    # ---- row B: the keys
    yb = 3.2
    xk = 9.3
    module(ax, xk, yb - h / 2, 2.3, h, 'Read each group\nat its P points')
    arrow(ax, xo + 0.675, ya - h / 2, xo + 0.675, yb + h / 2)
    arrow(ax, xr, yb, xk, yb)
    label(ax, 6.9, yb + 0.08, '$F_k$', va='bottom')
    feature(ax, 11.9, yb - h / 2, 1.05, h, 'Keys $z$')
    label(ax, 11.9 + 0.525, yb - h / 2 - 0.1, '(P, C)')
    arrow(ax, xk + 2.3, yb, 11.9, yb)
    xa, wa = 13.2, 1.7                            # attention module spans rows B and C
    ya0, ya1 = 1.6, 3.55
    module(ax, xa, ya0, wa, ya1 - ya0, 'Attention,\nM heads,\nsoftmax over\nP keys,\nbias $b_h$')
    arrow(ax, 12.95, yb, xa, yb)
    # the offsets also give the position bias
    line(ax, [xo + 1.35, xa + wa / 2, xa + wa / 2], [ya, ya, ya1 + 0.35])
    arrow(ax, xa + wa / 2, ya1 + 0.35, xa + wa / 2, ya1)
    label(ax, 12.85, ya + 0.08, 'for the bias', va='bottom')

    # ---- row C: the query
    yc = 1.95
    feature(ax, 4.7, yc - h / 2, 1.5, h, '$[o_{ik}, f_{ik}]$')
    label(ax, 4.7 + 0.75, yc - h / 2 - 0.1, '(C + 3)')
    module(ax, 6.55, yc - h / 2, 1.2, h, 'LN, $W_Q$')
    arrow(ax, 6.2, yc, 6.55, yc)
    arrow(ax, 7.75, yc, xa, yc)
    label(ax, 10.5, yc + 0.08, 'query $q$', va='bottom')

    # ---- row D: residual and MLP, right to left
    yd = 0.75
    ax_ = xa + wa / 2
    module(ax, xa + 0.1, yd - h / 2, wa - 0.2, h, '$W_O$')
    arrow(ax, ax_, ya0, ax_, yd + h / 2)
    p1 = 12.55
    oplus(ax, p1, yd)
    arrow(ax, xa + 0.1, yd, p1 + 0.15, yd)
    module(ax, 10.35, yd - h / 2, 1.5, h, 'LN, MLP')
    arrow(ax, p1 - 0.15, yd, 11.85, yd)
    p2 = 9.75
    oplus(ax, p2, yd)
    arrow(ax, 10.35, yd, p2 + 0.15, yd)
    feature(ax, 7.95, yd - h / 2, 1.25, h, "$f'_{ik}$")
    label(ax, 7.85, yd, '(C)', ha='right', va='center')
    arrow(ax, p2 - 0.15, yd, 9.2, yd)
    # residual of f_ik into the first sum
    fx = 4.85
    line(ax, [fx, fx, p1], [yc - h / 2, 0.2, 0.2])
    arrow(ax, p1, 0.2, p1, yd - 0.15)
    label(ax, 6.9, 0.28, '$f_{ik}$', va='bottom')
    # residual around the MLP
    rx = 12.2
    line(ax, [rx, rx, p2], [yd, yd + 0.55, yd + 0.55])
    arrow(ax, p2, yd + 0.55, p2, yd + 0.15)
    style.save(fig, out)


def fig_carriers(data_dir, out):
    W, H = 15.0, 5.6
    fig, ax = canvas(W, H)
    panel(ax, 0, 0, W, H, BLUE_BG)
    h = H_ROW

    # ---- (a) windows, carriers and drawn pixels on Bear
    d = np.load(os.path.join(data_dir, 'bear.npz'))
    m = d['mask'] > 0.5
    R = m.shape[0]
    img = tonemap(d['image'], d['mask'])
    img = np.repeat((0.6 * img.mean(2))[..., None], 3, 2)
    hl = np.array(to_rgb(TOKEN_HL))
    for idx in d['drawn']:
        r, c = divmod(int(idx), R)
        img[max(r - 1, 0):r + 2, max(c - 1, 0):c + 2] = hl
    s, tx, ty = 4.3, 0.35, 0.75
    ax.imshow(img, extent=(tx, tx + s, ty, ty + s), zorder=2, interpolation='lanczos')
    g = 8
    for k in range(g + 1):
        ax.plot([tx, tx + s], [ty + k * s / g] * 2, color='white', lw=0.4, zorder=3)
        ax.plot([tx + k * s / g] * 2, [ty, ty + s], color='white', lw=0.4, zorder=3)
    win = R // g
    ys, xs = np.mgrid[0:R, 0:R]
    for wr in range(g):
        for wc in range(g):
            sl = (slice(wr * win, (wr + 1) * win), slice(wc * win, (wc + 1) * win))
            mm = m[sl]
            if not mm.any():
                continue                                       # empty window: dropped
            cy, cx = ys[sl][mm].mean() + 0.5, xs[sl][mm].mean() + 0.5
            x, y = tx + cx / R * s, ty + s - cy / R * s
            ax.add_patch(Rectangle((x - 0.07, y - 0.07), 0.14, 0.14, fc=TOKEN_AFTER, ec=ARROW,
                                   lw=0.5, zorder=4))
    ly = 5.3
    ax.add_patch(Rectangle((0.35 - 0.07, ly - 0.07), 0.14, 0.14, fc=TOKEN_HL, ec='none'))
    label(ax, 0.55, ly, 'drawn pixel', ha='left', va='center')
    ax.add_patch(Rectangle((2.25 - 0.07, ly - 0.07), 0.14, 0.14, fc=TOKEN_AFTER, ec=ARROW, lw=0.5))
    label(ax, 2.45, ly, 'carrier', ha='left', va='center')
    label(ax, tx + s / 2, 0.45, '(a) Windows, carriers and drawn pixels')

    # ---- (b) top row: building the carriers (shapes above the boxes)
    yt = 4.55
    feature(ax, 5.1, yt - h / 2, 1.45, h, 'GLC maps')
    label(ax, 5.1 + 0.725, yt + h / 2 + 0.1, '(K, C, H, W)', va='bottom')
    module(ax, 6.9, yt - 0.45, 1.7, 0.9, '3×3 conv,\nforeground\naverage')
    arrow(ax, 6.55, yt, 6.9, yt)
    feature(ax, 8.95, yt - h / 2, 1.15, h, 'Window\ntokens')
    label(ax, 8.95 + 0.575, yt + h / 2 + 0.1, '(T, K, C + 3)', va='bottom')
    arrow(ax, 8.6, yt, 8.95, yt)
    module(ax, 10.45, yt - 0.475, 1.7, 0.95, 'Light-axis\naggregation', transformer=True)
    arrow(ax, 10.1, yt, 10.45, yt)
    label(ax, 10.45 + 0.85, yt + 0.575, 'shared weights', va='bottom')
    xp = 12.65
    oplus(ax, xp, yt)
    arrow(ax, 12.25, yt, xp - 0.15, yt)
    feature(ax, 13.15, yt - h / 2, 1.3, h, '$\\Gamma^{(0)}$')
    label(ax, 13.15 + 0.65, yt + h / 2 + 0.1, '(T, D)', va='bottom')
    arrow(ax, xp + 0.15, yt, 13.15, yt)
    label(ax, xp, yt + 0.25, 'position\nMLP', va='bottom')

    # ---- (b) one layer of hierarchical attention
    gx, gy, gw, gt = 5.0, 0.6, 9.8, 3.25
    group(ax, gx, gy, gw, gt - gy, 'layer $l$ of $L$')
    y1, y2 = 2.5, 1.35                             # carrier row, pixel row
    feature(ax, 5.2, y1 - h / 2, 1.1, h, '$\\Gamma^{(l-1)}$')
    label(ax, 5.75, y1 - h / 2 - 0.1, '(T, D)')
    feature(ax, 5.2, y2 - h / 2, 1.1, h, '$X^{(l-1)}$')
    label(ax, 5.75, y2 - h / 2 - 0.1, '(m, D)')
    # Gamma(0) feeds the first layer
    line(ax, [13.8, 13.8, 4.82, 4.82], [yt - h / 2, 3.85, 3.85, y1])
    arrow(ax, 4.82, y1, 5.2, y1)
    module(ax, 6.75, y1 - 0.475, 1.75, 0.95, 'Carrier self-\nattention', transformer=True)
    arrow(ax, 6.3, y1, 6.75, y1)
    feature(ax, 8.9, y1 - h / 2, 0.85, h, '$\\tilde{\\Gamma}^{(l)}$')
    arrow(ax, 8.5, y1, 8.9, y1)
    xj, wj = 10.1, 1.85
    module(ax, xj, 1.05, wj, 1.75, 'Joint self-\nattention over\nm + T tokens', transformer=True)
    arrow(ax, 9.75, y1, xj, y1)
    arrow(ax, 6.3, y2, xj, y2)
    label(ax, xj + wj / 2, 0.97, 'last layer: pixel queries only')
    feature(ax, 12.25, y1 - h / 2, 0.85, h, '$\\Gamma^{(l)}$')
    arrow(ax, xj + wj, y1, 12.25, y1)
    label(ax, 13.25, y1, 'to layer $l + 1$', ha='left', va='center')
    feature(ax, 12.25, y2 - h / 2, 0.85, h, '$X^{(l)}$')
    arrow(ax, xj + wj, y2, 12.25, y2)
    label(ax, 13.25, y2, 'after layer $L$,\nto the head', ha='left', va='center')
    label(ax, 9.9, 0.45, '(b) Building the carriers and one layer of hierarchical attention')
    style.save(fig, out)


def fig_decoder(out):
    """Figure 6.3: the pixel-sampling Transformer of Model C with real shapes (marker 3)."""
    W, H = 15.0, 6.1
    fig, ax = canvas(W, H)
    panel(ax, 0, 0, W, H, BLUE_BG)
    yA, yP, yC = 5.0, 3.6, 1.65
    h = H_ROW
    new = dict(edge=RED, ls='--', lw=0.9)

    # inputs: the GLC (tall, feeds all three rows) and the images with the mask
    feature(ax, 0.2, yC - 0.31, 1.3, yA - yC + 0.62, 'GLC\n(K, 256,\n128, 128)')
    feature(ax, 0.2, 0.45, 1.3, 0.65, 'Images\n+ mask')
    label(ax, 0.2, 0.35, '(K, 3, 512, 512)', ha='left')
    xr = 2.05
    line(ax, [1.5, xr, xr], [0.775, 0.775, yP - 0.2])
    arrow(ax, xr, yP - 0.2, 2.35, yP - 0.2)
    arrow(ax, xr, yC - 0.2, 2.35, yC - 0.2)

    # group: the pixel-sampling Transformer of Model C
    group(ax, 2.2, 0.95, 10.15, 4.5, 'Pixel-sampling Transformer of Model C', n=3)

    # row A: offset network -> offset field
    module(ax, 2.35, yA - h / 2, 1.6, h, 'Offset\nnetwork')
    arrow(ax, 1.5, yA, 2.35, yA)
    fx, fw = 4.45, 1.5
    feature(ax, fx, yA - 0.275, fw, 0.55, 'Offset field')
    arrow(ax, 3.95, yA, fx, yA)
    label(ax, fx + fw + 0.1, yA, '(K, 32, 128, 128)', ha='left', va='center')

    # row P: interpolation -> deformable pixel attention -> aggregation
    module(ax, 2.35, yP - 0.5, 1.6, 1.0, 'Interpolate\nat 2048\npixels')
    arrow(ax, 1.5, yP + 0.2, 2.35, yP + 0.2)
    label(ax, 3.15, yP - 0.6, '(2048, K, 256)')
    dx, dw = 4.3, 1.85
    module(ax, dx, yP - 0.5, dw, 1.0, 'Deformable\npixel attention', **new)
    arrow(ax, 3.95, yP, dx, yP)
    arrow(ax, fx + fw / 2, yA - 0.275, fx + fw / 2, yP + 0.5)
    label(ax, dx + dw / 2, yP - 0.6, '(2048, K, 256)')

    # row C: carrier pooling
    module(ax, 2.35, yC - 0.4, 1.6, 0.8, 'Windows\nand pooling', **new)
    arrow(ax, 1.5, yC + 0.15, 2.35, yC + 0.15)

    # shared light-axis aggregation (both rows)
    gx, gw = 6.5, 1.65
    module(ax, gx, yC - 0.5, gw, yP - yC + 1.0, 'Light-axis\naggregation\n(shared)',
           transformer=True)
    arrow(ax, dx + dw, yP, gx, yP)
    arrow(ax, 3.95, yC, gx, yC)
    label(ax, (3.95 + gx) / 2, yC + 0.1, '(T, K, 259)\nT ≤ 64', va='bottom')

    # position MLP, added to both rows
    xo = 9.8
    label(ax, (gx + gw + xo - 0.15) / 2, yP + 0.1, '(2048, 384)', va='bottom')
    label(ax, (gx + gw + xo - 0.15) / 2, yC + 0.1, '(T, 384)', va='bottom')
    oplus(ax, xo, yP)
    oplus(ax, xo, yC)
    arrow(ax, gx + gw, yP, xo - 0.15, yP)
    arrow(ax, gx + gw, yC, xo - 0.15, yC)
    module(ax, xo - 0.55, 2.3, 1.1, 0.65, 'Position\nMLP', **new)
    arrow(ax, xo, 2.95, xo, yP - 0.15)
    arrow(ax, xo, 2.3, xo, yC + 0.15)

    # hierarchical attention (both rows in, pixels out)
    hx, hw = 10.5, 1.7
    module(ax, hx, yC - 0.5, hw, yP - yC + 1.0, 'Hierarchical\nattention\n(2 layers)',
           transformer=True, **new)
    label(ax, hx + hw / 2, yP + 0.6, '2048 + T tokens', va='bottom')
    arrow(ax, xo + 0.15, yP, hx, yP)
    arrow(ax, xo + 0.15, yC, hx, yC)

    # prediction head
    px_, pw = 12.7, 1.75
    module(ax, px_, yP - 0.4, pw, 0.8, 'MLP\n384→192→3')
    arrow(ax, hx + hw, yP, px_, yP)
    label(ax, px_ + pw / 2, yP - 0.5, '(2048, 3)')
    style.save(fig, out)


def fig_c_objects(runs, out):
    """Figure 6.4: per-object Model C - B1 and noise reference - B1 at K = 16 (as Figures 4.3, 5.5)."""
    import matplotlib.pyplot as plt
    from ch4_wtconv import load_diligent, OBJECTS as DOBJ, DELTA
    b1 = load_diligent(runs, 'modelB1_wtconv')
    arms = [('Model C − B1', load_diligent(runs, 'modelC_uniform'), style.MODEL_COLORS['C'], 1.0),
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


def main():
    data_dir, runs, out_dir = sys.argv[1], sys.argv[2], sys.argv[3]
    os.makedirs(out_dir, exist_ok=True)
    fig_deformable(os.path.join(out_dir, 'fig_c_deformable.pdf'))
    fig_carriers(data_dir, os.path.join(out_dir, 'fig_c_carriers.pdf'))
    fig_decoder(os.path.join(out_dir, 'fig_c_decoder.pdf'))
    fig_c_objects(runs, os.path.join(out_dir, 'fig_c_objects.pdf'))
    sys.exit(style.finish())


if __name__ == '__main__':
    main()
