"""Architecture diagrams for Section 3.2 (SDM-UniPS walkthrough), in the SDM-UniPS Fig. 2 style.

Usage:  python sdmunips_diagrams.py SAMPLES_DIR OUT_DIR [figure ...]
SAMPLES_DIR is the same folder dataset_examples.py uses; the thumbnails are the
hdlong-complexv1 object mannequin-head-001@1K-Leopard_skin-diffuse, camera 1.
Shapes are those of one sample at R = 512 (see thesis/drafts/3_baseline_framework.md).
Optional figure names (overview, encoder, decoder, split, lightaxis, fusion, aggregation)
build only those.
Normally run through thesis/tools/make_figures.sh.

Primitives come from diagram.py; style.save checks every figure's layout before saving, and the
script exits with status 1 if any figure has a problem. Rules: thesis/FORMAT_RULES.md, Figures.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import style  # noqa: E402
from diagram import *  # noqa: E402,F401,F403
from dataset_examples import normal_rgb, read, tonemap  # noqa: E402


# ---------------------------------------------------------------- thumbnails
def load_thumbs(samples):
    d = os.path.join(samples, 'hdlong', 'cam_00001')
    m = read(os.path.join(d, 'binary_mask.exr'))
    m = m[..., 0] if m.ndim == 3 else m
    ys, xs = np.where(m > 0.5)
    pad = 10
    y0, y1, x0, x1 = ys.min() - pad, ys.max() + pad, xs.min() - pad, xs.max() + pad
    side = max(y1 - y0, x1 - x0)
    cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
    sl = (slice(max(cy - side // 2, 0), cy + side // 2), slice(max(cx - side // 2, 0), cx + side // 2))
    imgs = [tonemap(read(os.path.join(d, f)), m)[sl] for f in
            ('dir_light_00001.exr', 'point_light_00001.exr', 'env_light_00001.exr')]
    nrm = normal_rgb(read(os.path.join(d, 'local_normal.exr')), m)[sl]
    mask = np.repeat(np.clip(m, 0, 1)[sl][..., None], 3, axis=2)
    rng = np.random.default_rng(0)
    yy, xx = np.where(mask[..., 0] > 0.5)
    pick = rng.choice(len(yy), 120, replace=False)
    sampled = mask * 0.35
    for py, px in zip(yy[pick], xx[pick]):
        sampled[max(py - 2, 0):py + 3, max(px - 2, 0):px + 3] = [0.96, 0.69, 0.51]
    return imgs, mask, nrm, sampled


# ---------------------------------------------------------------- figures
def fig_overview(t, out):
    imgs, mask, nrm, _ = t
    W, H = 15.0, 5.3
    fig, ax = canvas(W, H)
    panel(ax, 0, 0, W, H, GREEN_BG)
    ym = 3.0                                          # centre line of the main row
    bh = 1.05                                         # module height

    # inputs
    stack(ax, imgs, 0.3, 4.05, 0.9)
    label(ax, 0.95, 3.7, 'Images\n(3, 512, 512, K)')
    thumb(ax, mask, 0.5, 1.05, 0.85)
    label(ax, 0.95, 0.95, 'Mask\n(1, 512, 512)')

    # pre-processing
    prx, prw = 2.15, 1.5
    module(ax, prx, ym - 0.375, prw, 0.75, 'Pre-\nprocessing')
    arrow(ax, 1.5, 4.3, prx, ym + 0.2)
    arrow(ax, 1.35, 1.6, prx, ym - 0.2)
    label(ax, prx + prw / 2, ym - 0.475, '(K, 4, 512, 512)')

    # encoder (tall box) with markers 1 and 4 above it
    ex, ew, ey, eh = 4.0, 1.35, 1.6, 2.95
    module(ax, ex, ey, ew, eh, 'Scale-\ninvariant\nspatial-\nlight\nfeature\nencoder')
    arrow(ax, prx + prw, ym, ex, ym)
    marker(ax, ex + 0.33, ey + eh + 0.1 + MARKER_R, 1)
    marker(ax, ex + ew - 0.33, ey + eh + 0.1 + MARKER_R, 4)

    # global lighting contexts
    gx, gw = 5.65, 1.2
    for i, yy in enumerate((3.85, 2.75, 1.5)):
        feature(ax, gx, yy, gw, 0.6, f'GLC $F_{{{["1", "2", "K"][i]}}}$')
        arrow(ax, ex + ew, yy + 0.3, gx, yy + 0.3)
    ax.plot([gx + gw / 2] * 3, [2.28, 2.4, 2.52], 'o', ms=1.3, color=TXT, zorder=3)   # vertical dots
    label(ax, gx + gw / 2, 1.4, '(K, 256, 128, 128)')

    # pixel-sampling transformer
    px0, pw = 7.35, 6.2
    group(ax, px0, 1.6, pw, 3.05, 'Non-local interaction with pixel-sampling Transformer')
    sx, sw = px0 + 0.15, 1.65
    module(ax, sx, ym - bh / 2, sw, bh, 'Sampling +\ninterpolation')
    marker(ax, sx + sw - MARKER_R, ym + bh / 2 + 0.1 + MARKER_R, 2)
    for yy in (4.15, 3.05, 1.8):
        arrow(ax, gx + gw, yy, sx, ym + (yy - 3.05) * 0.25)
    label(ax, sx + sw / 2, ym - bh / 2 - 0.1, '(2048, K, 259)')
    axx, aw = sx + sw + 0.3, 1.65
    module(ax, axx, ym - bh / 2, aw, bh, 'Aggregation\n(light axis)', transformer=True)
    arrow(ax, sx + sw, ym, axx, ym)
    label(ax, axx + aw / 2, ym - bh / 2 - 0.1, '(2048, 384)')
    cx, cw = axx + aw + 0.3, 2.0
    module(ax, cx, ym - bh / 2, cw, bh, 'Communication\n(spatial axis)', transformer=True)
    arrow(ax, axx + aw, ym, cx, ym)
    label(ax, cx + cw / 2, ym - bh / 2 - 0.1, '(2048, 384)')
    marker(ax, cx + cw - MARKER_R, ym + bh / 2 + 0.1 + MARKER_R, 3)
    # token legend
    ly = 4.22
    tx = tokens(ax, px0 + 0.3, ly - 0.085, 6, FEAT)
    arrow(ax, tx + 0.1, ly, tx + 0.5, ly)
    tx2 = tokens(ax, tx + 0.6, ly - 0.085, 1, TOKEN_AFTER)
    label(ax, tx2 + 0.15, ly, 'K tokens per pixel → one vector', ha='left', va='center')

    # head, with the normal map below it
    hx, hw = 13.65, 1.3
    module(ax, hx, ym - bh / 2, hw, bh, 'Normal\nprediction\nhead')
    arrow(ax, cx + cw, ym, hx, ym)
    label(ax, hx + hw / 2, ym + bh / 2 + 0.1, '(2048, 3)', va='bottom')
    thumb(ax, nrm, hx + hw / 2 - 0.47, 1.05, 0.94)
    arrow(ax, hx + hw / 2, ym - bh / 2, hx + hw / 2, 1.99)
    label(ax, hx + hw / 2 - 0.1, 0.95, 'Normal map\n(3, 512, 512)')
    style.save(fig, out)


def fig_encoder(t, out):
    imgs, mask, _, _ = t
    W, H = 15.0, 7.0
    fig, ax = canvas(W, H)
    panel(ax, 0, 0, W, H, BLUE_BG)

    # input
    stack(ax, imgs, 0.25, 4.65, 1.05)
    label(ax, 0.92, 4.3, 'Input\n(K, 4, 512, 512)')

    # split into sub-tensors (top) and downsize (bottom)
    arrow(ax, 1.62, 5.1, 2.35, 5.1)
    label(ax, 1.98, 5.2, 'split', va='bottom')
    for i in range(4):
        thumb(ax, imgs[0], 2.45 + (i % 2) * 0.55, 5.15 - (i // 2) * 0.55, 0.5)
    label(ax, 2.97, 4.5, 'P² = 4 sub-tensors\n(4K, 4, 256, 256)')
    thumb(ax, imgs[0], 2.67, 1.4, 0.6)
    arrow(ax, 0.6, 3.7, 2.6, 1.7, conn='arc3,rad=0.35')
    label(ax, 1.75, 2.75, 'downsize', ha='left', va='center')
    label(ax, 2.97, 1.3, '(K, 4, 256, 256)')

    # backbone stages + light-axis Transformers, shared by both paths
    gx0, gy0, gw, gh = 4.3, 0.95, 4.55, 5.15
    group(ax, gx0, gy0, gw, gh, 'ConvNeXt-T stages +\nlight-axis communication', n=1)
    bx, bw, bh = gx0 + 0.2, 1.95, 0.55
    lx, lw_ = bx + bw + 0.45, 1.75
    rows = [5.15, 3.9, 2.65, 1.4]
    stages = [('96 × 64²', 0), ('192 × 32²', 1), ('384 × 16²', 2), ('768 × 8²', 4)]
    for i, ((lab, nblk), yy) in enumerate(zip(stages, rows)):
        feature(ax, bx, yy, bw, bh, f'$B^{{({i + 1})}}$  {lab}')
        if i < 3:
            arrow(ax, bx + bw / 2, yy, bx + bw / 2, rows[i + 1] + bh)
        if nblk:
            module(ax, lx, yy + bh / 2 - 0.4, lw_, 0.8, f'Light axis ×{nblk}', transformer=True)
            arrow(ax, bx + bw, yy + bh / 2, lx, yy + bh / 2)
    label(ax, gx0 + gw / 2, gy0 - 0.12,
          'Shared weights; stages of 3, 3, 9, 3 ConvNeXt blocks (7×7 depthwise conv)')
    # both paths enter stage 1 from the left
    arrow(ax, 3.5, 5.15, bx, rows[0] + bh * 0.72)
    line(ax, [3.27, 4.05, 4.05], [1.7, 1.7, rows[0] + bh * 0.28])
    arrow(ax, 4.05, rows[0] + bh * 0.28, bx, rows[0] + bh * 0.28)

    # UPerNet fusion
    ux, uw, uy, uh = 9.25, 1.8, 2.85, 1.15
    module(ax, ux, uy, uw, uh, 'UPerNet\nfusion\n(PPM + FPN)')
    marker(ax, ux + uw - MARKER_R, uy + uh + 0.1 + MARKER_R, 4)
    line(ax, [bx + bw, ux - 0.3], [rows[0] + bh / 2, rows[0] + bh / 2])
    arrow(ax, ux - 0.3, rows[0] + bh / 2, ux + 0.25, uy + uh)
    for i in (1, 2, 3):
        arrow(ax, lx + lw_, rows[i] + bh / 2, ux, uy + uh - 0.3 - (i - 1) * 0.28)
    label(ax, ux + uw / 2, uy - 0.1, '(256, 64, 64)\nper input')

    # merge the sub-tensors, up-sample the downsized map, add
    mx, mw = 11.4, 1.45
    feature(ax, mx, 4.6, mw, 0.6, 'Merge')
    label(ax, mx + mw / 2, 5.3, '(K, 256, 128, 128)', va='bottom')
    feature(ax, mx, 1.75, mw, 0.6, 'Up-sample', '(K, 256, 128, 128)')
    arrow(ax, ux + uw, uy + uh - 0.25, mx, 4.9)
    arrow(ax, ux + uw, uy + 0.25, mx, 2.05)
    ox, oy = 13.25, 3.45
    oplus(ax, ox, oy)
    arrow(ax, mx + mw, 4.9, ox - 0.07, oy + 0.14)
    arrow(ax, mx + mw, 2.05, ox - 0.07, oy - 0.14)
    feature(ax, 13.65, oy - 0.33, 1.15, 0.66, 'GLC')
    label(ax, 14.22, oy - 0.43, '(K, 256,\n128, 128)')
    arrow(ax, ox + 0.15, oy, 13.65, oy)
    style.save(fig, out)


def fig_decoder(t, out):
    imgs, mask, nrm, sampled = t
    W, H = 15.0, 5.7
    fig, ax = canvas(W, H)
    panel(ax, 0, 0, W, H, GREEN_BG)
    ym = 3.25
    bh = 1.05

    # inputs
    feature(ax, 0.2, 4.4, 1.25, 0.55, 'GLC')
    label(ax, 0.2, 4.3, '(K, 256, 128, 128)', ha='left')
    feature(ax, 0.2, 3.25, 1.25, 0.55, 'Images')
    label(ax, 0.2, 3.15, '(K, 3, 512, 512)', ha='left')
    thumb(ax, sampled, 0.35, 1.05, 1.1)
    label(ax, 0.95, 0.95, 'm = 2048 pixels\nin the mask')
    marker(ax, 1.45 - MARKER_R, 2.15 + 0.1 + MARKER_R, 2)

    # interpolate + concat (tall, so the input arrows stay horizontal)
    ix, iw, iy, ih = 2.35, 1.45, 2.65, 2.45
    module(ax, ix, iy, iw, ih, 'Interpolate\n+ concat')
    arrow(ax, 1.45, 4.675, ix, 4.675)
    arrow(ax, 1.45, 3.525, ix, 3.525)
    arrow(ax, 1.45, 1.45, ix, iy + 0.5, conn='arc3,rad=0.15')
    label(ax, ix + iw / 2, iy - 0.1, '(2048, K, 259)')

    # light-axis aggregation
    g1, g1w = 4.05, 5.2
    group(ax, g1, 1.0, g1w, 4.0, 'Light-axis aggregation', n=3)
    l1x, mw_ = g1 + 0.15, 1.5
    module(ax, l1x, ym - bh / 2, mw_, bh, 'Light axis\n×1', transformer=True)
    arrow(ax, ix + iw, ym, l1x, ym)
    label(ax, l1x + mw_ / 2, ym - bh / 2 - 0.1, '(2048, K, 256)')
    l2x = l1x + mw_ + 0.5
    module(ax, l2x, ym - bh / 2, mw_, bh, 'Light axis\n×2', transformer=True)
    arrow(ax, l1x + mw_, ym, l2x, ym)
    label(ax, (l1x + mw_ + l2x) / 2, ym + bh / 2 + 0.12, '+ raw obs. → (2048, K, 259)', va='bottom')
    pmx, pmw = l2x + mw_ + 0.3, 0.8
    module(ax, pmx, ym - bh / 2, pmw, bh, 'PMA')
    arrow(ax, l2x + mw_, ym, pmx, ym)
    label(ax, pmx + pmw / 2, ym - bh / 2 - 0.1, '(2048, 384)')
    tx = tokens(ax, g1 + 1.45, 1.95, 5, FEAT, s=0.17)
    arrow(ax, tx + 0.1, 2.035, tx + 0.5, 2.035)
    tokens(ax, tx + 0.6, 1.95, 1, TOKEN_AFTER, s=0.17)
    label(ax, g1 + g1w / 2, 1.82, 'K tokens of one pixel → one vector')

    # spatial-axis communication
    g2, g2w = g1 + g1w + 0.2, 2.4
    group(ax, g2, 1.0, g2w, 4.0, 'Spatial-axis\ncommunication', n=3)
    spx, spw = g2 + (g2w - 1.6) / 2, 1.6
    module(ax, spx, ym - bh / 2, spw, bh, 'Spatial axis\n×1', transformer=True)
    arrow(ax, pmx + pmw, ym, spx, ym)
    label(ax, spx + spw / 2, ym - bh / 2 - 0.1, '(1, 2048, 384)')
    tokens(ax, g2 + (g2w - 1.3) / 2, 1.95, 6, TOKEN_AFTER, s=0.17)
    label(ax, g2 + g2w / 2, 1.82, 'all 2048 pixels\nattend to each other')

    # head
    hx, hw = g2 + g2w + 0.2, 1.75
    module(ax, hx, ym - bh / 2, hw, bh, 'MLP\n384→192→3')
    arrow(ax, spx + spw, ym, hx, ym)
    label(ax, hx + hw / 2, ym + bh / 2 + 0.1, '(2048, 3)\nunit length', va='bottom')
    nx = hx + hw + 0.15
    thumb(ax, nrm, nx, ym - 0.4, 0.8)
    arrow(ax, hx + hw, ym, nx, ym)
    label(ax, nx + 0.2, ym - 0.65, 'all pixels,\nin sets of\n2048:\n(3, 512, 512)')
    style.save(fig, out)


PALETTE = ['#A9D18E', '#F8CBAD', '#9DC3E6', '#FFD966']   # light tints of the series colours


def fig_split(out):
    W, H = 15.0, 5.0
    fig, ax = canvas(W, H)
    panel(ax, 0, 0, W, H, BLUE_BG)
    c = 0.36   # cell size

    def cell(x, y, k, show=True, color=None):
        ax.add_patch(Rectangle((x, y), c, c, fc=color or PALETTE[k], ec='white', lw=0.6, zorder=2))
        if show:
            ax.text(x + c / 2, y + c / 2, str(k + 1), ha='center', va='center', fontsize=FS_LABEL,
                    color=TXT, zorder=3)

    # (a) input 8x8, pixel (r, q) belongs to sub-tensor (r % 2, q % 2)
    x0, y0 = 0.4, 1.2
    for r in range(8):
        for q in range(8):
            cell(x0 + q * c, y0 + (7 - r) * c, (r % 2) * 2 + (q % 2))
    for r in range(0, 8, 2):
        for q in range(0, 8, 2):
            ax.add_patch(Rectangle((x0 + q * c, y0 + (6 - r) * c), 2 * c, 2 * c, fc='none',
                                   ec=GREY, lw=0.5, zorder=3))
    label(ax, x0 + 4 * c, y0 - 0.12, '(a) Input, 8 × 8 (R);\none 2 × 2 block = pixels 1–4')

    # (b) four 4x4 sub-tensors
    xs = [4.25, 6.1, 4.25, 6.1]
    ys = [3.05, 3.05, 1.2, 1.2]
    for k in range(4):
        for r in range(4):
            for q in range(4):
                cell(xs[k] + q * c, ys[k] + (3 - r) * c, k, show=(r == 0 and q == 0))
        ax.text(xs[k] + 2 * c, ys[k] + 4 * c + 0.06, f'sub-tensor {k + 1}', ha='center',
                va='bottom', fontsize=FS_LABEL, color=TXT)
    arrow(ax, 3.4, 2.65, 4.1, 2.65)
    label(ax, 3.75, 2.75, 'split', va='bottom')
    label(ax, 5.8, y0 - 0.12, '(b) P² = 4 sub-tensors, 4 × 4 each (G);\nevery pixel kept once')

    # formula and note
    label(ax, 11.2, 4.75, 'pixel (u, v) of sub-tensor (i, j)\n= pixel (Pu + i, Pv + j) of the input',
          va='top')
    label(ax, 11.2, 3.85, 'On a real image, each sub-tensor is a slightly\nshifted copy of the whole object at half resolution',
          va='top')

    # (c) downsized 4x4, blended
    x2, y2 = 10.5, 1.2
    for r in range(4):
        for q in range(4):
            cell(x2 + q * c, y2 + (3 - r) * c, 0, show=False, color='#BFBFBF')
    arrow(ax, 8.15, 1.9, 10.3, 1.9)
    label(ax, 9.22, 2.0, 'instead: downsize\nthe input', va='bottom')
    label(ax, x2 + 2 * c, y2 - 0.12, '(c) Downsized, 4 × 4;\neach block blended into one pixel')
    style.save(fig, out)


def fig_lightaxis(out):
    W, H = 15.0, 4.6
    fig, ax = canvas(W, H)
    panel(ax, 0, 0, W, H, BLUE_BG)
    c = 0.3

    def fmap(x, y, hl_color, n=4):
        for r in range(n):
            for q in range(n):
                hl = (r == 1 and q == 2)
                ax.add_patch(Rectangle((x + q * c, y + r * c), c, c, fc=hl_color if hl else FEAT,
                                       ec='white', lw=0.5, zorder=2))

    # K stacked feature maps
    for k in range(3):
        fmap(1.25 + k * 0.28, 1.5 + (2 - k) * 0.28, '#FFC000')
    label(ax, 2.15, 3.8, 'image 1 … image K', va='bottom')
    label(ax, 2.15, 1.38, 'Stage feature maps of K images,\n(4K, C, h, w); highlighted:\nthe same cell in every image')

    arrow(ax, 3.3, 2.5, 4.05, 2.5)
    label(ax, 3.68, 2.6, 'reshape', va='bottom')

    # sequence of K tokens
    tokens(ax, 4.25, 2.4, 6, '#FFC000', s=0.2, gap=0.06)
    label(ax, 4.98, 2.25, 'one sequence of\nK tokens per cell:\n(4 · h · w, K, C)')

    module(ax, 6.35, 2.0, 1.85, 1.0, 'Light axis ×n', transformer=True)
    arrow(ax, 5.85, 2.5, 6.35, 2.5)
    arrow(ax, 8.2, 2.5, 8.7, 2.5)
    tokens(ax, 8.8, 2.4, 6, TOKEN_AFTER, s=0.2, gap=0.06)
    label(ax, 9.53, 2.25, 'same shape\n(4 · h · w, K, C)')

    arrow(ax, 10.45, 2.5, 11.2, 2.5)
    label(ax, 10.82, 2.6, 'reshape\nback', va='bottom')
    for k in range(3):
        fmap(11.45 + k * 0.28, 1.5 + (2 - k) * 0.28, TOKEN_AFTER)
    label(ax, 12.35, 1.38, 'Same stage feature maps,\nnow informed by all K lights,\n(4K, C, h, w)')
    style.save(fig, out)


def fig_fusion(out):
    W, H = 15.0, 8.0
    fig, ax = canvas(W, H)
    panel(ax, 0, 0, W, H, BLUE_BG)
    ys = {1: 6.75, 2: 5.45, 3: 4.15}
    shapes = {1: '96 × 64²', 2: '192 × 32²', 3: '384 × 16²'}
    outs = {1: '256 × 64²', 2: '256 × 32²', 3: '256 × 16²'}
    h = 0.62
    XP = 8.3   # top-down column
    for l in (1, 2, 3):
        y = ys[l]
        feature(ax, 0.2, y, 1.95, h, f'$B^{{({l})}}$  {shapes[l]}')
        module(ax, 2.45, y - 0.07, 1.75, h + 0.14, 'lateral 1×1\nconv + ReLU')
        arrow(ax, 2.15, y + h / 2, 2.45, y + h / 2)
        feature(ax, 4.55, y, 1.35, h, outs[l])
        arrow(ax, 4.2, y + h / 2, 4.55, y + h / 2)
        oplus(ax, XP, y + h / 2)
        arrow(ax, 5.9, y + h / 2, XP - 0.15, y + h / 2)
        module(ax, 8.85, y - 0.07, 1.3, h + 0.14, '3×3 conv\n+ ReLU')
        arrow(ax, XP + 0.15, y + h / 2, 8.85, y + h / 2)
    label(ax, XP, 7.55, 'top-down path (FPN)', va='bottom', color=GREY, size=FS_GROUP)
    # top-down arrows
    for lo, hi in ((3, 2), (2, 1)):
        arrow(ax, XP, ys[lo] + h / 2 + 0.15, XP, ys[hi] + h / 2 - 0.15)
        label(ax, XP - 0.12, (ys[lo] + ys[hi]) / 2 + h / 2, 'up ×2', ha='right', va='center')

    # coarse branch
    yb = 1.95
    feature(ax, 0.2, yb, 1.95, h, '$B^{(4)}$  768 × 8²')
    group(ax, 2.4, 1.0, 3.3, 2.2, 'Pyramid pooling module')
    for i, g in enumerate([1, 2, 3, 6]):
        gx, gy, gs = 2.58 + i * 0.8, 2.3, 0.55
        for r in range(g):
            for q in range(g):
                ax.add_patch(Rectangle((gx + q * gs / g, gy + r * gs / g), gs / g, gs / g,
                                       fc=FEAT, ec='white', lw=0.3, zorder=2))
        label(ax, gx + gs / 2, gy - 0.08, f'{g}×{g}')
    label(ax, 4.05, 1.8, 'avg-pool → 1×1 conv (256)\n→ upsample to 8×8')
    arrow(ax, 2.15, yb + h / 2, 2.4, yb + h / 2)
    ccx, ccw = 5.95, 1.35
    module(ax, ccx, 1.88, ccw, 0.76, 'concat\n1792 × 8²')
    arrow(ax, 5.7, 2.26, ccx, 2.26)
    line(ax, [1.12, 1.12, ccx + ccw / 2], [yb, 0.42, 0.42])
    arrow(ax, ccx + ccw / 2, 0.42, ccx + ccw / 2, 1.88)
    label(ax, 4.05, 0.5, '$B^{(4)}$ itself', va='bottom')
    # bottleneck, highlighted: the only path of the coarse branch
    bkw, bky, bkh = 1.45, 1.7, 1.12
    bkx = XP - bkw / 2
    module(ax, bkx, bky, bkw, bkh, 'bottleneck\n3×3 conv\n+ ReLU', edge=RED, ls='--', lw=0.9)
    marker(ax, bkx + bkw - MARKER_R, bky + bkh + 0.1 + MARKER_R, 4)
    arrow(ax, ccx + ccw, 2.26, bkx, 2.26)
    label(ax, XP, bky - 0.1, 'only path of the\ncoarse branch', color=RED)
    arrow(ax, XP, bky + bkh, XP, ys[3] + h / 2 - 0.15)
    label(ax, XP - 0.12, (bky + bkh + ys[3] + h / 2) / 2, 'up ×2', ha='right', va='center')

    # concat + final conv
    cx, cw, cy, ch = 10.55, 1.4, 4.45, 1.12
    module(ax, cx, cy, cw, ch, 'upsample\nall to 64²,\nconcat')
    for l in (1, 2, 3):
        arrow(ax, 10.15, ys[l] + h / 2, cx, cy + ch - 0.2 - (l - 1) * 0.25)
    arrow(ax, bkx + bkw, bky + 0.3, cx + 0.3, cy)
    label(ax, bkx + bkw + 0.15, bky + 0.2, '256 × 8²', ha='left', va='top')
    label(ax, cx + cw / 2 + 0.25, cy - 0.1, '1024 × 64²', ha='left')
    module(ax, 12.3, cy + ch / 2 - 0.38, 1.25, 0.76, '3×3 conv\n+ ReLU')
    arrow(ax, cx + cw, cy + ch / 2, 12.3, cy + ch / 2)
    feature(ax, 13.85, cy + ch / 2 - 0.31, 0.95, 0.62, 'Fused', '256 × 64²')
    arrow(ax, 13.55, cy + ch / 2, 13.85, cy + ch / 2)
    style.save(fig, out)


def fig_aggregation(out):
    """Light-axis aggregation for one pixel (zoom into Figure 3.10): two light-axis Transformers,
    the raw observations concatenated again in between, then PMA with a learned seed.
    Shapes from model.py: GLC_Upsample (259 -> 256), GLC_Aggregation (259 -> 384, then PMA)."""
    W, H = 15.0, 5.0
    fig, ax = canvas(W, H)
    panel(ax, 0, 0, W, H, BLUE_BG)
    ym, bh = 2.6, 1.05            # main line, module height
    s, gap = 0.2, 0.06            # token size and gap on the main line
    label(ax, 0.3, H - 0.2, 'Drawn for one pixel x; shapes are for all 2048 pixels.', ha='left')

    # input: the K tokens of one pixel
    x0 = 0.4
    tx = tokens(ax, x0, ym - s / 2, 5, FEAT, s=s, gap=gap)
    label(ax, (x0 + tx) / 2, ym + s / 2 + 0.15, 'K tokens of\none pixel x', va='bottom')
    label(ax, (x0 + tx) / 2, ym - s / 2 - 0.1, '(2048, K, 259):\nraw obs. (3)\n+ GLC (256)')

    # first light-axis Transformer
    l1x, lw_ = tx + 0.4, 1.5
    arrow(ax, tx + 0.1, ym, l1x, ym)
    module(ax, l1x, ym - bh / 2, lw_, bh, 'Light axis\n×1', transformer=True)
    t1 = l1x + lw_ + 0.4
    arrow(ax, l1x + lw_, ym, t1 - 0.1, ym)
    t1e = tokens(ax, t1, ym - s / 2, 5, FEAT, s=s, gap=gap)
    label(ax, (t1 + t1e) / 2, ym - s / 2 - 0.1, '(2048, K, 256)')

    # concat the raw observations again
    cx, cw, ch = t1e + 0.45, 1.05, 0.75
    arrow(ax, t1e + 0.1, ym, cx, ym)
    module(ax, cx, ym - ch / 2, cw, ch, 'concat')
    label(ax, cx + cw / 2, ym + ch / 2 + 0.1, '(2048, K, 259)', va='bottom')
    rw = 1.35
    feature(ax, cx + cw / 2 - rw / 2, 0.75, rw, 0.5, 'raw obs.', '(2048, K, 3)')
    arrow(ax, cx + cw / 2, 1.25, cx + cw / 2, ym - ch / 2)

    # second light-axis Transformer
    l2x = cx + cw + 0.4
    arrow(ax, cx + cw, ym, l2x, ym)
    module(ax, l2x, ym - bh / 2, lw_, bh, 'Light axis\n×2', transformer=True)

    # PMA: a learned seed attends to the K tokens and returns their weighted sum
    gx0, gx1, gy0, gy1 = l2x + lw_ + 0.35, 12.7, 1.2, 4.4
    group(ax, gx0, gy0, gx1 - gx0, gy1 - gy0, 'PMA (pooling by multi-head attention)')
    ps, pg = 0.25, 0.12
    px = gx0 + 0.3
    arrow(ax, l2x + lw_, ym, px - 0.08, ym)
    pe = tokens(ax, px, ym - ps / 2, 5, FEAT, s=ps, gap=pg)
    label(ax, (px + pe) / 2, ym - ps / 2 - 0.1, 'K tokens\n(2048, K, 384)')
    sx = (px + pe) / 2 - ps / 2
    sy = ym + 1.15
    ax.add_patch(Rectangle((sx, sy), ps, ps, fc=TOKEN_HL, ec='white', lw=0.3, zorder=3))
    label(ax, sx + ps + 0.15, sy + ps / 2, 'learned seed S\n(the query)', ha='left', va='center')
    for i in range(5):
        tcx = px + i * (ps + pg) + ps / 2
        line(ax, [sx + ps / 2, tcx], [sy, ym + ps / 2])
    label(ax, pe - 0.02, ym + 0.62, 'weights\n$\\alpha_1$ … $\\alpha_K$', ha='left', va='center')

    # output: one vector per pixel
    ox = 13.8
    arrow(ax, pe + 0.1, ym, ox - 0.08, ym)
    tokens(ax, ox, ym - ps / 2, 1, TOKEN_AFTER, s=ps)
    label(ax, ox + ps / 2, ym + ps / 2 + 0.15, 'weighted sum,\none per pixel', va='bottom')
    label(ax, ox + ps / 2, ym - ps / 2 - 0.1, '(2048, 384)')
    style.save(fig, out)


FIGS = {'overview': fig_overview, 'encoder': fig_encoder, 'decoder': fig_decoder,
        'split': fig_split, 'lightaxis': fig_lightaxis, 'fusion': fig_fusion,
        'aggregation': fig_aggregation}

if __name__ == '__main__':
    samples, outdir = sys.argv[1:3]
    only = sys.argv[3:] or list(FIGS)
    os.makedirs(outdir, exist_ok=True)
    t = load_thumbs(samples)
    for name in only:
        f = FIGS[name]
        path = os.path.join(outdir, f'fig_sdmunips_{name}.pdf')
        f(t, path) if name in ('overview', 'encoder', 'decoder') else f(path)
    sys.exit(style.finish())
