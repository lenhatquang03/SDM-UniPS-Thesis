"""Chapter 4 (B1, wavelet convolution) figures.

Usage:  python ch4_wtconv.py OUT_DIR

  fig_wtconv.pdf       Figure 4.1: one WTConv layer, drawn with two levels, symbols only
                       (thesis/drafts/REVISION_RULES.md 3a.3: real shapes go in Backbone Integration).
  fig_b1_backbone.pdf  Figure 4.2: the ConvNeXt-T backbone of B1 and one block of stage 1, where
                       WTConv replaces the 7x7 depthwise convolution; shapes per canonical tensor.
  fig_b1_objects.pdf   Figure 4.3: per-object paired MAE difference against Model A on DiLiGenT at
                       K = 16, for B1 and B2 (tau = 1, lambda = 1), with paired SE over 10 trials.

Usage of the plot: python ch4_wtconv.py RUNS_DIR OUT_DIR, where RUNS_DIR holds modelA/,
modelB1_wtconv/ and modelB2_ctrl_lam1/, each with diligent_eval/diligent_eval.jsonl
(one record per object, K and trial; trials share their seeds across runs).

Sources: modules/model/wtconv.py and modules/model/convnext.py on branch modelB-wtconv
(Haar analysis by stride-2 conv, 5x5 depthwise kernel per sub-band with a gain initialised at
0.1, cascade on the raw LL, synthesis by transposed conv, 5x5 base conv with gain 1.0; stages
(3, 3, 9, 3) blocks, dims (96, 192, 384, 768), block = dwconv -> LayerNorm -> Linear(C, 4C) ->
GELU -> Linear(4C, C) -> layer scale -> residual add).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import style  # noqa: E402
from diagram import *  # noqa: E402,F401,F403

SQ, SG = 0.56, 0.04          # sub-band square and gap


def bands(ax, x, yc, filtered):
    """Four sub-bands as a 2 x 2 grid centred on yc; LL bottom left. Green before filtering,
    orange after. Returns the centre of the LL square."""
    names = [['HL', 'HH'], ['LL', 'LH']]          # top row, bottom row
    y0 = yc - SQ - SG / 2
    for r in range(2):
        for q in range(2):
            sx, sy = x + q * (SQ + SG), y0 + (1 - r) * (SQ + SG)
            if filtered:
                ax.add_patch(Rectangle((sx, sy), SQ, SQ, fc=TOKEN_AFTER, ec='none', zorder=2))
                label(ax, sx + SQ / 2, sy + SQ / 2, names[r][q], va='center')
            else:
                feature(ax, sx, sy, SQ, SQ, names[r][q])
    return x + SQ / 2, y0 + SQ / 2


def fig_wtconv(out):
    W, H = 15.0, 6.3
    fig, ax = canvas(W, H)
    panel(ax, 0, 0, W, H, BLUE_BG)
    y1, y2, yb = 3.4, 1.2, 5.5          # level 1, level 2, base convolution
    mh, gw = 0.62, 2 * SQ + SG          # module height, width of a sub-band grid
    dww, dwh = 2.2, 0.82                # depthwise module

    # input
    feature(ax, 0.2, y1 - 0.3, 1.1, 0.6, 'Input x', '(C, H, W)')

    # level 1
    label(ax, 2.27, y1 + mh / 2 + 0.1, 'level 1', va='bottom', color=GREY, size=FS_GROUP)
    module(ax, 1.65, y1 - mh / 2, 1.25, mh, 'Haar WT\nstride 2')
    arrow(ax, 1.3, y1, 1.65, y1)
    llx, lly = bands(ax, 3.25, y1, False)
    label(ax, 3.25 + gw / 2, y1 + SQ + SG / 2 + 0.08, '(C, 4, H/2, W/2)', va='bottom')
    arrow(ax, 2.9, y1, 3.25, y1)
    module(ax, 4.75, y1 - dwh / 2, dww, dwh, '5×5 depthwise\nper band, gain $s_1$')
    arrow(ax, 3.25 + gw, y1, 4.75, y1)
    bands(ax, 7.3, y1, True)
    arrow(ax, 4.75 + dww, y1, 7.3, y1)
    xa = 11.4                                       # where level 2 is added to the LL band
    oplus(ax, xa, y1)
    arrow(ax, 7.3 + gw, y1, xa - 0.15, y1)
    module(ax, 11.8, y1 - mh / 2, 1.05, mh, 'inverse\nWT')
    arrow(ax, xa + 0.15, y1, 11.8, y1)
    xo = 13.25                                       # final sum with the base convolution
    oplus(ax, xo, y1)
    arrow(ax, 12.85, y1, xo - 0.15, y1)
    feature(ax, 13.6, y1 - 0.3, 1.2, 0.6, 'Output y', '(C, H, W)')
    arrow(ax, xo + 0.15, y1, 13.6, y1)

    # level 2: the raw (unfiltered) LL band of level 1 is split again
    line(ax, [llx, llx], [lly - SQ / 2, y2])
    label(ax, llx - 0.1, (lly - SQ / 2 + y2) / 2, 'raw LL', ha='right', va='center')
    label(ax, 4.47, y2 + mh / 2 + 0.1, 'level 2', va='bottom', color=GREY, size=FS_GROUP)
    module(ax, 3.85, y2 - mh / 2, 1.25, mh, 'Haar WT\nstride 2')
    arrow(ax, llx, y2, 3.85, y2)
    bands(ax, 5.45, y2, False)
    label(ax, 5.45 + gw / 2, y2 + SQ + SG / 2 + 0.08, '(C, 4, H/4, W/4)', va='bottom')
    arrow(ax, 5.1, y2, 5.45, y2)
    module(ax, 6.95, y2 - dwh / 2, dww, dwh, '5×5 depthwise\nper band, gain $s_2$')
    arrow(ax, 5.45 + gw, y2, 6.95, y2)
    bands(ax, 9.5, y2, True)
    arrow(ax, 6.95 + dww, y2, 9.5, y2)
    module(ax, xa - 0.525, y2 - mh / 2, 1.05, mh, 'inverse\nWT')
    arrow(ax, 9.5 + gw, y2, xa - 0.525, y2)
    arrow(ax, xa, y2 + mh / 2, xa, y1 - 0.15)
    label(ax, xa + 0.12, (y2 + mh / 2 + y1 - 0.15) / 2, 'added to the\nLL band', ha='left',
          va='center')

    # base convolution at full resolution
    line(ax, [0.75, 0.75], [y1 + 0.3, yb])
    module(ax, 5.0, yb - 0.3, 4.2, 0.6, 'base 5×5 depthwise conv, gain $s_0$')
    arrow(ax, 0.75, yb, 5.0, yb)
    line(ax, [9.2, xo], [yb, yb])
    arrow(ax, xo, yb, xo, y1 + 0.15)
    style.save(fig, out)


def fig_b1_backbone(out):
    W, H = 15.0, 4.9
    fig, ax = canvas(W, H)
    panel(ax, 0, 0, W, H, BLUE_BG)

    # top: the backbone, one canonical tensor
    yt, h = 4.3, 0.62
    x = 0.3
    feature(ax, x, yt - h / 2, 1.4, h, 'Canonical\ntensor', '(4, 256, 256)')
    x += 1.4
    items = [('stem', 0.85, None), ('stage 1\n3 blocks', 1.2, '(96, 64, 64)'), ('down', 0.85, None),
             ('stage 2\n3 blocks', 1.2, '(192, 32, 32)'), ('down', 0.85, None),
             ('stage 3\n9 blocks', 1.2, '(384, 16, 16)'), ('down', 0.85, None),
             ('stage 4\n3 blocks', 1.2, '(768, 8, 8)')]
    s1 = None
    for name, w, shape in items:
        arrow(ax, x, yt, x + 0.35, yt)
        x += 0.35
        module(ax, x, yt - h / 2, w, h, name)
        if shape:
            label(ax, x + w / 2, yt - h / 2 - 0.1, shape)
        if name.startswith('stage 1'):
            s1 = x + w / 2
        x += w

    # bottom: one block of stage 1
    gx, gy, gw, gh = 0.3, 0.35, 14.4, 2.2
    group(ax, gx, gy, gw, gh, 'one block of stage 1')
    arrow(ax, s1, yt - h / 2 - 0.42, s1, gy + gh, dashed=True)
    yb = 1.3
    feature(ax, 0.5, yb - 0.3, 1.1, 0.6, 'Input', '(96, 64, 64)')
    wx, ww, wh = 2.0, 2.65, 0.66
    module(ax, wx, yb - wh / 2, ww, wh, 'WTConv\n(was 7×7 depthwise)', edge=RED, ls='--', lw=0.9)
    marker(ax, wx + ww - MARKER_R, yb + wh / 2 + 0.1 + MARKER_R, 1)
    label(ax, wx + ww / 2, yb - wh / 2 - 0.1, '(96, 64, 64)')
    arrow(ax, 1.6, yb, wx, yb)
    seq = [('LayerNorm', 1.5, None), ('1×1 conv\n96→384', 1.3, '(384, 64, 64)'), ('GELU', 0.95, None),
           ('1×1 conv\n384→96', 1.3, None), ('layer\nscale', 0.85, None)]
    x = wx + ww
    for name, w, shape in seq:
        arrow(ax, x, yb, x + 0.35, yb)
        x += 0.35
        module(ax, x, yb - wh / 2, w, wh, name)
        if shape:
            label(ax, x + w / 2, yb - wh / 2 - 0.1, shape)
        x += w
    xo = x + 0.45
    oplus(ax, xo, yb)
    arrow(ax, x, yb, xo - 0.15, yb)
    feature(ax, xo + 0.45, yb - 0.3, 1.1, 0.6, 'Output', '(96, 64, 64)')
    arrow(ax, xo + 0.15, yb, xo + 0.45, yb)
    # residual connection
    line(ax, [1.05, 1.05, xo], [yb + 0.3, 2.2, 2.2])
    arrow(ax, xo, 2.2, xo, yb + 0.15)
    label(ax, 7.6, 2.28, 'residual', va='bottom')
    style.save(fig, out)


OBJECTS = ['ball', 'bear', 'buddha', 'cat', 'cow', 'goblet', 'harvest', 'pot1', 'pot2', 'reading']
DELTA = 0.08      # DiLiGenT noise threshold, Chapter 3 Evaluation Protocol


def load_diligent(runs, session):
    import json
    path = os.path.join(runs, session, 'diligent_eval', 'diligent_eval.jsonl')
    out = {}
    with open(path) as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                out[(r['K'], r['objname'], r['trial'])] = r['mae_deg']
    return out


def fig_b1_objects(runs, out):
    import matplotlib.pyplot as plt
    import numpy as np
    a = load_diligent(runs, 'modelA')
    arms = [('B1', load_diligent(runs, 'modelB1_wtconv'), style.MODEL_COLORS['B1']),
            ('B2 ($\\tau$ = 1, $\\lambda$ = 1)', load_diligent(runs, 'modelB2_ctrl_lam1'),
             style.MODEL_COLORS['B2'])]
    fig, ax = plt.subplots(figsize=(style.FULL_W, 5.6 * style.CM), constrained_layout=True)
    x = np.arange(len(OBJECTS))
    w = 0.38
    ax.axhspan(-DELTA, DELTA, color=style.SERIES[4], alpha=0.18, lw=0, label='noise threshold ±0.08°')
    ax.axhline(0, color=style.TEXT_GREY, lw=0.6)
    for i, (name, d, col) in enumerate(arms):
        m, se = [], []
        for o in OBJECTS:
            diff = [d[(16, o, t)] - a[(16, o, t)] for t in range(10)]
            m.append(np.mean(diff))
            se.append(np.std(diff, ddof=1) / np.sqrt(len(diff)))
        ax.bar(x + (i - 0.5) * w, m, w, yerr=se, color=col, label=name + ' − Model A',
               error_kw=dict(lw=0.6, capsize=1.5, ecolor=style.TEXT_GREY))
    ax.set_xticks(x)
    ax.set_xticklabels([o.capitalize() for o in OBJECTS])
    ax.set_ylabel('MAE difference (°)')
    ax.xaxis.grid(False)
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, ncol=3, loc='lower center', bbox_to_anchor=(0.5, 1.0))
    style.save(fig, out)


if __name__ == '__main__':
    runs = sys.argv[1] if len(sys.argv) > 2 else None
    outdir = sys.argv[-1]
    os.makedirs(outdir, exist_ok=True)
    fig_wtconv(os.path.join(outdir, 'fig_wtconv.pdf'))
    fig_b1_backbone(os.path.join(outdir, 'fig_b1_backbone.pdf'))
    if runs:
        fig_b1_objects(runs, os.path.join(outdir, 'fig_b1_objects.pdf'))
    sys.exit(style.finish())
