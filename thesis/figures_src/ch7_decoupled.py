"""Chapter 7 (decoupled context/query decoder, Model D and Model D + WESS-IW) figures.

Usage:  python ch7_decoupled.py RUNS_DIR OUT_DIR

  fig_d_attention.pdf   Figure 7.1: which pixels attend to which in one layer of the spatial-axis
                        communication, symbols only (thesis/drafts/REVISION_RULES.md 3a.3: real
                        shapes go in Decoupled Decoder Integration). (a) B1: one drawn set S, every
                        drawn pixel attends to every drawn pixel. (b) decoupled decoder: context set
                        U attends to U; each query attends to U and to itself; U never attends to Q.
                        Drawn for 6 pixels in (a), 5 context pixels and 4 queries in (b).
  fig_d_decoder.pdf     Figure 7.2: data journey of one training step through the decoupled
                        decoder, L = 2, with the real shapes of one training sample.
  fig_d_objects.pdf     v1 Figure 7.3, removed in the concise version (not generated): per-object DiLiGenT MAE difference at K = 16, Model D - B1,
                        Model D + WESS-IW - B1 (hatched, as B2-IW in Figure 5.7) and B2 (tau 1,
                        lam 1) - B1, +- one paired SE over 10 trials (RUNS_DIR/<run>/diligent_eval/
                        diligent_eval.jsonl; runs modelX, modelZ, modelB2_ctrl_lam1), as Figure 6.4.
  fig_d_rules.pdf       Figure 7.3 (v1 7.4): per-object DiLiGenT MAE difference at K = 16 of the two decided
                        comparisons: Model D + WESS-IW - Model D (gain rule) and Model D + WESS-IW -
                        Model D + shuffled WESS-IW (placement rule; run modelZshuf_ess), +- paired SE.

Sources: sdm_unips/modules/model/model.py (_decode_decoupled: Q_l = MAB_l(Q_{l-1}, U_{l-1}) with the
query's own key, U_l = SAB_l(U_{l-1})) and transformer.py (MultiHeadSelfAttentionBlock.
forward_cross_self: key set = U plus the query itself) on branch modelZ-decoupled.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import style  # noqa: E402
from diagram import *  # noqa: E402,F401,F403

ATT_ALPHA = 0.55       # filled cell = the row pixel attends to the column pixel


def matrix(ax, x0, y0, c, rows, cols, attends):
    """Attention pattern: rows are query tokens (top row first), columns key/value tokens.

    rows / cols: list of token colours; attends(i, j) -> bool.
    """
    nr, nc = len(rows), len(cols)
    top = y0 + nr * c
    for i in range(nr):
        for j in range(nc):
            on = attends(i, j)
            ax.add_patch(Rectangle((x0 + j * c, top - (i + 1) * c), c, c,
                                   fc=GREY if on else 'white', alpha=ATT_ALPHA if on else 1.0,
                                   ec='none', zorder=2))
            ax.add_patch(Rectangle((x0 + j * c, top - (i + 1) * c), c, c, fc='none', ec=GREY,
                                   lw=0.3, zorder=3))
    t = 0.8 * c
    for i, col in enumerate(rows):          # row tokens, left of the matrix
        ax.add_patch(Rectangle((x0 - 0.1 - t, top - (i + 1) * c + (c - t) / 2), t, t, fc=col,
                               ec='white', lw=0.3, zorder=3))
    for j, col in enumerate(cols):          # column tokens, above the matrix
        ax.add_patch(Rectangle((x0 + j * c + (c - t) / 2, top + 0.1), t, t, fc=col, ec='white',
                               lw=0.3, zorder=3))
    return top, x0 - 0.1 - t, top + 0.1 + t


def fig_attention(out):
    W, H = 15.0, 5.0
    fig, ax = canvas(W, H)
    panel(ax, 0, 0, W, H, BLUE_BG)

    # ---- (a) B1: one drawn set S of m pixels, all attend to all
    label(ax, 0.3, H - 0.25, '(a) B1', ha='left')
    n, c, x0, y0 = 6, 0.4, 2.9, 1.15
    S = [FEAT] * n
    top, xl, ytok = matrix(ax, x0, y0, c, S, S, lambda i, j: True)
    label(ax, xl - 0.12, top - n * c / 2, 'attending:\ndrawn set $S$\n($m$ pixels)', ha='right',
          va='center')
    label(ax, x0 + n * c / 2, ytok + 0.1, 'attended to: drawn set $S$', va='bottom')
    label(ax, x0 + n * c / 2, y0 - 0.15, 'loss on all $m$ pixels')

    # legend, bottom left
    ly = 0.35
    ax.add_patch(Rectangle((0.3, ly - 0.1), 0.2, 0.2, fc=GREY, alpha=ATT_ALPHA, ec=GREY, lw=0.3))
    label(ax, 0.6, ly, 'row pixel attends to column pixel', ha='left', va='center')
    ax.add_patch(Rectangle((5.3, ly - 0.1), 0.2, 0.2, fc='white', ec=GREY, lw=0.3))
    label(ax, 5.6, ly, 'no attention', ha='left', va='center')

    # ---- (b) decoupled decoder: context set U (uniform) and query set Q (sampler)
    label(ax, 7.4, H - 0.25, '(b) Decoupled decoder', ha='left')
    nu, nq, c, x0, y0 = 5, 4, 0.32, 10.6, 0.95
    rows = [FEAT] * nu + [TOKEN_AFTER] * nq
    cols = [FEAT] * nu + [TOKEN_AFTER] * nq

    def attends(i, j):
        if i < nu:                      # context pixel: attends to the context set only
            return j < nu
        return j < nu or j == i         # query: context set and itself, never another query

    top, xl, ytok = matrix(ax, x0, y0, c, rows, cols, attends)
    nt = nu + nq
    # block boundaries
    ax.plot([x0 + nu * c] * 2, [y0, top], color=ARROW, lw=0.6, zorder=4)
    ax.plot([x0, x0 + nt * c], [top - nu * c] * 2, color=ARROW, lw=0.6, zorder=4)
    label(ax, xl - 0.12, top - 0.12, 'attending:', ha='right', va='top')
    label(ax, xl - 0.12, top - nu * c / 2, 'context set $U$\n(uniform)', ha='right', va='center')
    label(ax, xl - 0.12, top - nu * c - nq * c / 2, 'query set $Q$\n(sampler $p$)', ha='right',
          va='center')
    label(ax, x0 + nu * c / 2, ytok + 0.1, '$U$', va='bottom')
    label(ax, x0 + nu * c + nq * c / 2, ytok + 0.1, '$Q$', va='bottom')
    label(ax, x0 + nt * c / 2, ytok + 0.45, 'attended to:', va='bottom')
    label(ax, x0 + nt * c / 2, y0 - 0.15, 'loss on $Q$ only')

    style.save(fig, out)


def fig_decoder(out):
    """Data journey of one training step through the decoupled decoder, L = 2, with the real
    shapes of one training sample of K images at 512 x 512 (they replace v1's tensor-shape
    section, removed in the concise version)."""
    W, H = 15.0, 6.0
    fig, ax = canvas(W, H)
    panel(ax, 0, 0, W, H, BLUE_BG)
    yt, yb = 3.85, 1.55            # context lane, query lane
    bh, fh, fw = 1.0, 0.7, 0.9     # module height, feature height, feature width

    # two draws
    dw = 1.75
    module(ax, 0.3, yt - bh / 2, dw, bh, 'Uniform draw\n$m_U$ = 2048')
    module(ax, 0.3, yb - bh / 2, dw, bh, 'Sampler $p$\n$m$ = 2048')
    label(ax, 0.3 + dw / 2, yt - bh / 2 - 0.1, 'context set $U$')
    label(ax, 0.3 + dw / 2, yb - bh / 2 - 0.1, 'query set $Q$')

    # shared light-axis aggregation (one box spanning both lanes)
    lx, lw = 0.3 + dw + 0.3, 1.65
    module(ax, lx, yb - bh / 2, lw, yt - yb + bh,
           'Light-axis\naggregation\n(per pixel)')
    label(ax, lx + lw / 2, yb - bh / 2 - 0.1, 'input\n(2048, K, 259)\nper set')
    arrow(ax, 0.3 + dw, yt, lx, yt)
    arrow(ax, 0.3 + dw, yb, lx, yb)

    # light-axis outputs
    fx = lx + lw + 0.35
    feature(ax, fx, yt - fh / 2, fw, fh, '$U^{(0)}$')
    label(ax, fx + fw / 2, yt + fh / 2 + 0.1, '(2048, 384)', va='bottom')
    feature(ax, fx, yb - fh / 2, fw, fh, '$Q^{(0)}$', shape='(2048, 384)')
    arrow(ax, lx + lw, yt, fx, yt)
    arrow(ax, lx + lw, yb, fx, yb)

    # spatial-axis communication, decoupled (marker 3)
    mw = 1.75
    x1 = fx + fw + 0.6
    module(ax, x1, yt - bh / 2, mw, bh, 'Context\nself-attention')
    label(ax, x1 + mw / 2, yt + bh / 2 + 0.1, '(2048, 2048)', va='bottom')
    module(ax, x1, yb - bh / 2, mw, bh, 'Query\nattention')
    arrow(ax, fx + fw, yt, x1, yt)
    arrow(ax, fx + fw, yb, x1, yb)
    arrow(ax, fx + fw / 2, yt - fh / 2, x1 + 0.3, yb + bh / 2)             # queries read U^(0)
    xs = x1 + mw - 0.35                                                    # same block, layer 1
    ax.plot([xs, xs], [yb + bh / 2, yt - bh / 2], color=GREY, lw=0.6, ls=(0, (3, 2)), zorder=1)
    label(ax, xs + 0.1, (yt + yb) / 2, 'same\nweights', ha='left', va='center')
    ux = x1 + mw + 0.4
    feature(ax, ux, yt - fh / 2, fw, fh, '$U^{(1)}$')
    label(ax, ux + fw / 2, yt + fh / 2 + 0.1, '(2048, 384)', va='bottom')
    feature(ax, ux, yb - fh / 2, fw, fh, '$Q^{(1)}$', shape='(2048, 384)')
    arrow(ax, x1 + mw, yt, ux, yt)
    arrow(ax, x1 + mw, yb, ux, yb)
    x2 = ux + fw + 0.4
    module(ax, x2, yb - bh / 2, mw, bh, 'Query\nattention')
    arrow(ax, ux + fw, yb, x2, yb)
    arrow(ax, ux + fw / 2, yt - fh / 2, x2 + 0.3, yb + bh / 2)             # queries read U^(1)
    label(ax, x2 + mw / 2, yt, '$U^{(2)}$\nnot computed', va='center', color=GREY)
    label(ax, x1 + mw / 2, yb - bh / 2 - 0.1, 'layer 1\n(2048, 2049)')
    label(ax, x2 + mw / 2, yb - bh / 2 - 0.1, 'layer 2\n(2048, 2049)')
    gx0, gx1 = x1 - 0.2, x2 + mw + 0.2
    gy0, gy1 = yb - bh / 2 - 0.85, yt + bh / 2 + 0.55
    group(ax, gx0, gy0, gx1 - gx0, gy1 - gy0, 'Spatial-axis communication, decoupled', n=3)

    # head and loss
    hx = gx1 + 0.25
    hw = 1.35
    module(ax, hx, yb - bh / 2, hw, bh, 'Prediction\nhead')
    arrow(ax, x2 + mw, yb, hx, yb)
    lsx = hx + hw + 0.25
    module(ax, lsx, yb - bh / 2, W - 0.3 - lsx, bh, 'Loss $L_{\\mathrm{D}}$\nweights $w_i$')
    arrow(ax, hx + hw, yb, lsx, yb)
    label(ax, hx + hw / 2, yb - bh / 2 - 0.1, '(2048, 3)')
    label(ax, lsx + (W - 0.3 - lsx) / 2, yb - bh / 2 - 0.1, 'scalar')

    style.save(fig, out)


def fig_d_objects(runs, out):
    """Figure 7.3: per-object Model D - B1, Model D + WESS-IW - B1, noise reference - B1, K = 16."""
    import numpy as np
    import matplotlib.pyplot as plt
    from ch4_wtconv import load_diligent, OBJECTS as DOBJ, DELTA
    b1 = load_diligent(runs, 'modelB1_wtconv')
    cd, cb = style.MODEL_COLORS['D'], style.MODEL_COLORS['B1']
    arms = [('Model D − B1', load_diligent(runs, 'modelX'), cd, None, 1.0),
            ('Model D + WESS-IW − B1', load_diligent(runs, 'modelZ'), cd, '////', 1.0),
            ('B2 ($\\tau$ = 1, $\\lambda$ = 1) − B1, noise reference',
             load_diligent(runs, 'modelB2_ctrl_lam1'), cb, None, 0.6)]
    fig, ax = plt.subplots(figsize=(style.FULL_W, 5.8 * style.CM), constrained_layout=True)
    x = np.arange(len(DOBJ))
    w = 0.27
    ax.axhspan(-DELTA, DELTA, color=style.SERIES[4], alpha=0.18, lw=0, label='noise threshold ±0.08°')
    ax.axhline(0, color=style.TEXT_GREY, lw=0.6)
    for i, (name, d, col, hatch, alpha) in enumerate(arms):
        m, se = [], []
        for o in DOBJ:
            diff = [d[(16, o, t)] - b1[(16, o, t)] for t in range(10)]
            m.append(np.mean(diff))
            se.append(np.std(diff, ddof=1) / np.sqrt(len(diff)))
        ax.bar(x + (i - 1) * w, m, w, yerr=se, label=name, alpha=alpha,
               color='white' if hatch else col, edgecolor=col, hatch=hatch, lw=0.8 if hatch else 0,
               error_kw=dict(lw=0.6, capsize=1.2, ecolor=style.TEXT_GREY))
    ax.set_xticks(x)
    ax.set_xticklabels([o.capitalize() for o in DOBJ])
    ax.set_ylabel('MAE difference (°)')
    ax.xaxis.grid(False)
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, ncol=2, loc='lower center', bbox_to_anchor=(0.5, 1.0))
    style.save(fig, out)


def fig_d_rules(runs, out):
    """Figure 7.4: per-object differences of the gain rule and the placement rule at K = 16."""
    import numpy as np
    import matplotlib.pyplot as plt
    from ch4_wtconv import load_diligent, OBJECTS as DOBJ, DELTA
    z = load_diligent(runs, 'modelZ')
    cd = style.MODEL_COLORS['D']
    arms = [('Model D + WESS-IW − Model D', load_diligent(runs, 'modelX'), 1.0),
            ('Model D + WESS-IW − Model D + shuffled WESS-IW', load_diligent(runs, 'modelZshuf_ess'), 0.45)]
    fig, ax = plt.subplots(figsize=(style.FULL_W, 5.6 * style.CM), constrained_layout=True)
    x = np.arange(len(DOBJ))
    w = 0.38
    ax.axhspan(-DELTA, DELTA, color=style.SERIES[4], alpha=0.18, lw=0, label='noise threshold ±0.08°')
    ax.axhline(0, color=style.TEXT_GREY, lw=0.6)
    for i, (name, d, alpha) in enumerate(arms):
        m, se = [], []
        for o in DOBJ:
            diff = [z[(16, o, t)] - d[(16, o, t)] for t in range(10)]
            m.append(np.mean(diff))
            se.append(np.std(diff, ddof=1) / np.sqrt(len(diff)))
        ax.bar(x + (i - 0.5) * w, m, w, yerr=se, color=cd, alpha=alpha, label=name,
               error_kw=dict(lw=0.6, capsize=1.5, ecolor=style.TEXT_GREY))
    ax.set_xticks(x)
    ax.set_xticklabels([o.capitalize() for o in DOBJ])
    ax.set_ylabel('MAE difference (°)')
    ax.xaxis.grid(False)
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, ncol=2, loc='lower center', bbox_to_anchor=(0.5, 1.0))
    style.save(fig, out)


def main():
    runs, out_dir = sys.argv[1], sys.argv[-1]
    os.makedirs(out_dir, exist_ok=True)
    fig_attention(os.path.join(out_dir, 'fig_d_attention.pdf'))
    fig_decoder(os.path.join(out_dir, 'fig_d_decoder.pdf'))
    fig_d_rules(runs, os.path.join(out_dir, 'fig_d_rules.pdf'))
    sys.exit(style.finish())


if __name__ == '__main__':
    main()
