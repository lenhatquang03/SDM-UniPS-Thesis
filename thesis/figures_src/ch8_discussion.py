"""Chapter 8 (discussion) figures.

Usage:  python ch8_discussion.py RUNS_DIR OUT_DIR

  fig_all_transfer.pdf  Figure 8.1: for each of the twelve runs other than B1, the difference from B1
                        in synthetic test MAE (x; RUNS_DIR/<run>/logs/eval.jsonl, test_summary)
                        against the paired difference from B1 on DiLiGenT (y, +- one paired SE over
                        100 trials; RUNS_DIR/<run>/diligent_eval/diligent_eval.jsonl), at K = 4 (a)
                        and K = 16 (b).

Colour = model family (style.MODEL_COLORS); white fill = importance weights (as the hatched bars of
Figures 5.5 and 7.3).
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import style  # noqa: E402

REF = 'modelB1_wtconv'
# label, run, family, marker, filled, alpha
ARMS = [
    ('Model A', 'modelA', 'Model A', 'o', True, 1.0),
    ('B2 ($\\tau$ = 1, $\\lambda$ = 1), noise reference', 'modelB2_ctrl_lam1', 'B1', 'o', True, 0.6),
    ('B2', 'modelB2_wess', 'B2', 'o', True, 1.0),
    ('B2 ($\\tau$ = 2, $\\lambda$ = 0.25)', 'modelB2_tau2', 'B2', '^', True, 1.0),
    ('B2 ($\\tau$ = 1, $\\lambda$ = 0)', 'modelB2_lam0', 'B2', 'D', True, 1.0),
    ('B2 ($\\tau$ = 0.5, $\\lambda$ = 0.25)', 'modelB2_tau05', 'B2', 'v', True, 1.0),
    ('B2-IW', 'modelB2_iw', 'B2', 'o', False, 1.0),
    ('Model C', 'modelC_uniform', 'C', 'o', True, 1.0),
    ('Model C + WESS', 'modelC_wess', 'C', 's', True, 1.0),
    ('Model D', 'modelX', 'D', 'o', True, 1.0),
    ('Model D + WESS-IW', 'modelZ', 'D', 'o', False, 1.0),
    ('Model D + shuffled WESS-IW', 'modelZshuf_ess', 'D', 's', False, 1.0),
]


def test_mae(runs, session):
    with open(os.path.join(runs, session, 'logs', 'eval.jsonl')) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return [r for r in rows if r.get('kind') == 'test_summary'][-1]['test_mae_deg']


def fig_all_transfer(runs, out):
    import matplotlib.pyplot as plt
    from ch4_wtconv import load_diligent, DELTA
    b1, b1_test = load_diligent(runs, REF), test_mae(runs, REF)
    fig, axes = plt.subplots(1, 2, figsize=(style.FULL_W, 8.2 * style.CM), sharey=True,
                             constrained_layout=True)
    for ax, K, tag in zip(axes, (4, 16), 'ab'):
        band = ax.axhspan(-DELTA, DELTA, color=style.SERIES[4], alpha=0.18, lw=0,
                          label='noise threshold ±0.08°')
        ax.axhline(0, color=style.TEXT_GREY, lw=0.6)
        ax.axvline(0, color=style.TEXT_GREY, lw=0.6)
        handles = [band]
        for name, run, fam, mk, filled, alpha in ARMS:
            d = load_diligent(runs, run)
            keys = sorted(k for k in b1 if k[0] == K)
            diff = np.array([d[k] - b1[k] for k in keys])
            assert len(diff) == 100
            col = style.MODEL_COLORS[fam]
            x, y = test_mae(runs, run) - b1_test, diff.mean()
            ax.errorbar(x, y, yerr=diff.std(ddof=1) / 10, fmt='none', ecolor=col, alpha=alpha,
                        elinewidth=0.6, capsize=1.2, zorder=3)
            h, = ax.plot([x], [y], ls='none', marker=mk, ms=4.5, mec=col, mew=0.9, alpha=alpha,
                         mfc=col if filled else 'white', label=name, zorder=4)
            handles.append(h)
        z = load_diligent(runs, 'modelZ')      # name the one run below zero in both panels
        zx = test_mae(runs, 'modelZ') - b1_test
        zy = np.mean([z[k] - b1[k] for k in b1 if k[0] == K])
        ax.text(zx + 0.018, zy - (0.09 if K == 4 else 0.14), 'Model D + WESS-IW', color=style.MODEL_COLORS['D'],
                ha='left', va='center')
        ax.set_title(f'({tag}) $K$ = {K}')
        ax.set_xlabel('synthetic test MAE, difference from B1 (°)')
        ax.set_axisbelow(True)
    axes[0].set_ylabel('DiLiGenT MAE, difference from B1 (°)')
    fig.legend(handles=handles, frameon=False, ncol=3, loc='outside upper center')
    style.save(fig, out)


if __name__ == '__main__':
    runs_dir, out_dir = sys.argv[1], sys.argv[-1]
    os.makedirs(out_dir, exist_ok=True)
    fig_all_transfer(runs_dir, os.path.join(out_dir, 'fig_all_transfer.pdf'))
    sys.exit(style.finish())
