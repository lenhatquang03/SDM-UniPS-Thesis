"""Template for a new thesis figure script. Copy it, rename it, keep its structure.

Usage:  python figure_template.py OUT_DIR

What every figure script does (thesis/FORMAT_RULES.md, section 9):
  1. draws at the final printed size: canvas(15.0, h) for full width, canvas(7.3, h) for half;
  2. uses only the primitives of diagram.py and the constants of style.py (fonts, sizes,
     colours): no fontsize=, no colour hex codes, no font names in the script itself;
  3. saves every figure with style.save(fig, path), which runs the layout check (no text may
     touch a box edge, an arrow, another text or an image) before writing the file;
  4. ends with sys.exit(style.finish()), so the script fails when a figure is not clean;
  5. is registered in thesis/tools/make_figures.sh (JOBS), which is the only way figures reach
     thesis/manuscript/Figure/ (check_build.py warns about a figure no script produces).

Diagrams are saved as PDF; image grids and photographs as PNG (style.save(..., dpi=300)).
This template's outputs (fig_template_*.pdf) are examples and are not part of the thesis.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import style  # noqa: E402
from diagram import *  # noqa: E402,F401,F403


def fig_template_diagram(out):
    """A small data-flow diagram: feature -> Transformer module -> feature, one modification point."""
    W, H = 15.0, 3.2
    fig, ax = canvas(W, H)
    panel(ax, 0, 0, W, H, GREEN_BG)                 # green: main pipeline; BLUE_BG: a sub-module
    ym, bh = 1.6, 1.05                              # centre line, module height
    feature(ax, 0.4, ym - 0.3, 1.6, 0.6, 'Input', '(K, 3, 512, 512)')
    group(ax, 2.6, 0.45, 4.4, 2.35, 'Example group', n=1)          # marker above the top-right corner
    module(ax, 2.8, ym - bh / 2, 1.8, bh, 'Light axis\n×1', transformer=True)
    arrow(ax, 2.0, ym, 2.8, ym)
    module(ax, 5.0, ym - bh / 2, 1.8, bh, 'Pooling')
    arrow(ax, 4.6, ym, 5.0, ym)
    feature(ax, 7.6, ym - 0.3, 1.6, 0.6, 'Output', '(K, 384)')
    arrow(ax, 6.8, ym, 7.6, ym)
    label(ax, 12.1, ym, 'Labels are 7 pt, names 7.5 pt (style.py);\nboxes are sized to their text.',
          ha='center', va='center')
    style.save(fig, out)


def fig_template_plot(out):
    """A line plot in the thesis palette: series colours in style.SERIES order, units on the axes."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(style.HALF_W, 5.0 * style.CM), constrained_layout=True)
    x = np.arange(1, 11)
    for i, name in enumerate(['Model A', 'Model B1']):
        ax.plot(x, 12 - np.log(x) * (1 + 0.2 * i), color=style.SERIES[i], lw=1.0, label=name)
    ax.set_xlabel('epoch')
    ax.set_ylabel('MAE (°)')
    ax.legend(frameon=False)
    style.save(fig, out)


if __name__ == '__main__':
    outdir = sys.argv[1]
    os.makedirs(outdir, exist_ok=True)
    fig_template_diagram(os.path.join(outdir, 'fig_template_diagram.pdf'))
    fig_template_plot(os.path.join(outdir, 'fig_template_plot.pdf'))
    sys.exit(style.finish())
