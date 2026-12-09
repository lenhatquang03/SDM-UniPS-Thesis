"""Figure for Chapter 1 (Introduction).

Usage:  python ch1_introduction.py OUT_DIR

fig_model_overview.pdf   how the models of the thesis build on each other: what each one changes,
                         the research question it answers and the chapter that describes it.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import style  # noqa: E402
from diagram import *  # noqa: E402,F401,F403


def fig_model_overview(out):
    W, H = 15.0, 4.9
    fig, ax = canvas(W, H)
    panel(ax, 0, 0, W, H, GREEN_BG)
    h, ym = 0.6, 2.55

    def box(x, y, w, name, note=None):
        module(ax, x, y - h / 2, w, h, name)
        if note:
            label(ax, x + w / 2, y - h / 2 - 0.08, note)

    box(0.2, ym, 1.7, 'SDM-UniPS')
    box(3.1, ym, 1.4, 'Model A', 'Chapter 3')
    box(6.0, ym, 1.0, 'B1', 'Question 1\nChapter 4')
    arrow(ax, 1.9, ym, 3.1, ym)
    label(ax, 2.5, ym + 0.08, 'corrected\nnetwork', va='bottom')
    arrow(ax, 4.5, ym, 6.0, ym)
    label(ax, 5.25, ym + 0.08, 'wavelet\nconvolutions', va='bottom')

    xb, x1, w1, x2, w2 = 7.35, 9.8, 1.35, 11.8, 3.0         # branch line, first and second column
    rows = [(4.1, 'B2', 'draw by wavelet\nenergy (WESS)', 'Question 2, Chapter 5', None),
            (ym, 'Model C', 'context from the\nfeature map', 'Question 3, Chapter 6',
             'Model C + WESS'),
            (1.0, 'Model D', 'decoupled\ndecoder', 'Question 4, Chapter 7', 'Model D + WESS-IW')]
    line(ax, [7.0, xb], [ym, ym])
    line(ax, [xb, xb], [rows[-1][0], rows[0][0]])
    for y, name, change, note, second in rows:
        arrow(ax, xb, y, x1, y)
        label(ax, (xb + x1) / 2, y + 0.08, change, va='bottom')
        box(x1, y, w1, name)
        if second:
            arrow(ax, x1 + w1, y, x2, y)
            box(x2, y, w2, second)
            label(ax, (x1 + x2 + w2) / 2, y - h / 2 - 0.08, note)
        else:
            label(ax, x1 + w1 / 2, y - h / 2 - 0.08, note)
    style.save(fig, out)


if __name__ == '__main__':
    outdir = sys.argv[1]
    os.makedirs(outdir, exist_ok=True)
    fig_model_overview(os.path.join(outdir, 'fig_model_overview.pdf'))
    sys.exit(style.finish())
