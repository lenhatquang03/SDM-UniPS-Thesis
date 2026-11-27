"""Drawing primitives for architecture and data-flow diagrams (thesis/FORMAT_RULES.md, 9.2).

Every diagram in the thesis is built from these, in centimetres on a canvas of the final printed
size, so boxes, arrows, markers and labels look the same in every chapter. Colours and sizes are
the SDM-UniPS Fig. 2 palette and the type scale of style.py; do not restyle them per figure.

    from diagram import *            # canvas, module, feature, label, arrow, group, marker, ...
    fig, ax = canvas(15.0, 5.0)
    panel(ax, 0, 0, 15.0, 5.0, GREEN_BG)
    module(ax, 1.0, 2.0, 1.6, 0.9, 'Light axis\n×1', transformer=True)
    style.save(fig, 'out.pdf')       # checks the layout, then saves
    sys.exit(style.finish())         # status 1 if any figure has a layout problem
"""
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

import style
from style import FS_GROUP, FS_LABEL, FS_MARKER, FS_NAME  # noqa: F401

style.apply()

__all__ = ['GREEN_BG', 'BLUE_BG', 'FEAT', 'TOKEN_AFTER', 'TOKEN_HL', 'RED', 'GREY', 'ARROW', 'TXT',
           'LS', 'MARKER_R', 'LINE', 'canvas', 'panel', 'module', 'feature', 'label', 'arrow',
           'line', 'group', 'marker', 'oplus', 'thumb', 'stack', 'tokens', 'Rectangle',
           'FS_NAME', 'FS_LABEL', 'FS_GROUP', 'FS_MARKER']

GREEN_BG = '#EAF4E2'
BLUE_BG = '#E8EEF5'
FEAT = '#70AD47'
TOKEN_AFTER = '#F4B183'
TOKEN_HL = '#FFC000'   # highlighted token / cell
RED = '#C00000'
GREY = '#7F7F7F'
ARROW = '#595959'
TXT = '#262626'
LS = 1.15          # line spacing of multi-line labels
MARKER_R = 0.19    # cm
LINE = 0.27        # cm, height of one FS_NAME line at LS


# ---------------------------------------------------------------- primitives
def canvas(w_cm, h_cm):
    """A figure of w x h cm whose data coordinates are centimetres (origin bottom left)."""
    fig = plt.figure(figsize=(w_cm * style.CM, h_cm * style.CM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w_cm)
    ax.set_ylim(0, h_cm)
    ax.set_aspect('equal')
    ax.axis('off')
    return fig, ax


def panel(ax, x, y, w, h, color):
    ax.add_patch(Rectangle((x, y), w, h, fc=color, ec='none', zorder=0))


def module(ax, x, y, w, h, name, transformer=False, edge=GREY, ls='-', lw=0.6):
    """White rounded box, thin grey outline; 'Transformer' in red below the name."""
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=0.12',
                                fc='white', ec=edge, lw=lw, ls=ls, zorder=2))
    if transformer:
        n = name.count('\n') + 1
        block = n * LINE + 0.05 + 0.23                 # name lines, gap, 'Transformer'
        top = y + h / 2 + block / 2
        ax.text(x + w / 2, top - n * LINE / 2, name, ha='center', va='center', fontsize=FS_NAME,
                color=TXT, zorder=3, linespacing=LS)
        ax.text(x + w / 2, top - block + 0.115, 'Transformer', ha='center', va='center',
                fontsize=FS_LABEL, color=RED, zorder=3)
    else:
        ax.text(x + w / 2, y + h / 2, name, ha='center', va='center', fontsize=FS_NAME,
                color=TXT, zorder=3, linespacing=LS)


def feature(ax, x, y, w, h, name, shape=None):
    """Solid green feature box, white text; the shape in brackets below it."""
    ax.add_patch(Rectangle((x, y), w, h, fc=FEAT, ec='none', zorder=2))
    ax.text(x + w / 2, y + h / 2, name, ha='center', va='center', fontsize=FS_NAME,
            color='white', zorder=3, linespacing=LS)
    if shape:
        label(ax, x + w / 2, y - 0.1, shape)


def label(ax, x, y, text, ha='center', va='top', color=TXT, size=FS_LABEL):
    ax.text(x, y, text, ha=ha, va=va, fontsize=size, color=color, zorder=3, linespacing=LS)


def arrow(ax, x0, y0, x1, y1, dashed=False, conn=None):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle='-|>', mutation_scale=6,
                                 lw=0.6, color=ARROW, ls='--' if dashed else '-',
                                 connectionstyle=conn or 'arc3', zorder=1, shrinkA=0,
                                 shrinkB=0))


def line(ax, xs, ys):
    ax.plot(xs, ys, color=ARROW, lw=0.6, zorder=1, solid_capstyle='butt')


def group(ax, x, y, w, h, name, n=None):
    """Dashed grey group; title above its top-left corner, marker (if any) above its top-right."""
    ax.add_patch(Rectangle((x, y), w, h, fc='none', ec=GREY, lw=0.6, ls=(0, (3, 2)), zorder=1))
    ax.text(x + 0.05, y + h + 0.1, name, ha='left', va='bottom', fontsize=FS_GROUP, color=GREY,
            linespacing=LS)
    if n is not None:
        marker(ax, x + w - MARKER_R, y + h + 0.1 + MARKER_R, n)


def marker(ax, x, y, n):
    ax.add_patch(Circle((x, y), MARKER_R, fc='white', ec=RED, lw=0.7, zorder=4))
    ax.text(x, y - 0.005, str(n), ha='center', va='center', fontsize=FS_MARKER, color=RED,
            fontweight='bold', zorder=5)


def oplus(ax, x, y, r=0.15):
    ax.add_patch(Circle((x, y), r, fc='white', ec=ARROW, lw=0.6, zorder=3))
    ax.plot([x - 0.1, x + 0.1], [y, y], color=ARROW, lw=0.6, zorder=4)
    ax.plot([x, x], [y - 0.1, y + 0.1], color=ARROW, lw=0.6, zorder=4)


def thumb(ax, img, x, y, s, cmap=None):
    ax.imshow(img, extent=(x, x + s, y, y + s), cmap=cmap, vmin=0, vmax=1, zorder=2,
              interpolation='lanczos')
    ax.add_patch(Rectangle((x, y), s, s, fc='none', ec=GREY, lw=0.3, zorder=3))


def stack(ax, imgs, x, y, s, dx=0.12, dy=0.12):
    """K images drawn as a small offset stack, last on top; (x, y) is the back image's corner."""
    for i, im in enumerate(imgs):
        thumb(ax, im, x + i * dx, y - i * dy, s)


def tokens(ax, x, y, n, color, s=0.17, gap=0.05):
    for i in range(n):
        ax.add_patch(Rectangle((x + i * (s + gap), y), s, s, fc=color, ec='white', lw=0.3,
                               zorder=3))
    return x + n * (s + gap) - gap     # right end
