"""Shared figure style for the thesis (rules: thesis/FORMAT_RULES.md, section Figures)."""
import matplotlib as mpl
import matplotlib.font_manager as fm
import numpy as np

CM = 1 / 2.54
FULL_W = 15.0 * CM   # full text width
HALF_W = 7.3 * CM

# Type scale, in pt at the printed size (figures are drawn at their final width, never scaled).
FS_NAME = 7.5    # names inside module and feature boxes
FS_LABEL = 7.0   # shapes under boxes, annotations, axis and grid labels, legends
FS_GROUP = 7.0   # titles of dashed groups (grey)
FS_MARKER = 6.5  # number inside a red modification marker

# Plot series colours, in order. A model keeps its colour in every figure.
SERIES = ['#70AD47', '#ED7D31', '#4472C4', '#C00000', '#7F7F7F']
# Fixed with the first results plot (Chapter 4, 2026-11-29); use these in every later figure.
MODEL_COLORS = {'Model A': SERIES[4], 'B1': SERIES[0], 'B2': SERIES[1], 'C': SERIES[2],
                'D': SERIES[3]}   # Model D added with Chapter 7 (2026-12-06)

TEXT_GREY = '#404040'


def _register_env_fonts():
    """Arial comes from conda-forge `mscorefonts` in the thesis env ($CONDA_PREFIX/fonts)."""
    import glob
    import os
    import sys
    for f in glob.glob(os.path.join(sys.prefix, 'fonts', '*.ttf')):
        try:
            fm.fontManager.addfont(f)
        except Exception:
            pass


def apply():
    _register_env_fonts()
    names = {f.name for f in fm.fontManager.ttflist}
    family = 'Arial' if 'Arial' in names else ('Helvetica' if 'Helvetica' in names else 'DejaVu Sans')
    mpl.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': [family],
        'font.size': FS_LABEL,
        'axes.titlesize': FS_LABEL,
        'axes.labelsize': FS_LABEL,
        'xtick.labelsize': FS_LABEL,
        'ytick.labelsize': FS_LABEL,
        'legend.fontsize': FS_LABEL,
        # math ($B^{(1)}$, $\mathcal{F}$) in the same sans-serif as the labels
        'mathtext.fontset': 'custom',
        'mathtext.rm': family,
        'mathtext.it': family + ':italic',
        'mathtext.bf': family + ':bold',
        'mathtext.cal': family + ':italic',   # never the 'cursive' default (Comic Sans)
        'mathtext.sf': family,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.grid': True,
        'grid.color': '#D9D9D9',
        'savefig.dpi': 300,
        'pdf.fonttype': 42,
    })


def text_size(text, size=FS_NAME, linespacing=1.15):
    """Printed width and height of a label, in cm, so a box can be sized before drawing it:
    a box needs at least the text width + 0.15 cm and the text height + 0.07 cm."""
    import matplotlib.pyplot as plt
    apply()
    fig = plt.figure(figsize=(4, 4))
    t = fig.text(0, 0, text, fontsize=size, linespacing=linespacing)
    fig.canvas.draw()
    bb = t.get_window_extent(fig.canvas.get_renderer())
    plt.close(fig)
    return bb.width / fig.dpi * 2.54, bb.height / fig.dpi * 2.54


# ---------------------------------------------------------------- layout check
PROBLEMS = {}     # figure file -> list of layout problems, filled by save()


def _texts(fig, ax):
    """Every visible, non-empty text of one axes: annotations, axis labels, title, tick labels."""
    out = list(ax.texts) + [ax.xaxis.label, ax.yaxis.label, ax.title]
    if ax.axison:                      # tick labels that are drawn: inside the axis limits
        (x0, x1), (y0, y1) = sorted(ax.get_xlim()), sorted(ax.get_ylim())
        out += [t for t in ax.get_xticklabels() if x0 <= t.get_position()[0] <= x1]
        out += [t for t in ax.get_yticklabels() if y0 <= t.get_position()[1] <= y1]
    return [t for t in out if t.get_visible() and t.get_text().strip()]


def check_layout(fig, name, padx=2.0, pady=1.0, gap=1.0, clear=0.5):
    """Report text that touches anything it should not, in pt at the printed size.

    Scans every axes of the figure. A text may sit fully inside a box, with `padx` pt to spare
    left and right and `pady` pt above and below (the line box already carries some space); it
    may not cross a box edge, overlap another text, an image, a token square or a marker circle,
    come within `gap` pt of a shape it is not inside, come within `clear` pt of an arrow or a
    line, or leave the figure. Returns the list of problems (empty = clean).
    """
    from matplotlib.patches import Circle, FancyArrowPatch
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    k = 72.0 / fig.dpi                      # display units -> pt
    W, H = fig.bbox.width, fig.bbox.height

    def box(bb, grow=0.0, growy=None):
        gx = grow / k
        gy = (grow if growy is None else growy) / k
        return (bb.x0 - gx, bb.y0 - gy, bb.x1 + gx, bb.y1 + gy)

    def inter(a, b):
        return min(a[2], b[2]) - max(a[0], b[0]) > 0 and min(a[3], b[3]) - max(a[1], b[1]) > 0

    def inside(a, b):
        return a[0] >= b[0] and a[1] >= b[1] and a[2] <= b[2] and a[3] <= b[3]

    texts, shapes, paths = [], [], []
    for t in fig.texts:
        if t.get_visible() and t.get_text().strip():
            texts.append((t, box(t.get_window_extent(r))))
    for ax in fig.axes:
        texts += [(t, box(t.get_window_extent(r))) for t in _texts(fig, ax)]
        for p in ax.patches:
            if isinstance(p, FancyArrowPatch):      # get_path() is in data coordinates
                for poly in p.get_path().to_polygons(closed_only=False):
                    paths.append(ax.transData.transform(poly))
                continue
            b = box(p.get_window_extent(r))
            if (b[2] - b[0]) * (b[3] - b[1]) > 0.8 * W * H:
                continue                          # background panel
            shapes.append((p, b))
        for im in ax.images:
            shapes.append((im, box(im.get_window_extent(r))))
        for ln in ax.lines:
            if ln.get_color() != 'none' and ln.get_visible():
                paths.append(ax.transData.transform(ln.get_xydata()))
    label = lambda t: repr(t.get_text().replace('\n', ' ')[:28])
    problems = []

    # figure bounds
    for t, b in texts:
        if b[0] < 0 or b[1] < 0 or b[2] > W or b[3] > H:
            problems.append(f'{label(t)} leaves the figure')

    # text vs text
    for i, (t1, b1) in enumerate(texts):
        for t2, b2 in texts[i + 1:]:
            if inter(b1, b2) and not (inside(b1, b2) or inside(b2, b1)):
                problems.append(f'{label(t1)} overlaps text {label(t2)}')

    # text vs closed shapes (boxes, groups, tokens, markers) and images
    for t, b in texts:
        tb = box(t.get_window_extent(r), grow=padx, growy=pady)
        near = box(t.get_window_extent(r), grow=gap)
        for p, pb in shapes:
            if not inter(b, pb):
                if inter(near, pb):
                    problems.append(f'{label(t)} is closer than {gap} pt to a {type(p).__name__}')
                continue
            small = (pb[2] - pb[0]) < (b[2] - b[0]) or isinstance(p, Circle)
            if isinstance(p, Circle) and inside(b, pb):
                continue                      # the marker's own number
            if small or not inside(tb, pb):
                problems.append(f'{label(t)} crosses a {type(p).__name__} edge')

    # text vs arrows and lines: sample the drawn path every 0.5 pt
    for t, b in texts:
        grown = box(t.get_window_extent(r), grow=clear)
        for pts in paths:
            dense = []
            for a, c in zip(pts[:-1], pts[1:]):
                n = max(int(np.hypot(*(c - a)) * k / 0.5), 1)
                dense.append(a + (c - a) * np.linspace(0, 1, n + 1)[:, None])
            q = np.concatenate(dense) if dense else np.asarray(pts)
            if len(q) and np.any((q[:, 0] > grown[0]) & (q[:, 0] < grown[2]) &
                                 (q[:, 1] > grown[1]) & (q[:, 1] < grown[3])):
                problems.append(f'{label(t)} is crossed by an arrow or line')
                break
    problems = list(dict.fromkeys(problems))
    print(f'[layout] {name}: ' + ('clean' if not problems else f'{len(problems)} problem(s)'))
    for p in problems:
        print('   -', p)
    return problems


def save(fig, out, dpi=None):
    """Check the layout, then save. Every figure script saves through this, never fig.savefig."""
    import os
    import matplotlib.pyplot as plt
    PROBLEMS[os.path.basename(out)] = check_layout(fig, os.path.basename(out))
    fig.savefig(out, dpi=dpi or mpl.rcParams['savefig.dpi'])
    plt.close(fig)
    print('wrote', out)


def finish():
    """Exit status for a figure script: 1 if any saved figure has a layout problem."""
    bad = [k for k, v in PROBLEMS.items() if v]
    print(f'[layout] {len(PROBLEMS)} figure(s), {len(bad)} with problems' + (f': {", ".join(bad)}' if bad else ''))
    return 1 if bad else 0
