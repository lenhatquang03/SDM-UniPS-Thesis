"""Figures for Chapter 2 (Background and Literature Review).

Usage:  python ch2_background.py DILIGENT_PMSDATA OUT_DIR

fig_photometric_stereo.pdf   (a) normal, light and view direction at a surface point;
                             (b) one DiLiGenT object under four of its 96 lights and its
                             ground-truth normal map. The lights are the most extreme ones in
                             light_directions.txt (smallest / largest x, largest y, largest z).
fig_transformer_block.pdf    (a) the Transformer block with the normalization before each part
                             (ViT); (b) which tokens self- and cross-attention read.
Images are tone-mapped for display only, as in dataset_examples.py.
"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import style  # noqa: E402
from dataset_examples import normal_rgb, read, tonemap  # noqa: E402
from diagram import *  # noqa: E402,F401,F403

OBJECT = 'cat'


def load_object(pms, name):
    """Four images under lights from the left, right, top and front, and the normal map."""
    d = os.path.join(pms, f'{name}PNG')
    L = np.loadtxt(os.path.join(d, 'light_directions.txt'))      # x right, y up, z to the camera
    files = [x.strip() for x in open(os.path.join(d, 'filenames.txt')) if x.strip()]
    m = read(os.path.join(d, 'mask.png'))
    m = (m[..., 0] if m.ndim == 3 else m) / m.max()
    ys, xs = np.where(m > 0.5)
    side = max(np.ptp(ys), np.ptp(xs)) + 24
    y0 = int(np.clip((ys.min() + ys.max() - side) // 2, 0, m.shape[0] - side))
    x0 = int(np.clip((xs.min() + xs.max() - side) // 2, 0, m.shape[1] - side))

    def crop(a):
        return np.clip(cv2.resize(a[y0:y0 + side, x0:x0 + side].astype(np.float32), (400, 400),
                                  interpolation=cv2.INTER_AREA), 0, 1)
    picks = [np.argmin(L[:, 0]), np.argmax(L[:, 0]), np.argmax(L[:, 1]), np.argmax(L[:, 2])]
    imgs = [crop(tonemap(read(os.path.join(d, files[k])) / 65535.0, m)) for k in picks]
    nrm = read(os.path.join(d, 'Normal_gt.png'))
    nrm = nrm / (65535.0 if nrm.max() > 255 else 255.0)
    return imgs, crop(normal_rgb(nrm, m))


def fig_photometric_stereo(pms, out):
    W, H = 15.0, 3.75
    fig, ax = canvas(W, H)
    # (a) geometry: a bump seen from above by the camera
    px, py = 2.0, 1.45                                   # the surface point
    slope = np.deg2rad(20)                               # the normal leans 20 deg to the right
    r = 3.2
    cx, cy = px - r * np.sin(slope), py - r * np.cos(slope)
    t = np.deg2rad(np.linspace(-12, 47, 80))
    line(ax, cx + r * np.sin(t), cy + r * np.cos(t))

    def ray(deg, length):
        a = np.deg2rad(deg)
        return px + length * np.sin(a), py + length * np.cos(a)
    for deg, name, dx, dy, ha in [(0, 'view $v$\n(camera)', 0.0, 0.08, 'center'),
                                  (20, 'normal $n$', 0.08, 0.08, 'left'),
                                  (65, 'light $l$', 0.1, 0.05, 'left')]:
        x, y = ray(deg, 1.5)
        arrow(ax, px, py, x, y)
        label(ax, x + dx, y + dy, name, ha=ha, va='bottom' if deg < 60 else 'center')
    ta = np.deg2rad(np.linspace(20, 65, 30))
    line(ax, px + 0.75 * np.sin(ta), py + 0.75 * np.cos(ta))
    x, y = ray(42.5, 0.98)
    label(ax, x, y, '$\\theta$', va='center')
    label(ax, 1.0, 0.78, 'surface', va='center')
    label(ax, 2.2, 0.27, '(a) Directions at a surface point', va='center')
    # (b) real images and the normal map
    imgs, nrm = load_object(pms, OBJECT)
    names = ['light from\nthe left', 'light from\nthe right', 'light from\nabove',
             'light from\nthe front', 'normal map']
    s, gap, x0 = 1.95, 0.1, 4.75
    y0 = 1.4
    for i, (im, name) in enumerate(zip(imgs + [nrm], names)):
        x = x0 + i * (s + gap)
        thumb(ax, im, x, y0, s)
        label(ax, x + s / 2, y0 - 0.1, name)
    label(ax, x0 + (5 * s + 4 * gap) / 2, 0.27,
          '(b) One object under different lights, and its normal map', va='center')
    style.save(fig, out)


def fig_transformer_block(out):
    W, H = 15.0, 3.9
    fig, ax = canvas(W, H)
    panel(ax, 0, 0.5, 10.6, H - 0.5, BLUE_BG)
    ym, h, ht = 2.45, 0.62, 0.78
    feature(ax, 0.15, ym - ht / 2, 1.05, ht, 'Tokens\n$X$')
    module(ax, 1.6, ym - h / 2, 1.5, h, 'LayerNorm')
    module(ax, 4.15, ym - 0.45, 1.55, 0.9, 'Multi-head\nattention')
    oplus(ax, 6.1, ym)
    module(ax, 6.55, ym - h / 2, 1.5, h, 'LayerNorm')
    module(ax, 8.35, ym - h / 2, 0.8, h, 'MLP')
    oplus(ax, 9.4, ym)
    label(ax, 10.14, ym, 'output', va='center')
    for x0, x1 in [(1.2, 1.6), (3.1, 4.15), (5.7, 5.95), (6.25, 6.55), (8.05, 8.35), (9.15, 9.25),
                   (9.55, 9.75)]:
        arrow(ax, x0, ym, x1, ym)
    label(ax, 3.6, ym + 0.1, 'queries', va='bottom')
    yr = 3.3                                              # residual connections
    for x0, x1 in [(1.4, 6.1), (6.4, 9.4)]:
        line(ax, [x0, x0, x1], [ym, yr, yr])
        arrow(ax, x1, yr, x1, ym + 0.15)
        label(ax, (x0 + x1) / 2, yr + 0.06, 'residual', va='bottom')
    feature(ax, 4.4, 0.65, 1.05, ht, 'Tokens\n$Y$')
    arrow(ax, 4.925, 0.65 + ht, 4.925, ym - 0.45)
    label(ax, 5.05, 1.72, 'keys, values', ha='left', va='center')
    label(ax, 5.3, 0.22, '(a) Transformer block', va='center')

    # (b) which tokens one query reads
    panel(ax, 10.75, 0.5, 4.25, H - 0.5, BLUE_BG)
    s, gap = 0.2, 0.16

    def reads(yq, n_q, n_k, q_name, k_name, k_color, title):
        xc = 13.55
        yk = yq - 0.72
        xq = xc - (n_q * (s + gap) - gap) / 2
        xk = xc - (n_k * (s + gap) - gap) / 2
        tokens(ax, xq, yq, n_q, FEAT, s=s, gap=gap)
        tokens(ax, xk, yk, n_k, k_color, s=s, gap=gap)
        j = n_q // 2
        ax.add_patch(Rectangle((xq + j * (s + gap), yq), s, s, fc=TOKEN_HL, ec='white', lw=0.3,
                               zorder=4))
        for i in range(n_k):
            xt = xq + j * (s + gap) + s / 2                # lines meet below one arrowhead
            line(ax, [xk + i * (s + gap) + s / 2, xt], [yk + s, yq - 0.16])
        arrow(ax, xt, yq - 0.2, xt, yq)
        label(ax, 10.9, yq + s / 2, q_name, ha='left', va='center')
        label(ax, 10.9, yk + s / 2, k_name, ha='left', va='center')
        label(ax, xc, yq + s + 0.08, title, va='bottom')
    reads(3.13, 5, 5, 'queries $X$', 'tokens $X$', FEAT, 'self-attention')
    reads(1.5, 5, 7, 'queries $X$', 'tokens $Y$', TOKEN_AFTER, 'cross-attention')
    label(ax, 12.87, 0.22, '(b) Tokens read by one query', va='center')
    style.save(fig, out)


if __name__ == '__main__':
    pms, outdir = sys.argv[1:3]
    os.makedirs(outdir, exist_ok=True)
    fig_photometric_stereo(pms, os.path.join(outdir, 'fig_photometric_stereo.pdf'))
    fig_transformer_block(os.path.join(outdir, 'fig_transformer_block.pdf'))
    sys.exit(style.finish())
