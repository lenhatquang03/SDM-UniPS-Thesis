"""Example figures for Section 3.1 (Datasets).

Usage:  python dataset_examples.py SAMPLES_DIR DILIGENT_PMSDATA OUT_DIR

SAMPLES_DIR holds files extracted from the training datasets:
  hdlong/cam_0000{1,2,3}/   mannequin-head-001@1K-Leopard_skin-diffuse
  merlmix/cam_0000{1,4,7}/  KitchenPot@gold-metallic-paint3
  polarps/<placement>/...   blob05@bottle-050 (two placements)
Renders are tone-mapped for display only: divided by the 99.5th percentile of the
foreground, clipped to [0, 1], gamma 1/2.2, background masked to black. Normal maps are shown as (n + 1) / 2.
Every grid goes through style.save (layout check); the script exits 1 if one is not clean.
Normally run through thesis/tools/make_figures.sh.
"""
import os
import sys

os.environ.setdefault('OPENCV_IO_ENABLE_OPENEXR', '1')
import cv2
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import style  # noqa: E402

style.apply()


def read(path):
    a = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if a is None:
        raise FileNotFoundError(path)
    if a.ndim == 3:
        a = cv2.cvtColor(a, cv2.COLOR_BGR2RGB)
    return a.astype(np.float32)


def tonemap(img, mask=None, pct=99.5):
    """Display only. With a mask, the background is set to black, as in the training input."""
    img = np.clip(img, 0, None)
    ref = img[mask > 0.5] if mask is not None else img
    s = np.percentile(ref, pct) + 1e-12
    out = np.clip(img / s, 0, 1) ** (1 / 2.2)
    if mask is not None:
        out = out * (mask[..., None] > 0.5) if out.ndim == 3 else out * (mask > 0.5)
    return out


def normal_rgb(enc, mask):
    """enc is already (n + 1) / 2 in [0, 1]; black background."""
    return np.clip(enc, 0, 1) * (mask[..., None] > 0.5)


def grid(images, col_labels, row_labels, out, width=style.FULL_W, label_rows=None):
    nr, nc = len(images), len(images[0])
    h, w = images[0][0].shape[:2]
    cell = width / (nc + 0.25)
    fig_h = cell * h / w * nr + 0.55 * style.CM
    fig = plt.figure(figsize=(width, fig_h))
    left = 0.25 * cell / width
    bottom = 0.55 * style.CM / fig_h
    cw = (1 - left) / nc
    ch = (1 - bottom) / nr
    for r in range(nr):
        for c in range(nc):
            ax = fig.add_axes([left + c * cw + 0.004, bottom + (nr - 1 - r) * ch + 0.004,
                               cw - 0.008, ch - 0.008])
            im = images[r][c]
            ax.imshow(im, cmap='gray' if im.ndim == 2 else None, vmin=0, vmax=1,
                      interpolation='lanczos')
            ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            for s in ax.spines.values():
                s.set_visible(False)
            if c == 0:
                ax.set_ylabel(row_labels[r], color=style.TEXT_GREY)
            if r == nr - 1:
                ax.set_xlabel(col_labels[c], color=style.TEXT_GREY, labelpad=3)
    style.save(fig, out, dpi=300)


def synthetic_fig(root, cams, out):
    cols = ['Mask', 'Normal (camera frame)', 'Directional light', 'Point light', 'Environment light']
    rows, labels = [], []
    for cam in cams:
        d = os.path.join(root, cam)
        m = read(os.path.join(d, 'binary_mask.exr'))
        if m.ndim == 3:
            m = m[..., 0]
        rows.append([
            np.clip(m, 0, 1),
            normal_rgb(read(os.path.join(d, 'local_normal.exr')), m),
            tonemap(read(os.path.join(d, 'dir_light_00001.exr')), m),
            tonemap(read(os.path.join(d, 'point_light_00001.exr')), m),
            tonemap(read(os.path.join(d, 'env_light_00001.exr')), m),
        ])
        labels.append(cam.replace('cam_', 'Camera ').replace('0000', ''))
    grid(rows, cols, labels, out)


def polarps_fig(root, out):
    placements = sorted(os.listdir(root))
    lights = ['light-01', 'light-09', 'light-17', 'light-25']
    rows, labels = [], []
    for i, p in enumerate(placements):
        d = os.path.join(root, p)
        enc = read(os.path.join(d, 'normal.exr'))
        n = enc * 2 - 1
        m = (np.linalg.norm(n, axis=2) > 0.5).astype(np.float32)
        mat = [x for x in os.listdir(d) if os.path.isdir(os.path.join(d, x))][0]
        row = [normal_rgb(enc, m)]
        for l in lights:
            row.append(tonemap(read(os.path.join(d, mat, l, 'S0.exr')), m))
        rows.append(row)
        labels.append(f'Placement {i + 1}')
    grid(rows, ['Ground-truth normal'] + [l.replace('light-', 'Light ') for l in lights],
         labels, out)


def diligent_fig(pms, objects, out):
    imgs, nrms, cols = [], [], []
    for o in objects:
        d = os.path.join(pms, f'{o}PNG')
        L = np.loadtxt(os.path.join(d, 'light_directions.txt'))
        names = [x.strip() for x in open(os.path.join(d, 'filenames.txt')) if x.strip()]
        k = int(np.argmax(L[:, 2]))  # most frontal light
        img = read(os.path.join(d, names[k])) / 65535.0
        m = read(os.path.join(d, 'mask.png'))
        m = (m[..., 0] if m.ndim == 3 else m) / m.max()
        gt = [x for x in os.listdir(d) if x.lower() == 'normal_gt.png'][0]
        nrm = read(os.path.join(d, gt)) / (65535.0 if read(os.path.join(d, gt)).max() > 255 else 255.0)
        ys, xs = np.where(m > 0.5)
        pad = 12
        y0, y1 = max(ys.min() - pad, 0), min(ys.max() + pad, m.shape[0])
        x0, x1 = max(xs.min() - pad, 0), min(xs.max() + pad, m.shape[1])
        side = max(y1 - y0, x1 - x0)
        cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
        y0, x0 = max(cy - side // 2, 0), max(cx - side // 2, 0)
        sl = (slice(y0, y0 + side), slice(x0, x0 + side))
        imgs.append(tonemap(img, m)[sl])
        nrms.append(normal_rgb(nrm, m)[sl])
        cols.append(o.capitalize() if o != 'pot2' else 'Pot2')
    # equal cell size: resize crops to a common square
    S = 256
    imgs = [cv2.resize(x, (S, S), interpolation=cv2.INTER_AREA) for x in imgs]
    nrms = [cv2.resize(x, (S, S), interpolation=cv2.INTER_AREA) for x in nrms]
    grid([imgs, nrms], cols, ['Input image', 'Ground-truth normal'], out)


if __name__ == '__main__':
    samples, pms, outdir = sys.argv[1:4]
    os.makedirs(outdir, exist_ok=True)
    synthetic_fig(os.path.join(samples, 'hdlong'), ['cam_00001', 'cam_00002', 'cam_00003'],
                  os.path.join(outdir, 'fig_data_hdlong.png'))
    synthetic_fig(os.path.join(samples, 'merlmix'), ['cam_00001', 'cam_00004', 'cam_00007'],
                  os.path.join(outdir, 'fig_data_merlmix.png'))
    polarps_fig(os.path.join(samples, 'polarps'), os.path.join(outdir, 'fig_data_polarps.png'))
    diligent_fig(pms, ['ball', 'harvest', 'pot2', 'reading'],
                 os.path.join(outdir, 'fig_data_diligent.png'))
    sys.exit(style.finish())
