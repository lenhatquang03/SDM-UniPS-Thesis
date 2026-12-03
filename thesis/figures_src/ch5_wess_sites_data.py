"""Data for the figure comparing tap sites (Figure 5.3 of the draft). Not a figure script: it
writes <object>_sites.npz, which ch5_wess.py draws.

Usage:  python ch5_wess_sites_data.py CKPT_B1 SAMPLES PMSDATA OUT_DIR

  CKPT_B1  best.pt of B1, run modelB1_wtconv (the checkpoint of the tap-site screen
           ~/runs/modelB1_wtconv/screen_gn, run_args.json), from the HF backup
           culacgiontan0312/UniPS: sdm-ckpt/modelB1_wtconv/best.pt.
  SAMPLES  thesis_fig_data/samples (hdlong/cam_00001 is used: mannequin-head-001@1K-Leopard_skin).
  PMSDATA  DiLiGenT pmsData folder.

For each object it stores, at 512 x 512: one input image, the GT curvature kappa and the image
gradient G of the probe (wess_probe.curvature_map / observation_gradient: |grad| of the GT normal
field and of the mean over channels and images, by np.gradient), and the energy maps of three
sites of sdm_unips/probes/wess/tap_sites.py, computed as there:
  S0  stage 1 (code: stage 0), first block, level 1: raw Haar bands of the stem output, 64 x 64
  S5  same layer, level 2: Haar of the raw level-1 LL band, 32 x 32
  S3  input images I * M at 512 x 512, Haar level 3 (cascade on the raw LL), 64 x 64, each
      image divided by its mean over masked cells before top-2
followed by mean of top-2 over the images (wess.reduce_over_lights).
Inputs: the hdlong object uses its three renders (point, directional, environment light), each
masked, cubic-upsampled 256 -> 512 and re-masked as in hdlong.py, then divided by the max of its
channel mean over the mask (evaluation end of the normalization); K = 3 here, since the sample
holds one render per light type. DiLiGenT objects: ch5_wess_data.load_object (K = 10).
"""
import os
import sys

import cv2
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ch5_wess_data as base  # noqa: E402
from ch5_wess_data import wess, haar_filters, divide_tensor_spatial  # noqa: E402

os.environ.setdefault('OPENCV_IO_ENABLE_OPENEXR', '1')
R, G = 512, 256


def grad_mag(field):
    if field.ndim == 2:
        field = field[..., None]
    tot = np.zeros(field.shape[:2])
    for c in range(field.shape[2]):
        gy, gx = np.gradient(field[..., c].astype(np.float64))
        tot += gy * gy + gx * gx
    return np.sqrt(tot)


def load_hdlong(cam):
    rd = lambda f: cv2.cvtColor(cv2.imread(os.path.join(cam, f), cv2.IMREAD_UNCHANGED),
                                cv2.COLOR_BGR2RGB).astype(np.float32)
    m = cv2.imread(os.path.join(cam, 'binary_mask.exr'), cv2.IMREAD_UNCHANGED)
    m = (m[..., 0] if m.ndim == 3 else m).astype(np.float32)
    mr = (cv2.resize(m, (R, R), interpolation=cv2.INTER_LINEAR) >= 0.5).astype(np.float32)
    imgs = []
    for f in ('point_light_00001.exr', 'dir_light_00001.exr', 'env_light_00001.exr'):
        a = rd(f) * m[..., None]
        a = cv2.resize(a, (R, R), interpolation=cv2.INTER_CUBIC) * mr[..., None]
        a = np.maximum(a, 0)
        imgs.append(a / (a.mean(2)[mr > 0].max() + 1e-6))
    n = rd('local_normal.exr') * 2 - 1
    n = cv2.resize(n, (R, R), interpolation=cv2.INTER_LINEAR) * mr[..., None]
    n = n / (np.linalg.norm(n, axis=2, keepdims=True) + 1e-12)
    return np.stack(imgs), mr, n


def load_diligent(d):
    I, m, _ = base.load_object(d)
    name = 'Normal_gt.png' if os.path.isfile(os.path.join(d, 'Normal_gt.png')) else 'normal_gt.png'
    # crop/resize of the normal map exactly as the images: reuse load_object's geometry
    n = cv2.imread(os.path.join(d, name), cv2.IMREAD_UNCHANGED)
    bits = 65535.0 if n.dtype == np.uint16 else 255.0
    n = cv2.cvtColor(n, cv2.COLOR_BGR2RGB).astype(np.float32) / bits * 2 - 1
    mask0 = (np.abs(1 - np.sqrt((n * n).sum(2))) < 0.5).astype(np.float32)
    rows, cols = np.nonzero(mask0)
    r0, r1, c0, c1 = rows.min(), rows.max(), cols.min(), cols.max()
    hr, wc, mg = r1 - r0, c1 - c0, 16
    if hr > wc:
        rs, re_ = r0 - mg, r1 + mg
        cs, ce = max(c0 - (hr - wc) // 2 - mg, 0), min(c1 + (hr - wc) // 2 + mg, mask0.shape[1])
    else:
        cs, ce = c0 - mg, c1 + mg
        rs, re_ = max(r0 - (wc - hr) // 2 - mg, 0), min(r1 + (wc - hr) // 2 + mg, mask0.shape[0])
    n = cv2.resize(n[rs:re_, cs:ce], (R, R), interpolation=cv2.INTER_CUBIC) * m[..., None]
    n = n / (np.linalg.norm(n, axis=2, keepdims=True) + 1e-12)
    return I, m, n


def stem_bands(I, m, stem):
    """Raw level-1 and level-2 Haar bands of the stem output, merged per image."""
    K = I.shape[0]
    x = torch.from_numpy(I).permute(0, 3, 1, 2)
    M = torch.from_numpy(m)[None, None].expand(K, 1, R, R)
    grid = divide_tensor_spatial(torch.cat([x * M, M], 1), block_size=G, method='tile_stride')
    grid = grid.permute(1, 0, 2, 3, 4).reshape(-1, 4, G, G)
    y = F.conv2d(grid, stem['0.weight'], stem['0.bias'], stride=4)
    u = y.mean(1, keepdim=True)
    y = (y - u) / torch.sqrt((y - u).pow(2).mean(1, keepdim=True) + 1e-6)
    y = stem['1.weight'][:, None, None] * y + stem['1.bias'][:, None, None]
    C = y.shape[1]
    b1 = F.conv2d(y, haar_filters(C), stride=2, groups=C)              # level 1
    ll = b1.reshape(-1, C, 4, *b1.shape[-2:])[:, :, 0]
    b2 = F.conv2d(ll, haar_filters(C), stride=2, groups=C)             # level 2, on the raw LL
    out = {}
    for name, b in (('S0', b1), ('S5', b2)):
        e = wess.subband_energy(b, C)
        out[name] = wess.reduce_over_lights(wess.merge_tile_energy(e, K, R // G), top_k=2)
    return out


def raw_level3(I, m):
    x = torch.from_numpy(I).permute(0, 3, 1, 2) * torch.from_numpy(m)[None, None]
    ll = x
    for _ in range(3):
        c = ll.shape[1]
        b = F.conv2d(ll, haar_filters(c), stride=2, groups=c)
        e = wess.subband_energy(b, c)
        ll = b.reshape(-1, c, 4, *b.shape[-2:])[:, :, 0]
    cells = F.adaptive_avg_pool2d(torch.from_numpy(m)[None, None], e.shape[-2:])[0, 0] >= 0.5
    e = e / e[:, cells].mean(1).clamp_min(1e-12)[:, None, None]
    return wess.reduce_over_lights(e, top_k=2)


def main(ckpt, samples, pms, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    stem = base.load_stem(ckpt)
    objs = [('mannequin', lambda: load_hdlong(os.path.join(samples, 'hdlong', 'cam_00001')))]
    objs += [(o, (lambda o=o: load_diligent(os.path.join(pms, o + 'PNG'))))
             for o in ('harvest', 'cow', 'cat', 'pot1', 'reading', 'pot2')]
    for name, load in objs:
        I, m, n = load()
        with torch.no_grad():
            maps = stem_bands(I, m, stem)
            maps['S3'] = raw_level3(I, m)
        kappa = grad_mag(n) * m
        G_img = grad_mag(I.mean(axis=(0, 3))) * m
        np.savez_compressed(os.path.join(out_dir, f'{name}_sites.npz'), image=I[0], mask=m,
                            kappa=kappa, G=G_img, **{k: v.numpy() for k, v in maps.items()})
        print(name, 'K =', I.shape[0], {k: tuple(v.shape) for k, v in maps.items()})


if __name__ == '__main__':
    if len(sys.argv) != 5:
        sys.exit(__doc__)
    main(*sys.argv[1:])
