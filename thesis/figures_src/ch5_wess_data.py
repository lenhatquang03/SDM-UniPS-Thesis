"""Data for Figure 5.1 (WESS steps on one object). Not a figure script: it writes an .npz that
ch5_wess.py draws.

Usage:  python ch5_wess_data.py CKPT PMSDATA OUT_DIR [OBJECT ...]

  CKPT     best.pt of B2 (tau = 1, lambda = 0.25), run modelB2_wess, from the HF backup
           culacgiontan0312/UniPS: sdm-ckpt/modelB2_wess/best.pt (151 epochs, decay from step
           56,592, pool fingerprint dca709407e0adb11, saved at epoch 149).
  PMSDATA  DiLiGenT pmsData folder (bearPNG/, cowPNG/, ...).
  OBJECT   object folders, default bearPNG.

What it reproduces, and from where (branch modelC-wess, the code B2 was trained with):
  * Input: realdata.py's evaluation path. Square crop of the bounding box of the normal-derived
    mask with a 16 px margin, bicubic resize to 512 x 512, mask = resized mask > 0.5, values /
    65535, each image divided by the max over the mask of its channel mean (the evaluation end
    of the U[mean, max] normalization). K = 10 images drawn with numpy seed 0.
  * Net.forward: data = cat([I * M, M]); the encoder splits the 512 x 512 input into P^2 = 4
    sub-tensors of 256 x 256 (divide_tensor_spatial, 'tile_stride').
  * Only the stem of the backbone runs: Conv2d(4, 96, 4, stride 4) + channels-first LayerNorm
    (eps 1e-6), weights image_encoder.backbone.backbone.0.downsample_layers.0.* of CKPT. Its
    output is the input of the first WTConv layer (stage 1, block 1), whose Haar transform is
    the tapped tensor (wess.SubbandTap band='raw'). No other layer is needed, and no full
    forward pass is run.
  * Energy, merge, top-2, interior, probabilities and draw: the functions of
    sdm_unips/modules/model/wess.py (subband_energy, merge_tile_energy, reduce_over_lights,
    interior_mask, wess_train_probabilities, torch.multinomial without replacement), with the
    launch values of B2 (tau 1.0, lam 0.25, erode_cells 2, top_k 2, m = 2048).
The sampler only runs during training; on a DiLiGenT object it is an illustration.
"""
import os
import sys

import cv2
import numpy as np
import torch
import torch.nn.functional as F

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, os.path.join(REPO, 'sdm_unips'))
from modules.model import wess  # noqa: E402
from modules.model.wtconv import haar_filters  # noqa: E402
from modules.model.decompose_tensors import divide_tensor_spatial  # noqa: E402

K, R, G, M_SAMPLES = 10, 512, 256, 2048
TAU, LAM, ERODE, TOP_K = 1.0, 0.25, 2, 2
STEM = 'image_encoder.backbone.backbone.0.downsample_layers.0.'


def load_stem(ckpt):
    sd = torch.load(ckpt, map_location='cpu', weights_only=False, mmap=True)['model']
    return {k[len(STEM):]: sd[k].float().clone() for k in sd if k.startswith(STEM)}


def load_object(d, seed=0):
    """realdata.py evaluation path for one DiLiGenT object (see module docstring)."""
    name = 'Normal_gt.png' if os.path.isfile(os.path.join(d, 'Normal_gt.png')) else 'normal_gt.png'
    n = cv2.imread(os.path.join(d, name), cv2.IMREAD_UNCHANGED)    # pot2PNG spells it lower case
    bits = 65535.0 if n.dtype == np.uint16 else 255.0
    n = cv2.cvtColor(n, cv2.COLOR_BGR2RGB).astype(np.float32) / bits * 2 - 1
    mask = (np.abs(1 - np.sqrt((n * n).sum(2))) < 0.5).astype(np.float32)
    rows, cols = np.nonzero(mask)
    r0, r1, c0, c1 = rows.min(), rows.max(), cols.min(), cols.max()
    hr, wc, mg = r1 - r0, c1 - c0, 16
    if hr > wc:
        rs, re_ = r0 - mg, r1 + mg
        cs, ce = max(c0 - (hr - wc) // 2 - mg, 0), min(c1 + (hr - wc) // 2 + mg, mask.shape[1])
    else:
        cs, ce = c0 - mg, c1 + mg
        rs, re_ = max(r0 - (wc - hr) // 2 - mg, 0), min(r1 + (wc - hr) // 2 + mg, mask.shape[0])
    files = sorted(f for f in os.listdir(d) if f[:3].isdigit() and f.endswith('.png'))
    idx = np.random.default_rng(seed).permutation(len(files))[:K]
    imgs = []
    for i in idx:
        a = cv2.imread(os.path.join(d, files[i]), cv2.IMREAD_UNCHANGED)
        a = cv2.cvtColor(a, cv2.COLOR_BGR2RGB)[rs:re_, cs:ce]
        a = cv2.resize(a, (R, R), interpolation=cv2.INTER_CUBIC).astype(np.float32) / 65535.0
        imgs.append(a)
    m = (cv2.resize(mask[rs:re_, cs:ce], (R, R), interpolation=cv2.INTER_CUBIC) > 0.5)
    m = m.astype(np.float32)
    I = np.stack(imgs)                                   # (K, R, R, 3)
    mx = I.mean(3)[:, m > 0].max(1)
    I = I / (mx[:, None, None, None] + 1e-6)
    return I, m, [files[i] for i in idx]


def energy_map(I, m, stem):
    x = torch.from_numpy(I).permute(0, 3, 1, 2)          # (K, 3, R, R)
    M = torch.from_numpy(m)[None, None].expand(K, 1, R, R)
    data = torch.cat([x * M, M], 1)                      # (K, 4, R, R)
    grid = divide_tensor_spatial(data, block_size=G, method='tile_stride')   # (K, P^2, 4, G, G)
    grid = grid.permute(1, 0, 2, 3, 4).reshape(-1, 4, G, G)                  # (P^2 K, 4, G, G)
    y = F.conv2d(grid, stem['0.weight'], stem['0.bias'], stride=4)           # (P^2 K, 96, 64, 64)
    u = y.mean(1, keepdim=True)
    s = (y - u).pow(2).mean(1, keepdim=True)
    y = (y - u) / torch.sqrt(s + 1e-6)
    y = stem['1.weight'][:, None, None] * y + stem['1.bias'][:, None, None]
    C = y.shape[1]
    bands = F.conv2d(y, haar_filters(C), stride=2, groups=C)                  # (P^2 K, 4C, 32, 32)
    e = wess.subband_energy(bands, C)                                         # (P^2 K, 32, 32)
    merged = wess.merge_tile_energy(e, K, R // G)                             # (K, 64, 64)
    return wess.reduce_over_lights(merged, top_k=TOP_K), merged


def main(ckpt, pms, out_dir, objects):
    os.makedirs(out_dir, exist_ok=True)
    stem = load_stem(ckpt)
    for obj in objects:
        I, m, files = load_object(os.path.join(pms, obj))
        with torch.no_grad():
            E, Ek = energy_map(I, m, stem)
        mask_t = torch.from_numpy(m)
        valid = torch.nonzero(mask_t.reshape(-1) > 0).reshape(-1)
        interior = wess.interior_mask(mask_t, E.shape[-2:], ERODE)
        p, e, is_int = wess.wess_train_probabilities(E, valid, interior.reshape(-1), R, R,
                                                     tau=TAU, lam=LAM)
        gen = torch.Generator().manual_seed(0)
        sel = torch.multinomial(p, M_SAMPLES, replacement=False, generator=gen)
        stats = wess.train_draw_stats(e, p, sel, is_int)
        pmap = np.full(R * R, np.nan, np.float32)
        pmap[valid.numpy()] = p.numpy()
        drawn = valid[sel].numpy()
        np.savez_compressed(
            os.path.join(out_dir, obj.replace('PNG', '') + '.npz'),
            image=I[0], images=I, mask=m, E=E.numpy(), E_k=Ek.numpy(),
            interior=interior.numpy(), p=pmap.reshape(R, R), drawn=drawn,
            drawn_interior=is_int[sel].numpy(), files=np.array(files),
            n_int=int(is_int.sum()), **stats)
        print(f"{obj}: N={len(valid)} N_I={int(is_int.sum())} "
              f"rim share of mask={1 - int(is_int.sum()) / len(valid):.3f} "
              f"ESS={stats['wess_ess']:.3f} tilt_int={stats['wess_tilt_int']:.3f} "
              f"interior share of draw={stats['wess_interior_frac']:.3f} images={files}")


if __name__ == '__main__':
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:] or ['bearPNG'])
