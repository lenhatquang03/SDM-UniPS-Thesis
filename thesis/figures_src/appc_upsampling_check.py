"""Numerical check for Appendix C (upsampling and the concentration of a shuffled energy map).

Usage:  python appc_upsampling_check.py      (CPU, a few seconds; torch from thesis-env)

Upsamples 64 x 64 random fields by 8 with the call of wess.wess_train_probabilities
(F.interpolate, bilinear, align_corners=False) and prints the ratio of the standard deviation
of the pixels to that of the cells, away from the border (8 cells, 64 pixels), averaged over 20
fields: independent cells (a permuted map; theory 0.664) and fields smoothed by a k x k box
filter (k = 3, 5, 9; theory close to 1). Also prints the largest upsampled value of a single
unit cell among zeros (theory (15/16)^2 = 0.8789). Seed 0.
"""
import torch
import torch.nn.functional as F


def up(E):
    return F.interpolate(E[None, None], scale_factor=8, mode='bilinear', align_corners=False)[0, 0]


def ratio(E):
    return (up(E)[64:-64, 64:-64].std() / E[8:-8, 8:-8].std()).item()


def main():
    torch.manual_seed(0)
    print('independent cells: %.3f' % (sum(ratio(torch.randn(64, 64)) for _ in range(20)) / 20))
    for k in (3, 5, 9):
        r = [ratio(F.avg_pool2d(torch.randn(1, 1, 63 + k, 63 + k), k, 1)[0, 0]) for _ in range(20)]
        print('box %dx%d: %.3f' % (k, k, sum(r) / len(r)))
    E = torch.zeros(64, 64)
    E[32, 32] = 1
    print('single cell peak: %.4f (theory %.4f)' % (up(E).max().item(), (15 / 16) ** 2))


if __name__ == '__main__':
    main()
