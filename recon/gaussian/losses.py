# SPDX-License-Identifier: Apache-2.0
"""Differentiable training losses; torch is imported only by training callers."""


def inverse_depth_pearson(rendered, prior, mask):
    """1 - Pearson correlation of inverse depth over the mask (`train.depth_loss: pearson`, the default until 2026-11-27).

    Invariant to the scale of the prior and to an offset in inverse depth, so it also works when the prior and the
    poses disagree about the scale; for the same reason it cannot hold a frame at the right distance.
    """
    x = rendered[mask].clamp_min(1e-6).reciprocal()
    y = prior[mask].reciprocal()
    if x.numel() < 2:
        raise ValueError('Pearson loss needs at least two valid pixels')
    mx, my = x.mean(), y.mean()
    x, y = x - mx, y - my
    # A variance floor of (1e-4 of the mean)^2 per pixel: without it a side that is constant over the mask gives
    # 0 / 0 and a NaN gradient; a normal frame's variance is many orders above the floor.
    floor = 1e-8 * x.numel()
    return 1 - (x * y).sum() / ((x.square().sum() + floor * mx.detach() ** 2) * (y.square().sum() + floor * my**2)).sqrt()


def log_depth_l1(rendered, prior, mask):
    """Mean absolute difference of log depth over the mask (`train.depth_loss: log`, the default).

    The rendered depth has to equal the prior, in the units of the poses. The Pearson term above does not see a
    frame rendered at a different overall scale or with an offset in inverse depth, which lets the first frames
    of a forward walk collapse onto a shrunken copy of the scene in front of the camera (measured 2026-11-26).
    This term does, so it needs a prior whose scale agrees with the poses: the fusion stage fits the depth of
    every window to the poses, which is the prior the trainer reads.
    """
    return (rendered[mask].clamp_min(1e-6).log() - prior[mask].log()).abs().mean()


def surface_depth(rendered, prior, mask):
    """Log depth with a near-side margin and local slope agreement, never across a prior depth edge.

    The prior and the rendered expected optical Z must already share a scale. This constrains visible
    surfaces, not individual Gaussians: a transparent floater can still hide in the expectation.
    """
    import math
    import torch

    valid = mask & torch.isfinite(prior) & (prior > 0)
    target = prior.masked_fill(~valid, 1).log()
    residual = rendered.masked_fill(~valid, 1).clamp_min(1e-6).log() - target
    point = residual.abs() + (math.log(0.9) - residual).relu()
    loss = point.sum() / valid.sum().clamp_min(1)
    # Relative slopes at neighbouring pixels are invariant to a common change of units.
    total, count = 0, 0
    for dim in (0, 1):
        ok = valid.transpose(0, dim)
        pairs = ok[1:] & ok[:-1] & (target.diff(dim=dim).abs().transpose(0, dim) <= math.log(1.03))
        total = total + (residual.transpose(0, dim).diff(dim=0).abs() * pairs).sum()
        count = count + pairs.sum()
    return loss + 0.5 * total / count.clamp_min(1)


DEPTH_LOSSES = dict(pearson=inverse_depth_pearson, log=log_depth_l1, surface=surface_depth)


def anisotropy(log_scales, max_ratio=10.0):
    axes = log_scales.exp()
    return (axes.max(dim=1).values / axes.min(dim=1).values - max_ratio).relu().mean()
