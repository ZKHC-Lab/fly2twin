# SPDX-License-Identifier: Apache-2.0
"""Flag Gaussian centres contradicted by training depths, without editing the model."""

import torch


@torch.no_grad()
def surface_votes(splats, poses, intrinsics, depth, good, meters_per_unit):
    """Count support and foreground conflicts in a stream of training views.

    Supply normalized camera-to-world matrices and intrinsics on the prior grid. The prior contains
    camera-axis Z in scene units. Supply only training frames; each view gets at most one vote per
    Gaussian. Only high-confidence rays can contradict a centre. Even a low-confidence depth match
    protects it. Occlusion and a lack of evidence are not contradictions.
    """
    centers = splats['means']
    radius = 2 * splats['scales'].amax(dim=1).exp() * meters_per_unit
    support = centers.new_zeros(len(centers), dtype=torch.int32)
    conflict = torch.zeros_like(support)
    if not (len(poses) == len(intrinsics) == len(depth) == len(good)):
        raise ValueError('Expected one camera, intrinsic, depth and mask per training view')
    for pose, K, prior, mask in zip(poses, intrinsics, depth, good):
        h, w = prior.shape
        camera = (centers - pose[:3, 3]) @ pose[:3, :3]
        z = camera[:, 2]
        xy = camera[:, :2] / z[:, None].clamp_min(1e-6)
        u, v = (xy @ K[:2, :2].T + K[:2, 2]).round().long().unbind(1)
        inside = (z > .01) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
        index = (v * w + u).clamp_(0, h * w - 1)
        target = prior.reshape(-1)[index]
        valid = inside & torch.isfinite(target) & (target > 0)
        gap = target - z * meters_per_unit
        margin = .1 * target + radius
        support += valid & (gap.abs() <= margin)
        conflict += valid & mask.reshape(-1)[index] & (gap > margin)
    return support, conflict


def suspect_centers(support, conflict):
    """Conservative review flag, not a free-space certificate or an instruction to delete."""
    return (support == 0) & (conflict >= 3)
