"""Spatially budgeted Gaussian seeds. Only footprint statistics cross a block face."""

from collections import defaultdict
from itertools import product

import numpy as np

from recon_core import fusion


def _partition(frames, width):
    """Bucket once, one frame at a time. Stable order keeps the source-frame votes intact."""
    blocks = defaultdict(list)
    for xyz, rgb, sizes in frames:
        if not len(xyz):
            continue
        indices = np.floor(xyz.astype(np.float64) / width)
        if not np.isfinite(indices).all() or np.abs(indices).max() >= 2**52:
            raise ValueError('invalid coordinates or block_size too small for the scene')
        order = np.lexsort(indices.T[::-1])
        keys = indices[order].astype(np.int64)
        boundaries = np.flatnonzero(np.any(keys[1:] != keys[:-1], axis=1)) + 1
        for rows in np.split(order, boundaries):
            key = tuple(indices[rows[0]].astype(int).tolist())
            blocks[key].append((xyz[rows], rgb[rows], sizes[rows]))
    for key, parts in blocks.items():
        offsets = np.cumsum([0] + [len(p) for p, _, _ in parts])
        blocks[key] = (*map(np.concatenate, zip(*parts)), offsets)
    return blocks


def _context(blocks, key, width, overlap):
    """A halo supplies pixel footprints, never positions, colours or extra votes to merge."""
    sizes = blocks[key][2]
    if not overlap:
        return sizes
    samples = [sizes]
    low = np.array(key) * width - overlap
    high = (np.array(key) + 1) * width + overlap
    for delta in product((-1, 0, 1), repeat=3):
        other = tuple(a + b for a, b in zip(key, delta))
        if other == key or other not in blocks:
            continue
        xyz, _, footprints, _ = blocks[other]
        inside = np.ones(len(xyz), bool)
        for axis, step in enumerate(delta):
            if step < 0:
                inside &= xyz[:, axis] >= low[axis]
            elif step > 0:
                inside &= xyz[:, axis] < high[axis]
        samples.append(footprints[inside])
    return np.concatenate(samples)


def _quotas(counts, budget):
    """One per occupied block if possible, then largest remainders on remaining capacity."""
    if budget < len(counts):
        selected = sorted(range(len(counts)), key=lambda i: -counts[i])[:budget]
        quota = [0] * len(counts)
        for i in selected:
            quota[i] = 1
        return quota
    if sum(counts) == budget:
        return counts.copy()
    remaining, capacity = budget - len(counts), sum(counts) - len(counts)
    parts = [divmod(remaining * (n - 1), capacity) for n in counts]
    quota = [1 + q for q, _ in parts]
    for i in sorted(range(len(parts)), key=lambda i: -parts[i][1])[: budget - sum(quota)]:
        quota[i] += 1
    return quota


def _levels(sizes, base):
    return np.round(np.log2(np.maximum(sizes.astype(np.float64), 1e-12) / base)).astype(np.int64)


def _fit(block, info):
    """Spend this core's exact quota using the same split score as global auto."""
    xyz, rgb, sizes, offsets = block
    budget, native, base = info['budget'], info['native_points'], info['footprint_base']
    if not budget:
        return np.empty((0, 3)), np.empty((0, 3))
    levels = _levels(sizes, base)
    if native == budget:
        return fusion.footprint_down_sample(xyz, rgb, levels, base)

    target = budget - min(round(0.15 * budget), native - budget, budget - 1)
    factor, count = 1.0, native
    parents = np.empty(len(xyz), np.int32)
    while count > target:
        factor *= max(1.03, (count / target) ** 0.5)
        points, colors = fusion.footprint_down_sample(xyz, rgb, levels, base, factor, parents)
        count = len(points)
    if count < budget:
        points, colors = fusion._split_cells(xyz, rgb, sizes, parents, offsets, points, colors, budget - count)
    if len(points) < budget:
        # A discrete grid jump may leave too few splittable cells. Never manufacture points or borrow a halo.
        points, colors = fusion.footprint_down_sample(xyz, rgb, levels, base)
        keep = np.linspace(0, native - 1, budget, dtype=int)
        info['grid_fallback'] = True
        return points[keep], colors[keep]
    info.update(footprint_factor=factor, split_cells=budget - count)
    return points, colors


def _assemble(frames, block_size, overlap, max_gaussians):
    width = float(block_size)
    overlap = width * 0.05 if overlap is None else float(overlap)
    if not np.isfinite(width) or width <= 0 or not 0 <= overlap < width / 2:
        raise ValueError('block_size must be positive and 0 <= overlap < block_size / 2')
    if max_gaussians is not None and (not isinstance(max_gaussians, int) or max_gaussians < 4):
        raise ValueError('max_gaussians must be an integer >= 4')
    blocks = _partition(frames, width)
    records = []
    for key in sorted(blocks):
        xyz, rgb, sizes, _ = blocks[key]
        context = _context(blocks, key, width, overlap)
        base = max(float(np.median(context.astype(np.float64))), 1e-12)
        native = len(fusion.footprint_down_sample(xyz, rgb, _levels(sizes, base), base)[0])
        records.append(
            {
                'index': list(key),
                'candidates': len(xyz),
                'halo': len(context) - len(xyz),
                'footprint_base': base,
                'native_points': native,
                'footprint_factor': 1.0,
                'split_cells': 0,
            }
        )

    counts = [r['native_points'] for r in records]
    budget = fusion._auto_budget(sum(counts), max_gaussians)
    xyz, rgb = np.empty((budget, 3)), np.empty((budget, 3))
    start = 0
    for record, quota in zip(records, _quotas(counts, budget)):
        record.update(budget=quota, start=start)
        end = start + quota
        xyz[start:end], rgb[start:end] = _fit(blocks.pop(tuple(record['index'])), record)
        start = end
    splits = sum(r['split_cells'] for r in records)
    return (
        xyz,
        rgb,
        {
            'mode': 'blocks',
            'block_size': width,
            'overlap': overlap,
            'blocks': records,
            'candidates': sum(r['candidates'] for r in records),
            'native_points': sum(counts),
            'budget': budget,
            'max_gaussians': max_gaussians,
            'points': len(xyz),
            'base_points': budget - splits,
            'split_cells': splits,
        },
    )


def block_footprint_cloud(points, colors, sizes, *, frame_offsets, block_size, overlap=None, max_gaussians=None):
    """Initialise from frame-ordered observations. RGB in byte units on input and output."""
    offsets = np.asarray(frame_offsets)
    if (
        offsets.ndim != 1
        or not len(offsets)
        or offsets.dtype.kind not in 'iu'
        or offsets[0] != 0
        or offsets[-1] != len(points)
        or np.any(offsets[1:] < offsets[:-1])
    ):
        raise ValueError('frame_offsets must span all observations in frame order')
    if (
        points.shape != (len(points), 3)
        or colors.shape != points.shape
        or colors.dtype != np.uint8
        or sizes.shape != (len(points),)
        or not np.isfinite(sizes).all()
        or np.any(sizes <= 0)
    ):
        raise ValueError('expected XYZ, uint8 RGB and positive finite sizes, one per observation')
    frames = ((points[l:r], colors[l:r], sizes[l:r]) for l, r in zip(offsets, offsets[1:]))
    return _assemble(frames, block_size, overlap, max_gaussians)


def gaussian_init_cloud(
    ids,
    poses,
    K,
    depth,
    good,
    image_paths,
    max_points='auto',
    points_of=None,
    image_of=None,
    max_gaussians=None,
    *,
    block_size,
    overlap=None,
):
    """Pipeline counterpart of recon_core.fusion.gaussian_init_cloud, returning RGB in [0, 1]."""
    if max_points != 'auto':
        raise ValueError('spatial blocks require fusion.init_max_points=auto')
    points_of, image_of = points_of or fusion.frame_points, image_of or fusion.frame_image

    def frames():
        neighbors = fusion.partners(poses)
        stride = fusion.STRIDE
        for i, frame in enumerate(ids):
            xyz, keep = points_of(i, poses, K, depth, good, neighbors, depth_range=None)
            rgb = image_of(image_paths[str(frame)], *depth.shape[1:])[keep][:, ::-1]
            sizes = np.asarray(depth[i])[::stride, ::stride][keep] * (stride / K[i, 0, 0])
            yield xyz.astype(np.float32), rgb, sizes.astype(np.float32)

    xyz, rgb, info = _assemble(frames(), block_size, overlap, max_gaussians)
    return xyz, rgb / 255.0, info
