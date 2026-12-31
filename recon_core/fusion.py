"""Per-frame depth mask and multiview-consistent coloured point clouds.

Two clouds with different aims come out of the same per-frame depth:

* the delivered cloud (``colored_cloud``): accurate rather than complete, rules below;
* the cloud Gaussians start from (``gaussian_init_cloud``): complete rather than accurate. Pixels above the
  20th confidence percentile, no depth range, the same multiview check; one point per cell as large as the
  pixel footprint at the point's depth before budgeting. Auto mode reserves room to split well-observed
  detail after global coarsening. The cells are
  relative to the scene (``footprint_levels``), not to metres. The multiview check itself still assumes metres:
  neighbours are views within 1.5 m, preferably 0.3 m apart, and points closer than 0.1 m to a neighbour are
  not compared.

Rules of the delivered cloud:

Rules: keep pixels above the frame's confidence median and off depth edges;
reproject the stride-2 source grid into the symmetric union of each view's top six neighbours (within 1.5 m, < 30 deg); a
neighbour supports it when |log depth ratio| < 0.03; keep pixels supported by
min(2, max(views that see it, 1)), with 0.3 m < depth < 4 m; stride 2; 2 cm voxels.
No point cap by default: the voxel is enlarged only when a caller asks for at most ``max_points``.
"""

import numpy as np

EDGE_REL = 0.03
INIT_CONFIDENCE_PERCENTILE = 20.0
STRIDE = 2
NEIGHBOR_RADIUS_M = 1.5
NEIGHBOR_ANGLE_DEG = 30.0
MAX_NEIGHBORS = 6
SUPPORT_LOG_RATIO = 0.03
DEPTH_RANGE_M = (0.3, 4.0)
VOXEL_M = 0.02


def confidence_mask(depth, confidence, percentile=None):
    """Confidence above the frame median (or above ``percentile`` of the frame), positive depth, not on a 3x3 depth edge."""
    from scipy.ndimage import maximum_filter, minimum_filter

    edge = (maximum_filter(depth, 3) - minimum_filter(depth, 3)) / np.maximum(depth, 1e-6) > EDGE_REL
    floor = np.median(confidence) if percentile is None else np.percentile(confidence, percentile)
    return (confidence > floor) & (depth > 0) & ~edge


def ranked_partners(a, centers, rotations, tree):
    """Up to six views for frame ``a`` within 1.5 m and 30 deg, by angle/30 + |distance - 0.3 m|.

    Depends only on the frames within 1.5 m of ``a``; ``tree`` is a cKDTree of ``centers``.
    """
    center, scored = centers[a], []
    for b in tree.query_ball_point(center, NEIGHBOR_RADIUS_M):
        if a == b:
            continue
        angle = np.degrees(np.arccos(np.clip((np.trace(rotations[a].T @ rotations[b]) - 1) / 2, -1, 1)))
        if angle < NEIGHBOR_ANGLE_DEG:
            scored.append((angle / NEIGHBOR_ANGLE_DEG + abs(np.linalg.norm(centers[b] - center) - 0.3), b))
    return [b for _, b in sorted(scored)[:MAX_NEIGHBORS]]


def symmetric_partners(ranked):
    """Neighbour lists from per-frame rankings: a pair counts if either frame picked the other."""
    pairs = {(min(a, b), max(a, b)) for a, picks in enumerate(ranked) for b in picks}
    neighbors = [[] for _ in ranked]
    for a, b in sorted(pairs):
        neighbors[a].append(b)
        neighbors[b].append(a)
    return neighbors


def partners(poses):
    """Symmetric union of each view's six best neighbours; final lists can be longer."""
    from scipy.spatial import cKDTree

    centers, rotations = poses[:, :3, 3], poses[:, :3, :3]
    tree = cKDTree(centers)
    return symmetric_partners([ranked_partners(a, centers, rotations, tree) for a in range(len(poses))])


_PACK_BITS = 21  # voxel index per axis below 2**21: 42 km at 2 cm


def voxel_down_sample(points, colors, voxel):
    """Mean point and colour per voxel; grid origin min(points) - voxel/2 as in Open3D.

    Output is in lexicographic voxel order (Open3D uses hash-map order). The three
    indices are packed into one int64 key and summed with bincount in input order,
    which gives the same voxels, order and sums as a row-wise unique with add.at.
    """
    points, colors = np.asarray(points, np.float64), np.asarray(colors, np.float64)
    if not len(points):
        return points.reshape(-1, 3), colors.reshape(-1, 3)
    indices = np.floor((points - (points.min(axis=0) - voxel * 0.5)) / voxel).astype(np.int64)
    if indices.max() < 1 << _PACK_BITS:
        keys = (indices[:, 0] << 2 * _PACK_BITS) | (indices[:, 1] << _PACK_BITS) | indices[:, 2]
        _, inverse, counts = np.unique(keys, return_inverse=True, return_counts=True)
    else:
        _, inverse, counts = np.unique(indices, axis=0, return_inverse=True, return_counts=True)
    inverse = inverse.reshape(-1)
    n = len(counts)
    xyz = np.stack([np.bincount(inverse, points[:, k], n) for k in range(3)], 1)
    rgb = np.stack([np.bincount(inverse, colors[:, k], n) for k in range(3)], 1)
    return xyz / counts[:, None], rgb / counts[:, None]


def frame_points(i, poses, K, depth, good, neighbors, depth_range=DEPTH_RANGE_M):
    """Points of frame ``i`` that pass the multiview check, stride 2.

    ``depth`` and ``good`` are indexed by frame (``depth[j]`` is H x W metric depth).
    ``depth_range`` None keeps every depth. Returns (xyz float64, keep mask on the stride-2 grid).
    """
    # Only the source is subsampled. A projected pixel can hit any neighbour row or column.
    depth_i = np.asarray(depth[i])
    H, W = depth_i.shape
    rows, cols = np.mgrid[0:H:STRIDE, 0:W:STRIDE]
    xyz, keep = _project_pixels(i, poses, K, depth, good, neighbors, depth_i, rows.ravel(), cols.ravel(), depth_range)
    return xyz, keep.reshape(rows.shape)


def supported_points(i, poses, K, depth, good, neighbors, rows, cols):
    """The multiview check of ``frame_points`` for the pixels (rows, cols) of frame ``i`` only.

    Returns (xyz float64 of the pixels that pass, keep mask over the given pixels): the
    decisions ``frame_points`` takes for those pixels, at a cost proportional to their number.
    """
    return _project_pixels(i, poses, K, depth, good, neighbors, np.asarray(depth[i]), rows, cols, DEPTH_RANGE_M)


def _project_pixels(i, poses, K, depth, good, neighbors, depth_i, rows, cols, depth_range):
    """Source depth passed in explicitly to avoid a second disk read in live preview."""
    H, W = depth_i.shape
    d, n = depth_i[rows, cols], len(rows)
    Ki = K[i]
    ray = np.stack([(cols - Ki[0, 2]) / Ki[0, 0], (rows - Ki[1, 2]) / Ki[1, 1], np.ones(n)], -1)
    world = (ray * d[:, None]) @ poses[i, :3, :3].T + poses[i, :3, 3]
    support, seen = np.zeros(n, np.int16), np.zeros(n, np.int16)
    for j in neighbors[i]:
        depth_j = depth[j]
        xyz = (world - poses[j, :3, 3]) @ poses[j, :3, :3]
        z = xyz[:, 2]
        front = z > 0.1
        uu, vv = np.full(n, -1, int), np.full(n, -1, int)
        uu[front] = np.rint(K[j, 0, 0] * xyz[front, 0] / z[front] + K[j, 0, 2]).astype(int)
        vv[front] = np.rint(K[j, 1, 1] * xyz[front, 1] / z[front] + K[j, 1, 2]).astype(int)
        inside = front & (uu >= 0) & (uu < W) & (vv >= 0) & (vv < H)
        observed = np.full(n, np.nan)
        observed[inside] = depth_j[vv[inside], uu[inside]]
        seen += inside
        support += inside & (np.abs(np.log(np.maximum(observed, 1e-6) / np.maximum(z, 1e-6))) < SUPPORT_LOG_RATIO)
    keep = np.asarray(good[i])[rows, cols] & (support >= np.minimum(2, np.maximum(seen, 1)))
    if depth_range is not None:
        keep &= (d > depth_range[0]) & (d < depth_range[1])
    return world[keep], keep


def frame_image(path, H, W):
    """BGR image resized to the depth grid, stride 2 (uint8), for point colours."""
    import cv2

    image = cv2.imread(str(path))
    if image is None:
        raise ValueError("Cannot decode RGB: " + str(path))
    return cv2.resize(image, (W, H), interpolation=cv2.INTER_AREA)[::2, ::2]


def frame_colors(image, keep):
    """RGB in [0, 1] for the kept points of a stride-2 BGR image."""
    return image[keep][:, ::-1] / 255.0


def adaptive_cloud(base_xyz, base_rgb, max_points):
    """Enlarge the voxel from 2 cm until the cloud fits ``max_points`` (0 keeps the 2 cm cloud)."""
    if max_points < 0:
        raise ValueError("max_points must be nonnegative (zero disables adaptation)")
    xyz, rgb, voxel = base_xyz, base_rgb, VOXEL_M
    while max_points and len(xyz) > max_points:
        voxel *= max(1.1, (len(xyz) / max_points) ** (1 / 3))
        xyz, rgb = voxel_down_sample(base_xyz, base_rgb, voxel)
    return xyz, rgb, dict(voxel_m=voxel, points_2cm=len(base_xyz), points=len(xyz))


def cloud_from_frames(points, colors, max_points):
    """2 cm voxel cloud of per-frame points, enlarged until it fits ``max_points``."""
    if max_points < 0:
        raise ValueError("max_points must be nonnegative (zero disables adaptation)")
    if not points:
        return np.empty((0, 3)), np.empty((0, 3)), dict(voxel_m=VOXEL_M, points_2cm=0, points=0)
    join = lambda arrays: arrays[0] if len(arrays) == 1 else np.concatenate(arrays)
    return adaptive_cloud(*voxel_down_sample(join(points), join(colors), VOXEL_M), max_points)


def colored_cloud(ids, poses, K, depth, good, image_paths, max_points=0, points_of=None, image_of=None):
    """Fused metric cloud of frames ``ids``.

    ``poses`` camera-to-world (N, 4, 4); ``K`` intrinsics at the depth
    resolution (N, 3, 3); ``depth`` metric (N, H, W), may be a read-only mmap;
    ``good`` boolean masks (N, H, W); ``image_paths`` maps str(frame id) to RGB,
    read one frame at a time. ``max_points`` 0 (default) keeps every 2 cm voxel; a positive
    value enlarges the voxel until the cloud has at most that many points.
    ``points_of`` and ``image_of`` replace ``frame_points`` and ``frame_image``
    (same arguments and results; the offline pipeline passes GPU versions).
    Returns (xyz, rgb in [0, 1], info dict with voxel_m, points_2cm, points).
    """
    if max_points < 0:
        raise ValueError("max_points must be nonnegative (zero disables adaptation)")
    points_of, image_of = points_of or frame_points, image_of or frame_image
    H, W = depth.shape[1:]
    neighbors = partners(poses)
    points, colors = [], []
    for i, frame in enumerate(ids):
        xyz, keep = points_of(i, poses, K, depth, good, neighbors)
        points.append(xyz)
        colors.append(frame_colors(image_of(image_paths[str(frame)], H, W), keep))
    return cloud_from_frames(points, colors, max_points)


def _cells(points, origin, cell):
    """Packed integer cell index of each point for cubic cells of edge ``cell`` (needs fewer than 2**21 cells per axis)."""
    index = np.floor((points - origin) / cell).astype(np.int64)
    return (index[:, 0] << 2 * _PACK_BITS) | (index[:, 1] << _PACK_BITS) | index[:, 2]


def footprint_levels(sizes):
    """(level of each point, base): the point's cell is ``base * 2**level``, the power of two nearest to its size.

    ``base`` is the median size, so the levels do not change when the scene is expressed in another unit.
    """
    sizes = np.maximum(np.asarray(sizes, np.float64), 1e-12)
    base = float(np.median(sizes))
    return np.round(np.log2(sizes / base)).astype(np.int64), base


def footprint_down_sample(points, colors, levels, base, factor=1.0, parents=None):
    """One point per cubic cell of edge ``factor * base * 2**level`` (``footprint_levels``): mean position and colour.

    Levels are filled from fine to coarse, and a coarse cell stays empty where a finer level already put a point, so a
    surface seen from near and from far keeps the near detail only. The grids nest: the finest level filled starts at
    the minimum of its points; the coarser levels' cell edges lie on that origin moved down by whole finest cells to
    below every point, plus multiples of their own edge. So a cell is two by two by two cells of the level below, "a
    finer point lies in this cell" means the finer cell is inside it, and no coarse edge runs along the lower side of
    the finest level (a flat wall on the edge would let the coarse points just below it through). Cell indices are counted per level from the points of that level and the finer points kept so far; a
    level whose points span 2**21 cells or more is merged into the next coarser one, so a far outlier coarsens only its
    own level.
    ``colors`` may be uint8. Returns (xyz float64, rgb float64 in the unit of ``colors``).
    If requested, write each input's output row to ``parents`` (-1 for suppressed coarse observations).
    """
    points = np.asarray(points)
    if parents is not None:
        parents.fill(-1)
    if not len(points):
        return np.empty((0, 3)), np.empty((0, 3))
    levels = np.array(levels, np.int64)
    kept_xyz, kept_rgb, anchor = [], [], None
    level, last = int(levels.min()), int(levels.max())
    while level <= last:
        chosen = np.flatnonzero(levels == level)
        if not len(chosen):
            level += 1
            continue
        cell = factor * base * 2.0**level
        xyz = points[chosen].astype(np.float64)
        finer = np.concatenate(kept_xyz) if kept_xyz else np.empty((0, 3))
        low = np.minimum(xyz.min(axis=0), finer.min(axis=0)) if len(finer) else xyz.min(axis=0)
        origin = low if anchor is None else anchor + np.floor((low - anchor) / cell) * cell
        origin = np.where(origin > low, origin - cell, origin)  # rounding must not leave a point below the origin
        top = np.maximum(xyz.max(axis=0), finer.max(axis=0)) if len(finer) else xyz.max(axis=0)
        if float((top - origin).max()) / cell >= (1 << _PACK_BITS) - 1:
            levels[chosen] += 1
            last = max(last, level + 1)
            level += 1
            continue
        if anchor is None:
            anchor = origin + np.floor((points.min(axis=0) - origin) / cell) * cell
        keys = _cells(xyz, origin, cell)
        if len(finer):
            free = ~np.isin(keys, _cells(finer, origin, cell))
            keys, chosen, xyz = keys[free], chosen[free], xyz[free]
        if len(keys):
            _, inverse, counts = np.unique(keys, return_inverse=True, return_counts=True)
            inverse, n = inverse.reshape(-1), len(counts)
            if parents is not None:
                parents[chosen] = len(finer) + inverse
            rgb = colors[chosen]
            kept_xyz.append(np.stack([np.bincount(inverse, xyz[:, k], n) for k in range(3)], 1) / counts[:, None])
            kept_rgb.append(np.stack([np.bincount(inverse, rgb[:, k], n) for k in range(3)], 1) / counts[:, None])
        level += 1
    if not kept_xyz:
        return np.empty((0, 3)), np.empty((0, 3))
    return np.concatenate(kept_xyz), np.concatenate(kept_rgb)


def _auto_budget(native, max_gaussians):
    """Keep small clouds intact, then smoothly approach the two-million initialisation ceiling."""
    ceiling = 2_000_000
    budget = min(native, round(ceiling * native / (native + ceiling // 2)))
    if max_gaussians is not None:
        if max_gaussians < 4:
            raise ValueError('max_gaussians must be at least 4')
        budget = min(budget, max_gaussians)
    return budget


def _split_cells(points, colors, sizes, parents, offsets, xyz, rgb, extra):
    """Spend one additional point per selected cell. Never borrow from a suppressed level or another cell."""
    n = len(xyz)
    views = np.zeros(n, np.int32)
    for start, stop in zip(offsets, offsets[1:]):
        cells = np.unique(parents[start:stop])
        views[cells[cells >= 0]] += 1  # one vote per source frame, not per pixel

    rows = np.flatnonzero(parents >= 0)
    group = parents[rows].astype(np.intp)
    count = np.bincount(group, minlength=n)
    # Split through the centroid along the widest axis. Only one coordinate's residuals at a time.
    variance = np.empty((n, 3))
    for k in range(3):
        delta = points[rows, k] - xyz[group, k]
        variance[:, k] = np.bincount(group, delta * delta, n) / count
    axis = variance.argmax(axis=1)[group]
    high = points[rows, axis] > xyz[group, axis]
    footprint = np.bincount(group, sizes[rows], n) / count
    del delta, axis, variance
    rows, group = rows[high], group[high]
    upper = np.bincount(group, minlength=n)
    lower = count - upper

    def halves(values, mean):
        sums = np.stack([np.bincount(group, values[rows, k], n) for k in range(3)], 1)
        low = (mean * count[:, None] - sums) / np.maximum(lower, 1)[:, None]
        return low, sums / np.maximum(upper, 1)[:, None]

    low_xyz, high_xyz = halves(points, xyz)
    low_rgb, high_rgb = halves(colors, rgb)
    # Prefer balanced, spatially distinct groups. Colour only matters if it differs *across* the split.
    spread = np.linalg.norm(low_xyz - high_xyz, axis=1) / np.maximum(footprint, 1e-12)
    contrast = np.linalg.norm(low_rgb - high_rgb, axis=1) / 255.0  # byte RGB
    balance = 2 * np.sqrt(lower.astype(float) * upper) / count
    score = spread * balance * (1 + contrast) * (views / (views + 2.0))
    selected = np.flatnonzero(score > 0)
    selected = selected[np.argsort(-score[selected], kind='stable')[:extra]]
    xyz[selected], rgb[selected] = low_xyz[selected], low_rgb[selected]
    return np.concatenate((xyz, high_xyz[selected])), np.concatenate((rgb, high_rgb[selected]))


def footprint_cloud(points, colors, sizes, max_points, *, frame_offsets=None, max_gaussians=None):
    """Enlarge cells to fit an integer cap (0: native). 'auto' needs byte RGB and per-frame point offsets."""
    auto = max_points == 'auto'
    if not auto and max_points < 0:
        raise ValueError("max_points must be nonnegative (zero disables adaptation)")
    levels, base = footprint_levels(sizes) if len(points) else (np.empty(0, np.int64), 1.0)
    factor = 1.0
    xyz, rgb = footprint_down_sample(points, colors, levels, base, factor)
    info, parents = {}, None
    if auto:
        native = len(xyz)
        # Native cells measure observed surface at the available resolution, not path length or bounding volume.
        budget = _auto_budget(native, max_gaussians)
        reserve = min(round(0.15 * budget), native - budget, max(0, budget - 4))
        max_points = budget - reserve
        info.update(mode='auto', native_points=native, budget=budget, max_gaussians=max_gaussians)
        if native > budget:
            frame_offsets = np.asarray(frame_offsets)
            if (frame_offsets.ndim != 1 or frame_offsets.size < 2 or frame_offsets.dtype.kind not in 'iu'
                    or frame_offsets[0] != 0 or frame_offsets[-1] != len(points)
                    or np.any(frame_offsets[1:] < frame_offsets[:-1])):
                raise ValueError('auto needs frame_offsets spanning all observations')
            parents = np.empty(len(points), np.int32)
    while max_points and len(xyz) > max_points:
        previous = factor
        factor *= max(1.03, (len(xyz) / max_points) ** 0.5)
        new_xyz, new_rgb = footprint_down_sample(points, colors, levels, base, factor, parents)
        if auto and len(new_xyz) < 4:
            # A tiny hard cap and a grid-aligned cloud can jump straight from >cap to <4 (untrainable).
            keep = np.linspace(0, len(xyz) - 1, min(len(xyz), budget), dtype=int)
            xyz, rgb, factor, parents = xyz[keep], rgb[keep], previous, None
            info['grid_fallback'] = True
            break
        xyz, rgb = new_xyz, new_rgb
    if auto:
        info['base_points'] = len(xyz)
        if parents is not None and len(xyz) < budget:
            xyz, rgb = _split_cells(np.asarray(points), colors, np.asarray(sizes), parents, frame_offsets,
                                    xyz, rgb, budget - len(xyz))
        info['split_cells'] = len(xyz) - info['base_points']
    return xyz, rgb, dict(footprint_factor=factor, footprint_base=base, candidates=len(points), points=len(xyz), **info)


def gaussian_init_cloud(ids, poses, K, depth, good, image_paths, max_points=1000000, points_of=None, image_of=None,
                        max_gaussians=None):
    """Cloud to initialize Gaussians from: complete rather than accurate (see the module docstring).

    Arguments as ``colored_cloud``; ``good`` are the masks of ``confidence_mask(..., INIT_CONFIDENCE_PERCENTILE)``.
    Returns (xyz, rgb in [0, 1], info dict with footprint_factor, footprint_base, candidates, points).
    """
    points_of, image_of = points_of or frame_points, image_of or frame_image
    H, W = depth.shape[1:]
    neighbors = partners(poses)
    points, colors, sizes = [], [], []
    for i, frame in enumerate(ids):
        xyz, keep = points_of(i, poses, K, depth, good, neighbors, depth_range=None)
        points.append(xyz.astype(np.float32))
        colors.append(image_of(image_paths[str(frame)], H, W)[keep][:, ::-1])  # uint8 RGB until averaged
        sizes.append((np.asarray(depth[i])[::STRIDE, ::STRIDE][keep] * (STRIDE / K[i, 0, 0])).astype(np.float32))
    offsets = np.cumsum([0] + [len(p) for p in points])
    if not points:
        return footprint_cloud(np.empty((0, 3)), np.empty((0, 3)), np.empty(0), max_points,
                               frame_offsets=offsets, max_gaussians=max_gaussians)
    join = lambda arrays: arrays[0] if len(arrays) == 1 else np.concatenate(arrays)
    points, colors, sizes = join(points), join(colors), join(sizes)
    xyz, rgb, info = footprint_cloud(points, colors, sizes, max_points, frame_offsets=offsets, max_gaussians=max_gaussians)
    return xyz, rgb / 255.0, info
