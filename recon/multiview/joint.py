# SPDX-License-Identifier: Apache-2.0
"""Joint RGB-D fusion and optional hand-off to the existing Gaussian trainer."""

import numpy as np

from recon.io.common import dump


def prepare(root, routes, transforms):
    """Pack aligned cameras and scale Z, never the rotation part of a pose."""
    if len(routes) < 2 or len(routes) != len(transforms) or any(t is None for t in transforms):
        raise ValueError('Every source must have passed registration')
    # Put training frames first: the fusion stage can take a view of the mapped cache.
    selected = [
        (j, int(i))
        for training in [True, False]
        for j, route in enumerate(routes)
        for i in np.flatnonzero(route.usable & (route.train == training))
    ]
    n = len(selected)
    ntrain = sum(int(routes[j].train[i]) for j, i in selected)
    if len({j for j, i in selected[:ntrain]}) != len(routes):
        raise ValueError('Missing training views on a route')
    pose, cache = root / 'pose', root / 'fuse/cache'
    pose.mkdir(parents=True)
    cache.mkdir(parents=True)
    frames, K, poses = [], [], []
    ids = np.arange(n, dtype=np.int64)
    for k, (j, i) in enumerate(selected):
        route, t = routes[j], transforms[j]
        row = route.rows[i]
        frames.append(
            dict(frame_id=k, route=j, source_id=int(row['frame_id']), path=str(route.root / row['rgb']), source_index=i)
        )
        K.append(route.K[i])
        poses.append(t.cameras(route.poses[i : i + 1])[0])
        _, z, valid = route.image(i)
        if k == 0:
            h, w = z.shape
            shape = (n, h, w)
            depths = np.lib.format.open_memmap(cache / 'depth_m.npy', 'w+', np.float32, shape)
            good = np.lib.format.open_memmap(cache / 'good.npy', 'w+', np.bool_, shape)
        if z.shape != (h, w):
            raise ValueError('All routes must use the same depth grid')
        if k < ntrain:
            depths[k], good[k] = t.scale * z, valid
        else:
            depths[k], good[k] = 0, False
    depths.flush()
    good.flush()
    np.savez(cache / 'frames.npz', frame_ids=ids)
    np.savez(pose / 'cameras.npz', frame_ids=ids, c2w=poses, K=K)
    dump(pose / 'report.json', dict(units='arbitrary'))
    dump(pose / 'manifest.json', dict(frames=frames, resolution=[w, h]))
    dump(pose / 'selection.json', dict(train_indices=ids[:ntrain].tolist(), test_indices=ids[ntrain:].tolist()))
    return ids[:ntrain], np.array(poses[:ntrain]), np.array(K[:ntrain]), depths[:ntrain], good[:ntrain], frames[:ntrain]


def reconstruct(root, routes, transforms, steps=None):
    """Recompute neighbours in the shared frame. Do not append per-route clouds."""
    from recon.fusion.gpu import FramePoints, ImageReader
    from recon.pipeline import load_data, train
    from recon_core.fusion import gaussian_init_cloud

    ids, poses, K, depth, good, frames = prepare(root, routes, transforms)
    paths = {str(f['frame_id']): f['path'] for f in frames}
    gpu = FramePoints()
    counts = [0] * len(routes)
    cross = set()

    def points(i, poses, K, depth, good, neighbors, depth_range):
        j = frames[i]['route']
        for other in neighbors[i]:
            if frames[other]['route'] != j:
                cross.add(tuple(sorted((i, other))))
        xyz, keep = gpu(i, poses, K, depth, good, neighbors, depth_range=depth_range)
        counts[j] += len(xyz)
        return xyz, keep

    images = ImageReader(list(paths.values()), *depth.shape[1:])
    try:
        xyz, rgb, info = gaussian_init_cloud(
            ids, poses, K, depth, good, paths, max_points='auto', points_of=points, image_of=images
        )
    finally:
        images.close()
    if len(xyz) < 4 or not all(counts):
        raise ValueError('At least one route contributed no supported points')
    np.savez(root / 'fuse/gaussian_init.npz', points=xyz.astype(np.float32), colors=rgb.astype(np.float32))
    cfg = dict(
        protocol='phone',
        depth=dict(resolution=sorted(depth.shape[1:], reverse=True)),
        train=dict(init_cloud='footprint'),
    )
    data, image = load_data(cfg, root, init=True)
    used = {frames[i]['route'] for i in data['train_indices']}
    if len(used) != len(routes):
        raise ValueError('Normalization dropped a complete route')
    for j in used:
        frame = next(i for i in data['train_indices'] if frames[i]['route'] == j)
        image(frame, data['width'], data['height'])
    info.update(
        train_frames=len(data['train_indices']),
        test_frames=len(data['test_indices']),
        observations_by_route=counts,
        cross_route_neighbor_pairs=len(cross),
        units='reference (assumed)',
    )
    dump(root / 'fuse/report.json', info)
    if steps is not None:
        cfg['train']['steps'] = steps
        (root / 'train').mkdir()
        train(cfg, root / 'train', root)
    return info
