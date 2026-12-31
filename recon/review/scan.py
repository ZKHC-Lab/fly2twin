# SPDX-License-Identifier: Apache-2.0
"""Project rendered expected Z into the training cameras, never the reference images."""

import os
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from recon.geometry.transforms import resize_K
from recon.io.common import image_loader, load_json
from recon.pipeline import load_cameras

from .archive import masks, table


def cameras(root):
    data = load_cameras(root)
    ids = data['frame_ids']
    # The phone normalisation guard can drop cameras after selection.json was written.
    norm = root / 'train/normalization.json'
    dropped = load_json(norm)['dropped_frames'] if norm.exists() else []
    with np.load(root / 'train/train_visits.npz', allow_pickle=False) as z:
        visited = z['frame_ids'][z['visits'] > 0]
    train = data['train_indices']
    test = data['test_indices']
    selected = np.concatenate((train, test))
    if (selected < 0).any() or (selected >= len(ids)).any() or len(np.unique(selected)) != len(selected):
        raise ValueError('Invalid or overlapping camera split')
    if len(set(ids)) != len(ids) or not np.isin(visited, ids[train]).all():
        raise ValueError('Training visits and camera split do not match')
    train = train[np.isin(ids[train], visited)]
    test = np.sort(test[~np.isin(ids[test], dropped)])
    if len(train) < 3 or not len(test):
        raise ValueError('Need at least three distinct training cameras and one test camera')
    data.update(train_indices=train, test_indices=test)
    return data


def cached_inputs(root, data):
    cache = root / 'fuse/cache'
    ids, manifest = data['frame_ids'], data['manifest']
    with np.load(cache / 'frames.npz', allow_pickle=False) as z:
        if not np.array_equal(z['frame_ids'], ids):
            raise ValueError('Prior frame order mismatch')
    depth, good = [np.load(cache / name, mmap_mode='r', allow_pickle=False) for name in ('depth_m.npy', 'good.npy')]
    size, h, w = depth.shape
    if size != len(ids) or good.shape != depth.shape or good.dtype != np.bool_:
        raise ValueError('Expected camera-aligned depth and boolean mask stacks')
    K = resize_K(data['K'], w, h, *manifest['resolution'])
    paths = {r['frame_id']: Path(r['path']) for r in manifest['frames']}
    image = image_loader({str(k): str(v) for k, v in paths.items()}, cache_frames=0)

    def training_frame(i):
        return depth[i].copy(), good[i].copy(), image(ids[i], w, h)

    return K, paths, training_frame


def _project(torch, rays, pose, z, q, priors):
    inv, centers, K, depth, valid, rgb = priors
    h, w = z.shape
    ray = rays @ pose[:3, :3].T
    origin = pose[:3, 3]
    world = ray * z.reshape(-1, 1) + origin
    distance = ray.norm(dim=1) * z.flatten()
    direction = torch.nn.functional.normalize(ray, dim=1)
    counts = torch.zeros((4, len(world)), device='cuda', dtype=torch.int32)
    for start in range(0, len(inv), 48):
        s = slice(start, start + 48)
        xyz = inv[s, :3, :3] @ world.T + inv[s, :3, 3, None]
        Z = xyz[:, 2]
        iz = 1.0 / Z.clamp_min(1e-5)
        x, y = [(xyz[:, j] * iz * K[s, j, j, None] + K[s, j, 2, None]).round().int() for j in (0, 1)]
        inside = (Z > 0) & (x >= 0) & (x < 2 * w) & (y >= 0) & (y < 2 * h)
        idx = (y * (2 * w) + x).clamp(0, 4 * w * h - 1).long()
        length = xyz.square().sum(1).sqrt()
        dot = distance[None] + (origin[None] - centers[s]) @ direction.T
        near = inside & (dot >= 0.866025403784 * length) & (length <= 1.5 * distance[None])
        d = depth[s].gather(1, idx)
        agree = near & torch.isfinite(d) & (d > 0) & ((d - Z).abs() <= 0.1 * d)
        confident = agree & valid[s].gather(1, idx)
        color = rgb[s].gather(1, idx[..., None].expand(-1, -1, 3))
        match = agree & ((color.float() - q.reshape(1, -1, 3) * 255).abs().mean(2) <= 30)
        for total, predicate in zip(counts, (near, agree, confident, match)):
            total += predicate.sum(0, dtype=torch.int32)
    return counts.reshape(4, h, w)


def _draw(torch, splats, config, pose, K, priors, h, w):
    from recon.gaussian.render import render

    def blocks(x):
        return x.reshape(h, 4, w, 4, -1).mean((1, 3))

    unit = float(config['meters_per_unit'])
    normalized = pose.copy()
    normalized[:3, 3] = (pose[:3, 3] - config['normalization_center']) / unit
    kr = torch.as_tensor(resize_K(K, 4 * w, 4 * h, 2 * w, 2 * h), device='cuda', dtype=torch.float32)
    camera = torch.as_tensor(normalized, device='cuda', dtype=torch.float32)
    pred, alpha, _ = render(splats, camera[None], kr[None], 4 * w, 4 * h, depth=True)
    image = pred[0, :, :, :3].clamp(0, 1)
    a = blocks(alpha[0])[..., 0]
    # ED is already normalised per pixel. Weight only when downsampling a 4x4 block.
    z = blocks(pred[0, :, :, 3] * alpha[0, :, :, 0])[..., 0] * unit / a.clamp_min(1e-7)
    Q = resize_K(K, w, h, 2 * w, 2 * h)
    y, x = torch.meshgrid(torch.arange(h, device='cuda'), torch.arange(w, device='cuda'), indexing='ij')
    rays = torch.stack(((x - Q[0, 2]) / Q[0, 0], (y - Q[1, 2]) / Q[1, 1], torch.ones_like(y)), 2).float()
    T = torch.as_tensor(pose, device='cuda', dtype=torch.float32)
    near, depth, conf, color = _project(torch, rays.reshape(-1, 3), T, z, blocks(image), priors)
    opaque = (a >= 0.5) & torch.isfinite(z) & (z > 0)
    bits = torch.stack((opaque, near >= 3, depth >= 3, conf >= 2, color >= 2))
    return (image * 255).round().byte().cpu().numpy(), bits.cpu().numpy()


def scan(root, out, data, inputs, modes, start=0, stride=1, limit=None):
    import cv2
    import torch

    test = data['test_indices']
    selected = list(range(start, len(test), stride))[:limit]
    if not selected:
        raise ValueError('No test cameras in the requested range')
    # train.py records torch.__version__, a str subclass, in the checkpoint config.
    with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
        model = torch.load(root / 'train/final.pt', map_location='cpu', mmap=True, weights_only=True)
    config = model['config']
    if config['pose_opt']:
        raise ValueError('Camera residuals are not supported')
    train, poses = data['train_indices'], data['c2w']
    K, paths, training_frame = inputs
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    rows, refs = [], []
    with torch.no_grad():

        def gpu(x):
            return torch.as_tensor(x, device='cuda', dtype=torch.float32)

        splats = {k: v.cuda() for k, v in model['splats'].items()}
        for j, i in enumerate(train):
            d, good, image = training_frame(i)
            if not j:
                H, W = d.shape
                if H % 2 or W % 16:
                    raise ValueError('Depth height must be even and width divisible by 16')
                depth = torch.empty((len(train), H * W), device='cuda')
                valid = torch.empty_like(depth, dtype=torch.bool)
                rgb = torch.empty((*depth.shape, 3), device='cuda', dtype=torch.uint8)
            depth[j] = torch.from_numpy(d.reshape(-1))
            valid[j] = torch.from_numpy(good.reshape(-1))
            rgb[j] = torch.from_numpy(image.reshape(-1, 3))
        cameras_gpu = gpu(poses[train])
        priors = torch.linalg.inv(cameras_gpu), cameras_gpu[:, :3, 3], gpu(K[train]), depth, valid, rgb
        for n in selected:
            i = test[n]
            frame = int(data['frame_ids'][i])
            source = paths[frame].resolve(strict=True)
            refs.append(dict(frame=frame, path=os.path.relpath(source, out)))
            for mode in modes:
                p = poses[i].copy()
                yaw = {'turn': 60, 'back': 180}.get(mode, 0)
                p[:3, :3] = p[:3, :3] @ Rotation.from_euler('y', yaw, degrees=True).as_matrix()
                if mode == 'side':
                    p[:3, 3] += 0.5 * p[:3, 0]
                image, bits = _draw(torch, splats, config, p, K[i], priors, H // 2, W // 2)
                graded, strict = masks(bits)
                name = out / f'{n:03d}_{mode}'
                if not cv2.imwrite(str(name) + '.jpg', image[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 94]):
                    raise OSError(f'Cannot save render: {name}')
                np.savez_compressed(str(name) + '_e.npz', evidence=np.packbits(bits, axis=2), pose=p)
                rows.append(
                    dict(
                        route=root.name,
                        n=n,
                        step=stride,
                        frame=frame,
                        mode=mode,
                        seconds=float(data['timestamp_ns'][i]) / 1e9,
                        graded=graded.mean(),
                        strict=strict.mean(),
                    )
                )
    table(out / 'sources.csv', refs)
    table(out / 'graded.csv', rows)
