# SPDX-License-Identifier: Apache-2.0
"""Fixed-camera evaluation on a separate, externally located route. No test-image fitting."""

import numpy as np

from recon.geometry.transforms import resize_K, validate_c2w
from recon.io.common import digest, dump, image_loader, load_manifest


def load_route(path):
    manifest = load_manifest(path)
    rows = manifest['frames']
    if not isinstance(manifest.get('pose_source'), str) or not manifest['pose_source'].strip():
        raise ValueError('Route needs pose_source identifying the independent camera localisation')
    if manifest.get('units', 'meters') != 'meters' or 'scale_assumption' in manifest:
        raise ValueError('Route requires externally calibrated metric poses')
    resolution = manifest.get('resolution')
    if (
        not isinstance(resolution, list)
        or len(resolution) != 2
        or any(type(v) is not int or v <= 0 for v in resolution)
    ):
        raise ValueError('Route resolution must be [width, height] in pixels')
    K = np.asarray(manifest.get('K'), float)
    if (
        K.shape != (3, 3)
        or not np.isfinite(K).all()
        or min(K[0, 0], K[1, 1]) <= 0
        or not np.allclose(K[2], [0, 0, 1])
        or K[0, 1]
        or K[1, 0]
    ):
        raise ValueError('Route needs a calibrated pinhole K')
    if not rows or any('c2w' not in r for r in rows):
        raise ValueError('Route needs at least one image and a fixed c2w for every image')
    for key in ('frame_id', 'timestamp_ns'):
        values = [r.get(key) for r in rows]
        if any(type(v) is not int for v in values) or any(a >= b for a, b in zip(values, values[1:])):
            raise ValueError(f'Route needs increasing integer {key}')
    validate_c2w(np.asarray([r['c2w'] for r in rows], float), len(rows))
    return manifest


def route_cameras(path, center, meters, width, height):
    """Keep the fitted scene fixed; transform only the independent cameras into its training frame."""
    route = load_route(path)
    frames = route['frames']
    poses = np.asarray([r['c2w'] for r in frames], float)
    poses[:, :3, 3] = (poses[:, :3, 3] - center) / meters
    K = resize_K(np.asarray(route['K'], float), width, height, *route['resolution'])
    return dict(
        frame_ids=np.asarray([r['frame_id'] for r in frames]),
        c2w=poses.astype(np.float32),
        K=np.repeat(K[None].astype(np.float32), len(frames), axis=0),
        paths={str(r['frame_id']): r['path'] for r in frames},
        pose_source=route['pose_source'],
    )


def score_route(path, out, data, checkpoint):
    import torch
    from recon.gaussian.render import render
    from .evaluate import image_metrics

    w, h = data['width'], data['height']
    views = route_cameras(path, data['center'], data['meters_per_unit'], w, h)
    image = image_loader(views['paths'], 0)
    metrics = image_metrics()
    rows = []
    with torch.no_grad():
        splats = {k: v.cuda() for k, v in checkpoint['splats'].items()}
        poses, intrinsics = (torch.from_numpy(views[k]).cuda() for k in ('c2w', 'K'))
        for i, frame in enumerate(views['frame_ids']):
            prediction, _, _ = render(splats, poses[i : i + 1], intrinsics[i : i + 1], w, h)
            target = torch.from_numpy(image(int(frame), w, h)).cuda().float()[None] / 255
            rows.append(dict(frame=int(frame), **metrics(prediction, target)))
    psnr = sorted(row['psnr'] for row in rows)
    dump(out / 'per_frame.json', rows)
    dump(
        out / 'metrics.json',
        dict(
            frames=len(rows),
            resolution=[w, h],
            pose_source=views['pose_source'],
            manifest_sha256=digest(path),
            fit_steps=0,
            fixed={k: float(np.mean([r[k] for r in rows])) for k in ('psnr', 'ssim', 'lpips')},
            psnr_p10=float(np.percentile(psnr, 10)),
            worst_tenth_psnr_mean=float(np.mean(psnr[: (len(rows) + 9) // 10])),
        ),
    )
