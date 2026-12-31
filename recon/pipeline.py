# SPDX-License-Identifier: Apache-2.0
"""Content-addressed, independently restartable offline stages."""

from pathlib import Path
import ast
import hashlib
import json
import time
import numpy as np
from .io.common import load_json, load_manifest, stage_file, stage_manifest, dump, digest, image_loader
from .geometry.transforms import resize_K, normalization, robust_normalization, validate_c2w

STAGES = ('prepare', 'pose', 'depth', 'fuse', 'train', 'eval', 'export')


def file_inputs(cfg):
    """Enumerate explicit input files, including images and cached predictions."""
    if cfg.get('video'):
        paths = [Path(cfg['video'])]
    elif cfg.get('delivery'):
        from .io.delivery import files

        paths = files(cfg['delivery'])
    else:
        paths = [Path(cfg['manifest'])]
        manifest = load_manifest(cfg['manifest'])
        paths += [Path(row['path']) for row in manifest['frames']]
    for key in ('cameras', 'selection', 'normalization_file', 'body_poses'):
        if cfg.get(key):
            paths.append(Path(cfg[key]))
    depth = cfg.get('depth', {})
    if depth.get('cache'):
        folder = Path(depth['cache'])
        paths.append(folder / 'windows.json')
        paths += [folder / w['id'] / 'prediction.npz' for w in load_json(folder / 'windows.json')['windows']]
    if depth.get('weights'):
        paths.append(Path(depth['weights']))
    pose = cfg.get('pose', {})
    if pose.get('xfeat_weights'):
        paths.append(Path(pose['xfeat_weights']))
    metric = pose.get('metric', {})
    if isinstance(metric, dict) and isinstance(metric.get('position_track'), str) and metric['position_track'].strip():
        paths.append(Path(metric['position_track']))
    if isinstance(metric, dict) and metric.get('luma_imu') is True and cfg.get('video'):
        from .poses.luma import sidecars

        paths.extend(sidecars(cfg['video']))
    if cfg.get('eval', {}).get('omega_dir'):
        folder = Path(cfg['eval']['omega_dir'])
        paths += [folder / name for name in ('depth.npy', 'conf.npy', 'frame_ids.npy')]
    return sorted(set(paths))


def source_digest(path):
    """Python source by syntax tree, so formatting and comments keep the cache.

    ast.dump changes between Python minor versions, so another interpreter gives another fingerprint.
    """
    return hashlib.sha256(ast.dump(ast.parse(path.read_bytes(), filename=str(path))).encode()).hexdigest()


def fingerprint(cfg):
    h = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode())
    route = cfg.get('eval', {}).get('route_manifest')
    inputs = set()
    for path in file_inputs(cfg):
        h.update(str(path).encode())
        sha = digest(path)
        h.update(sha.encode())
        if route:
            inputs.add(sha)
    if route:
        # Include evaluation inputs in cache invalidation, but never append them to reconstruction frames.
        from .evaluation.route import load_route

        manifest = load_route(route)
        h.update(digest(route).encode())
        for row in manifest['frames']:
            sha = digest(row['path'])
            if sha in inputs:
                raise ValueError('Route images overlap reconstruction inputs: ' + row['path'])
            h.update(sha.encode())
    # Cache also invalidates when installed numerical code changes.
    for path in sorted(Path(__file__).parent.rglob('*.py')):
        h.update(path.relative_to(Path(__file__).parent).as_posix().encode())
        h.update(source_digest(path).encode())
    import recon_core

    core = Path(recon_core.__file__).parent
    for path in sorted(core.rglob('*.py')):
        relative = path.relative_to(core)
        if relative.parts[0] == 'tests':
            continue
        h.update(('recon_core/' + relative.as_posix()).encode())
        h.update(source_digest(path).encode())
    # The depth model's code is not part of these packages: without it, replacing the inference code under
    # depth.omega_source would leave the fingerprint, and with it the cached stages, unchanged.
    depth = cfg.get('depth', {})
    if 'weights' in depth or 'omega_source' in depth:
        omega = Path(depth.get('omega_source', Path(__file__).resolve().parents[1] / 'third_party' / 'vggt-omega'))
        sources = sorted(p for p in omega.rglob('*.py') if 'tests' not in p.relative_to(omega).parts)
        if not sources:
            raise FileNotFoundError(f'No depth model code under {omega} (depth.omega_source)')
        for path in sources:
            h.update(('omega/' + path.relative_to(omega).as_posix()).encode())
            h.update(source_digest(path).encode())
    return h.hexdigest()


def prepare(cfg, out):
    if cfg.get('video'):
        from .video.extract_frames import prepare_video

        manifest = prepare_video(cfg, out)
    elif cfg.get('delivery'):
        from .io.delivery import load

        manifest, source = load(cfg['delivery'])
        dump(
            out / 'delivery.json',
            dict(package=str(Path(cfg['delivery']).resolve()), pose_source=source, frames=len(manifest['frames'])),
        )
    else:
        manifest = load_manifest(cfg['manifest'])
    if cfg.get('exclude_frames'):
        # Explicit, recorded removal (e.g. frames SfM cannot register); never silent.
        drop = set(int(i) for i in cfg['exclude_frames'])
        missing = drop - {int(r['frame_id']) for r in manifest['frames']}
        if missing:
            raise ValueError(f'exclude_frames not in manifest: {sorted(missing)}')
        manifest = dict(manifest, frames=[r for r in manifest['frames'] if int(r['frame_id']) not in drop])
        dump(out / 'excluded_frames.json', dict(frame_ids=sorted(drop), remaining=len(manifest['frames'])))
    rows = manifest['frames']
    ids = np.asarray([r['frame_id'] for r in rows])
    times = np.asarray([r['timestamp_ns'] for r in rows], np.int64)
    if len(ids) < 2 or len(set(ids.tolist())) != len(ids) or np.any(np.diff(ids) <= 0) or np.any(np.diff(times) <= 0):
        raise ValueError('Manifest needs unique increasing integer IDs and increasing timestamp_ns')
    if ids.dtype.kind not in 'iu':
        raise ValueError('Frame IDs must be integers')
    poses = None
    sparse = {}
    if cfg.get('cameras'):
        with np.load(cfg['cameras'], allow_pickle=False) as z:
            np.testing.assert_array_equal(z['frame_ids'], ids)
            poses = z['c2w'].copy()
            K = z['K'].copy()
            sparse = {key: z[key].copy() for key in ('points', 'colors') if key in z}
    else:
        if 'K' not in manifest and (cfg.get('body_poses') or all('c2w' in r for r in rows)):
            raise ValueError('Calibrated pose modes require manifest K')
        # Image-only SfM estimates its shared camera; this placeholder is never used for rendering.
        K = np.broadcast_to(np.asarray(manifest.get('K', np.eye(3)), float), (len(ids), 3, 3)).copy()
        if cfg.get('body_poses'):
            from .geometry.transforms import interpolate, deduplicate

            with np.load(cfg['body_poses'], allow_pickle=False) as z:
                t, p, q = deduplicate(z['timestamp_ns'], z['position'], z['quaternion_xyzw'])
            poses, valid = interpolate(times, t, p, q, cfg['body_from_camera'], cfg.get('time_offset_ms', 0))
            if not valid.all():
                raise ValueError('Images outside body trajectory; trim them explicitly')
        elif all('c2w' in r for r in rows):
            poses = np.array([r['c2w'] for r in rows], float)
    if poses is not None:
        validate_c2w(poses, len(ids))
    elif cfg.get('eval', {}).get('route_manifest'):
        raise ValueError('eval.route_manifest requires known external poses for the reconstruction')
    # Blur reference is the candidate sequence, before motion-keyframe thinning.
    from .keyframes.selection import blur_mask
    import cv2

    sharp = []
    for row in rows:
        im = cv2.imread(row['path'], 0)
        if im is None:
            raise ValueError(f'Cannot decode {row["path"]}')
        sharp.append(cv2.Laplacian(cv2.resize(im, (640, 360), interpolation=cv2.INTER_AREA), cv2.CV_64F).var())
    blur, _ = blur_mask(sharp)
    if cfg.get('keyframes', {}).get('enabled', False):
        if poses is None:
            raise ValueError('Motion keyframes require poses')
        from .keyframes.selection import select

        options = {k: v for k, v in cfg['keyframes'].items() if k != 'enabled'}
        chosen = select(times, poses, **options)
        ids, times, poses, K = ids[chosen], times[chosen], poses[chosen], K[chosen]
        rows = [rows[i] for i in chosen]
        blur = blur[chosen]
    if cfg.get('selection'):
        selection = load_json(cfg['selection'])
        for key in ('train', 'test'):
            ix = np.asarray(selection[key + '_indices'], int)
            if (ix < 0).any() or (ix >= len(ids)).any() or len(set(ix)) != len(ix):
                raise ValueError('Invalid split indices')
            expected = selection.get(key + '_frame_ids')
            if expected is not None:
                np.testing.assert_array_equal(ids[ix], expected)
        # Frozen splits are authoritative; never recalculate historical blur selection.
    else:
        mode = cfg.get('split', {}).get('mode', 'holdout')
        if mode not in ('holdout', 'all_clear'):
            raise ValueError('Unknown split mode')
        test = np.arange(7, len(ids), 8) if mode == 'holdout' else np.array([], dtype=int)
        candidates = np.flatnonzero(~blur) if cfg.get('split', {}).get('exclude_blur', True) else np.arange(len(ids))
        train = np.setdiff1d(candidates, test)
        selection = dict(
            train_indices=train.tolist(),
            test_indices=test.tolist(),
            train_frame_ids=ids[train].tolist(),
            test_frame_ids=ids[test].tolist(),
            interpolation_frame_ids=ids[test].tolist(),
            holdout_frame_ids=[],
        )
    if set(selection['train_indices']) & set(selection['test_indices']):
        raise ValueError('Train/test overlap')
    subsets = {k: selection[k + '_frame_ids'] for k in ('holdout', 'interpolation') if k + '_frame_ids' in selection}
    if subsets and set().union(*map(set, subsets.values())) != set(ids[selection['test_indices']]):
        raise ValueError('Test subset IDs disagree with frozen test indices')
    if not subsets:
        subsets = {'test': ids[selection['test_indices']].tolist()}
    dump(out / 'manifest.json', dict(manifest, frames=rows))
    dump(out / 'selection.json', selection)
    dump(out / 'subsets.json', subsets)
    arrays = dict(frame_ids=ids, timestamp_ns=times, K=K, blur=blur, **sparse)
    if poses is not None:
        arrays['c2w'] = poses
    np.savez(out / 'inputs.npz', **arrays)


def split_without(selection, subsets, prepared, kept):
    """The prepared split and test subsets for the frames `kept` of `prepared` (frame ids, both in prepared order).

    `*_indices` are re-indexed into the kept frames, `*_frame_ids` and the subsets lose the dropped frames.
    """
    position = {int(frame): k for k, frame in enumerate(kept)}
    prepared = [int(frame) for frame in prepared]
    result = {}
    for key, value in selection.items():
        if key.endswith('_indices'):
            result[key] = [position[prepared[i]] for i in value if prepared[i] in position]
        elif key.endswith('_frame_ids'):
            result[key] = [frame for frame in value if int(frame) in position]
        else:
            result[key] = value
    return result, {name: [frame for frame in frames if int(frame) in position] for name, frames in subsets.items()}


def pose(cfg, out, root):
    from .poses.pipeline import estimate

    with np.load(root / 'prepare/inputs.npz', allow_pickle=False) as z:
        data = dict(z)
    manifest = load_json(root / 'prepare/manifest.json')
    settings = cfg.get('pose', {})
    provider = settings.get('provider', 'external' if 'c2w' in data else 'colmap')
    refine = settings.get('refine', 'none')
    metric = settings.get('metric', {})
    unitless = provider != 'external' or settings.get('units', 'meters') == 'arbitrary'
    track = metric.get('position_track')
    inertial = metric.get('luma_imu', False)
    if unitless and metric.get('camera_height_m') is None and metric.get('speed_mps') is None and track is None and not inertial:
        from .config import UNITLESS

        raise ValueError(UNITLESS.format(provider=provider))
    if provider == 'external':
        report = dict(
            provider=provider,
            registered=len(data['frame_ids']),
            input_frames=len(data['frame_ids']),
            units=settings.get('units', 'meters'),
            recomputed=False,
        )
    else:
        prepared = data['frame_ids']
        if provider == 'vggt':
            from .poses.vggt import reconstruct

            data, report = reconstruct(data, manifest, out, cfg.get('sfm', {}), cfg.get('depth', {}))
        else:
            from .sfm import reconstruct

            data, report = reconstruct(data, manifest, out, cfg.get('sfm', {}))
        if len(data['frame_ids']) < len(prepared):
            selection, subsets = split_without(
                load_json(root / 'prepare/selection.json'), load_json(root / 'prepare/subsets.json'), prepared, data['frame_ids']
            )
            dump(out / 'selection.json', selection)
            dump(out / 'subsets.json', subsets)
    height, speed = (settings.get('metric', {}).get(key) for key in ('camera_height_m', 'speed_mps'))
    if 'up_from' in settings.get('metric', {}) and report['units'] != 'arbitrary':
        raise ValueError('pose.metric.up_from sets the up direction of poses without a unit; these poses are in metres')
    if report['units'] != 'arbitrary' and track is not None:
        raise ValueError('pose.metric.position_track cannot rescale poses already in metres')
    if report['units'] == 'arbitrary' and (height is not None or speed is not None or track is not None or inertial):
        from .poses.metric import camera_height_scale, position_scale, speed_scale

        if inertial:
            from .poses.luma import resolve

            scale, diagnostic = resolve(cfg['video'], load_json(root / 'prepare/extract.json'), data, speed)
        elif track is not None:
            scale, diagnostic = position_scale(data['c2w'], data['frame_ids'], data['timestamp_ns'], track)
        elif height is not None:
            scale, diagnostic = camera_height_scale(data['c2w'], data['points'], height)
        else:
            kwargs = {'time_based': True} if metric.get('time_based') else {}
            scale, diagnostic = speed_scale(data['c2w'], data['timestamp_ns'], speed, **kwargs)
            if settings.get('metric', {}).get('up_from', 'walk') == 'images':
                from .poses.gravity import replace_walk_up

                frames = load_json(out / 'manifest.json' if (out / 'manifest.json').exists() else root / 'prepare/manifest.json')
                path = {int(r['frame_id']): r['path'] for r in frames['frames']}
                diagnostic = replace_walk_up(diagnostic, data['c2w'], data['K'], [path[int(f)] for f in data['frame_ids']])
        data['c2w'][:, :3, 3] *= scale
        if 'points' in data:  # external poses come without a sparse cloud
            data['points'] *= scale
        report.update(units='meters', scale_assumption=diagnostic)
    if refine == 'ba':
        refinement = out / 'refine'
        refinement.mkdir()
        if (out / 'manifest.json').exists():
            manifest = load_json(out / 'manifest.json')
        estimate(data, manifest, refinement, dict(settings, units=report['units'], gpu=cfg.get('sfm', {}).get('gpu', True)))
        with np.load(refinement / 'cameras.npz', allow_pickle=False) as z:
            data = dict(z)
        report['refinement'] = load_json(refinement / 'report.json')
    report.update(provider=provider, refine=refine)
    np.savez(out / 'cameras.npz', **data)
    dump(out / 'report.json', report)


def depth(cfg, out, root):
    settings = cfg.get('depth', {})
    if settings.get('cache'):
        dump(out / 'source.json', dict(folder=str(Path(settings['cache']).resolve()), reused_predictions=True))
        return
    from .depth.backends import infer_windows

    infer_windows(stage_manifest(root), settings, out)
    dump(out / 'source.json', dict(folder=str(out.resolve()), reused_predictions=False))


def depth_grid(cfg, manifest):
    """(width, height) of the depth maps for these frames.

    `depth.resolution` is written long edge first, as for landscape frames; the model keeps the aspect of the
    frames it is given, so for portrait frames (a phone held upright) the grid is the other way round.
    """
    width, height = cfg.get('depth', {}).get('resolution', [512, 288])
    frame_width, frame_height = manifest['resolution']
    return (height, width) if (frame_height > frame_width) != (height > width) else (width, height)


def fuse(cfg, out, root):
    from .config import init_point_limit
    from .depth.cache import load_windows
    from recon_core.scale import batch_window_scales
    from .fusion.cloud import cache_depths
    from recon_core.fusion import colored_cloud

    data = load_cameras(root)
    ids, poses, K = data['frame_ids'], data['c2w'], data['K']
    train = data['train_indices']
    train_ids = ids[train]
    folder = Path(load_json(root / 'depth/source.json')['folder'])
    width, height = depth_grid(cfg, data['manifest'])
    windows = load_windows(folder, ids, width, height)
    retained = []
    for win in windows:
        keep = np.isin(win['idx'], train_ids)
        if keep.any():
            retained.append(
                dict(
                    id=win['id'],
                    idx=win['idx'][keep],
                    new=np.intersect1d(win['new'], train_ids),
                    **{k: win[k][keep] for k in ('vc', 'vR', 'depth', 'conf')},
                )
            )
    del windows
    scales, trajectory, edges = batch_window_scales(retained, ids, poses)
    depths, good, loose, frame_scales = cache_depths(retained, scales, ids, out / 'cache', width, height)
    paths = {str(r['frame_id']): r['path'] for r in data['manifest']['frames']}
    sw, sh = data['manifest']['resolution']
    # The delivered cloud keeps every 2 cm voxel; fusion.max_points (optional) caps it by enlarging the voxel.
    cap = int(cfg.get('fusion', {}).get('max_points') or 0)
    if 0 < cap < 4:
        raise ValueError('fusion.max_points must be at least 4 (leave it unset to keep every 2 cm voxel)')
    Kd, depth_train, good_train = resize_K(K[train], width, height, sw, sh), depths[train], good[train]
    fusion = cfg.get('fusion', {})
    frame_mode = fusion.get('scale_mode', 'window') == 'frame'
    revisit = fusion.get('revisit', False)
    extra, diagnostics = {}, {}
    if frame_mode or revisit:
        owner = np.full(len(ids), -1)
        for k, win in enumerate(retained):
            owner[np.searchsorted(ids, win['new'])] = k
        owner = owner[train]
    del retained
    if frame_mode:
        from .fusion.cloud import frame_scale_factors

        factor, diagnostics['frame_scale_fit'] = frame_scale_factors(
            train_ids, poses[train], Kd, depth_train, owner, scales, trajectory, edges
        )
        depth_train *= factor[:, None, None].astype(np.float32)
        frame_scales[train] *= factor
        extra['frame_scale_factor'] = factor
    if revisit:
        # Keep this last multiplier separate: lidar-landing can undo just the revisit correction.
        from recon_core.revisit import frame_log_scale_corrections

        corrections, diagnostics['revisit'] = frame_log_scale_corrections(poses[train], Kd, depth_train, good_train, owner)
        factor = np.exp(corrections)
        depth_train *= factor[:, None, None].astype(np.float32)
        frame_scales[train] *= factor
        extra['revisit_log_scale'] = corrections
    if frame_mode or revisit:
        depths[train] = depth_train
        depths.flush()
    # fusion.gpu (on by default): the multiview check on the GPU, frames decoded once in threads (recon/fusion/gpu.py)
    start_cap = init_point_limit(fusion)
    init_options = {}
    if 'init_block_size' in fusion:
        from .fusion.blocks import gaussian_init_cloud

        init_options.update(block_size=fusion['init_block_size'], overlap=fusion.get('init_block_overlap'))
    else:
        from recon_core.fusion import gaussian_init_cloud

    gpu = {}
    if cfg.get('fusion', {}).get('gpu', True):
        from .fusion.gpu import FramePoints, ImageReader

        gpu['points_of'] = FramePoints()  # fails before any decoding starts when there is no CUDA device
        gpu['image_of'] = ImageReader([paths[str(f)] for f in train_ids], *depth_train.shape[1:])
    try:
        xyz, rgb, info = colored_cloud(train_ids, poses[train], Kd, depth_train, good_train, paths, max_points=cap, **gpu)
        if len(xyz) < 4:
            raise ValueError('Insufficient fused points')
        np.savez(out / 'initial.npz', points=xyz.astype(np.float32), colors=rgb.astype(np.float32))
        # A second cloud for the Gaussians to start from: complete rather than accurate (recon_core.fusion docstring).
        start, start_rgb, start_info = gaussian_init_cloud(
            train_ids, poses[train], Kd, depth_train, loose[train], paths, max_points=start_cap,
            max_gaussians=cfg.get('train', {}).get('max_gaussians'), **gpu, **init_options
        )
    finally:
        if gpu:
            gpu['image_of'].close()
    if len(start) < 4:
        raise ValueError('Insufficient points to initialize Gaussians')
    np.savez(out / 'gaussian_init.npz', points=start.astype(np.float32), colors=start_rgb.astype(np.float32))
    np.savez(out / 'scales.npz', frame_ids=train_ids, scales=frame_scales[train], window_scales=scales, **extra)
    dump(
        out / 'report.json',
        dict(
            frame_count=len(train),
            depth_slots=len(ids),
            populated_slots=int(np.any(good, axis=(1, 2)).sum()),
            points_at_2cm=info['points_2cm'],
            points=info['points'],
            voxel_m=info['voxel_m'],
            gaussian_init=start_info,
            window_scales=scales.tolist(),
            trajectory=trajectory,
            edges=edges,
            **diagnostics,
        ),
    )


def wal_size(path):
    """Size of an SQLite WAL file; 0 when there is none (it may vanish when its last reader closes)."""
    try:
        return path.stat().st_size
    except FileNotFoundError:
        return 0


def settle_sqlite(path):
    """Checkpoint a WAL-mode SQLite database into its main file and truncate the WAL; True when that succeeded
    (False: a reader still holds an older snapshot, so the WAL could not be emptied)."""
    import sqlite3

    con = sqlite3.connect(path)
    try:
        busy = con.execute('PRAGMA wal_checkpoint(TRUNCATE)').fetchone()[0]
    finally:
        con.close()
    return busy == 0


def load_cameras(root):
    """Pose-stage cameras with the prepared split and the stage manifest, not normalized."""
    with np.load(root / 'pose/cameras.npz', allow_pickle=False) as z:
        data = dict(z)
    selection = load_json(stage_file(root, 'selection.json'))
    data.update(
        manifest=stage_manifest(root),
        train_indices=np.array(selection['train_indices'], int),
        test_indices=np.array(selection['test_indices'], int),
        arbitrary_scale=load_json(root / 'pose/report.json').get('units') == 'arbitrary',
    )
    return data


def load_data(cfg, root, init=False):
    """Cameras in normalized training coordinates and an image source; the protocol picks the normalization.

    drone: mean training centre and maximum radius (or a fixed normalization), K resized to
    train.resolution with pixel centres. phone: the reference phone run's median/P95 normalization,
    which also drops outlier cameras from the split, and K scaled proportionally to train.max_width.
    The phone protocol always loads the fused initial cloud, which its evaluation reads.
    """
    data = load_cameras(root)
    poses, K = data['c2w'], data['K']
    settings = cfg.get('train', {})
    sw, sh = data['manifest']['resolution']
    phone = cfg.get('protocol', 'drone') == 'phone'
    normalized = poses.astype(np.float32).copy()
    if phone:
        data['registered_indices'] = np.arange(len(data['frame_ids']))
        norm = robust_normalization(data)
        center, meters = np.array(norm['center']), norm['p95_radius']
        normalized[:, :3, 3] = (normalized[:, :3, 3] - center) / meters
        locations = normalized[data['registered_indices'], :3, 3]
        scale = float(np.linalg.norm(locations - locations.mean(0), axis=1).max()) * 1.1
        w = min(settings.get('max_width', 1600) or sw, sw)
        h = int(round(sh * w / sw))
        resized = K.copy()
        resized[:, :2, :] *= w / sw
        data.update(normalization=norm, scale=meters, group='B0', camera_group='provider')
    else:
        fixed = load_json(cfg['normalization_file']) if cfg.get('normalization_file') else cfg.get('normalization')
        center, meters, scale = normalization(poses, data['train_indices'], fixed)
        # The reference drone run cast poses to float32 first, then translated in float64.
        source = normalized if cfg.get('normalization_cast_first', False) else poses
        normalized[:, :3, 3] = (source[:, :3, 3] - center) / meters
        w, h = settings.get('resolution', [640, 360])
        resized = resize_K(K, w, h, sw, sh)
        data.update(group='BEST', camera_group='mixed')
    data.update(
        c2w_m=poses,
        K_native=K,
        c2w=normalized,
        K=resized.astype(np.float32),
        center=center.tolist(),
        meters_per_unit=meters,
        scene_scale=scale,
        width=w,
        height=h,
        image_cache_frames=settings.get('image_cache_frames', 32),
    )
    if init or phone:
        # Training starts from the wider cloud; everything else reads the delivered one.
        dense = init and settings.get('init_cloud', 'footprint') == 'footprint'
        with np.load(root / ('fuse/gaussian_init.npz' if dense else 'fuse/initial.npz'), allow_pickle=False) as z:
            data.update(
                points=((z['points'] - center) / meters).astype(np.float32), colors=z['colors'].astype(np.float32)
            )
    image = image_loader(
        {str(r['frame_id']): r['path'] for r in data['manifest']['frames']}, data['image_cache_frames']
    )
    return data, image


def gpu_data(cfg, root, init=False):
    import torch
    import cv2

    torch.set_num_threads(int(cfg.get('threads', 4)))
    cv2.setNumThreads(1)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required for Gaussian training/evaluation')
    data, image = load_data(cfg, root, init)
    data['c2w'], data['K'] = (torch.from_numpy(data[k]).cuda() for k in ('c2w', 'K'))
    return data, image


def train(cfg, out, root):
    from .gaussian.train import train as fit

    data, image = gpu_data(cfg, root, True)
    if cfg.get('protocol', 'drone') == 'phone':
        dump(out / 'normalization.json', data['normalization'])
    settings = dict(cfg.get('train', {}))
    settings.setdefault('depth_shape', list(reversed(depth_grid(cfg, data['manifest']))))
    fit(data, out, root / 'fuse/cache', image, settings)


def evaluate(cfg, out, root):
    import torch
    from .evaluation.evaluate import evaluate as score

    data, image = gpu_data(cfg, root)
    ck = torch.load(root / 'train/final.pt', map_location='cpu', weights_only=False)
    score(cfg, root, out, data, ck, image)
    route = cfg.get('eval', {}).get('route_manifest')
    if route:
        from .evaluation.route import score_route

        score_route(route, out / 'route', data, ck)


def export(cfg, out, root):
    from .io.export import export_scene

    data, _ = load_data(cfg, root)
    ex = cfg.get('export', {})
    export_scene(
        root,
        out,
        data,
        reference_drone=ex.get('reference_drone', False),
        name=ex.get('name'),
        subtitle=ex.get('subtitle'),
    )


def timings(path):
    """Wall seconds a run recorded: per stage (complete.json `seconds`) and, for the `vggt` pose stage, per step and
    per BA round (pose/report.json). `path` is a run folder or an output folder (then its latest.json run).
    Runs made before 2026-12-02 have none of these."""
    root = Path(path)
    if (root / 'latest.json').is_file():
        latest = load_json(root / 'latest.json')
        root = root / latest['fingerprint'] if (root / latest['fingerprint']).is_dir() else Path(latest['root'])  # copied outputs
    out = dict(run=str(root), stages={})
    for stage in STAGES:
        if (root / stage / 'complete.json').is_file():
            out['stages'][stage] = load_json(root / stage / 'complete.json').get('seconds')
    if (root / 'pose/report.json').is_file():
        report = load_json(root / 'pose/report.json')
        for key, name in (('seconds', 'pose_steps'), ('matching_seconds', 'matching'), ('threads', 'threads'), ('devices', 'devices')):
            if report.get(key) is not None:
                out[name] = report[key]
        rounds = [
            dict(threshold_px=r['threshold_px'], triangulation=r.get('triangulation_seconds'), adjustment=r.get('adjustment_seconds'), solver=r.get('solver'), device=r.get('device'))
            for r in report.get('rounds', [])
            if 'adjustment_seconds' in r
        ]
        if rounds:
            out['ba_rounds'] = rounds
        guard = report.get('focal_guard') or {}
        if guard.get('round_seconds'):
            out['focal_guard'] = dict(
                used='fixed_focal' if guard.get('focal_fixed') else 'self_calibrated',
                round_seconds=guard['round_seconds'],  # [triangulation, solver] per round, both attempts
                discarded_solver=[r.get('solver') for r in guard.get('discarded_rounds') or []],
            )
    if (root / 'train/train_stats.json').is_file():
        out['training_loop_seconds'] = load_json(root / 'train/train_stats.json').get('train_seconds')  # across resumptions
    return out


def _verify_cached(out, key):
    """Verify a completed stage without opening SQLite databases or modifying the run."""
    error = f'Cached {out.name} artifact changed; choose a fresh output directory'
    try:
        record = load_json(out / 'complete.json')
    except ValueError as exc:
        raise RuntimeError(error) from exc
    if not isinstance(record, dict) or record.get('fingerprint') != key:
        raise RuntimeError(f'Cached {out.name} fingerprint mismatch; choose a fresh output directory')
    outputs = record.get('outputs')
    if not isinstance(outputs, dict) or not outputs:
        raise RuntimeError(error)
    if out.name == 'pose':
        # stage_file prefers these optional replacements to the recorded prepare files.
        for name in ('manifest.json', 'selection.json', 'subsets.json'):
            if name not in outputs and stage_file(out.parent, name).parent == out:
                raise RuntimeError(f'{error} (unrecorded {name})')
    # A database whose WAL holds writes is not the recorded one, whatever its main file says.
    for name in outputs:
        if name.endswith('.db') and wal_size(out / (name + '-wal')):
            raise RuntimeError(f'{error} (nonempty {name}-wal)')
    for name, sha in outputs.items():
        path = out / name
        if not path.is_file() or digest(path) != sha:
            raise RuntimeError(f'{error} ({name})')


def run(cfg, through='export', only=None, progress=None):
    """Run the stages (all up to `through`, or `only` one) and return the run folder. `progress`, when given, is
    called with one dict per event: {'event': 'run', 'run', 'stages'} once the run folder is known, then for every
    stage {'event': 'stage', 'stage', 'index', 'count', 'state'} with state cached, running or resuming, and
    state done with its 'seconds'. This is the event stream of `recon run --events` (SCENE_PACKAGE.md)."""
    from .config import validate

    validate(cfg)
    key = fingerprint(cfg)
    root = Path(cfg['output']) / key
    if only:
        for stage in STAGES[:STAGES.index(only)]:
            if not (root / stage / 'complete.json').is_file():
                raise RuntimeError(f'Run prerequisite stage {stage} first')
            _verify_cached(root / stage, key)
    root.mkdir(parents=True, exist_ok=True)
    dump(Path(cfg['output']) / 'latest.json', dict(root=str(root.resolve()), fingerprint=key))
    planned = [only] if only else list(STAGES[: STAGES.index(through) + 1])
    note = progress or (lambda record: None)
    note(dict(event='run', run=str(root.resolve()), stages=planned))

    def step(stage, state, **extra):
        note(dict(event='stage', stage=stage, index=planned.index(stage) + 1, count=len(planned), state=state, **extra))

    functions = dict(
        prepare=lambda c, o, r: prepare(c, o),
        pose=pose,
        depth=depth,
        fuse=fuse,
        train=train,
        eval=evaluate,
        export=export,
    )
    for stage in (only,) if only else STAGES:
        out = root / stage
        marker = out / 'complete.json'
        if marker.exists():
            _verify_cached(out, key)
            print(f'{stage}: cached', flush=True)
            step(stage, 'cached')
            if stage == through:
                break
            continue
        resume = stage == 'train' and (out / 'checkpoint.pt').is_file()
        if out.exists() and any(out.iterdir()) and not resume:
            raise RuntimeError(f'Incomplete stage {stage} at {out}; inspect it and choose a fresh output directory')
        out.mkdir(exist_ok=True)
        print(f'{stage}: {"resuming from its checkpoint" if resume else "running"}', flush=True)
        step(stage, 'resuming' if resume else 'running')
        start = time.perf_counter()
        functions[stage](cfg, out, root)
        seconds = round(time.perf_counter() - start, 1)
        # SQLite keeps recent writes in a -wal file next to the database, and any later connection that closes
        # removes it: write the WAL into the database first, then record the database alone (the WAL only when it
        # could not be emptied, so that the record still covers everything written).
        for database in sorted(out.rglob('*.db')):
            if not settle_sqlite(database):
                raise RuntimeError(f'Could not write the WAL of {database} into it (another process holds the database); rerun the stage')
        transient = lambda p: p.name.endswith('.db-shm') or (p.name.endswith('.db-wal') and wal_size(p) == 0)
        outputs = {str(p.relative_to(out)): digest(p) for p in sorted(out.rglob('*')) if p.is_file() and not transient(p)}
        dump(marker, dict(fingerprint=key, outputs=outputs, seconds=seconds))
        print(f'{stage}: done in {seconds:.0f} s', flush=True)
        step(stage, 'done', seconds=seconds)
        if stage == through:
            break
    return root
