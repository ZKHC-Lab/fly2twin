# SPDX-License-Identifier: Apache-2.0
"""Distance of an onboard delivery package's fused cloud to the LiDAR reference of the same recording.

Two paths, one fusion (the one ``drone3d_onboard.export`` runs, ``recon_core.fusion.colored_cloud``):

* ``onboard``: the package's LIO poses; revisit correction (``recon_core.revisit``) as the export applies it.
* ``landing``: the same depth and masks with the poses of a landing BA (the package's completed
  ``onboard_ba`` or a cameras file given by the caller); the revisit correction is solved again for those poses.
  Or, with ``run``, the fusion inputs of an offline ``recon`` run on the package with the landing BA poses (its own
   depth maps, window or frame scales, the frames of its training split), fused the same way.

The cloud is the delivered one: 2 cm voxels, enlarged until it holds at most ``max_points``. It is scored
with ``recon.evaluation.lidar.distances`` (identity, no registration) and written with the digests of every input.
Colours do not enter the distances, so the images are not read.
"""

import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np

from recon.evaluation._lidar_outputs import check_outputs, cloud_path, new_output
from recon.evaluation.lidar import distances
from recon.io.common import digest

__all__ = ['evaluate_package', 'load_package']
PATHS = ('onboard', 'landing')
_REPO = Path(__file__).resolve().parents[2]


def code_version():
    """Commit id of the checkout this module runs from, and whether tracked files differ from it."""
    try:
        run = lambda *args: subprocess.run(  # noqa: E731
            ['git', '-C', str(_REPO), *args], capture_output=True, text=True, check=True
        ).stdout.strip()
        return dict(commit=run('rev-parse', 'HEAD'), tracked_files_modified=bool(run('status', '--porcelain', '-uno')))
    except (OSError, subprocess.CalledProcessError):
        return dict(commit=None, tracked_files_modified=None)


def _frame_selection(frames):
    if frames is None:
        return None
    if isinstance(frames, (str, Path)):
        loaded = np.load(frames, allow_pickle=False)
        frames = loaded['frame_ids'] if hasattr(loaded, 'files') else loaded
    return np.unique(np.asarray(frames, np.int64))


def _landing_poses(package, poses):
    """(path, recon.io.delivery record or None) of the BA cameras used for the landing path."""
    from recon.io.delivery import landing_ba

    if poses is not None:
        return Path(poses), None
    meta = json.loads((Path(package) / 'manifest.json').read_text())
    record = landing_ba(package, meta)
    if record is None:
        raise ValueError('The package has no completed landing BA; pass the cameras file with --poses')
    if not record.get('poses'):
        raise ValueError('onboard_ba/record.json names no poses file')
    return Path(package) / record['poses'], record


def load_package(package, poses=None, frames=None, verify=False):
    """Frames of a delivery package as the fusion takes them.

    ``poses``: cameras file (``frame_ids``, ``c2w``) replacing the package's poses, matched by frame id.
    ``frames``: frame ids (array or .npy/.npz with ``frame_ids``) to keep; default all.
    Frames whose pose is not finite are dropped (counted in ``info``). Returns a dict with
    c2w, K (at the depth grid), depth (float32, as delivered), good, window, frame_ids, manifest, info.
    """
    package = Path(package).resolve()
    manifest_path = package / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    if manifest.get('schema_version') != 1 or manifest.get('units') != 'meters':
        raise ValueError('Expected a metric onboard delivery package, schema 1')
    if verify:
        for relative, expected in manifest['hashes'].items():
            if digest(package / relative) != expected:
                raise ValueError('Package file changed: ' + relative)
    with np.load(package / 'poses.npz', allow_pickle=False) as z:
        ids, c2w = z['frame_ids'], z['c2w']
        corrections = z['revisit_log_scale'] if 'revisit_log_scale' in z.files else None
    if poses is not None:
        with np.load(poses, allow_pickle=False) as z:
            where = {int(f): k for k, f in enumerate(z['frame_ids'])}
            if any(int(f) not in where for f in ids):
                raise ValueError('The cameras file lacks frames of the package')
            c2w = z['c2w'][[where[int(f)] for f in ids]]
    depth = np.load(package / 'cache/depth_m.npy', mmap_mode='r')
    good = np.load(package / 'cache/good.npy', mmap_mode='r')
    if len(depth) != len(ids) or len(good) != len(ids) or len(manifest['frames']) != len(ids):
        raise ValueError('Package depth cache, masks, poses and frame list differ in length')
    # Window and intrinsics at the depth grid, as the export fused them: the window file's own K.
    source = np.array([row['source_frame_id'] for row in manifest['frames']])
    row_of = {int(f): k for k, f in enumerate(source)}
    window, K = np.full(len(ids), -1), np.zeros((len(ids), 3, 3))
    for entry in manifest['windows']:
        with np.load(package / entry['path'], allow_pickle=False) as z:
            owned = z['frame_ids'][z['owned_indices']]
            for f in owned:
                if int(f) in row_of:
                    window[row_of[int(f)]], K[row_of[int(f)]] = entry['window_id'], z['K']
    keep = (window >= 0) & np.isfinite(c2w).all((1, 2))
    selection = _frame_selection(frames)
    info = dict(
        package_frames=len(ids),
        frames_without_window=int((window < 0).sum()),
        frames_with_nonfinite_pose=int((~np.isfinite(c2w).all((1, 2))).sum()),
        frame_selection=None if selection is None else int(len(selection)),
    )
    if selection is not None:
        keep &= np.isin(ids, selection)
    rows = np.flatnonzero(keep)
    if len(rows) < 2:
        raise ValueError('Fewer than two usable frames')
    whole = len(rows) == len(ids)
    return dict(
        manifest=manifest,
        manifest_sha256=digest(manifest_path),
        frame_ids=ids[rows],
        c2w=c2w[rows].astype(np.float64),
        K=K[rows],
        window=window[rows],
        depth=depth if whole else np.asarray(depth[rows[0] : rows[-1] + 1])[rows - rows[0]],
        good=good if whole else np.asarray(good[rows[0] : rows[-1] + 1])[rows - rows[0]],
        revisit_in_package=None if corrections is None else np.asarray(corrections, np.float64)[rows],
        info=info,
    )


def load_run(run, frames=None):
    """Fusion inputs of an offline ``recon`` run that has finished its fuse stage, as ``load_package`` returns them.

    Frames are those of ``fuse/scales.npz`` (the training split), poses ``pose/cameras.npz`` (the landing BA), depth
    and masks ``fuse/cache`` (metric depth with its fitted scales), the window of a frame the one
    of the depth source that lists it as new; K is resized to the depth grid as ``recon.pipeline.fuse`` does.
    """
    from recon.geometry.transforms import resize_K
    from recon.io.common import load_json, stage_file

    run = Path(run).resolve()
    with np.load(run / 'pose/cameras.npz', allow_pickle=False) as z:
        camera_ids, c2w, K = z['frame_ids'], z['c2w'], z['K']
    with np.load(run / 'fuse/scales.npz', allow_pickle=False) as z:
        used = z['frame_ids']
        scale_mode = 'frame' if 'frame_scale_factor' in z.files else 'window'
        # Corrections are stored in training order, unlike the depth cache (all camera slots).
        corrections = z['revisit_log_scale'] if 'revisit_log_scale' in z.files else None
        if corrections is not None and (corrections.shape != used.shape or not np.isfinite(corrections).all()):
            raise ValueError('Expected one finite revisit_log_scale per fused frame')
    depth = np.load(run / 'fuse/cache/depth_m.npy', mmap_mode='r')
    good = np.load(run / 'fuse/cache/good.npy', mmap_mode='r')
    position = np.searchsorted(camera_ids, used)
    if np.any(position == len(camera_ids)) or not np.array_equal(camera_ids[position], used):
        raise ValueError('fuse/scales.npz names frames that pose/cameras.npz lacks')
    manifest = stage_file(run, 'manifest.json')
    files = {name: run / name for name in (
        'pose/cameras.npz', 'fuse/scales.npz', 'fuse/cache/depth_m.npy', 'fuse/cache/good.npy', 'depth/windows.json',
    )}
    files[str(manifest.relative_to(run))] = manifest
    # A copied self-contained run may have moved. Only external caches need the recorded absolute path.
    source_path = run / 'depth/source.json'
    if source_path.is_file():
        files['depth/source.json'] = source_path
        source = load_json(source_path)
        if source.get('reused_predictions'):
            if not source.get('folder'):
                raise ValueError('External depth source has no folder')
            files['depth/windows.json'] = Path(source['folder']) / 'windows.json'
    window = np.full(len(camera_ids), -1)
    for k, row in enumerate(load_json(files['depth/windows.json'])['windows']):
        slots = np.searchsorted(camera_ids, row['new'])
        if (np.any(slots == len(camera_ids)) or not np.array_equal(camera_ids[slots], row['new'])
                or np.any(window[slots] >= 0) or len(np.unique(slots)) != len(slots)):
            raise ValueError('Depth source has unknown or multiply owned frames')
        window[slots] = k
    width, height = load_json(manifest)['resolution']
    Kd = np.array([resize_K(k, depth.shape[2], depth.shape[1], width, height) for k in K[position]])
    selection = _frame_selection(frames)
    keep = (window[position] >= 0) & np.isfinite(c2w[position]).all((1, 2))
    info = dict(
        run_frames=len(used),
        offline_scale_mode=scale_mode,
        frames_without_window=int((window[position] < 0).sum()),
        frames_with_nonfinite_pose=int((~np.isfinite(c2w[position]).all((1, 2))).sum()),
        frame_selection=None if selection is None else int(len(selection)),
    )
    if selection is not None:
        keep &= np.isin(used, selection)
    rows = np.flatnonzero(keep)
    if len(rows) < 2:
        raise ValueError('Fewer than two usable frames')
    # depth slots are indexed by the position in pose/cameras.npz, as recon.pipeline.fuse does
    return dict(
        manifest=None,
        frame_ids=used[rows],
        c2w=c2w[position[rows]].astype(np.float64),
        K=Kd[rows],
        window=window[position[rows]],
        depth=np.stack([np.asarray(depth[i]) for i in position[rows]]),
        good=np.stack([np.asarray(good[i]) for i in position[rows]]),
        revisit_in_package=None if corrections is None else corrections[rows].astype(np.float64),
        info=info,
        files=files,
    )


class _Reader:
    """``image_of`` that returns a black image: colours are not scored."""

    def __call__(self, path, H, W):
        return np.zeros(((H + 1) // 2, (W + 1) // 2, 3), np.uint8)


def fuse_package(data, revisit, max_points=1000000, gpu=False, landing=False):
    """(xyz float32, info): the delivered cloud of the loaded frames, with or without revisit correction.

    A package exported with revisit correction (``revisit_log_scale`` in its poses) already holds corrected depth:
    the onboard path uses it as it is; the landing path takes the correction off and solves it again for the new poses.
    """
    from recon_core.fusion import adaptive_cloud, colored_cloud

    in_package = data['revisit_in_package']
    depth = data['depth']
    applied, summary = 'off', None
    if in_package is not None and (not revisit or landing):
        depth = np.array(depth, np.float32)  # undo: the stored depth is raw * exp(correction)
        for i, c in enumerate(in_package):
            depth[i] = depth[i] * np.float32(np.exp(-c))
    if revisit and not (in_package is not None and not landing):
        from recon_core.revisit import frame_log_scale_corrections

        corrections, summary = frame_log_scale_corrections(data['c2w'], data['K'], depth, data['good'], data['window'])
        # arrays loaded for this call are corrected in place; a read-only map of the package gets a copy
        corrected = (
            depth
            if isinstance(depth, np.ndarray) and depth.flags.writeable and not isinstance(depth, np.memmap)
            else np.empty(depth.shape, np.float32)
        )
        for i, c in enumerate(corrections):
            corrected[i] = depth[i] * np.float32(np.exp(c))
        depth, applied = corrected, 'solved here'
    elif revisit:
        applied = 'in package'
    elif in_package is not None:
        applied = 'off (taken out of the offline depth)' if data['manifest'] is None else 'off (taken out of the package depth)'
    gpu_args = {}
    if gpu:
        from recon.fusion.gpu import FramePoints

        gpu_args['points_of'] = FramePoints()
    ids = np.arange(len(data['frame_ids']))
    xyz2, rgb2, info = colored_cloud(
        ids,
        data['c2w'],
        data['K'],
        depth,
        data['good'],
        {str(i): None for i in ids},
        max_points=0,
        image_of=_Reader(),
        **gpu_args,
    )
    xyz, _, grown = adaptive_cloud(xyz2, rgb2, max_points)
    info = dict(
        points_2cm=int(len(xyz2)),
        points=int(len(xyz)),
        voxel_m=float(grown['voxel_m']),
        max_points=int(max_points),
        revisit=applied,
        device='cuda' if gpu else 'cpu',
    )
    if summary is not None:
        used = np.abs(corrections)
        info['revisit_summary'] = dict(
            frames=int(summary['frames']),
            windows=int(summary['windows']),
            member_points=int(summary['member_points']),
            matches_per_round=[int(r['matches']) for r in summary['rounds']],
            gates_m=[float(r['gate_m']) for r in summary['rounds']],
            abs_log_scale_median=float(np.median(used)),
            abs_log_scale_max=float(used.max()),
        )
    return np.asarray(xyz, np.float32), info


def _inputs(data, package, run, pose_file, record, reference, verify):
    """Digests of every file the numbers depend on, and the code version."""
    inputs = dict(reference_sha256=digest(reference), code=code_version())
    if run is not None:
        inputs.update(
            offline_run_files={name: digest(f) for name, f in data['files'].items()},
            poses_file='pose/cameras.npz of the offline run',
        )
        return inputs
    inputs.update(
        package_manifest_sha256=data['manifest_sha256'],
        package_files_verified=bool(verify),
        poses_file='poses.npz of the package' if pose_file is None else Path(pose_file).name,
        poses_sha256=digest(Path(package) / 'poses.npz' if pose_file is None else pose_file),
        landing_ba_record='' if record is None else 'package onboard_ba/record.json',
    )
    return inputs


def evaluate_package(
    package,
    reference,
    path='onboard',
    poses=None,
    revisit=True,
    max_points=1000000,
    frames=None,
    gpu=True,
    verify=False,
    cloud_out=None,
    run=None,
):
    """Score the delivered cloud of ``package`` against ``reference`` (NPZ with ``points``); returns the result dict.

    ``path`` 'onboard' or 'landing' (see the module docstring). ``poses`` is only for 'landing' (default: the
    package's completed landing BA). ``gpu`` runs the multiview check on the GPU (same decisions as NumPy);
    a False value is the CPU version the onboard computer runs. ``cloud_out`` must name a new file
    after appending ``.npz`` if needed.
    """
    if path not in PATHS:
        raise ValueError('path must be one of %s' % (PATHS,))
    if path == 'onboard' and (poses is not None or run is not None):
        raise ValueError('The onboard path uses the poses of the package; give --poses or --run to the landing path')
    if run is not None and (package is not None or poses is not None):
        raise ValueError('--run replaces --package and --poses: the offline run holds its own poses and depth')
    if run is None and package is None:
        raise ValueError('Give --package (or --run to the landing path)')
    if max_points != 0 and not 4 <= max_points <= 1000000:
        raise ValueError('max_points must be 0 (keep the 2 cm cloud) or 4..1000000, as the delivery export')
    cloud_out = cloud_path(cloud_out)
    check_outputs(cloud_out)
    reference = Path(reference)
    pose_file, record = (None, None)
    if run is not None:
        data = load_run(run, frames=frames)
    else:
        if path == 'landing':
            pose_file, record = _landing_poses(package, poses)
        data = load_package(package, poses=pose_file, frames=frames, verify=verify)
    xyz, fusion = fuse_package(data, revisit, max_points, gpu, landing=path == 'landing')
    fusion.update(frames=int(len(data['frame_ids'])), windows=int(len(np.unique(data['window']))), **data['info'])
    result = distances(xyz, reference)
    pose_source = 'poses of the package' if path == 'onboard' else 'landing BA poses'
    if run is not None:
        pose_source = 'poses of the offline run'
    result.update(
        p50_cm=result['p50'] * 100,
        p90_cm=result['p90'] * 100,
        path=path,
        cloud=dict(
            points=int(len(xyz)),
            voxel_m=fusion['voxel_m'],
            xyz_float32_sha256=hashlib.sha256(xyz.tobytes()).hexdigest(),
        ),
        fusion=fusion,
        inputs=_inputs(data, package, run, pose_file, record, reference, verify),
        scope=(
            'Delivered cloud (2 cm voxels, enlarged until at most max_points) of %s; %s; scored with the clean LiDAR '
            'reference of the same recording, no registration. '
            'The reference is built from the same LIO poses, not an independent truth.'
            % (
                'the offline run frames fused as recon.pipeline.fuse does'
                if run is not None
                else 'the package frames fused as drone3d_onboard.export does',
                '%s, revisit correction %s' % (pose_source, fusion['revisit']),
            )
        ),
    )
    if cloud_out is not None:
        with new_output(cloud_out) as stream:
            np.savez(stream, points=xyz)
    return json.loads(json.dumps(result, allow_nan=False))
