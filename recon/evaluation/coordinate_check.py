# SPDX-License-Identifier: Apache-2.0
"""Audit existing camera poses, never rescale them or fit to the check points."""

import numpy as np
from scipy.spatial.transform import Rotation


MIN_BASELINE_M = 2.
MAX_RELATIVE_ERROR = .05
MAX_POSITION_M = .10
MAX_ROTATION_DEG = 1.
MAX_UP_DEG = 3.


def _keys(track):
    ids, stamps = (np.asarray(track.get(k)) for k in ('frame_ids', 'timestamp_ns'))
    for a in (ids, stamps):
        if (a.ndim != 1 or not a.size or a.shape != ids.shape or a.dtype.kind not in 'iu'
                or np.any(a > np.iinfo(np.int64).max) or np.any(a[1:] <= a[:-1])):
            raise ValueError('Expected ordered unique integer frame_ids and timestamp_ns')
    return ids.astype(np.int64), stamps.astype(np.int64)


def _numeric(a, shape):
    a = np.asarray(a)
    if a.shape != shape or a.dtype.kind not in 'iuf' or not np.isfinite(a).all():
        raise ValueError(f'Expected finite coordinates with shape {shape}')
    return a.astype(float)


def _poses(track, count):
    p = _numeric(track.get('c2w'), (count, 4, 4))
    r = p[:, :3, :3]
    if (not np.allclose(p[:, 3], [0, 0, 0, 1], atol=1e-7, rtol=0)
            or not np.allclose(r.transpose(0, 2, 1) @ r, np.eye(3), atol=1e-5, rtol=0)
            or np.any(np.linalg.det(r) <= 0)):
        raise ValueError('Expected rigid right-handed camera-to-world poses')
    return p


def _join(ref, ids, stamps):
    keys, times = _keys(ref)
    idx = np.searchsorted(ids, keys)
    if (np.any(idx >= len(ids)) or not np.array_equal(ids[idx], keys)
            or not np.array_equal(stamps[idx], times)):
        raise ValueError('Reference frame IDs and timestamps must match the poses exactly')
    if ('position_m' in ref) == ('c2w' in ref):
        raise ValueError('Supply exactly one of position_m or c2w for each reference')
    if 'c2w' in ref:
        p = _poses(ref, len(idx))
        return idx, p[:, :3, 3], p[:, :3, :3]
    return idx, _numeric(ref['position_m'], (len(idx), 3)), None


def _baselines(local, reference):
    if len(reference) > 512:
        raise ValueError('Preselect at most 512 check points before evaluation')
    i, j = np.triu_indices(len(reference), 1)
    distance = np.linalg.norm(reference[i] - reference[j], axis=1)
    use = distance >= MIN_BASELINE_M
    i, j = i[use], j[use]
    # Every two edges intersect only in a star or triangle. Count by location
    # so repeated captures of the same two endpoints do not provide two lengths.
    _, labels = np.unique(reference, axis=0, return_inverse=True)
    degree = np.bincount(labels.reshape(-1)[np.r_[i, j]])
    disjoint = np.count_nonzero(degree) >= 4 and degree.max() < len(i)
    errors = np.linalg.norm(local[i] - local[j], axis=1) / distance[use] - 1.
    return dict(count=len(i), disjoint=bool(disjoint),
                median_bias=float(np.median(errors)) if len(i) else None,
                max_abs_error=float(np.abs(errors).max()) if len(i) else None)


def _residuals(poses, centers, rotations, r, t):
    delta = r @ poses[:, :3, :3] @ rotations.transpose(0, 2, 1)
    angle = np.degrees(Rotation.from_matrix(delta).magnitude())
    error = np.linalg.norm(poses[:, :3, 3] @ r.T + t - centers, axis=1)
    return dict(max_position_m=float(error.max()), max_rotation_deg=float(angle.max()))


def _name(value):
    return value.strip().casefold() if isinstance(value, str) else ''


def check_coordinates(poses, scale_assumption, *, input_sources=None, anchors=None, checkpoints=None):
    """Return a JSON-ready audit. Inputs are synchronized cameras, already scaled.

    ``input_sources`` names all data sources used to estimate the poses and scale.
    A check source must explicitly attest independence as well as have a different
    identifier. This is a provenance contract, not proof of a sensor's accuracy.
    See COORDINATES.md for the reference and world-frame conventions.
    """
    ids, stamps = _keys(poses)
    p = _poses(poses, len(ids))
    fit = scale_assumption.get('inertial', {})
    up = None
    if fit.get('up_accepted') is True:
        up = _numeric(fit.get('up_direction'), (3,))
        if not np.isclose(np.linalg.norm(up), 1., atol=1e-5):
            raise ValueError('Inertial up must be a unit vector')
        up = up / np.linalg.norm(up)
    origin = 'unknown'
    if 'assumed_median_speed_mps' in scale_assumption:
        origin = 'assumed_speed'
    elif 'assumed_median_camera_height_m' in scale_assumption:
        origin = 'assumed_height'
    elif scale_assumption.get('reference') == 'position_track':
        origin = 'position_track'
    elif scale_assumption.get('reference') == 'luma_imu' and fit.get('scale_accepted') is True and up is not None:
        origin = 'inertial_estimate'

    scale_errors, world_errors = [], []
    sources = {_name(s) for s in input_sources} if isinstance(input_sources, (list, tuple, set)) else set()
    report = dict(input_sources=sorted(sources), scale_origin=origin, gravity_up_estimate=None if up is None else up.tolist(),
                  scale_rejections=scale_errors, world_rejections=world_errors, world_from_local=None)
    if anchors is None:
        world_errors.append('missing anchors')
    else:
        a, x, axes = _join(anchors, ids, stamps)
        report.update(anchor_source=_name(anchors.get('source')), anchor_frames=len(a))
        if len(a) < 3 or axes is None or not report['anchor_source'] or anchors.get('external') is not True:
            world_errors.append('need at least three external full anchor poses')
    if checkpoints is None:
        scale_errors.append('missing independent check points')
    else:
        b, y, rotations = _join(checkpoints, ids, stamps)
        source = _name(checkpoints.get('source'))
        report.update(check_source=source, check_frames=len(b))
        if not sources or '' in sources or not source or source in sources or checkpoints.get('independent') is not True:
            scale_errors.append('check source not independent of input sources')
        if anchors is not None:
            if np.intersect1d(a, b).size or not report['anchor_source'] or source == report['anchor_source']:
                scale_errors.append('check points overlap anchors or share their source')
            if not _name(anchors.get('world_frame')) or anchors['world_frame'] != checkpoints.get('world_frame'):
                world_errors.append('missing or inconsistent world frame')
        if rotations is None:
            world_errors.append('missing independent orientations')
        stats = report['baselines'] = _baselines(p[b, :3, 3], y)
        if not stats['disjoint']:
            scale_errors.append('insufficient disjoint baselines')
        elif not stats['max_abs_error'] <= MAX_RELATIVE_ERROR:
            scale_errors.append('baseline error')

    if scale_errors:
        world_errors.append('scale not verified')
    if not world_errors:
        # Full anchor orientations constrain rotation about a straight flight path.
        r = Rotation.from_matrix(axes @ p[a, :3, :3].transpose(0, 2, 1)).mean().as_matrix()
        t = (x - p[a, :3, 3] @ r.T).mean(axis=0)
        for name, subset, centers, orientation in [('anchors', a, x, axes), ('checks', b, y, rotations)]:
            result = report[name] = _residuals(p[subset], centers, orientation, r, t)
            if not result['max_position_m'] <= MAX_POSITION_M:
                world_errors.append(name + ' position error')
            if not result['max_rotation_deg'] <= MAX_ROTATION_DEG:
                world_errors.append(name + ' rotation error')
        if up is not None:
            report['up_error_deg'] = float(np.degrees(np.arccos(np.clip(r[2] @ up, -1., 1.))))
            if not report['up_error_deg'] <= MAX_UP_DEG:
                world_errors.append('gravity inconsistent with world +Z')
        if not world_errors:
            report['world_frame'] = anchors['world_frame']
            report['world_from_local'] = np.vstack((np.c_[r, t], [0., 0., 0., 1.])).tolist()
    report.update(scale_verified=not scale_errors, world_verified=not world_errors)
    return report
