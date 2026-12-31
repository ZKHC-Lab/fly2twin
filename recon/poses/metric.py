"""Global scale for a visual trajectory, from an assumption or synchronized metric camera centres."""

import numpy as np


# Thresholds of walk_up, on the singular values of the stacked image x axes. Eleven phone videos gave a second /
# first ratio of 0.64-0.93 and a third / second ratio of 0.06-0.25, with the walking directions at a median |cosine|
# of 0.02-0.16 to the result (0.30 for one filmed standing in place); one filmed looking down at the floor gave
# 0.26, 0.57 and 0.59: its x axes do not give an up, and its result changed by 63 degrees with this function and is
# marked uncertain (2026-11-28). UP_STRONG_TURN 0.3 would need about 17 degrees of roll jitter to be met by roll alone.
UP_STRONG_TURN, UP_MAX_RATIO, UP_WALK_COSINE, UP_MIN_SPREAD = 0.3, 0.35, 0.34, 0.1

def camera_height_scale(c2w, points, camera_height_m):
    """Fit the floor plane and return SfM-to-assumed-metres scale and diagnostics."""
    centers = c2w[:, :3, 3]
    center = np.median(centers, axis=0)
    radius = np.percentile(np.linalg.norm(centers - center, axis=1), 95)
    up = -np.median(c2w[:, :3, 1], axis=0)
    up /= np.linalg.norm(up)
    height = (points - center) @ up
    candidate = points[height < -0.1 * radius]
    rng = np.random.default_rng(42)
    sample = candidate[rng.choice(len(candidate), min(30000, len(candidate)), replace=False)]
    threshold = 0.01 * radius
    best = None
    for _ in range(3000):
        p = sample[rng.choice(len(sample), 3, replace=False)]
        n = np.cross(p[1] - p[0], p[2] - p[0])
        norm = np.linalg.norm(n)
        if norm < 1e-9:
            continue
        n /= norm
        if n @ up < 0:
            n = -n
        if n @ up < np.cos(np.deg2rad(25)):
            continue
        d = -n @ p[0]
        h = centers @ n + d
        if np.median(h) < 0.2 * radius or np.mean(h > 0) < 0.95:
            continue
        residual = np.abs(sample @ n + d)
        count = int(np.sum(residual < threshold))
        if best is None or count > best[0]:
            best = (count, n.copy(), float(d))
    if best is None:
        raise ValueError('No floor plane found below the cameras; camera-height scale needs a visible floor')
    _, n, d = best
    for _ in range(3):
        inliers = candidate[np.abs(candidate @ n + d) < threshold]
        origin = inliers.mean(0)
        _, v = np.linalg.eigh((inliers - origin).T @ (inliers - origin))
        n = v[:, 0]
        n = n if n @ up > 0 else -n
        d = float(-n @ origin)
    heights = centers @ n + d
    scale = camera_height_m / float(np.median(heights))
    residual = np.abs(candidate @ n + d)
    support = residual < threshold
    plane = dict(
        assumed_median_camera_height_m=camera_height_m,
        measured=False,
        sfm_units_to_assumed_meters=scale,
        plane_normal=n.tolist(),
        plane_offset_sfm=d,
        median_camera_height_sfm=float(np.median(heights)),
        camera_height_assumed_m_p10_p50_p90=np.percentile(heights * scale, [10, 50, 90]).tolist(),
        reference_radius_sfm=float(radius),
        camera_up_prior=up.tolist(),
        candidate_points=len(candidate),
        inliers=int(support.sum()),
        candidate_inlier_fraction=float(support.mean()),
        threshold_sfm=float(threshold),
        threshold_assumed_m=float(threshold * scale),
        inlier_residual_p95_assumed_m=float(np.percentile(residual[support] * scale, 95)),
        method='RANSAC3000, seed42; candidates >0.1 trajectory P95 radius below median camera along median -camera_y; normal within25deg of that up; >=95% cameras above; plane height>0.2radius; max support within0.01radius; three PCA refits',
    )
    return scale, plane


def walk_up(c2w, steps):
    """Up direction of a hand-held walk and how it was found: (unit vector, record).

    Up is the direction the image x axes turn about: across a walk it stays put while the pitch varies, so it is
    the direction no x axis has a component in. That needs a camera that turns. On a walk that keeps one heading
    all x axes agree and the direction is not defined by them (an independent review measured 90 degrees off on
    a straight synthetic walk, 2026-11-28); and when the little spread there is comes from the hand rolling the
    camera, the x axes span a vertical plane and the answer is the walking direction (70 degrees off with 6
    degrees of roll, a second review the same day). So:

    1. x axes that span a plane well (second singular value at least UP_STRONG_TURN of the first, third at most
       UP_MAX_RATIO of the second) decide alone, as before. Eleven of twelve phone videos are here.
    2. x axes that span a plane weakly decide only if the walking directions `steps` are perpendicular to the
       result (median |cosine| under UP_WALK_COSINE), which the roll case fails.
    3. Otherwise the walking directions are stacked onto the x axes: both lie in the horizontal plane on level
       ground.
    4. If those run along the x axes too (walking sideways without turning), the image-up direction made
       orthogonal to the x axes is all that is left; the pitch of the camera then goes into the result, and it is
       marked uncertain.
    """
    x = c2w[:, :3, 0]
    image_up = -np.median(c2w[:, :3, 1], axis=0)
    d = steps / np.maximum(np.linalg.norm(steps, axis=1, keepdims=True), 1e-12)
    _, s, Vt = np.linalg.svd(x)
    planar = s[1] > 0.02 * s[0] and s[2] <= UP_MAX_RATIO * s[1]
    across = float(np.median(np.abs(d @ Vt[-1])))
    record = dict(up_from='image x axes', up_uncertain=False, x_axis_singular_ratios=[float(s[1] / s[0]), float(s[2] / max(s[1], 1e-12))], walking_direction_cosine=across)
    up = Vt[-1]
    if not (planar and (s[1] >= UP_STRONG_TURN * s[0] or across < UP_WALK_COSINE)):
        _, s2, Vt2 = np.linalg.svd(np.concatenate([x, d * np.sqrt(len(x) / len(d))]))
        if s2[1] >= UP_MIN_SPREAD * s2[0] and s2[2] <= UP_MAX_RATIO * s2[1]:
            up, record['up_from'] = Vt2[-1], 'image x axes and walking directions'
        else:
            up = image_up - (image_up @ Vt[0]) * Vt[0]
            up, record['up_from'], record['up_uncertain'] = up / np.linalg.norm(up), 'image up, orthogonal to the x axes', True
    return (up if up @ image_up > 0 else -up), record


def _time_steps(centers, timestamp_ns):
    """One-second chords on a half-second clock. Do not interpolate across long gaps."""
    stamps = np.asarray(timestamp_ns)
    if len(stamps) != len(centers) or np.any(stamps[1:] <= stamps[:-1]):
        raise ValueError('time-based speed needs strictly increasing timestamps')
    seconds = (stamps - stamps[0]).astype(float) * 1e-9
    chunks = np.split(np.arange(len(stamps)), np.flatnonzero(np.diff(seconds) > 1.) + 1)
    steps = []
    for idx in chunks:
        t = seconds[idx] - seconds[idx[0]]
        grid = .5 * np.arange(1 + int(np.floor(2 * t[-1] + 1e-9)))
        p = np.column_stack([np.interp(grid, t, axis) for axis in centers[idx].T])
        steps.append(p[2:] - p[:-2])
    return np.concatenate(steps)


def speed_scale(c2w, timestamp_ns, speed_mps, stretch=30, *, time_based=False):
    """Scale that makes the median speed of the moving stretches equal `speed_mps`, and diagnostics.

    For hand-held walks: it needs no visible floor and no points, only a trajectory with one consistent scale.
    Speed is the straight distance between the ends of a stretch of `stretch` frames over its duration, so
    frame-to-frame jitter does not count as travel; stretches slower than a quarter of the 90th percentile are
    taken as standing still and left out.
    """
    centers = c2w[:, :3, 3]
    details = {}
    if time_based:
        steps = _time_steps(centers, timestamp_ns)
        speeds = np.linalg.norm(steps, axis=1)  # each step spans exactly one second
        if len(steps) < 3:
            raise ValueError('time-based speed needs at least three one-second intervals')
        details.update(window_seconds=1., stride_seconds=.5)
    else:
        seconds = np.asarray(timestamp_ns, np.float64) * 1e-9
        if len(centers) <= stretch:
            raise ValueError('speed scale needs more frames than one stretch')
        starts = np.arange(0, len(centers) - stretch, stretch)
        steps = centers[starts + stretch] - centers[starts]
        speeds = np.linalg.norm(steps, axis=1) / (seconds[starts + stretch] - seconds[starts])
    moving = speeds > 0.25 * np.percentile(speeds, 90)
    if time_based and moving.sum() < 3:
        raise ValueError('time-based speed needs at least three moving intervals')
    if not moving.any() or not np.median(speeds[moving]) > 0:
        raise ValueError('speed scale needs a moving camera')
    scale = speed_mps / float(np.median(speeds[moving]))
    up, up_source = walk_up(c2w, steps[moving])
    return scale, dict(
        **details,
        assumed_median_speed_mps=speed_mps,
        up_direction=up.tolist(),
        **up_source,
        measured=False,
        sfm_units_to_assumed_meters=scale,
        moving_stretches=int(moving.sum()),
        stretches=int(len(speeds)),
        speed_assumed_mps_p10_p50_p90=np.percentile(speeds * scale, [10, 50, 90]).tolist(),
        path_length_assumed_m=float(np.linalg.norm(np.diff(centers, axis=0), axis=1).sum() * scale),
    )


def position_scale(c2w, frame_ids, timestamp_ns, track):
    """Estimate just one length ratio. Neither reference directions nor individual poses replace visual estimates."""
    with np.load(track, allow_pickle=False) as z:
        if not {'frame_ids', 'timestamp_ns', 'position_m'}.issubset(z.files):
            raise ValueError('position_track needs frame_ids, timestamp_ns and position_m')
        ids, times, ref = z['frame_ids'], z['timestamp_ns'], z['position_m']
    if (ids.ndim != 1 or len(ids) < 6 or ids.dtype.kind not in 'iu' or np.any(ids[1:] <= ids[:-1])
            or times.shape != ids.shape or times.dtype.kind not in 'iu' or ref.shape != (len(ids), 3)
            or ref.dtype.kind not in 'iuf' or not np.isfinite(ref).all()):
        raise ValueError('position_track needs at least six ordered unique frames with finite metric positions')
    idx = np.searchsorted(frame_ids, ids)
    if (np.any(idx >= len(frame_ids)) or not np.array_equal(frame_ids[idx], ids)
            or not np.array_equal(timestamp_ns[idx], times)):
        raise ValueError('position_track frame IDs and timestamps must match registered images exactly')
    # Bound pair memory for a dense sensor log. Sample in time order, never by agreement.
    sample = np.linspace(0, len(ids) - 1, min(len(ids), 128), dtype=int)
    x, y = c2w[idx[sample], :3, 3].astype(float), ref[sample].astype(float)
    i, j = np.triu_indices(len(x), 1)
    a = np.linalg.norm(x[i] - x[j], axis=1)
    b = np.linalg.norm(y[i] - y[j], axis=1)
    use = (a > 1e-10) & (b > 1e-6)
    if not use.any():
        raise ValueError('position_track has no usable baselines')
    ratios = b[use] / a[use]
    scale = float(np.median(ratios))
    support = int(np.count_nonzero(np.abs(ratios / scale - 1.) <= .1))
    if not np.isfinite(scale) or scale <= 0 or 3 * support < 2 * len(i):
        raise ValueError('position_track lacks a consistent global scale (need 2/3 of baselines within 10%)')
    up, source = walk_up(c2w, x[i[use]] - x[j[use]])
    return scale, dict(
        reference='position_track', measured=False, reference_frames=len(ids), sampled_frames=len(x),
        baselines=len(i), supporting_baselines=support, sfm_units_to_assumed_meters=scale,
        baseline_ratio_p10_p50_p90=np.percentile(ratios, [10, 50, 90]).tolist(),
        up_direction=up.tolist(), **source,
    )
