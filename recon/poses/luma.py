# SPDX-License-Identifier: Apache-2.0
"""Offline LumaVIO/1 alignment of visual camera motion with raw phone IMU.

The visual trajectory is fixed. The accelerometer observes specific force, not
linear acceleration with gravity removed. No velocity or heading prior is needed.
"""

import json
from pathlib import Path

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import interp1d
from scipy.spatial.transform import Rotation, Slerp


def sidecars(video):
    path = Path(video)
    if path.name != 'data.mov':
        raise ValueError('luma_imu needs the original data.mov and its three sibling recording files')
    return [path.with_name(name) for name in ('metadata.json', 'calibration.json', 'data.jsonl')]


def read_recording(video, extract, ids, stamps):
    """Join by the original video frame number, never JSON line order or a nominal frame rate."""
    ids, stamps = np.asarray(ids), np.asarray(stamps)
    if ids.ndim != 1 or not ids.size or ids.dtype.kind not in 'iu' or stamps.shape != ids.shape:
        raise ValueError('LumaVIO needs original frame indices and corresponding timestamps')
    try:
        return _read_recording(video, extract, ids, stamps)
    except (KeyError, IndexError, TypeError, AttributeError) as exc:
        raise ValueError(f'Malformed LumaVIO metadata or stream: {exc}') from exc


def _read_recording(video, extract, ids, stamps):
    meta_file, cal_file, stream = sidecars(video)
    meta = json.loads(meta_file.read_text())
    if (meta.get('format') != 'LumaVIO/1' or meta.get('status') != 'complete'
            or meta.get('videoOrientation') != 'landscapeRight' or meta.get('stabilization') != 'off'
            or meta.get('gyroscope') != 'rad/s' or meta.get('accelerometer') != '-CoreMotion acceleration * 9.80665, m/s^2'):
        raise ValueError('Unsupported LumaVIO recording, orientation, stabilization or IMU units')
    if (extract['frame_times']['source'] != 'packet timestamps' or extract['video']['rotation'] != 0
            or extract['decoded_frames'] != meta['frames']):
        raise ValueError('LumaVIO requires unrotated original frames and matching video timestamps')
    cameras = json.loads(cal_file.read_text())['cameras']
    if len(cameras) != 1:
        raise ValueError('Expected a single LumaVIO camera')
    transform = np.asarray(cameras[0]['imuToCamera'], float)
    if (transform.shape != (4, 4) or not np.allclose(transform[:, 3], [0, 0, 0, 1])
            or not np.allclose(transform.T @ transform, np.eye(4), atol=1e-5)
            or not np.isclose(np.linalg.det(transform), 1.)):
        raise ValueError('Expected a proper IMU-to-camera rotation and zero nominal lever arm')
    records = {'accelerometer': [], 'gyroscope': []}
    frames = []
    with stream.open(encoding='utf-8') as source:
        for line in source:
            row = json.loads(line)
            if 'sensor' in row:
                sensor = row['sensor']
                if sensor['type'] not in records or len(sensor['values']) != 3:
                    raise ValueError('Unexpected LumaVIO sensor record')
                records[sensor['type']].append([row['time'], *sensor['values']])
            elif row.get('number') == len(frames) and len(row['frames']) == 1 and row['frames'][0]['cameraInd'] == 0:
                frames.append(row['time'])
            else:
                raise ValueError('Expected sequential LumaVIO frames from camera 0')
    times = np.asarray(frames, float)
    if (len(times) != meta['frames'] or not np.isfinite(times).all() or np.any(np.diff(times) <= 0)
            or np.any(ids < 0) or np.any(ids >= len(times)) or np.any(ids[1:] <= ids[:-1])):
        raise ValueError('LumaVIO frame order/count mismatch')
    times -= times[0]
    # The video extractor stores relative seconds rounded to milliseconds.
    if not np.allclose(times[ids], stamps * 1e-9, rtol=0., atol=.001):
        raise ValueError('LumaVIO image times disagree with the video')
    streams = []
    for name, key in [('accelerometer', 'accelSamples'), ('gyroscope', 'gyroSamples')]:
        samples = np.asarray(records[name], float)
        if (len(samples) < 2 or len(samples) != meta[key] or not np.isfinite(samples).all()
                or np.any(np.diff(samples[:, 0]) <= 0) or np.max(np.diff(samples[:, 0])) > .05):
            raise ValueError(f'Invalid, incomplete or discontinuous LumaVIO {name} stream')
        samples[:, 0] -= frames[0]
        if samples[0, 0] > times[ids[0]] - .1 or samples[-1, 0] < times[ids[-1]] + .1:
            raise ValueError(f'Insufficient LumaVIO {name} coverage for clock search')
        streams.append(samples)
    return times[ids], streams[0], streams[1], transform[:3, :3]


def _clock(t, rotations, gyro, axes):
    delta = Rotation.from_matrix(rotations[:-1].transpose(0, 2, 1) @ rotations[1:]).as_rotvec()
    integral = cumulative_trapezoid(gyro[:, 1:], gyro[:, 0], axis=0, initial=0)
    at = interp1d(gyro[:, 0], integral, axis=0, bounds_error=True)
    offsets = np.arange(-100, 101, 2)
    errors = []
    for ms in offsets:
        predicted = np.diff(at(t + ms * .001), axis=0) @ axes.T
        errors.append(np.degrees(np.linalg.norm(predicted - delta, axis=1)))
    errors = np.asarray(errors)
    best = np.median(errors, axis=1).argmin()
    halves = [int(offsets[np.median(part, axis=1).argmin()]) for part in np.split(errors, [errors.shape[1] // 2], axis=1)]
    return int(offsets[best]), halves, float(np.median(errors[best]))


def _local_up(t, acc, gyro, axes, rotations):
    """Independent 2 s accelerometer averages in gyro-stabilised axes, before any visual alignment."""
    clock = gyro[:, 0]
    increments = (gyro[:-1, 1:] + gyro[1:, 1:]) * (.5 * np.diff(clock)[:, None])
    orientation = np.empty((len(gyro), 3, 3))
    orientation[0] = np.eye(3)
    for i, step in enumerate(Rotation.from_rotvec(increments).as_matrix()):
        orientation[i + 1] = orientation[i] @ step
    attitude = Slerp(clock, Rotation.from_matrix(orientation))
    mask = (acc[:, 0] >= clock[0]) & (acc[:, 0] <= clock[-1])
    times = acc[mask, 0]
    fixed = attitude(times).apply(acc[mask, 1:])
    sums = np.vstack((np.zeros(3), np.cumsum(fixed, axis=0)))
    local = sums[np.searchsorted(times, t + 1., side='right')] - sums[np.searchsorted(times, t - 1.)]
    magnitudes = np.linalg.norm(local, axis=1)
    if np.any(magnitudes < 1e-8):
        return None
    camera = attitude(t).inv().apply(local / magnitudes[:, None]) @ axes.T
    # Visual orientations only put the already estimated directions in a common frame.
    up = np.median((rotations @ camera[:, :, None])[..., 0], axis=0)
    length = np.linalg.norm(up)
    return up / length if length > 1e-8 else None


def _motion(t, poses, acc, axes, ms):
    # Work in the fixed visual world. Integrate twice before differencing;
    # the same operator on positions cancels unknown initial velocity and origin.
    clock = acc[:, 0] - ms * .001
    keep = (clock >= t[0]) & (clock <= t[-1])
    clock = clock[keep]
    world = Slerp(t, Rotation.from_matrix(poses[:, :3, :3]))(clock).as_matrix() @ axes
    force = (world @ acc[keep, 1:, None])[..., 0]
    samples = np.column_stack((force, world.reshape(-1, 9)))
    velocity = cumulative_trapezoid(samples, clock, axis=0, initial=0)
    position = cumulative_trapezoid(velocity, clock, axis=0, initial=0)
    j = np.clip(np.searchsorted(clock, t) - 1, 0, len(clock) - 2)
    dt = (t - clock[j])[:, None]
    integrated = position[j] + dt * velocity[j] + .5 * dt**2 * samples[j]
    return np.column_stack((poses[:, :3, 3], integrated))


def _windows(t, values, h):
    i = np.arange(h + 1, len(t) - h - 1)
    left, right = (t[i] - t[i - h])[:, None], (t[i + h] - t[i])[:, None]
    d = 2 * ((values[i + h] - values[i]) / right - (values[i] - values[i - h]) / left) / (left + right)
    # y = scale * visual_acceleration + gravity_up + world_from_imu * constant_accel_bias
    design = np.concatenate((d[:, :3, None], np.tile(np.eye(3), (len(i), 1, 1)), d[:, 6:].reshape(-1, 3, 3)), 2)
    return i, design, d[:, 3:6]


def _fit(design, target):
    weights = np.ones(len(target))
    prior = np.diag([0., 0., 0., 0., 1., 1., 1.])
    # Use the augmented system rather than squaring the condition number.
    for _ in range(10):
        root = np.sqrt(weights)[:, None]
        matrix = np.vstack(((design * root[:, :, None]).reshape(-1, 7), prior))
        rhs = np.r_[(target * root).ravel(), np.zeros(7)]
        solution = np.linalg.lstsq(matrix, rhs, rcond=None)[0]
        errors = np.linalg.norm(design @ solution - target, axis=1)
        weights = np.minimum(1., .3 / np.maximum(errors, 1e-9))
    return solution


def estimate(t, poses, acc, gyro, axes):
    """One global inertial scale and up from visual motion, with separate consistency checks."""
    if len(t) < 40 or np.max(np.diff(t)) > .4 or np.any(np.diff(t) <= 0):
        raise ValueError('LumaVIO needs >=40 ordered visual poses and no gap over 0.4 s')
    offset, halves, error = _clock(t, poses[:, :3, :3], gyro, axes)
    values = _motion(t, poses, acc, axes, offset)
    # Around 0.4 s on each side of a sample, including higher-cadence video.
    h = max(2, round(.4 / float(np.median(np.diff(t)))))
    if len(t) < 4 * h + 20:
        raise ValueError('LumaVIO recording too short for split validation')
    idx, design, target = _windows(t, values, h)
    fit = _fit(design, target)
    scales = [float(_fit(*_windows(t, values, k)[1:])[0]) for k in (h - 1, h + 1)]
    scales.append(float(fit[0]))
    gains, directions = [], []
    masks = (idx < len(t) // 2 - h, idx >= len(t) // 2 + h)
    for k, delay in enumerate(halves):
        _, A, y = _windows(t, _motion(t, poses, acc, axes, delay), h)
        part = _fit(A[masks[k]], y[masks[k]])
        scales.append(float(part[0]))
        directions.append(part[1:4] / max(1e-12, np.linalg.norm(part[1:4])))
        test = masks[1 - k]
        baseline = y[test] - A[test, :, 1:] @ part[1:]
        residual = y[test] - A[test] @ part
        gains.append(float(1. - np.linalg.norm(residual) / max(1e-10, np.linalg.norm(baseline))))
    split_angle = float(np.degrees(np.arccos(np.clip(directions[0] @ directions[1], -1., 1.))))
    magnitude = float(np.linalg.norm(fit[1:4]))
    up = fit[1:4] / max(1e-12, magnitude)
    independent = _local_up(t, acc, gyro, axes, poses[:, :3, :3])
    gap = None if independent is None else float(np.degrees(np.arccos(np.clip(independent @ up, -1., 1.))))
    up_ok = (abs(offset) < 100 and abs(halves[0] - halves[1]) <= 20 and error <= 1.
             and abs(magnitude - 9.80665) <= .5 and split_angle <= 3.)
    scale_ok = up_ok and min(scales) > 0 and max(scales) <= 1.25 * min(scales) and min(gains) >= .15
    return dict(offset_ms=offset, half_offsets_ms=halves, gyro_median_deg=error, gravity_norm=magnitude,
                up_direction=up.tolist(), up_split_deg=split_angle, local_up_gap_deg=gap,
                local_up_direction=None if independent is None else independent.tolist(),
                accel_bias=fit[4:].tolist(), half_window=h, scale=float(fit[0]), scale_checks=scales,
                acceleration_gains=gains, up_accepted=bool(up_ok), scale_accepted=bool(scale_ok))


def resolve(video, extract, data, speed):
    times, acc, gyro, axes = read_recording(video, extract, data['frame_ids'], data['timestamp_ns'])
    fit = estimate(times, data['c2w'], acc, gyro, axes)
    if fit['scale_accepted']:
        scale = fit['scale']
        info = dict(reference='luma_imu', measured=False, sfm_units_to_assumed_meters=scale)
    elif speed is not None:
        from .metric import speed_scale

        scale, info = speed_scale(data['c2w'], data['timestamp_ns'], speed)
        info['fallback'] = 'inertial scale rejected; explicit speed assumption used'
    else:
        raise ValueError(f'LumaVIO inertial consistency check failed: {fit}')
    if fit['up_accepted']:
        info.update(up_direction=fit['up_direction'], up_from='LumaVIO accelerometer and visual rotations', up_uncertain=True)
    info['inertial'] = fit
    return scale, info
