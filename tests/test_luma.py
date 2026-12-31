import json
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from recon import pipeline
from recon.config import validate
from recon.poses import luma


def motion(delay, static=False):
    axes = np.array([[0., -1, 0], [-1., 0, 0], [0, 0, -1.]])
    t = np.arange(0., 12., 4 / 30)
    hi = np.arange(-.6, 12.61, .01)

    def rotations(s):
        return Rotation.from_euler('zyx', np.column_stack((.5 * s + .15 * np.sin(4*s), .2 * np.cos(1.5*s), .1 * np.sin(2*s))))

    pose = np.tile(np.eye(4), (len(t), 1, 1))
    pose[:, :3, :3] = rotations(t).as_matrix()
    freq = np.array([3., 5., 7.])
    size = np.array([.15, .05, .015]) * (not static)
    pose[:, :3, 3] = size * np.sin(np.outer(t, freq)) / 2.25
    world = rotations(hi).as_matrix() @ axes
    force = [0., 0., 9.80665] - freq**2 * size * np.sin(np.outer(hi, freq))
    measured = np.einsum('nji,nj->ni', world, force) + [.02, -.04, .01]
    omega = (rotations(hi - .0001).inv() * rotations(hi + .0001)).as_rotvec() @ axes / .0002
    return t, pose, np.c_[hi + delay, measured], np.c_[hi + delay, omega], axes


@pytest.mark.parametrize('delay', [-.024, 0., .024])
def test_known_scale_clock_and_up(delay):
    fit = luma.estimate(*motion(delay))
    assert fit['up_accepted'] and fit['scale_accepted']
    assert fit['offset_ms'] == pytest.approx(delay * 1000, abs=2)
    assert fit['scale'] == pytest.approx(2.25, rel=.02)
    np.testing.assert_allclose(fit['up_direction'], [0, 0, 1], atol=.01)
    assert fit['local_up_gap_deg'] < 2.
    json.dumps(fit, allow_nan=False)


def test_no_translation_or_wrong_axes_cannot_certify_scale():
    fit = luma.estimate(*motion(.01, static=True))
    assert not fit['scale_accepted']
    t, p, acc, gyro, _ = motion(.01)
    assert not luma.estimate(t, p, acc, gyro, np.eye(3))['scale_accepted']
    with pytest.raises(ValueError, match='40 ordered'):
        luma.estimate(t[:25], p[:25], acc, gyro, np.eye(3))


def recording(root):
    t, poses, acc, gyro, axes = motion(.012)
    trans = np.eye(4)
    trans[:3, :3] = axes
    info = dict(format='LumaVIO/1', status='complete', videoOrientation='landscapeRight', stabilization='off',
                gyroscope='rad/s', accelerometer='-CoreMotion acceleration * 9.80665, m/s^2', frames=len(t),
                accelSamples=len(acc), gyroSamples=len(gyro))
    video = root / 'data.mov'
    video.touch()
    meta, calib, events = luma.sidecars(video)
    meta.write_text(json.dumps(info))
    calib.write_text(json.dumps(dict(cameras=[dict(imuToCamera=trans.tolist())])))
    with events.open('w') as stream:
        # Deliberately not interleaved: callback arrival order is not the sampling clock.
        for name, samples in [('accelerometer', acc), ('gyroscope', gyro)]:
            for row in samples:
                print(json.dumps(dict(sensor=dict(type=name, values=row[1:].tolist()), time=12345. + row[0])), file=stream)
        for i, ts in enumerate(t):
            print(json.dumps(dict(frames=[dict(cameraInd=0)], number=i, time=12345. + ts)), file=stream)
    return video, dict(frame_times=dict(source='packet timestamps'), video=dict(rotation=0), decoded_frames=len(t)), dict(
        frame_ids=np.arange(len(t)), timestamp_ns=np.rint(t * 1000).astype(np.int64) * 10**6, c2w=poses)


def test_recording_join_cache_and_rejection(tmp_path):
    video, extract, data = recording(tmp_path)
    cfg = dict(video=str(video), output='out', pose=dict(provider='vggt', metric=dict(luma_imu=True)))
    validate(cfg)
    assert set(pipeline.file_inputs(cfg)) == {video, *luma.sidecars(video)}
    scale, info = luma.resolve(video, extract, data, None)
    assert scale == pytest.approx(2.25, rel=.02) and info['measured'] is False and info['up_uncertain']
    from recon.scenepkg.writer import _provenance

    source, up, warnings = _provenance(dict(scale_assumption=info), True)
    assert not source['measured'] and 'inertial' in source['source']
    assert not up['reliable'] and 'accelerometer' in up['source']
    assert {w['code'] for w in warnings} == {'scale_assumed', 'up_uncertain'}
    data['timestamp_ns'][2] += 15_000_000
    with pytest.raises(ValueError, match='disagree'):
        luma.resolve(video, extract, data, 1.)
    extract['frame_times']['source'] = 'frame number / average frame rate'
    with pytest.raises(ValueError, match='timestamps'):
        luma.resolve(video, extract, data, 1.)


def test_rejected_fit_requires_explicit_fallback(tmp_path):
    video, extract, data = recording(tmp_path)
    data['c2w'][:, :3, 3] = 0.
    data['c2w'][:, 0, 3] = np.arange(len(data['c2w']))
    with pytest.raises(ValueError, match='consistency'):
        luma.resolve(video, extract, data, None)
    _, info = luma.resolve(video, extract, data, 1.)
    assert not info['inertial']['scale_accepted'] and info['assumed_median_speed_mps'] == 1.
    assert 'fallback' in info and not info['measured']


def test_malformed_and_changed_recording_stops_before_fallback(tmp_path):
    video, extract, data = recording(tmp_path)
    meta, cal, stream = luma.sidecars(video)
    cfg = dict(video=str(video), output='out', pose=dict(provider='vggt', metric=dict(luma_imu=True)))
    key = pipeline.fingerprint(cfg)
    stream.write_text(stream.read_text() + '{}\n')
    assert key != pipeline.fingerprint(cfg)
    with pytest.raises(ValueError, match='sequential'):
        luma.resolve(video, extract, data, 1.)
    cal.write_text('{}')
    with pytest.raises(ValueError, match='Malformed'):
        luma.resolve(video, extract, data, 1.)
    meta.write_text('{}')
    with pytest.raises(ValueError, match='Unsupported'):
        luma.resolve(video, extract, data, 1.)


@pytest.mark.parametrize('metric', [dict(luma_imu='on'), dict(luma_imu=True, position_track='t'),
                                    dict(luma_imu=True, camera_height_m=1.3), dict(luma_imu=True, up_from='images')])
def test_config_rejects_conflicts(metric):
    with pytest.raises(ValueError, match='luma_imu'):
        validate(dict(video='data.mov', output='out', pose=dict(provider='vggt', metric=metric)))
