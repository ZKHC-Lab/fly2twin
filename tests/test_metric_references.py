import json

import numpy as np
import pytest

from recon import pipeline
from recon.config import validate
from recon.poses.holdout import frame_disagreement
from recon.poses.metric import position_scale, speed_scale
from recon.scenepkg.writer import _provenance


def trajectory():
    ids = np.arange(101) * 3
    stamps = np.arange(len(ids)) * 100_000_000 + 1_780_000_000_000_000_000
    poses = np.tile(np.eye(4), (len(ids), 1, 1))
    poses[:, 2, 3] = np.arange(len(ids)) * .2
    return poses, ids, stamps


def test_cadence_and_scale_ambiguity():
    p, _, t = trajectory()
    for stride in [1, 2, 5, 10]:
        s, info = speed_scale(p[::stride], t[::stride], 1., time_based=True)
        assert s == pytest.approx(.5)
        assert info['moving_stretches'] == 19 and not info['measured']
    # Stretch the clock: identical pictures, different assumed distance travelled.
    assert speed_scale(p, (t - t[0]) * 2, 1., time_based=True)[0] == pytest.approx(1.)
    with pytest.raises(ValueError, match='three one-second'):
        speed_scale(p[::20], t[::20], 1., time_based=True)
    with pytest.raises(ValueError, match='increasing'):
        speed_scale(p, t[::-1], 1., time_based=True)
    with pytest.raises(ValueError, match='moving'):
        speed_scale(p * 0., t, 1., time_based=True)


def test_metric_baselines_are_not_poses_or_world_axes(tmp_path):
    p, ids, stamps = trajectory()
    ref = tmp_path / 'track.npz'
    pos = 3 * p[::10, :3, 3][:, [2, 0, 1]] + [1., 20., 3.]
    pos[3] += [200., -80., 90.]
    np.savez(ref, frame_ids=ids[::10], timestamp_ns=stamps[::10], position_m=pos)
    scale, info = position_scale(p, ids, stamps, ref)
    assert scale == pytest.approx(3.)
    assert info['supporting_baselines'] == 45 and info['baselines'] == 55
    assert not info['measured'] and info['reference'] == 'position_track'
    source, _, warnings = _provenance(dict(scale_assumption=info), False)
    assert 'camera positions' in source['source'] and warnings[0]['code'] == 'scale_assumed'
    cfg = dict(manifest=str(tmp_path / 'm.json'), output='out',
               pose=dict(provider='external', units='arbitrary', metric=dict(position_track=str(ref))))
    validate(cfg)
    manifest = dict(resolution=[640, 480], frames=[dict(path='x.png', frame_id=int(i), timestamp_ns=int(t))
                                                 for i, t in zip(ids, stamps)])
    (tmp_path / 'm.json').write_text(json.dumps(manifest))
    assert ref in pipeline.file_inputs(cfg)
    (tmp_path / 'prepare').mkdir()
    (tmp_path / 'prepare/manifest.json').write_text(json.dumps(manifest))
    np.savez(tmp_path / 'prepare/inputs.npz', c2w=p, frame_ids=ids, timestamp_ns=stamps,
             K=np.tile(np.eye(3), (len(ids), 1, 1)), points=np.array([[1., 2., 3.]]))
    out = tmp_path / 'pose'
    out.mkdir()
    pipeline.pose(cfg, out, tmp_path)
    with np.load(out / 'cameras.npz') as z:
        np.testing.assert_allclose(z['c2w'][:, :3, 3], 3 * p[:, :3, 3])
        np.testing.assert_array_equal(z['c2w'][:, :3, :3], p[:, :3, :3])
        np.testing.assert_allclose(z['points'], [[3., 6., 9.]])
    assert json.loads((out / 'report.json').read_text())['scale_assumption'] == info


def test_reject_inconsistent_reference_without_speed_fallback(tmp_path):
    p, ids, stamps = trajectory()
    ref = tmp_path / 'track.npz'
    x = p[::10, :3, 3]
    for bad, message in [({'timestamp_ns': stamps[::10] + 1}, 'timestamps'),
                         ({'frame_ids': ids[::10] + 1}, 'frame IDs'),
                         ({'frame_ids': ids[::10][::-1]}, 'ordered'),
                         ({'position_m': x * np.nan}, 'finite'),
                         ({'position_m': x * 0.}, 'no usable'),
                         ({'position_m': x ** 2}, 'consistent')]:
        data = dict(frame_ids=ids[::10], timestamp_ns=stamps[::10], position_m=x)
        np.savez(ref, **{**data, **bad})
        with pytest.raises(ValueError, match=message):
            position_scale(p, ids, stamps, ref)


@pytest.mark.parametrize('metric', [dict(speed_mps=1., position_track='a'), dict(time_based=True),
                                    dict(time_based='yes', speed_mps=1.), dict(position_track=' '),
                                    dict(position_track='a', camera_height_m=1.5)])
def test_reference_config_is_explicit(metric):
    with pytest.raises(ValueError, match='metric'):
        validate(dict(video='a', output='b', pose=dict(provider='vggt', metric=metric)))


def test_rotation_about_trajectory_is_not_observable_from_centres():
    before, _, _ = trajectory()
    after = before.copy()
    after[:, :3, :3] = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    diag = frame_disagreement(before, after)
    assert diag['input_axes_rotation_deg'] == pytest.approx(90.)
    assert diag['implied_center_shift_rms_m'] == pytest.approx(0.)
    assert not diag['absolute_frame_verified']
