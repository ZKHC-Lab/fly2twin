# SPDX-License-Identifier: Apache-2.0
"""Up direction from image gravity: rig sampling, combination and the pose-stage wiring (GeoCalib not needed)."""

import json

import numpy as np
import pytest

from recon.poses import gravity


def test_rigs_spread_over_the_sequence_and_differ():
    rigs = gravity.rig_frames(1200)
    assert len(rigs) == gravity.RIGS
    for pick in rigs:
        assert len(pick) == gravity.RIG_FRAMES and pick.min() >= 0 and pick.max() < 1200
        assert np.diff(pick).min() >= 100  # evenly spread, not a burst
    assert len({tuple(p) for p in rigs}) == gravity.RIGS
    assert all(len(p) == 3 and p.max() == 2 for p in gravity.rig_frames(3, frames=10))  # short sequences: no repeats


def test_combine_is_the_mean_direction_and_its_spread():
    tilt = np.radians(4.0)
    up, spread = gravity.combine([[0, 0, 1], [np.sin(tilt), 0, np.cos(tilt)]])
    assert np.degrees(np.arccos(up[2])) == pytest.approx(2.0, abs=1e-6)
    assert spread == pytest.approx(2.0, abs=1e-6)


def test_image_gravity_replaces_the_walk_estimate_and_keeps_it_beside(monkeypatch):
    def image_up(c2w, K, paths, **options):
        return np.array([0.0, 0.0, 1.0]), dict(up_from='images', up_uncertain=False, rig_spread_deg=0.4, rig_ups=[[0, 0, 1]])

    monkeypatch.setattr(gravity, 'image_up', image_up)
    walk = dict(up_direction=[0.0, np.sin(0.1), np.cos(0.1)], up_from='image up, orthogonal to the x axes', up_uncertain=True)
    out = gravity.replace_walk_up(walk, None, None, None)
    assert out['up_direction'] == [0.0, 0.0, 1.0] and out['up_uncertain'] is False and out['up_from'] == 'images'
    assert out['walk_up_uncertain'] is True and out['walk_up_direction'] == walk['up_direction']
    assert out['gravity_to_walk_up_deg'] == pytest.approx(np.degrees(0.1), abs=1e-9)


def test_pose_stage_reads_the_frames_in_camera_order(tmp_path, monkeypatch):
    import recon.pipeline as pipeline
    import recon.poses.metric as metric

    (tmp_path / 'prepare').mkdir()
    out = tmp_path / 'pose'
    out.mkdir()
    ids = np.array([3, 1, 2])
    c2w = np.tile(np.eye(4), (3, 1, 1))
    np.savez(tmp_path / 'prepare/inputs.npz', frame_ids=ids, timestamp_ns=ids * 10**8, blur=np.zeros(3, bool),
             c2w=c2w, K=np.tile(np.eye(3), (3, 1, 1)))  # external poses: no sparse cloud
    rows = [dict(frame_id=int(f), timestamp_ns=int(f) * 10**8, path=f'/frames/{f}.jpg') for f in (1, 2, 3)]
    (tmp_path / 'prepare/manifest.json').write_text(json.dumps(dict(resolution=[4, 3], frames=rows)))
    seen = {}

    def replace(diagnostic, c2w, K, paths):
        seen['paths'] = paths
        return dict(diagnostic, up_from='images')

    monkeypatch.setattr(metric, 'speed_scale', lambda c2w, t, s: (1.0, dict(up_direction=[0, 0, 1], up_from='walk', up_uncertain=False)))
    monkeypatch.setattr(gravity, 'replace_walk_up', replace)
    cfg = dict(pose=dict(provider='external', units='arbitrary', metric=dict(speed_mps=1.0, up_from='images')))
    pipeline.pose(cfg, out, tmp_path)
    assert seen['paths'] == ['/frames/3.jpg', '/frames/1.jpg', '/frames/2.jpg']
    assert json.loads((out / 'report.json').read_text())['scale_assumption']['up_from'] == 'images'


@pytest.mark.parametrize('metric', [dict(speed_mps=1.0, up_from='sky'), dict(camera_height_m=1.4, up_from='images')])
def test_up_from_configuration_boundary(metric):
    from recon.config import validate

    with pytest.raises(ValueError, match='up_from'):
        validate(dict(manifest='m.json', output='out', pose=dict(provider='vggt', metric=metric)))



def test_rig_estimates_that_cancel_out_leave_the_walk_up(monkeypatch):
    up, spread = gravity.combine([[0, 0, 1], [0, 0, 1], [0, 0, -1], [0, 0, -1]])
    assert up is None and spread == 180.0

    def image_up(c2w, K, paths, **options):
        return None, dict(up_from='images', up_uncertain=True, rig_spread_deg=180.0, rig_ups=[[0, 0, 1], [0, 0, -1]])

    monkeypatch.setattr(gravity, 'image_up', image_up)
    walk = dict(up_direction=[0.0, 0.0, 1.0], up_from='image x axes', up_uncertain=False)
    out = gravity.replace_walk_up(walk, None, None, None)
    assert out['up_direction'] == [0.0, 0.0, 1.0] and out['up_from'] == 'image x axes' and 'gravity_failed' in out


def test_up_from_images_needs_poses_without_a_unit():
    from recon.config import validate

    for up_from in ('images', 'walk'):  # poses in metres keep their own up: an explicit request is an error
        with pytest.raises(ValueError, match='up_from sets the up direction of poses without a unit'):
            validate(dict(manifest='m.json', output='out', pose=dict(provider='external', units='meters', metric=dict(speed_mps=1.0, up_from=up_from))))
    with pytest.raises(ValueError, match='up_from must be walk or images'):
        validate(dict(manifest='m.json', output='out', pose=dict(provider='vggt', metric=dict(speed_mps=1.0, up_from=None))))
    validate(dict(manifest='m.json', output='out', pose=dict(provider='external', units='arbitrary', metric=dict(speed_mps=1.0, up_from='images'))))
    validate(dict(manifest='m.json', output='out', pose=dict(metric=dict(speed_mps=1.0, up_from='images'))))  # provider known later
    with pytest.raises(ValueError, match='up_from sets the up direction of poses without a unit'):
        validate(dict(delivery='flight', output='out', pose=dict(metric=dict(speed_mps=1.0, up_from='images'))))  # metric poses


def test_unusable_rig_vectors_are_left_out_and_recorded_as_null(monkeypatch):
    up, spread = gravity.combine([[0, 0, 1], [np.nan, 0, 0], [0, 0, 0], [0, 0, 2]])
    np.testing.assert_allclose(up, [0, 0, 1])
    assert spread == 0.0

    def image_up(c2w, K, paths, **options):
        return None, dict(up_from='images', up_uncertain=True, rig_spread_deg=180.0, rig_ups=[None, None])

    monkeypatch.setattr(gravity, 'image_up', image_up)
    with pytest.raises(ValueError, match='No usable up direction'):
        gravity.replace_walk_up(dict(up_direction=[np.nan, 0.0, 0.0], up_from='x', up_uncertain=True), None, None, None)


def test_calibration_limit_uses_each_axis_focal_length(monkeypatch, tmp_path):
    import cv2

    frame = tmp_path / 'f.png'
    cv2.imwrite(str(frame), np.zeros((800, 1000, 3), np.uint8))
    K = np.array([[1008.0, 0, 517.02], [0, 1000.0, 399.5], [0, 0, 1]])  # 0.8% from square, 0.996 deg off axis

    class Stop(Exception):
        pass

    class Model:  # the guard runs before GeoCalib is asked anything
        def __init__(self, weights):
            pass

        def to(self, device):
            return self

        def calibrate(self, *args, **kwargs):
            raise Stop

    import sys
    import types

    monkeypatch.setitem(sys.modules, 'geocalib', types.SimpleNamespace(GeoCalib=Model))
    c2w = np.tile(np.eye(4), (3, 1, 1))
    with pytest.raises(Stop):
        gravity.image_up(c2w, np.tile(K, (3, 1, 1)), [frame] * 3, rigs=1, frames=3, device='cpu')
    K[0, 2] = 540.0  # 1.3 deg off axis
    with pytest.raises(ValueError, match='principal point'):
        gravity.image_up(c2w, np.tile(K, (3, 1, 1)), [frame] * 3, rigs=1, frames=3, device='cpu')
