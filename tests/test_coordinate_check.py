# SPDX-License-Identifier: Apache-2.0
import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from recon.evaluation.coordinate_check import check_coordinates


def example():
    ids = np.arange(12)
    times = ids * 1_000_000 + 1_800_000_000_000_000_000
    local = np.tile(np.eye(4), (len(ids), 1, 1))
    local[:, 0, 3] = ids
    local[:, :3, :3] = Rotation.from_euler('y', .1 * ids).as_matrix()
    transform = np.eye(4)
    transform[:3, :3] = Rotation.from_euler('zyx', [1., .2, -.3]).as_matrix()
    transform[:3, 3] = [10., 2., 1.]

    def ref(selection, source):
        return dict(frame_ids=ids[selection], timestamp_ns=times[selection], c2w=transform @ local[selection],
                    world_frame='room', source=source, independent=True, external=True)

    fit = dict(up_accepted=True, up_direction=transform[2, :3].tolist(), scale_accepted=True)
    data = dict(poses=dict(frame_ids=ids, timestamp_ns=times, c2w=local),
                scale_assumption=dict(reference='luma_imu', measured=False, inertial=fit), input_sources=['camera', 'imu'],
                anchors=ref(ids % 3 == 0, 'survey'), checkpoints=ref(ids % 3 != 0, 'mocap'))
    return data, transform


def test_imu_and_speed_fallback_cannot_certify_lengths_or_world():
    args, _ = example()
    info = args['scale_assumption']
    result = check_coordinates(args['poses'], info)
    assert result['scale_origin'] == 'inertial_estimate' and result['gravity_up_estimate']
    assert not result['scale_verified'] and not result['world_verified']
    assert result['world_from_local'] is None
    info['inertial']['scale_accepted'] = False
    info['assumed_median_speed_mps'] = 1.
    fallback = check_coordinates(args['poses'], info)
    assert fallback['scale_origin'] == 'assumed_speed' and fallback['gravity_up_estimate']
    visual = check_coordinates(args['poses'], dict(assumed_median_camera_height_m=1., up_direction=[0, 0, 1]))
    assert visual['scale_origin'] == 'assumed_height' and visual['gravity_up_estimate'] is None
    assert not check_coordinates(args['poses'], dict(measured=True))['scale_verified']


def test_independent_centers_verify_only_scale():
    args, _ = example()
    args['scale_assumption'] = dict(reference='position_track')
    assert not check_coordinates(args['poses'], args['scale_assumption'])['scale_verified']
    ref = args['checkpoints']
    ref['position_m'] = ref.pop('c2w')[:, :3, 3]
    for anchors in [args['anchors'], None]:
        args['anchors'] = anchors
        result = check_coordinates(**args)
        assert result['scale_verified'] and not result['world_verified']
        assert result['world_from_local'] is None


def test_known_rigid_transform_and_no_fit_to_check_points():
    args, transform = example()
    args['checkpoints']['c2w'][:, 0, 3] += .04
    result = check_coordinates(**args)
    json.dumps(result, allow_nan=False)
    assert result['scale_verified'] and result['world_verified'] and result['world_frame'] == 'room'
    np.testing.assert_allclose(result['world_from_local'], transform, atol=1e-10)
    assert result['checks']['max_position_m'] == pytest.approx(.04)
    assert args['scale_assumption']['measured'] is False


@pytest.mark.parametrize('problem', ['attitude', 'origin', 'up', 'frame', 'anchor', 'not_external'])
def test_scale_does_not_certify_global_axes_or_origin(problem):
    args, _ = example()
    ref = args['checkpoints']
    if problem == 'attitude':
        # Rotation around the straight flight path changes no camera center.
        axis = ref['c2w'][1, :3, 3] - ref['c2w'][0, :3, 3]
        ref['c2w'][:, :3, :3] = Rotation.from_rotvec(axis * np.deg2rad(2)).as_matrix() @ ref['c2w'][:, :3, :3]
    elif problem == 'origin':
        ref['c2w'][:, 0, 3] += .2
    elif problem == 'up':
        args['scale_assumption']['inertial']['up_direction'] = [0., 0., -1.]
    elif problem == 'frame':
        ref['world_frame'] = 'another room'
    elif problem == 'not_external':
        del args['anchors']['external']
    else:
        args['anchors']['c2w'][0, 0, 3] += .2
    result = check_coordinates(**args)
    assert result['scale_verified'] and not result['world_verified'] and result['world_from_local'] is None
    if problem == 'attitude':
        assert result['checks']['max_rotation_deg'] == pytest.approx(2.)


@pytest.mark.parametrize('problem', ['scale', 'same_source', 'used_for_input', 'no_sources', 'unconfirmed',
                                     'overlap', 'short', 'one_endpoint', 'repeated'])
def test_refuse_bad_or_insufficient_length_evidence(problem):
    args, _ = example()
    ref = args['checkpoints']
    if problem == 'scale':
        args['poses']['c2w'][:, :3, 3] *= 1.1
    elif problem == 'same_source':
        ref['source'] = ' SURVEY '
    elif problem == 'used_for_input':
        ref['source'] = 'IMU'
    elif problem == 'no_sources':
        del args['input_sources']
    elif problem == 'unconfirmed':
        ref['independent'] = 'true'
    elif problem == 'overlap':
        ref.update(args['anchors'], source='mocap')
    else:
        x = np.arange(len(ref['c2w'])) * .01
        if problem == 'one_endpoint':
            x[-1] = 5.
        if problem == 'repeated':
            x = np.arange(len(x)) % 2 * 5.
        ref['c2w'][:, :3, 3] = x[:, None]
        args['poses']['c2w'][ref['frame_ids'], :3, 3] = x[:, None]
    result = check_coordinates(**args)
    assert not result['scale_verified'] and not result['world_verified']
    if problem == 'scale':
        assert result['baselines']['median_bias'] == pytest.approx(.1)


@pytest.mark.parametrize('problem', ['timestamp', 'duplicate', 'mirror', 'nonfinite'])
def test_malformed_references_raise(problem):
    args, _ = example()
    ref = args['checkpoints']
    if problem == 'timestamp':
        ref['timestamp_ns'][0] += 1
    elif problem == 'duplicate':
        ref['frame_ids'][0] = ref['frame_ids'][1]
    elif problem == 'mirror':
        ref['c2w'][0, :3, 0] *= -1
    else:
        ref['c2w'][0, :3, 3] = np.nan
    with pytest.raises(ValueError):
        check_coordinates(**args)
