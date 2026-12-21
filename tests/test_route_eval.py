"""Route photos are a second, fixed-camera data source, never a reconstruction input."""

import json
from pathlib import Path

import numpy as np
import pytest

from recon import pipeline
from recon.config import validate
from recon.io.common import dump, load_json


@pytest.fixture
def route_case(tmp_path):
    cv2 = pytest.importorskip('cv2')
    config = dict(
        output=str(tmp_path / 'runs'),
        manifest=str(tmp_path / 'train.json'),
        split={'mode': 'all_clear', 'exclude_blur': False},
        pose={'provider': 'external'},
        depth={'resolution': [64, 48]},
        train={'resolution': [64, 48], 'steps': 10},
        eval={'route_manifest': str(tmp_path / 'test.json')},
    )
    for group, frames in [('train', range(8)), ('test', range(2))]:
        rows = []
        for i in frames:
            pose = np.eye(4)
            pose[0, 3] = 100.0 + 0.2 * i + (0.1 if group == 'test' else 0.0)
            name = f'{group}{i}.png'
            rgb = np.random.default_rng(i + (100 if group == 'test' else 0)).integers(0, 256, (48, 64, 3), np.uint8)
            assert cv2.imwrite(str(tmp_path / name), rgb)
            rows.append(dict(frame_id=i, timestamp_ns=i + 1, path=name, c2w=pose.tolist()))
        dump(
            tmp_path / f'{group}.json',
            dict(
                resolution=[64, 48],
                K=[[50, 0, 31.5], [0, 50, 23.5], [0, 0, 1]],
                pose_source='external tracking',
                frames=rows,
            ),
        )
    return config


def test_route_cannot_overlap_any_reconstruction_photo_even_under_a_new_name(route_case, tmp_path):
    validate(route_case)
    old = pipeline.fingerprint(route_case)
    (tmp_path / 'test0.png').write_bytes((tmp_path / 'train7.png').read_bytes())
    with pytest.raises(ValueError, match='overlap'):
        pipeline.run(route_case, through='prepare')
    assert not (tmp_path / 'runs').exists()
    (tmp_path / 'test0.png').write_bytes((tmp_path / 'test1.png').read_bytes())
    assert pipeline.fingerprint(route_case) != old


@pytest.mark.parametrize(
    'override',
    [
        dict(protocol='phone'),
        dict(depth={'cache': 'old'}),
        dict(pose={'provider': 'colmap', 'metric': {'speed_mps': 1.0}}),
        dict(pose={'provider': 'external', 'units': 'arbitrary', 'metric': {'speed_mps': 1.0}}),
    ],
)
def test_route_requires_metric_external_cameras_and_fresh_depth(route_case, override):
    with pytest.raises(ValueError, match='route_manifest'):
        validate(dict(route_case, **override))


def test_route_rejects_invalid_camera_before_reconstruction(route_case, tmp_path):
    path = tmp_path / 'test.json'
    data = load_json(path)
    data['frames'][0]['c2w'][1][1] = -1
    dump(path, data)
    with pytest.raises(ValueError, match='proper rotations'):
        pipeline.run(route_case, through='prepare')


def test_route_frozen_world_and_independent_ids(route_case):
    from recon.evaluation.route import route_cameras

    views = route_cameras(route_case['eval']['route_manifest'], [100.0, 0.0, 0.0], 2.0, 32, 24)
    np.testing.assert_allclose(views['c2w'][:, 0, 3], [0.05, 0.15])
    np.testing.assert_allclose(views['K'][0], [[25.0, 0.0, 15.5], [0.0, 25.0, 11.5], [0.0, 0.0, 1.0]])
    assert views['frame_ids'].tolist() == [0, 1]


@pytest.mark.parametrize('bad', [-1, False, True, 0.5, '0', None])
def test_alignment_count_is_explicit(route_case, bad):
    route_case['eval']['alignment_steps'] = bad
    with pytest.raises(ValueError, match='eval.alignment_steps'):
        validate(route_case)


@pytest.mark.gpu
@pytest.mark.parametrize('steps', [0, 1])
def test_alignment_record_matches_real_pose_updates(tmp_path, monkeypatch, steps):
    import torch
    from recon.evaluation import evaluate as scoring
    from recon.gaussian.render import initialize

    rng = np.random.default_rng(73)
    points = rng.uniform(-0.4, 0.4, (48, 3)).astype(np.float32)
    points[:, 2] += 2.
    splats, _ = initialize(points, rng.random(points.shape).astype('f'), 1.)
    data = dict(width=32, height=32, frame_ids=np.array([3]), test_indices=np.array([0]),
                c2w=torch.eye(4, device='cuda')[None],
                K=torch.tensor([[[40., 0., 16.], [0., 40., 16.], [0., 0., 1.]]], device='cuda'))
    updates = []
    step = torch.optim.Adam.step

    def counted(opt, *args, **kwargs):
        updates.append(True)
        return step(opt, *args, **kwargs)

    monkeypatch.setattr(torch.optim.Adam, 'step', counted)
    rgb = rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)
    scoring.drone_protocol(data, {'splats': splats}, tmp_path, lambda *_: rgb, {'test': [3]}, steps)
    cfg = load_json(tmp_path / 'config.json')
    assert len(updates) == steps == cfg['alignment_steps']
    assert cfg['target_rgb_used_for_alignment'] is bool(updates)
    if not steps:
        row = load_json(tmp_path / 'per_frame.json')[0]
        assert row['before'] == row['after']
        with np.load(tmp_path / 'poses.npz') as poses:
            np.testing.assert_array_equal(poses['before'], poses['after'])


@pytest.mark.gpu
def test_route_isolated_through_training_and_rendering(route_case, monkeypatch):
    from recon.depth import backends

    def infer(manifest, settings, out):
        rows = manifest['frames']
        assert [Path(r['path']).name for r in rows] == [f'train{i}.png' for i in range(8)]
        ids = list(range(8))
        dump(out / 'windows.json', {'windows': [dict(id='K000', idx=ids, new=ids)]})
        (out / 'K000').mkdir()
        np.savez(
            out / 'K000/prediction.npz',
            frame_ids=ids,
            depth=np.full((8, 48, 64, 1), 2.0, np.float32),
            depth_conf=np.tile(np.arange(48 * 64).reshape(48, 64), (8, 1, 1)),
            extrinsic=np.linalg.inv([r['c2w'] for r in rows])[:, :3],
        )

    monkeypatch.setattr(backends, 'infer_windows', infer)
    root = pipeline.run(route_case, through='eval')
    assert load_json(root / 'train/train_stats.json')['train_frames'] == 8
    assert load_json(root / 'train/train_stats.json')['test_frames'] == 0
    assert load_json(root / 'eval/config.json')['target_rgb_used_for_alignment'] is False
    scores = json.loads((root / 'eval/route/metrics.json').read_text())
    assert scores['frames'] == 2 and scores['pose_source'] == 'external tracking'
    assert scores['fit_steps'] == 0 and scores['psnr_p10'] <= scores['fixed']['psnr']
    assert [r['frame'] for r in load_json(root / 'eval/route/per_frame.json')] == [0, 1]
