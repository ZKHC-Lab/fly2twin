import json
import sqlite3

import numpy as np
import pytest

from recon.config import validate
from recon.poses.database import MAX_IMAGE_ID
from recon.poses.holdout import evaluate, reserved_pairs, select
from recon.poses.xfeat import _correct


@pytest.mark.parametrize('key', ['ba_holdout', 'xfeat_debias'])
def test_requires_metric_landing_ba(key):
    cfg = dict(manifest='images.json', output='run', pose=dict(provider='external', refine='ba'))
    cfg['pose'][key] = True
    validate(cfg)
    for change in [dict(provider='vggt'), dict(units='arbitrary'), dict(refine='none'), {key: 'false'}]:
        with pytest.raises(ValueError, match=key):
            validate(dict(cfg, pose={**cfg['pose'], **change}))


def test_holdout_is_absent_from_both_solver_tables(tmp_path):
    pc = pytest.importorskip('pycolmap')
    from recon.poses.merge import merge

    db = tmp_path / 'sift.db'
    with pc.Database.open(db):
        pass
    xy = np.arange(16, dtype=np.float32).reshape(-1, 2)
    ids = np.arange(8, dtype=np.uint32).repeat(2).reshape(-1, 2)
    with sqlite3.connect(db) as c:
        c.execute('INSERT INTO cameras VALUES (1,1,64,64,?,1)', (np.array([60., 60., 32., 32.]).tobytes(),))
        for i in (1, 2, 3):
            c.execute('INSERT INTO images VALUES (?,?,1)', (i, str(i)))
            c.execute('INSERT INTO keypoints VALUES (?,8,2,?)', (i, (xy + i).tobytes()))
        for key in [MAX_IMAGE_ID + 2, MAX_IMAGE_ID + 3]:
            c.execute('INSERT INTO matches VALUES (?,8,2,?)', (key, ids.tobytes()))
            c.execute('INSERT INTO two_view_geometries VALUES (?,8,2,?,3,NULL,NULL,NULL,NULL,NULL,NULL,NULL)',
                      (key, ids.tobytes()))
    data = dict(frame_ids=np.arange(3), image_names=['2', '1', '3'])
    np.savez(tmp_path / 'x.npz', frame_ids=data['frame_ids'], pair_indices=[[0, 1], [1, 2]],
             coords=np.tile(np.c_[xy, xy + 12], (2, 1)), offsets=[0, 8, 16], F=np.tile(np.eye(3), (2, 1, 1)))
    samples = merge(data, db, tmp_path / 'x.npz', tmp_path / 'mixed.db', holdout=True)
    assert [s[:3] for s in samples] == [(0, 1, 'sift'), (0, 1, 'xfeat')]
    np.testing.assert_allclose(samples[0][3], np.c_[xy + 1.5, xy + .5])
    np.testing.assert_allclose(samples[1][3], np.c_[xy, xy + 12])
    with sqlite3.connect(tmp_path / 'mixed.db') as c:
        for table in ('matches', 'two_view_geometries'):
            assert c.execute(f'SELECT pair_id, rows FROM {table}').fetchall() == [(MAX_IMAGE_ID + 3, 16)]


def scene(n=32):
    poses = np.tile(np.eye(4), (n, 1, 1))
    poses[:, 0, 3] = np.arange(n)
    prior = poses.copy()
    prior[1::4, 1, 3] = .5
    data = dict(c2w=prior, K=np.tile(np.eye(3), (n, 1, 1)), frame_ids=np.arange(n))
    xy = np.tile([0., 0., -1., 0.], (8, 1))
    samples = [(i, j, name, xy) for i, j in reserved_pairs(n) for name in ('sift', 'xfeat')]
    return data, dict(c2w=poses, frame_ids=np.arange(n)), samples


def test_each_source_must_improve_and_have_support():
    data, candidate, pairs = scene()
    assert evaluate(data, candidate, pairs)['accepted']
    assert not evaluate(data, data, pairs)['accepted']
    assert not evaluate(data, candidate, pairs[:-1])['accepted']
    conflict = [(i, j, name, xy if name == 'sift' else xy + [0, 0, 0, -.5]) for i, j, name, xy in pairs]
    v = evaluate(data, candidate, conflict)
    assert v['selected'] == 'input' and v['sources']['xfeat']['reason'] == 'no_consistent_gain'
    assert not evaluate(*scene(28))['accepted']
    a, b, rows = scene(68)
    assert not evaluate(a, b, rows[:16])['accepted']
    candidate['c2w'][1] = candidate['c2w'][0]
    assert not evaluate(data, candidate, pairs)['accepted']
    with pytest.raises(ValueError, match='frame order'):
        evaluate(data, dict(candidate, frame_ids=data['frame_ids'][::-1]), pairs)
    candidate['c2w'][1, 0, 3] = np.nan
    with pytest.raises(ValueError, match='Non-finite'):
        evaluate(data, candidate, pairs)


def test_bias_excludes_reserved_coordinates_and_preserves_epipolar_form():
    xy = np.array([[6., 8., 2., 3.]], np.float32)
    coords = [xy.copy(), xy.copy()]
    F = np.arange(9.).reshape(3, 3)
    matrices = [F.copy(), F.copy()]
    _correct(coords, matrices, [(0, 1), (1, 2)], {(0, 1)}, [[2., -3.]])
    np.testing.assert_array_equal(coords[0], xy)
    np.testing.assert_array_equal(matrices[0], F)
    np.testing.assert_array_equal(coords[1], [[4., 11., 2., 3.]])
    np.testing.assert_allclose(matrices[1] @ [4., 11., 1.], F @ [6., 8., 1.])
    with pytest.raises(ValueError, match='bidirectional'):
        _correct([], [], [], set(), [])


@pytest.mark.parametrize('accepted', [True, False])
def test_selection_publishes_only_the_corresponding_geometry(tmp_path, accepted):
    data, candidate, pairs = scene()
    data.update(timestamp_ns=np.arange(32), blur=np.zeros(32, bool))
    (tmp_path / 'candidate').mkdir()
    path = tmp_path / 'candidate/cameras.npz'
    np.savez(path, **candidate, points=np.ones((2, 3)), observations=np.ones(32))
    result = select(data, tmp_path, pairs if accepted else [])
    assert result['accepted'] is accepted
    assert json.loads((tmp_path / 'holdout.json').read_text())['selected'] == ('ba' if accepted else 'input')
    with np.load(tmp_path / 'cameras.npz') as output:
        np.testing.assert_array_equal(output['c2w'], (candidate if accepted else data)['c2w'])
        assert ('points' in output) == ('observations' in output) == accepted
    with np.load(path) as actual:
        np.testing.assert_array_equal(actual['c2w'], candidate['c2w'])
