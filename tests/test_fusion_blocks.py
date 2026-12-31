"""Spatial Gaussian seeds: ownership, shared context, source votes and one global cap."""

import json

import numpy as np
import pytest

from recon.fusion.blocks import block_footprint_cloud, gaussian_init_cloud
from recon_core.fusion import footprint_cloud


def _run(p, **kw):
    xyz = np.asarray(p, dtype=float).reshape(-1, 3)
    kw.setdefault('block_size', 1.0)
    kw.setdefault('frame_offsets', [0, len(xyz)])
    return block_footprint_cloud(xyz, np.zeros(xyz.shape, np.uint8), np.full(len(xyz), 0.01), **kw)


def test_faces_corners_and_negative_indices_have_one_owner():
    p = [[x] * 3 for x in (-1.001, -1, -0.001, 0, 0.999, 1, 1.001)]
    x, _, info = _run(p, overlap=0.02)
    assert [r['index'] for r in info['blocks']] == [[k] * 3 for k in (-2, -1, 0, 1)]
    assert [r['halo'] for r in info['blocks']] == [1, 2, 3, 1]
    assert info['candidates'] == len(p)
    # The final pair shares one native cell; nothing crosses the boundary at x=y=z=1.
    np.testing.assert_allclose(x[:, 0], [-1.001, -1, -0.001, 0, 0.999, 1.0005])
    assert len(x) == info['budget'] == info['native_points']


def test_halo_changes_scale_without_borrowing_positions_or_colours():
    p = np.array([[0.96, 0, 0], [0.995, 0, 0], [1.001, 0, 0], [1.01, 0, 0], [1.02, 0, 0]])
    rgb = np.array([[255, 0, 0]] * 2 + [[0, 0, 255]] * 3, np.uint8)
    sizes = np.array([0.03, 0.03, 0.04, 0.04, 0.04])
    args = {'frame_offsets': [0, 2, 5], 'block_size': 1}
    x, c, report = block_footprint_cloud(p, rgb, sizes, **args)
    _, _, control = block_footprint_cloud(p, rgb, sizes, overlap=0, **args)
    assert report['blocks'][0]['footprint_base'] == 0.04
    assert control['blocks'][0]['footprint_base'] == 0.03
    assert report['points'] == 2 and control['points'] == 3
    assert report['overlap'] == 0.05 and report['candidates'] == control['candidates'] == len(p)
    np.testing.assert_array_equal(c, rgb[[0, -1]])
    np.testing.assert_allclose(x, [p[:2].mean(0), p[2:].mean(0)])


@pytest.mark.parametrize(('cap', 'expected'), [(4, [1, 1, 1, 1, 0]), (7, [2, 2, 1, 1, 1]), (30, [5, 5, 3, 2, 1])])
def test_exact_apportionment_and_tie_break(cap, expected):
    p = [[i + j * 0.1, 0, 0] for i, n in enumerate([5, 5, 3, 2, 1]) for j in range(n)]
    x, c, report = _run(p[::-1], max_gaussians=cap)
    assert [r['budget'] for r in report['blocks']] == expected
    assert report['points'] == report['budget'] == len(x) == len(c) == min(len(p), cap)
    assert json.loads(json.dumps(report)) == report
    for r in report['blocks']:
        start = r['start']
        assert np.all(np.floor(x[start : start + r['budget']]) == r['index'])


def test_one_block_preserves_auto_split_score_and_source_frame_votes():
    rng = np.random.default_rng(12)
    p = rng.uniform(0.1, 0.9, (10000, 3))
    rgb = rng.integers(0, 256, p.shape, dtype=np.uint8)
    sizes = np.full(len(p), 0.025)
    frames = np.array([0, 777, 777, 6666, len(p)])
    args = {'frame_offsets': frames, 'max_gaussians': 2000}
    x, c, info = block_footprint_cloud(p, rgb, sizes, block_size=1, **args)
    y, d, other = footprint_cloud(p, rgb, sizes, 'auto', **args)
    assert info['split_cells'] == other['split_cells'] > 0
    np.testing.assert_array_equal(x, y)
    np.testing.assert_array_equal(c, d)


def test_discrete_grid_collapse_keeps_distinct_native_points_instead_of_padding():
    corners = np.indices((2, 2, 2)).reshape(3, -1).T * 0.011
    x, _, report = _run(corners, max_gaussians=4)
    assert report['blocks'][0]['grid_fallback']
    assert len(x) == len(np.unique(x, axis=0)) == 4
    assert set(map(tuple, x)) <= set(map(tuple, corners))


def test_pipeline_reads_each_frame_once_and_returns_normalised_rgb():
    ids = [11, 23]
    poses = np.tile(np.eye(4), (2, 1, 1))
    K = np.tile(np.diag([200.0, 200.0, 1.0]), (2, 1, 1))
    depth = np.ones((2, 2, 4), np.float32)
    good = depth > 0
    paths = dict(zip(map(str, ids), ['a', 'b']))
    seen = []

    def project(i, poses, K, depth, good, neighbors, depth_range):
        assert depth_range is None
        return np.array([[i, 0, 0], [i, 0.1, 0]]), np.ones((1, 2), bool)

    def image(path, h, w):
        seen.append(path)
        return np.full((h // 2, w // 2, 3), [0, 64, 255], np.uint8)

    args = (ids, poses, K, depth, good, paths)
    x, c, info = gaussian_init_cloud(*args, block_size=1, points_of=project, image_of=image)
    assert seen == ['a', 'b'] and len(x) == info['points'] == 4
    np.testing.assert_allclose(c, np.tile([1, 64 / 255, 0], (4, 1)))
    with pytest.raises(ValueError, match='auto'):
        gaussian_init_cloud(*args, block_size=1, max_points=1000)


def test_empty_input_and_invalid_arguments():
    x, c, info = _run([], frame_offsets=[0])
    assert x.shape == c.shape == (0, 3) and info['budget'] == 0 and not info['blocks']
    for kw in [
        {'block_size': 0},
        {'block_size': np.inf},
        {'overlap': -1},
        {'overlap': 0.5},
        {'overlap': np.nan},
        {'max_gaussians': 3},
        {'max_gaussians': 4.5},
        {'frame_offsets': [0, 2, 1]},
        {'frame_offsets': [1]},
        {'frame_offsets': [0, 0]},
        {'frame_offsets': [0.0, 1.0]},
    ]:
        with pytest.raises(ValueError):
            _run([[0, 0, 0]], **kw)
    with pytest.raises(ValueError, match='coordinates'):
        _run([[np.nan, 0, 0]])
