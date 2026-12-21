"""Chunked prior BA (recon/poses/chunks.py): block plan, merge across seams, dropped matches, and a small synthetic
scene run through the real pycolmap BA block by block (CPU)."""

import json
import sqlite3
import numpy as np
import pytest

from recon.poses.chunks import blend, dropped_matches, merge_poses, plan_chunks, subset_database

MAX_ID = 2147483647


def test_plan_chunks_cover_overlap_and_size():
    for n, size, overlap in [(3470, 800, 80), (3470, 1200, 120), (100, 60, 10), (12, 6, 2), (7001, 1000, 99)]:
        ranges = plan_chunks(n, size, overlap)
        assert ranges[0][0] == 0 and ranges[-1][1] == n
        assert all(b - a <= size for a, b in ranges)
        assert [ranges[i][1] - ranges[i + 1][0] for i in range(len(ranges) - 1)] == [overlap] * (len(ranges) - 1)
        assert all(ranges[i][0] < ranges[i + 1][0] and ranges[i][1] < ranges[i + 1][1] for i in range(len(ranges) - 1))
        # every frame lies in at most two blocks
        count = np.zeros(n, int)
        for a, b in ranges:
            count[a:b] += 1
        assert count.min() == 1 and count.max() == 2
    assert plan_chunks(50, 60, 5) == [(0, 50)]
    for bad in ((100, 10, 5), (100, 60, 0)):
        with pytest.raises(ValueError):
            plan_chunks(*bad)


def _pose(x, yaw=0.0):
    c, s = np.cos(yaw), np.sin(yaw)
    out = np.eye(4)
    out[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
    out[0, 3] = x
    return out


def test_blend_is_linear_in_position_and_spherical_in_rotation():
    a, b = _pose(0.0, 0.0), _pose(1.0, np.radians(40))
    half = blend(a, b, 0.5)
    np.testing.assert_allclose(half[:3, 3], [0.5, 0, 0])
    np.testing.assert_allclose(half[:3, :3], _pose(0, np.radians(20))[:3, :3], atol=1e-12)
    np.testing.assert_allclose(blend(a, b, 0.0), a, atol=1e-12)
    np.testing.assert_allclose(blend(a, b, 1.0), b, atol=1e-12)


def test_merge_poses_weights_and_seam_differences():
    ranges = [(0, 6), (4, 10)]  # frames 4 and 5 are shared
    truth = [_pose(0.1 * i) for i in range(10)]
    first = [truth[i].copy() for i in range(6)]
    second = [truth[i].copy() for i in range(4, 10)]
    for p in second[:2]:
        p[0, 3] += 0.03  # the later block puts the two shared frames 3 cm off in x
    poses, weight, seams = merge_poses(ranges, [np.array(first), np.array(second)])
    np.testing.assert_allclose(weight, [0, 0, 0, 0, 1 / 3, 2 / 3, 0, 0, 0, 0])
    np.testing.assert_allclose(poses[:4, 0, 3], [0.0, 0.1, 0.2, 0.3])  # block 0 alone
    np.testing.assert_allclose(poses[4, 0, 3], 0.4 + 0.03 / 3)  # a third of the way to block 1
    np.testing.assert_allclose(poses[5, 0, 3], 0.5 + 0.03 * 2 / 3)
    np.testing.assert_allclose(poses[6:, 0, 3], [0.6, 0.7, 0.8, 0.9])  # block 1 alone
    assert len(seams) == 1 and seams[0]['frames'] == [4, 6]
    np.testing.assert_allclose(seams[0]['position_m_median_p90_max'], [0.03, 0.03, 0.03])
    np.testing.assert_allclose(seams[0]['rotation_deg_median_p90_max'], [0, 0, 0], atol=1e-9)


def _scene(tmp_path, n, noise=0.0, seed=0, pairs=None):
    """n cameras 0.3 m apart looking at 30 points seen by all of them; all pairs matched. Returns (data, db, images)."""
    pc = pytest.importorskip('pycolmap')
    cv2 = pytest.importorskip('cv2')
    poses = np.tile(np.eye(4), (n, 1, 1))
    poses[:, 0, 3] = np.arange(n) * 0.3
    K = np.array([[120.0, 0, 64], [0, 120, 48], [0, 0, 1]])
    xyz = np.array([[x, y, 3 + 0.1 * x] for x in np.linspace(-0.5, 0.5, 6) for y in np.linspace(-0.4, 0.4, 5)])
    images = tmp_path / 'images'
    images.mkdir()
    names = [f'{i:03d}.png' for i in range(n)]
    path = tmp_path / 'mixed.db'
    with pc.Database.open(path):
        pass
    with sqlite3.connect(path) as db:
        db.execute(
            'INSERT INTO cameras VALUES (?,?,?,?,?,?)', (1, 1, 128, 96, np.array([120.0, 120.0, 64.0, 48.0]).tobytes(), 1)
        )
        for i, name in enumerate(names):
            assert cv2.imwrite(str(images / name), np.full((96, 128, 3), 127, np.uint8))
            camera = xyz - poses[i, :3, 3]
            xy = (camera[:, :2] / camera[:, 2:]) * 120 + [64, 48]
            db.execute('INSERT INTO images VALUES (?,?,?)', (i + 1, name, 1))
            db.execute('INSERT INTO keypoints VALUES (?,?,?,?)', (i + 1, len(xy), 2, xy.astype(np.float32).tobytes()))
        m = np.repeat(np.arange(len(xyz), dtype=np.uint32)[:, None], 2, axis=1)
        F = np.array([[0.0, 0, 0], [0, 0, -1], [0, 1, 0]])
        for i in range(n):
            for j in range(i + 1, n):
                if pairs is not None and (i, j) not in pairs:
                    continue
                pair = (i + 1) * MAX_ID + j + 1
                db.execute('INSERT INTO matches VALUES (?,?,?,?)', (pair, len(m), 2, m.tobytes()))
                db.execute(
                    'INSERT INTO two_view_geometries VALUES (?,?,?,?,?,?,?,?,?,?,?,?)',
                    (pair, len(m), 2, m.tobytes(), 3, F.tobytes(), None, None, None, None, None, None),
                )
    prior = poses.copy()
    prior[:, :3, 3] += np.random.default_rng(seed).normal(0, noise, (n, 3))
    data = dict(
        frame_ids=np.arange(n),
        timestamp_ns=np.arange(n) * 200_000_000,
        blur=np.zeros(n, bool),
        c2w_L=prior,
        K_L=np.tile(K, (n, 1, 1)),
        image_names=names,
    )
    return data, path, images, poses


def test_subset_database_keeps_only_inner_pairs(tmp_path):
    data, path, images, _ = _scene(tmp_path, 8)
    sub = subset_database(path, tmp_path / 'sub.db', data['image_names'][2:6])
    with sqlite3.connect(sub) as db:
        assert [r[0] for r in db.execute('SELECT name FROM images ORDER BY image_id')] == data['image_names'][2:6]
        assert db.execute('SELECT COUNT(*) FROM keypoints').fetchone()[0] == 4
        pairs = {r[0] for r in db.execute('SELECT pair_id FROM two_view_geometries')}
        assert pairs == {a * MAX_ID + b for a in range(3, 7) for b in range(a + 1, 7)}  # original ids 3..6
        assert db.execute('SELECT COUNT(*) FROM matches').fetchone()[0] == 6
        assert db.execute('SELECT COUNT(*) FROM cameras').fetchone()[0] == 1


def test_dropped_matches_counts_pairs_no_block_contains(tmp_path):
    data, path, images, _ = _scene(tmp_path, 12)
    ranges = plan_chunks(12, 6, 2)  # (0,5) (3,9) (7,12)
    stats = dropped_matches(path, data['image_names'], ranges)
    inside = [(i, j) for i in range(12) for j in range(i + 1, 12)]
    lost = [(i, j) for i, j in inside if not any(a <= i and j < b for a, b in ranges)]
    assert stats['verified_pairs'] == len(inside) == 66
    assert stats['verified_pairs_dropped'] == len(lost)
    assert stats['verified_matches'] == 66 * 30 and stats['verified_matches_dropped'] == len(lost) * 30
    assert stats['verified_pairs_dropped_fraction'] == pytest.approx(len(lost) / 66)
    assert stats['dropped_pair_frame_gap_p50_p90_max'][2] == max(j - i for i, j in lost)
    one = dropped_matches(path, data['image_names'], [(0, 12)])
    assert one['verified_pairs_dropped'] == 0 and one['dropped_pair_frame_gap_p50_p90_max'] is None


def test_chunked_ba_recovers_poses_and_records_seams(tmp_path):
    from recon.poses.chunks import build_chunked

    data, path, images, truth = _scene(tmp_path, 12)
    out = tmp_path / 'out'
    out.mkdir()
    poses = build_chunked(data, path, images, out, size=6, overlap=2, gpu=False, log=lambda row: None)
    np.testing.assert_allclose(poses, truth, atol=1e-4)
    with np.load(out / 'cameras.npz', allow_pickle=False) as z:
        assert z['c2w'].shape == (12, 4, 4) and len(z['registered_indices']) == 12
        assert (z['observations'] > 0).all()
        assert z['points'].shape[1] == 3 and len(z['points']) == len(z['colors'])
    report = json.loads((out / 'reconstruction_prior.json').read_text())
    assert report['chunked'] and [c['frames'] for c in report['chunks']] == [[0, 5], [3, 9], [7, 12]]
    assert len(report['seams']) == 2 and report['seam_position_m_max'] < 1e-3
    assert report['cross_chunk_matches']['verified_pairs_dropped'] > 0
    for j in range(3):
        directory = out / 'chunks' / f'chunk_{j:02d}'
        rounds = json.loads((directory / 'prior_rounds.json').read_text())
        assert [r['threshold_px'] for r in rounds] == [16.0, 8.0, 4.0]  # the same three rounds as the whole-sequence BA
        assert not (directory / 'mixed.db').exists() and not list(directory.glob('prior_round[0-9]'))
    with pytest.raises(FileExistsError):
        build_chunked(data, path, images, out, size=6, overlap=2, gpu=False, log=lambda row: None)


def test_chunked_ba_with_noisy_priors_matches_whole_ba_closely(tmp_path):
    """Priors 1 cm off, exact image data: blocks and whole sequence both pull towards the images; seams stay small."""
    from recon.poses.ba import build
    from recon.poses.chunks import build_chunked

    data, path, images, truth = _scene(tmp_path, 12, noise=0.01)
    whole = tmp_path / 'whole'
    whole.mkdir()
    import shutil

    shutil.copy(path, whole / 'mixed.db')
    build(data, whole / 'mixed.db', images, whole, gpu=False)
    with np.load(whole / 'cameras.npz', allow_pickle=False) as z:
        reference = z['c2w']
    out = tmp_path / 'chunks'
    out.mkdir()
    poses = build_chunked(data, path, images, out, size=6, overlap=2, gpu=False, log=lambda row: None)
    assert np.linalg.norm(poses[:, :3, 3] - reference[:, :3, 3], axis=1).max() < 0.01
    report = json.loads((out / 'reconstruction_prior.json').read_text())
    assert 0 <= report['seam_position_m_max'] < 0.02


def test_chunk_keys_in_config():
    from recon.config import validate

    base = dict(manifest='m.json', output='out')
    validate(dict(base, pose=dict(provider='external', refine='ba', ba_chunk_frames=1200, ba_chunk_overlap=120)))
    validate(dict(base, pose=dict(provider='external', refine='ba', ba_chunk_frames=1200)))
    validate(dict(base, pose=dict(provider='external', refine='ba', ba_chunk_frames=1200, ba_chunk_by='graph')))
    for bad in (dict(ba_chunk_frames=0), dict(ba_chunk_by='space'), dict(ba_chunk_frames=True), dict(ba_chunk_frames='big'),
                dict(ba_chunk_frames=100, ba_chunk_overlap=60), dict(ba_chunk_overlap=10)):
        with pytest.raises(ValueError, match='ba_chunk'):
            validate(dict(base, pose=dict(provider='external', refine='ba', **bad)))


def test_graph_blocks_keep_revisits_together(tmp_path):
    """Frames alternate between two places (even: place A, odd: place B) and only frames of one place are matched, so
    time blocks cut half of the matches and graph blocks cut none."""
    from recon.poses.chunks import build_chunked, plan_graph_blocks

    n = 16
    pairs = {(i, j) for i in range(n) for j in range(i + 1, n) if (j - i) % 2 == 0}
    data, path, images, truth = _scene(tmp_path, n, pairs=pairs)
    members, owner = plan_graph_blocks(path, data['image_names'], size=10, overlap=1)
    assert len(members) == 2 and sorted(np.bincount(owner)) == [8, 8]
    for j in range(2):  # a block owns one place only
        assert len(set(np.flatnonzero(owner == j) % 2)) == 1
    assert dropped_matches(path, data['image_names'], members)['verified_pairs_dropped'] == 0
    by_time = dropped_matches(path, data['image_names'], plan_chunks(n, 10, 1))
    assert by_time['verified_pairs_dropped'] > 0
    out = tmp_path / 'out'
    out.mkdir()
    poses = build_chunked(data, path, images, out, size=10, overlap=1, gpu=False, log=lambda row: None, by='graph')
    np.testing.assert_allclose(poses, truth, atol=1e-4)
    report = json.loads((out / 'reconstruction_prior.json').read_text())
    assert report['chunk_by'] == 'graph' and report['cross_chunk_matches']['verified_pairs_dropped'] == 0


def test_graph_blocks_halo_and_owner_merge():
    from recon.poses.chunks import merge_owned

    owner = np.array([0, 0, 0, 1, 1, 1])
    members = [np.array([0, 1, 2, 3]), np.array([2, 3, 4, 5])]  # block 0 hosts frame 3, block 1 hosts frame 2
    first = np.array([_pose(0.1 * i) for i in (0, 1, 2, 3)])
    second = np.array([_pose(0.1 * i) for i in (2, 3, 4, 5)])
    first[3][0, 3] += 0.02
    second[0][0, 3] += 0.04
    poses, seams = merge_owned(members, owner, [first, second])
    np.testing.assert_allclose(poses[:, 0, 3], [0.0, 0.1, 0.2, 0.3, 0.4, 0.5])  # owners' poses only
    assert seams[0]['frames'] == 2
    np.testing.assert_allclose(seams[0]['position_m_median_p90_max'][2], 0.04)


def test_graph_blocks_are_reproducible_and_saved(tmp_path):
    from recon.poses.chunks import build_chunked, plan_graph_blocks

    n = 16
    pairs = {(i, j) for i in range(n) for j in range(i + 1, n) if (j - i) % 2 == 0 or j - i == 1}
    data, path, images, _ = _scene(tmp_path, n, pairs=pairs)
    first = plan_graph_blocks(path, data['image_names'], size=10, overlap=2)
    second = plan_graph_blocks(path, data['image_names'], size=10, overlap=2)
    assert all(np.array_equal(a, b) for a, b in zip(first[0], second[0])) and np.array_equal(first[1], second[1])
    out = tmp_path / 'out'
    out.mkdir()
    build_chunked(data, path, images, out, size=10, overlap=2, gpu=False, log=lambda row: None, by='graph')
    with np.load(out / 'chunks' / 'partition.npz') as z:
        assert np.array_equal(z['owner'], first[1])
        assert all(np.array_equal(z[f'member_{j}'], m) for j, m in enumerate(first[0]))
    report = json.loads((out / 'reconstruction_prior.json').read_text())
    assert [c['halo_frames'] for c in report['chunks']] == [int((first[1][m] != j).sum()) for j, m in enumerate(first[0])]
