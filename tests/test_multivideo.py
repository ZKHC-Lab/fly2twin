# SPDX-License-Identifier: Apache-2.0
"""Registration checks must veto wrong, repeated or leaked camera evidence."""

import csv
import json
from dataclasses import replace

import numpy as np
import pytest

from recon.multiview.joint import prepare
from recon.multiview.matches import Route, load_route
from recon.multiview.registration import Similarity, register


def _correspondences():
    n = 12
    K = np.tile([[320.0, 0.0, 255.0], [0.0, 320.0, 143.0], [0.0, 0.0, 1.0]], (n, 1, 1))
    poses = np.tile(np.eye(4), (n, 1, 1))
    poses[:, 0, 3] = np.arange(n) * 1.25
    a = Route(None, [], K, poses, np.ones(n, bool), np.ones(n, bool))
    change = Similarity(1.5, np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]), np.array([3.0, 2.0, -4.0]))
    b = replace(a, poses=change.cameras(poses), K=K.copy())
    b.K[:, 0, 0] *= 0.8
    rng = np.random.default_rng(9)
    rows = []
    for i in range(n):
        for k in range(20):
            u, v, z = rng.uniform([60, 50, 2], [425, 237, 7])
            x = (u - 255) * 0.8 + 255 if k >= 4 else 0
            rows.append([i % 3 == 1, i, i, u, v, z, x, v, z * 1.5, 0.92])
    return a, b, np.array(rows)


def test_register_separate_intrinsics_outliers_and_guards():
    a, b, matches = _correspondences()
    t, report = register(a, b, matches)
    assert report['accepted'] and report['check']['inliers'] == 64
    np.testing.assert_allclose(t.cameras(b.poses), a.poses, atol=1.0e-9)
    assert t.scale == pytest.approx(2 / 3)
    b.poses[1::3, 1, 3] += 10
    rejected, bad = register(a, b, matches)
    assert rejected is None and not bad['accepted'] and bad['check']['inliers'] == 0
    assert bad['fit'] == report['fit'] and 'source_to_reference' not in bad


def test_no_overlap_leakage_or_single_site():
    a, b, matches = _correspondences()
    assert register(a, b, matches[:0])[0] is None
    assert register(a, b, matches[matches[:, 0] == 0])[0] is None
    leak = matches.copy()
    leak[0, 0] = 1
    with pytest.raises(ValueError, match='disjoint'):
        register(a, b, leak)
    for r in (a, b):
        r.poses[:, :3, 3] = r.poses[0, :3, 3]
    t, report = register(a, b, matches)
    assert t is None and report['fit']['places'] == 1


def test_one_convincing_shared_lobby_is_not_a_route():
    a, b, matches = _correspondences()
    # Even a perfectly matching held-out camera pair does not verify the route.
    subset = matches[(matches[:, 0] == 0) | ((matches[:, 1] == 1) & (matches[:, 6] > 0))]
    t, report = register(a, b, subset)
    assert report['fit']['passed']
    assert report['check']['inliers'] == report['check']['matches'] == 16
    assert report['check']['places'] == 1 and not report['accepted'] and t is None


def test_multiple_checks_in_one_room_cannot_certify_a_long_route():
    a, b, matches = _correspondences()
    # Extend only one route, leaving all matched pairs intact and still passing locally.
    tail = a.poses.copy()
    tail[:, 0, 3] += 150
    extended = replace(a, poses=np.concatenate((a.poses, tail)), K=np.tile(a.K, (2, 1, 1)),
                       train=np.ones(24, bool), usable=np.ones(24, bool))
    t, report = register(extended, b, matches)
    assert t is None and not report['accepted'] and 'source_to_reference' not in report
    assert report['check']['passed'] and report['check']['places'] >= 3
    assert report['check_extent']['ref'] < 0.25 < report['check_extent']['src']


def test_repeated_camera_cannot_count_as_several_pairs():
    a, b, matches = _correspondences()
    matches[matches[:, 0] == 0, 1] = 0
    t, report = register(a, b, matches)
    assert t is None and report['fit_pairs'] == 1
    assert report['fit_candidates'] == [dict(ref=0, src=0, matches=20)]
    assert len(report['check_candidates']) == 4


def _package(root):
    import cv2

    root.mkdir()
    n = 16
    K = np.tile([[200.0, 0.0, 5.0], [0.0, 200.0, 5.0], [0.0, 0.0, 1.0]], (n, 1, 1))
    poses = np.tile(np.eye(4), (n, 1, 1))
    poses[:, 0, 3] = np.arange(n)
    ids = np.arange(n)
    np.savez(root / 'cameras.npz', K_depth=K, c2w=poses, train=ids < 14, weak=ids == 2, jump=ids == 3, frame_id=ids)
    np.save(root / 'z.npy', np.ones((12, 12), np.float32))
    assert cv2.imwrite(str(root / 'img.png'), np.full((12, 12), 255, np.uint8))
    with (root / 'frames.csv').open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow('index frame_id split weak jump rgb mask depth'.split())
        for i in ids:
            w.writerow([i, i, 'train' if i < 14 else 'test', int(i == 2), int(i == 3), 'img.png', 'img.png', 'z.npy'])
    return load_route(root)


def test_local_segments_exclude_other_locations_from_fusion_and_checks(tmp_path):
    route = _package(tmp_path / 'a')
    with pytest.raises(ValueError, match='pts_s'):
        route.segment(1, 2)
    for i, row in enumerate(route.rows):
        row['pts_s'] = str(i * .5)
    part = route.segment(.5, 7)
    assert route.segment(0, 7).sample(20).tolist() == [0, 1] + list(range(4, 14))
    assert np.flatnonzero(part.usable).tolist() == [1] + list(range(4, 15))
    assert route.usable[0] and not part.usable[0]
    with pytest.raises(ValueError, match='12 usable'):
        part.sample(20)
    with pytest.raises(ValueError, match='finite time'):
        route.segment(1, float('inf'))
    route.rows[-1]['pts_s'] = '1'
    with pytest.raises(ValueError, match='increasing'):
        route.segment(.5, 3)


def test_joint_camera_ids_z_and_masks(tmp_path):
    a, b = _package(tmp_path / 'a'), _package(tmp_path / 'b')
    assert a.sample(20).tolist() == [0, 1] + list(range(4, 14))
    root = tmp_path / 'joint'
    identity = Similarity(1.0, np.eye(3), np.zeros(3))
    with pytest.raises(ValueError, match='passed registration'):
        prepare(root, [a, b], [identity, None])
    assert not root.exists()
    ids, poses, K, depth, good, frames = prepare(root, [a, b], [identity, Similarity(2.0, np.eye(3), np.ones(3))])
    assert ids.tolist() == list(range(24)) and len({x['frame_id'] for x in frames}) == 24
    np.testing.assert_allclose(poses[13, :3, 3], [3, 1, 1])
    np.testing.assert_allclose(poses[13, :3, :3], np.eye(3))
    assert good.all() and (depth[:12] == 1).all() and (depth[12:] == 2).all()
    assert not np.load(root / 'fuse/cache/good.npy')[24:].any()


def test_one_missing_link_refuses_the_whole_set(tmp_path, monkeypatch):
    from recon.multiview import __main__ as cli

    a, b, matches = _correspondences()
    sources = iter([a, b, b])
    evidence = iter([matches, matches[:0]])
    monkeypatch.setattr(cli, 'load_route', lambda _: next(sources))
    monkeypatch.setattr(cli, 'extractor', lambda _: None)
    monkeypatch.setattr(cli, 'features', lambda *args: None)
    monkeypatch.setattr(cli, 'match', lambda *args: next(evidence))
    out = tmp_path / 'out'
    assert cli.main(['a', 'b', 'c', '--weights', 'unused', '--out', str(out), '--fuse']) == 2
    report = json.loads((out / 'registration.json').read_text())
    assert not report['accepted'] and [r['accepted'] for r in report['pairs']] == [True, False]
    assert not (out / 'pose').exists() and not (out / 'fuse').exists()
