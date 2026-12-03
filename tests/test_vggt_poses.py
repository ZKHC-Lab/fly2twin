# SPDX-License-Identifier: Apache-2.0
"""VGGT pose provider on a synthetic room: windows with their own frame and scale, exact depth."""

import json
import sqlite3

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from recon.poses import vggt

def _cuda():
    try:
        import torch

        return torch.cuda.is_available()
    except ImportError:
        return False


# Every pose-graph test runs for the CPU solver and the GPU one (recon/poses/graph_gpu.py, sfm.gpu).
SOLVERS = [False, pytest.param(True, marks=[pytest.mark.gpu, pytest.mark.skipif(not _cuda(), reason='needs a CUDA device')])]

H, W, FOCAL = 36, 64, 40.0
K = np.array([[FOCAL, 0, W / 2], [0, FOCAL, H / 2], [0, 0, 1.0]])
ROOM = np.array([[-5.0, 5.0], [-2.0, 2.0], [-4.0, 4.0]])  # x, y, z walls
SCALES = (1.0, 1.7, 0.6, 2.2, 0.9)


def trajectory(n=160):
    """Cameras walking 1.3 turns of a circle of radius 2 m, looking along the direction of travel, 5 cm bob.

    Frame i + 123 stands where frame i stood, so the last window sees what the first one saw.
    """
    poses = np.tile(np.eye(4), (n, 1, 1))
    for i, a in enumerate(np.linspace(0, 2.6 * np.pi, n)):
        poses[i, :3, :3] = Rotation.from_euler('y', -a).as_matrix() @ Rotation.from_euler('x', 0.05 * np.sin(5 * a)).as_matrix()
        poses[i, :3, 3] = [2 * np.cos(a), 0.05 * np.sin(7 * a), 2 * np.sin(a)]
    return poses


FRAMES = [5, 20, 30, 50, 70, 100, 128, 143, 153]  # windows 0 0 0 1 2 3 4 4 4; 128 revisits 5


def depth_map(pose):
    """Optical depth of the room walls seen from `pose`, pixel centres at +0.5."""
    v, u = np.mgrid[0:H, 0:W] + 0.5
    rays = np.stack([(u - K[0, 2]) / FOCAL, (v - K[1, 2]) / FOCAL, np.ones_like(u)], -1) @ pose[:3, :3].T
    with np.errstate(divide='ignore', invalid='ignore'):
        hits = np.stack([(ROOM[axis, side] - pose[axis, 3]) / rays[..., axis] for axis in range(3) for side in range(2)])
    hits[~(hits > 1e-6)] = np.inf
    return hits.min(0).astype(np.float32)


def write_windows(folder, poses, scales=SCALES, first=40, new=30, overlap=10):
    from recon.depth.backends import plan_windows

    rng = np.random.default_rng(0)
    plan = plan_windows(range(len(poses)), first, new, overlap)
    for win, g in zip(plan, scales):
        base = poses[win['idx'][0]]
        E, depth = [], []
        for i in win['idx']:
            R = base[:3, :3].T @ poses[i, :3, :3]
            c = g * base[:3, :3].T @ (poses[i, :3, 3] - base[:3, 3])
            E.append(np.c_[R.T, -R.T @ c])
            depth.append(g * depth_map(poses[i]))
        (folder / win['id']).mkdir(parents=True)
        np.savez(
            folder / win['id'] / 'prediction.npz',
            extrinsic=np.array(E),
            intrinsic=np.tile(K, (len(E), 1, 1)),
            depth=np.array(depth)[..., None],
            depth_conf=rng.random((len(E), H, W)).astype(np.float32),
        )
    (folder / 'windows.json').write_text(json.dumps(dict(windows=plan)))
    return plan


def to_chain(points, poses, g=SCALES[0]):
    """World points in the chain frame (the frame and unit of window 0)."""
    return g * (points - poses[0, :3, 3]) @ poses[0, :3, :3]


def error(found, truth):
    """Largest camera-centre distance after one similarity fit, relative to the path length."""
    s, R, t = vggt.similarity(found[:, :3, 3], truth[:, :3, 3])
    path = np.linalg.norm(np.diff(truth[:, :3, 3], axis=0), axis=1).sum()
    return float(np.linalg.norm(s * found[:, :3, 3] @ R.T + t - truth[:, :3, 3], axis=1).max() / path)


@pytest.fixture
def scene(tmp_path):
    poses = trajectory()
    write_windows(tmp_path, poses)
    windows = vggt.load_windows(tmp_path)
    placed, spread = vggt.chain(windows)
    assert max(spread) < 1e-4  # exact depth: the shared frames agree about the scale
    return poses, windows, placed


def test_chain_recovers_trajectory_and_scale_from_windows_in_their_own_units(scene):
    poses, windows, placed = scene
    np.testing.assert_allclose([s for s, _, _ in placed], [SCALES[0] / g for g in SCALES], rtol=1e-4)
    ids, found = vggt.frame_poses(windows, placed)
    assert ids.tolist() == list(range(len(poses)))
    assert error(found, poses) < 1e-4
    turn = np.einsum('nji,njk->nik', found[:, :3, :3], poses[:, :3, :3])
    assert np.allclose(turn, turn[0], atol=1e-5)  # one fixed rotation between the chain frame and the world


def room_links(poses, rng, a, b, drift=None, noise=0.0, n=40, pairs=6, shift=None):
    """Links between windows a and b: room points seen from a camera of each window.

    `drift[k]` maps chain coordinates to where window k has drifted; `noise` is relative depth noise along each
    camera's own viewing ray; `shift` moves window b's points (a match between two look-alike places).
    """
    first = {0: 0, 1: 40, 2: 70, 3: 100, 4: 130}
    links = []
    for _ in range(pairs):
        world = rng.uniform(ROOM[:, 0], ROOM[:, 1], (n, 3))
        ca, cb = (poses[first[k] + int(rng.integers(0, 25)), :3, 3] for k in (a, b))
        Pa, Pb = (c + (world - c) * np.exp(noise * rng.standard_normal((n, 1))) for c in (ca, cb))
        if shift is not None:
            Pb = Pb + shift
        Pa, Pb, ca, cb = (to_chain(x, poses) for x in (Pa, Pb, ca, cb))
        if drift is not None:
            Pa, ca, Pb, cb = drift[a](Pa), drift[a](ca), drift[b](Pb), drift[b](cb)
        links.append((a, b, Pa, Pb, ca, cb))
    return links


@pytest.mark.parametrize('gpu', SOLVERS)
def test_pose_graph_leaves_a_correct_chain_alone(scene, gpu):
    poses, windows, placed = scene
    rng = np.random.default_rng(1)
    corrections, info = vggt.pose_graph(windows, placed, room_links(poses, rng, 0, 2) + room_links(poses, rng, 1, 3) + room_links(poses, rng, 0, 4), gpu=gpu)
    assert info['pair_residual_median_before'] < 1e-9 and info['pairs_dropped'] == 0
    np.testing.assert_allclose([c.scale for c in corrections], 1.0, atol=1e-6)
    _, found = vggt.frame_poses(windows, placed, corrections)
    assert error(found, poses) < 1e-4
    untouched, info = vggt.pose_graph(windows, placed, [], gpu=gpu)
    assert [c.scale for c in untouched] == [1.0] * 5 and info['pairs'] == 0 and info['solves'] == []


@pytest.mark.parametrize('gpu', SOLVERS)
def test_pose_graph_repairs_accumulated_drift(scene, gpu):
    poses, windows, placed = scene

    def drift_of(k):  # 3% scale, 1.2 degrees and a few centimetres more with every window, as a chain drifts
        scale, turn = 1.03**k, Rotation.from_euler('xyz', np.array([0.5, 1.0, -0.4]) * k, degrees=True).as_matrix()
        shift = np.array([0.04, -0.01, 0.03]) * k
        return scale, turn, shift

    drift, drifted = [], []
    for k, (s, A, t) in enumerate(placed):
        scale, turn, shift = drift_of(k)
        drift.append(lambda X, scale=scale, turn=turn, shift=shift: scale * X @ turn.T + shift)
        drifted.append((scale * s, turn @ A, scale * turn @ t + shift))
    _, before = vggt.frame_poses(windows, drifted)
    rng = np.random.default_rng(2)
    links = sum((room_links(poses, rng, a, b, drift, pairs=20) for a, b in ((0, 4), (1, 3), (0, 2))), [])
    corrections, info = vggt.pose_graph(windows, drifted, links, gpu=gpu)
    _, after = vggt.frame_poses(windows, drifted, corrections)
    assert error(before, poses) > 0.01
    assert error(after, poses) < 0.25 * error(before, poses)
    assert info['pair_residual_median_after'] < 0.1 * info['pair_residual_median_before']
    assert all(solve['status'] > 0 for solve in info['solves'])
    assert abs(corrections[4].scale * 1.03**4 - 1) < 0.02


@pytest.mark.parametrize('gpu', SOLVERS)
def test_pose_graph_does_not_shrink_windows_that_are_not_tied_to_the_first(scene, gpu):
    poses, windows, placed = scene
    rng = np.random.default_rng(3)  # noisy depth, no link to window 0
    links = room_links(poses, rng, 1, 3, noise=0.03, pairs=30) + room_links(poses, rng, 2, 4, noise=0.03, pairs=30)
    corrections, _ = vggt.pose_graph(windows, placed, links, gpu=gpu)
    np.testing.assert_allclose([c.scale for c in corrections], 1.0, atol=0.01)


@pytest.mark.parametrize('gpu', SOLVERS)
def test_noisy_depth_on_a_correct_chain_moves_nothing_much(scene, gpu):
    """The input is already right: 3% depth noise along each camera's own ray must not bend or rescale the chain."""
    poses, windows, placed = scene
    for seed in (4, 5):
        rng = np.random.default_rng(seed)
        links = sum((room_links(poses, rng, a, b, noise=0.03, pairs=25) for a, b in ((0, 1), (1, 2), (2, 3), (3, 4), (0, 4), (1, 3))), [])
        corrections, info = vggt.pose_graph(windows, placed, links, gpu=gpu)
        np.testing.assert_allclose([c.scale for c in corrections], 1.0, atol=0.01)
        _, found = vggt.frame_poses(windows, placed, corrections)
        assert error(found, poses) < 0.003 and info['pairs_dropped'] <= 2


@pytest.mark.parametrize('gpu', SOLVERS)
def test_matches_between_look_alike_places_do_not_drag_the_chain(scene, gpu):
    poses, windows, placed = scene
    rng = np.random.default_rng(6)
    true = sum((room_links(poses, rng, a, b, noise=0.02, pairs=12) for a, b in ((0, 1), (1, 2), (2, 3), (3, 4), (0, 4))), [])
    false = room_links(poses, rng, 1, 3, noise=0.02, pairs=6, shift=np.array([1.5, 0.0, 0.8]))
    corrections, info = vggt.pose_graph(windows, placed, true + false, gpu=gpu)
    _, found = vggt.frame_poses(windows, placed, corrections)
    assert info['pairs_dropped'] >= 5
    assert error(found, poses) < 0.005


def test_a_degenerate_pair_is_judged_on_its_own_extent():
    """Where the origin is does not matter: a valid point 1e-4 from a camera stays valid 256 or 1e4 units away from
    the origin (review counterexample, 2026-12-03); a point at the centre and a NaN are degenerate."""
    rng = np.random.default_rng(0)
    Pa = rng.normal(size=(30, 3)) + [0, 0, 3]
    Pb, ca, cb = Pa + 1e-3 * rng.normal(size=(30, 3)), np.zeros(3), np.array([0.2, 0, 0])
    Pa[0] = cb + [1e-4, 0, 0]
    for shift in (0.0, 256.0, 1e4):
        assert not vggt.degenerate_pair((0, 1, Pa + shift, Pb + shift, ca + shift, cb + shift))
    at = Pa.copy()
    at[0] = cb
    assert vggt.degenerate_pair((0, 1, at, Pb, ca, cb))
    bad = Pb.copy()
    bad[3, 1] = np.nan
    assert vggt.degenerate_pair((0, 1, Pa, bad, ca, cb))


@pytest.mark.parametrize('gpu', SOLVERS)
def test_a_pair_with_an_undefined_residual_is_left_out(scene, gpu):
    """A lifted point exactly at the other camera's centre has no viewing direction: the pair is counted and left out,
    the other pairs still repair nothing on a correct chain, and nothing becomes NaN."""
    poses, windows, placed = scene
    rng = np.random.default_rng(1)
    links = room_links(poses, rng, 0, 2) + room_links(poses, rng, 1, 3)
    a, b, Pa, Pb, ca, cb = links[0]
    Pa, Pb = Pa.copy(), Pb.copy()
    Pa[0] = Pb[0] = cb
    links[0] = (a, b, Pa, Pb, ca, cb)
    a, b, Pa, Pb, ca, cb = links[1]
    Pa = Pa.copy()
    Pa[0] = cb  # one end only: the identity correction would move it off the centre by rounding (review, 2026-12-03)
    links[1] = (a, b, Pa, Pb, ca, cb)
    corrections, info = vggt.pose_graph(windows, placed, links, gpu=gpu)
    assert info['pairs_undefined'] == 2 and all(np.isfinite(s['cost']) for s in info['solves'])
    np.testing.assert_allclose([c.scale for c in corrections], 1.0, atol=1e-6)


@pytest.mark.parametrize('gpu', SOLVERS)
def test_loop_closure_made_of_bad_matches_only_leaves_the_chain(scene, gpu):
    """The only pair is a match between two places 3.6 m apart: the chain cannot bend that far, the pair still
    disagrees after the solve, and no camera may move.

    Before 2026-11-28 the pair was reported as dropped while the trajectory kept the correction it had produced
    (found by an independent review). A wrong pair the chain can bend to (1.7 m in this scene) still passes.
    """
    poses, windows, placed = scene
    rng = np.random.default_rng(6)
    false = room_links(poses, rng, 1, 3, pairs=1, shift=np.array([3.0, 0.0, 2.0]))
    corrections, info = vggt.pose_graph(windows, placed, false, gpu=gpu)
    assert info['pairs_dropped'] == len(false) and 'loop_closure_rejected' in info and 'loop_warning' in info
    np.testing.assert_array_equal([c.scale for c in corrections], 1.0)
    _, plain = vggt.frame_poses(windows, placed)
    _, found = vggt.frame_poses(windows, placed, corrections)
    np.testing.assert_allclose(found, plain, atol=1e-12)
    assert info['pair_residual_median_after'] == info['pair_residual_median_before']


def write_matches(path, poses, frames, scale, rng, count=200):
    """A minimal COLMAP database: keypoints of room points in `frames` (image pixels = depth grid * scale) and their matches."""
    world = np.concatenate([rng.uniform(ROOM[:, 0], ROOM[:, 1], (count, 3)) * [1, 1, 0] + [0, 0, ROOM[2, side]] for side in (0, 1)]
                           + [rng.uniform(ROOM[:, 0], ROOM[:, 1], (count, 3)) * [0, 1, 1] + [ROOM[0, side], 0, 0] for side in (0, 1)])
    con = sqlite3.connect(path)
    con.execute('create table images (image_id integer primary key, name text)')
    con.execute('create table keypoints (image_id integer primary key, rows integer, cols integer, data blob)')
    con.execute('create table two_view_geometries (pair_id integer primary key, rows integer, data blob)')
    seen = {}
    for image_id, frame in enumerate(frames, 1):
        cam = (world - poses[frame, :3, 3]) @ poses[frame, :3, :3]
        uv = cam[:, :2] / cam[:, 2:3] * FOCAL + [W / 2, H / 2]
        inside = (cam[:, 2] > 0.2) & (uv[:, 0] > 2) & (uv[:, 0] < W - 2) & (uv[:, 1] > 2) & (uv[:, 1] < H - 2)
        seen[image_id] = np.flatnonzero(inside)
        con.execute('insert into images values (?, ?)', (image_id, f'{frame:08d}.jpg'))
        data = (uv[inside] * scale).astype(np.float32)
        con.execute('insert into keypoints values (?, ?, 2, ?)', (image_id, len(data), data.tobytes()))
    for a in seen:
        for b in seen:
            if a < b:
                common, ia, ib = np.intersect1d(seen[a], seen[b], return_indices=True)
                matches = np.c_[ia, ib].astype(np.uint32)
                con.execute('insert into two_view_geometries values (?, ?, ?)', (a * vggt.PAIR_ID_BASE + b, len(matches), matches.tobytes()))
    con.commit()
    con.close()


def test_match_links_lift_the_same_room_points_from_both_frames(scene, tmp_path):
    poses, windows, placed = scene
    database = tmp_path / 'matches.db'
    write_matches(database, poses, FRAMES, 30.0, np.random.default_rng(4))
    links, counts = vggt.match_links(windows, placed, database, lambda name: int(name[:8]), np.array([1 / 30.0, 1 / 30.0]), min_matches=20)
    assert counts['used'] >= 3 and counts['inconsistent'] == 0 and counts['far'] >= 1
    assert (0, 4) in {(a, b) for a, b, *_ in links}  # the revisit
    ids, chained = vggt.frame_poses(windows, placed)
    centres = {tuple(np.round(c, 9)) for c in chained[:, :3, 3]}
    for a, b, Pa, Pb, ca, cb in links:
        depth = np.linalg.norm(Pa - ca, axis=1)
        assert np.median(np.linalg.norm(Pa - Pb, axis=1) / depth) < 0.03  # nearest-pixel depth, exact geometry
        assert tuple(np.round(ca, 9)) in centres and tuple(np.round(cb, 9)) in centres


def test_match_links_reject_matches_between_different_places(scene, tmp_path):
    poses, windows, placed = scene
    database = tmp_path / 'matches.db'
    write_matches(database, poses, [5, 128], 30.0, np.random.default_rng(5))
    con = sqlite3.connect(database)
    n, blob = con.execute('select rows, data from two_view_geometries').fetchone()
    matches = np.frombuffer(blob, np.uint32).reshape(n, 2).copy()
    matches[:, 1] = np.random.default_rng(6).permutation(matches[:, 1])  # the same keypoints, paired wrongly
    con.execute('update two_view_geometries set data = ?', (matches.tobytes(),))
    con.commit()
    con.close()
    links, counts = vggt.match_links(windows, placed, database, lambda name: int(name[:8]), np.array([1 / 30.0, 1 / 30.0]), min_matches=20)
    assert links == [] and counts['inconsistent'] + counts['few_points'] + counts['displaced'] == counts['candidates'] == 1


def test_track_returns_poses_for_every_frame(scene, tmp_path):
    poses, _, _ = scene
    database = tmp_path / 'matches.db'
    write_matches(database, poses, FRAMES, 30.0, np.random.default_rng(7))
    ids, closed, plain, info, focal = vggt.track(tmp_path, database, lambda name: int(name[:8]), W * 30, H * 30)
    assert ids.tolist() == list(range(len(poses))) and closed.shape == plain.shape == (len(poses), 4, 4)
    assert error(closed, poses) < 2e-3 and info['windows'] == 5 and info['match_pairs']['used'] >= 3
    assert focal == pytest.approx(FOCAL * 30)


def test_a_match_to_a_shifted_copy_of_the_place_is_not_used(scene, tmp_path):
    """Frame 128 revisits frame 5. Its keypoints are taken 1.5 m along the wall: the points still fit each other."""
    poses, windows, placed = scene
    database = tmp_path / 'matches.db'
    moved = poses.copy()
    moved[128, :3, 3] += moved[128, :3, :3] @ [1.5, 0, 0]  # what a camera 1.5 m to the side would see
    write_matches(database, moved, [5, 128], 30.0, np.random.default_rng(8))
    links, counts = vggt.match_links(windows, placed, database, lambda name: int(name[:8]), np.array([1 / 30.0, 1 / 30.0]), min_matches=20)
    assert links == [] and counts['candidates'] == 1 and counts['displaced'] + counts['inconsistent'] == 1


def translating_cameras(tmp_path, turn_deg):
    """Six cameras 0.2 apart along x looking at 50 points 3-5 away, the last one turned by up to `turn_deg`.

    A COLMAP database with exact keypoints (true focal length 100) and all-pairs matches. Adapted from the
    counterexample of the independent review of 2026-11-28.
    """
    import itertools

    import cv2
    import pycolmap as pc

    pc.logging.minloglevel = 2
    rng = np.random.default_rng(24)
    P = np.c_[rng.uniform(-1, 1, (50, 2)), rng.uniform(3, 5, 50)]
    poses = np.tile(np.eye(4), (6, 1, 1))
    poses[:, 0, 3] = np.linspace(-0.5, 0.5, 6)
    poses[:, 1, 3] = [0.1, 0.2, -0.1, 0.0, 0.2, -0.3]
    for n, a in enumerate(np.radians(np.linspace(-turn_deg, turn_deg, 6))):
        poses[n, :3, :3] = Rotation.from_euler('y', a).as_matrix()
    images = tmp_path / 'images'
    images.mkdir()
    (tmp_path / 'work').mkdir()
    names = [f'{n}.png' for n in range(6)]
    rec = pc.Reconstruction()
    camera = pc.Camera.create_from_model_id(1, pc.CameraModelId.SIMPLE_RADIAL, 100, 128, 128)
    rec.add_camera_with_trivial_rig(camera)
    matches = np.repeat(np.arange(50, dtype=np.uint32)[:, None], 2, axis=1)
    with pc.Database.open(tmp_path / 'db') as db:
        db.write_camera(camera, True)
        db.write_rig(rec.rigs[1], True)
        for n, name in enumerate(names):
            cv2.imwrite(str(images / name), np.full((128, 128, 3), 127, np.uint8))
            image = pc.Image(name=name, camera_id=1, image_id=n + 1)
            rec.add_image_with_trivial_frame(image, pc.Rigid3d(np.linalg.inv(poses[n])[:3]))
            db.write_frame(rec.frames[n + 1], True)
            db.write_image(rec.images[n + 1], True)
            cam = (P - poses[n, :3, 3]) @ poses[n, :3, :3]
            db.write_keypoints(n + 1, (100 * cam[:, :2] / cam[:, 2:3] + 64).astype(np.float32))
        for i, j in itertools.combinations(range(1, 7), 2):
            db.write_matches(i, j, matches)
            db.write_two_view_geometry(i, j, pc.TwoViewGeometry(config=pc.TwoViewGeometryConfiguration.CALIBRATED, inlier_matches=matches))
    start = poses.copy()
    start[:, :3, 3] += rng.normal(0, 0.01, (6, 3))
    return start, names, P


def test_a_camera_that_only_translates_does_not_get_a_runaway_focal_length(tmp_path):
    """Without rotation the focal length and the depths can grow together at an unchanged reprojection error.

    Free, the BA of this scene returns several times the true 100 px with under 0.1 px of reprojection error. With
    the focal length fixed the features fit as well, so the data did not determine it and the fixed solution is used.
    """
    start, names, P = translating_cameras(tmp_path, turn_deg=0)
    _, observations, camera, rounds, points, _, guard = vggt.refine(start, names, tmp_path / 'db', tmp_path / 'images', tmp_path / 'work', 0.02, 100.0, threads=1)
    assert guard is not None and guard['focal_fixed'] and guard['self_calibrated_focal_over_vggt'] > 2
    assert guard['self_calibrated_reprojection_mean_px'] < 0.1  # the runaway solution looked perfect
    assert guard['fixed_focal_reprojection_mean_px'] < 1.2 * guard['self_calibrated_reprojection_mean_px'] + 0.02
    assert camera.params[0] == pytest.approx(100.0) and (observations > 0).all()
    assert np.median(points[:, 2]) == pytest.approx(np.median(P[:, 2]), rel=0.2)


@pytest.mark.parametrize('model_focal', [125.0, 80.0])
def test_a_depth_model_that_is_off_does_not_override_a_focal_length_the_features_determine(tmp_path, model_focal):
    """The cameras turn, so the features fix the focal length; the depth model's estimate is 20-25% off. Fixing the
    focal length there fits several times worse, so the self-calibrated 100 px stays (case found by the review of
    the first version of the guard, which replaced it by the depth model's value)."""
    start, names, P = translating_cameras(tmp_path, turn_deg=30)
    _, _, camera, _, points, _, guard = vggt.refine(start, names, tmp_path / 'db', tmp_path / 'images', tmp_path / 'work', 0.02, model_focal, threads=1)
    assert guard is not None and not guard['focal_fixed']
    assert guard['fixed_focal_reprojection_mean_px'] > 3 * guard['self_calibrated_reprojection_mean_px']
    assert camera.params[0] == pytest.approx(100.0, rel=0.02)
    assert np.median(points[:, 2]) == pytest.approx(np.median(P[:, 2]), rel=0.05)


def test_a_camera_that_turns_keeps_its_self_calibrated_focal_length(tmp_path):
    """The opposite case: the same scene with the cameras turning, started 5% off, calibrates itself and is left alone."""
    start, names, P = translating_cameras(tmp_path, turn_deg=30)
    _, _, camera, _, points, _, guard = vggt.refine(start, names, tmp_path / 'db', tmp_path / 'images', tmp_path / 'work', 0.02, 105.0, threads=1)
    assert guard is None
    assert camera.params[0] == pytest.approx(100.0, rel=0.02)
    assert np.median(points[:, 2]) == pytest.approx(np.median(P[:, 2]), rel=0.05)


def test_each_ba_round_stops_at_its_own_iteration_limit(tmp_path):
    """sfm.ba_iterations reaches the solver per round; each round records its time and the solver's one-line report."""
    import re

    start, names, _ = translating_cameras(tmp_path, turn_deg=30)
    start[:, :3, 3] += np.random.default_rng(3).normal(0, 0.05, (6, 3))  # far enough off that one step cannot finish
    _, _, _, rounds, _, _, _ = vggt.refine(
        start, names, tmp_path / 'db', tmp_path / 'images', tmp_path / 'work', 0.02, 105.0, threads=1, iterations=(100, 1, 1)
    )
    used = [int(re.search(r'Iterations: (\d+)', r['solver']).group(1)) for r in rounds]
    assert used[0] > 2 and used[1] <= 2 and used[2] <= 2  # Ceres counts the start as an iteration
    assert all(r['adjustment_seconds'] >= 0 and r['triangulation_seconds'] >= 0 for r in rounds)


def test_a_window_file_of_other_frames_is_refused(tmp_path):
    (tmp_path / 'K000').mkdir()
    (tmp_path / 'windows.json').write_text(json.dumps(dict(windows=[dict(id='K000', idx=[10, 20], new=[10, 20])])))
    arrays = dict(depth=np.ones((2, 4, 4, 1)), depth_conf=np.ones((2, 4, 4)), extrinsic=np.tile(np.eye(4)[:3], (2, 1, 1)), intrinsic=np.tile(np.eye(3), (2, 1, 1)))
    np.savez(tmp_path / 'K000/prediction.npz', frame_ids=[20, 10], **arrays)
    with pytest.raises(ValueError, match='stores other frames'):
        vggt.load_windows(tmp_path)
    from recon.depth.cache import load_windows

    with pytest.raises(ValueError, match='Invalid prediction/window'):
        load_windows(tmp_path, np.array([10, 20]), 4, 4)
    np.savez(tmp_path / 'K000/prediction.npz', frame_ids=[10, 20], **arrays)
    assert len(vggt.load_windows(tmp_path)) == 1 and len(load_windows(tmp_path, np.array([10, 20]), 4, 4)) == 1


def test_start_camera_sets_every_focal_length_and_clears_distortion():
    pc = pytest.importorskip('pycolmap')
    radial = pc.Camera(model='SIMPLE_RADIAL', width=1920, height=1080, params=[2304.0, 960.0, 540.0, 0.3])
    np.testing.assert_allclose(vggt.start_camera(radial, 1500.0), [1500, 960, 540, 0])
    opencv = pc.Camera(model='OPENCV', width=1920, height=1080, params=[2304.0, 2304.0, 960.0, 540.0, 0.1, 0.2, 0.3, 0.4])
    np.testing.assert_allclose(vggt.start_camera(opencv, 1500.0), [1500, 1500, 960, 540, 0, 0, 0, 0])


def test_calibrated_input_is_refused(tmp_path):
    with pytest.raises(ValueError, match='calibrated input'):
        vggt.reconstruct(dict(frame_ids=np.arange(3)), dict(resolution=[64, 36], K=np.eye(3).tolist(), frames=[]), tmp_path, {}, {})


def test_speed_scale():
    from recon.poses.metric import speed_scale

    n = 200
    c2w = np.tile(np.eye(4), (n, 1, 1))
    c2w[:, 0, 3] = np.arange(n) * 0.02  # 0.02 units per frame
    stamps = (np.arange(n) * 0.1e9).astype(np.int64)  # 10 frames per second: 0.2 units per second
    scale, report = speed_scale(c2w, stamps, 1.0)
    assert scale == pytest.approx(5.0) and report['measured'] is False
    assert report['path_length_assumed_m'] == pytest.approx(5.0 * 0.02 * (n - 1))
    with pytest.raises(ValueError, match='moving camera'):
        speed_scale(np.tile(np.eye(4), (n, 1, 1)), stamps, 1.0)


def test_speed_scale_ignores_standing_still_and_jitter():
    from recon.poses.metric import speed_scale

    rng = np.random.default_rng(9)
    n = 600
    step = np.where((np.arange(n) > 150) & (np.arange(n) < 510), 0.0, 0.02)  # stands still for 60% of the time
    c2w = np.tile(np.eye(4), (n, 1, 1))
    c2w[:, 0, 3] = np.cumsum(step)
    c2w[:, :3, 3] += 0.003 * rng.standard_normal((n, 3))  # hand jitter
    stamps = (np.arange(n) * 0.1e9).astype(np.int64)
    scale, report = speed_scale(c2w, stamps, 1.0)
    assert scale == pytest.approx(5.0, rel=0.03) and report['moving_stretches'] < report['stretches']


def test_up_direction_survives_a_pitched_camera():
    from recon.poses.metric import speed_scale

    n = 240
    c2w = np.tile(np.eye(4), (n, 1, 1))
    for i, a in enumerate(np.linspace(0, 1.5 * np.pi, n)):  # walking a curve, camera pitched 30 degrees down
        c2w[i, :3, :3] = Rotation.from_euler('y', a).as_matrix() @ Rotation.from_euler('x', -np.radians(30)).as_matrix()
        c2w[i, :3, 3] = [3 * np.sin(a), 0, 3 * np.cos(a)]
    _, report = speed_scale(c2w, (np.arange(n) * 0.1e9).astype(np.int64), 1.0)
    np.testing.assert_allclose(report['up_direction'], [0, -1, 0], atol=1e-6)  # world up is -y here (image y points down)


def straight_walk(heading_deg, turn_deg=0.0, n=240, pitch_deg=-28.0, roll_deg=0.0, seed=0):
    """A walk along +x with the camera at `heading_deg` about the vertical (swinging by up to `turn_deg`), pitched
    down, the hand rolling it with a standard deviation of `roll_deg`. World up is -y."""
    rng = np.random.default_rng(seed)
    c2w = np.tile(np.eye(4), (n, 1, 1))
    for i in range(n):
        heading = np.radians(heading_deg + turn_deg * np.sin(2 * np.pi * i / n))
        turn, pitch = Rotation.from_euler('y', heading), Rotation.from_euler('x', np.radians(pitch_deg))
        c2w[i, :3, :3] = (turn * pitch * Rotation.from_euler('z', np.radians(roll_deg * rng.standard_normal()))).as_matrix()
        c2w[i, :3, 3] = [0.02 * i, 0, 0]
    return c2w, (np.arange(n) * 0.1e9).astype(np.int64)


def up_error(report):
    return float(np.degrees(np.arccos(np.clip(np.array(report['up_direction']) @ [0, -1, 0], -1, 1))))


@pytest.mark.parametrize('heading', [30, 45, 60, 90, 135])
def test_up_direction_of_a_walk_that_never_turns_comes_from_the_walking_direction(heading):
    """All image x axes agree, so they define no up; before 2026-11-28 the answer was whatever the SVD returned
    (90 degrees off at a heading of 30 degrees, found by an independent review). The walking direction settles it."""
    from recon.poses.metric import speed_scale

    _, report = speed_scale(*straight_walk(heading), 1.0)
    np.testing.assert_allclose(report['up_direction'], [0, -1, 0], atol=1e-6)
    assert not report['up_uncertain'] and report['up_from'] == 'image x axes and walking directions'


@pytest.mark.parametrize('roll', [2, 4, 6, 10])
def test_up_direction_of_a_forward_walk_is_not_taken_from_the_roll_of_the_hand(roll):
    """Walking forward without turning, the hand rolling the camera: the x axes spread in a vertical plane, whose
    normal is the walking direction. With 6 degrees of roll the first version of the fallback accepted that as up
    (70 degrees off, found by its review); the walking directions are not perpendicular to it, which gives it away."""
    from recon.poses.metric import speed_scale

    for seed in range(3):
        _, report = speed_scale(*straight_walk(90, pitch_deg=-20, roll_deg=roll, seed=seed), 1.0)
        assert up_error(report) < 2 and report['up_from'] == 'image x axes and walking directions'


def test_up_direction_of_a_sideways_walk_with_a_little_turning_still_comes_from_the_x_axes():
    """The case the x axes alone get right and the fallbacks cannot: little turning, walking along the x axes."""
    from recon.poses.metric import speed_scale

    _, report = speed_scale(*straight_walk(0, turn_deg=5, pitch_deg=-20, roll_deg=1), 1.0)
    assert report['up_from'] == 'image x axes' and not report['up_uncertain'] and up_error(report) < 5  # 3 degrees here


def test_up_direction_of_a_sideways_walk_that_never_turns_is_the_image_up_and_marked_uncertain():
    """Camera x axis along the walking direction: nothing in the trajectory fixes the pitch."""
    from recon.poses.metric import speed_scale

    _, report = speed_scale(*straight_walk(0), 1.0)
    up = np.array(report['up_direction'])
    assert report['up_uncertain'] and report['up_from'] == 'image up, orthogonal to the x axes'
    assert abs(up[0]) < 1e-9 and np.degrees(np.arccos(up @ [0, -1, 0])) == pytest.approx(28.0, abs=1e-6)


def test_up_direction_of_a_walk_that_turns_is_unchanged_by_the_fallback():
    from recon.poses.metric import speed_scale

    c2w, stamps = straight_walk(30, turn_deg=30)
    _, report = speed_scale(c2w, stamps, 1.0)
    _, _, Vt = np.linalg.svd(c2w[:, :3, 0])
    assert not report['up_uncertain'] and report['up_from'] == 'image x axes'
    np.testing.assert_allclose(np.abs(report['up_direction']), np.abs(Vt[-1]), atol=1e-12)
    np.testing.assert_allclose(report['up_direction'], [0, -1, 0], atol=1e-6)


def test_configuration_of_the_provider_and_its_scale():
    from recon.config import validate

    base = dict(video='v.mov', output='out', protocol='phone')
    validate(dict(base, pose=dict(provider='vggt', metric=dict(speed_mps=1.0))))
    validate(dict(base, pose=dict(provider='vggt', metric=dict(camera_height_m=1.4))))
    for metric, message in ((dict(speed_mps=0), 'speed_mps must be positive'), (dict(speed_mps=1.0, camera_height_m=1.4), 'not both')):
        with pytest.raises(ValueError, match=message):
            validate(dict(base, pose=dict(provider='vggt', metric=metric)))
    with pytest.raises(ValueError, match='external, colmap or vggt'):
        validate(dict(base, pose=dict(provider='orb')))


def test_weakly_observed_frames_follow_their_neighbours_not_their_own_ba_pose():
    loops = trajectory(12)
    change = np.eye(4)  # what BA did to every well-observed frame, in the camera frame
    change[:3, :3] = Rotation.from_euler('z', 1.0, degrees=True).as_matrix()
    change[:3, 3] = [0.0, 0.01, 0.0]
    ba = loops @ change
    wrong = np.eye(4)
    wrong[:3, :3] = Rotation.from_euler('x', 30.0, degrees=True).as_matrix()
    ba[5] = loops[5] @ wrong  # 3 points: BA turned it far
    ba[0] = loops[0] @ wrong  # at the start, one neighbour side only
    observations = np.full(12, 200)
    observations[[0, 5]] = [0, 3]
    poses, weak = vggt.keep_weak_frames(ba, loops, observations)
    assert weak.tolist() == [0, 5]
    for i in (0, 5):
        np.testing.assert_allclose(poses[i], loops[i] @ change, atol=1e-9)
    keep = np.setdiff1d(np.arange(12), [0, 5])
    np.testing.assert_array_equal(poses[keep], ba[keep])
    # Different changes on either side: the weak frame halfway between gets half of each.
    other = change.copy()
    other[:3, :3] = Rotation.from_euler('z', 3.0, degrees=True).as_matrix()
    ba[6:] = loops[6:] @ other
    poses, _ = vggt.keep_weak_frames(ba, loops, observations)
    middle = np.linalg.inv(loops[5]) @ poses[5]
    assert Rotation.from_matrix(middle[:3, :3]).magnitude() == pytest.approx(np.radians(2.0), abs=1e-9)
    # Nothing well observed: every frame keeps its loop-closure pose, and all are listed.
    poses, weak = vggt.keep_weak_frames(ba, loops, np.full(12, 5))
    assert weak.tolist() == list(range(12))
    np.testing.assert_array_equal(poses, loops)
