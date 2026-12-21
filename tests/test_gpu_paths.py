"""The GPU paths of the offline pipeline (sfm.gpu, on by default): SIFT and matching, undistortion and BA on the GPU,
and the phone pipeline through fusion with all of them.

Marked `gpu`: skipped without a CUDA device for torch or a CUDA build of pycolmap, and the BA test also without Ceres
built with CUDA inside pycolmap. The gate runs this marker on its own line and fails when anything here is skipped.
"""
import json

import numpy as np
import pytest

torch = pytest.importorskip('torch')
pc = pytest.importorskip('pycolmap')
pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not (torch.cuda.is_available() and pc.has_cuda), reason='needs a CUDA device and pycolmap built with CUDA'),
]


@pytest.fixture(scope='module')
def ceres_cuda(tmp_path_factory):
    """Whether this pycolmap's Ceres solves on the GPU: the device of a small BA asked to."""
    from test_vggt_poses import translating_cameras
    from recon.poses import vggt

    tmp = tmp_path_factory.mktemp('probe')
    start, names, _ = translating_cameras(tmp, turn_deg=30)
    rounds = vggt.refine(start, names, tmp / 'db', tmp / 'images', tmp / 'work', 0.02, 105.0, threads=1, gpu=True)[3]
    return rounds


def frames(tmp_path, n=6):
    import cv2
    import phone_scene

    truth, K = phone_scene.cameras()
    paths = []
    for i in range(n):
        path = tmp_path / f'{i:03d}.jpg'
        grey, _ = phone_scene.render(truth[i * 4], K, phone_scene.WIDTH, phone_scene.HEIGHT)
        rgb = np.stack([grey, 0.8 * grey + 0.2, 1 - 0.6 * grey], -1)  # as phone_scene.write_video
        cv2.imwrite(str(path), np.rint(rgb[..., ::-1] * 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 95])
        paths.append(path)
    return paths, K


def test_sift_and_matching_run_on_the_gpu(tmp_path):
    from recon.sfm import DEFAULTS, SETTINGS, match_features

    paths, _ = frames(tmp_path)
    options = {**SETTINGS, **DEFAULTS['colmap'], 'gpu': True, 'threads': 2, 'overlap': 3, 'max_features': 4096}
    database, _, names, loops = match_features(dict(frames=[dict(path=str(p)) for p in paths]), tmp_path, options)
    with pc.Database.open(database) as db:
        keypoints = [db.read_keypoints(i.image_id).shape[0] for i in db.read_all_images()]
        inliers = db.read_two_view_geometry_num_inliers()[1]
    assert min(keypoints) > 200 and len(inliers) >= len(names) - 1 and np.median(inliers) > 50


def test_undistortion_on_the_gpu_matches_opencv(tmp_path):
    import cv2
    import phone_scene
    from recon.sfm import undistort

    paths, K = frames(tmp_path, n=2)
    distortion = np.array([0.06, -0.02, 0.0, 0.0, 0.0])
    size = (phone_scene.WIDTH, phone_scene.HEIGHT)
    results = []
    for gpu in (False, True):
        out = tmp_path / f'gpu{gpu}'
        out.mkdir()
        manifest = dict(frames=[dict(path=str(p)) for p in paths])
        new_K = undistort(manifest, [p.name for p in paths], tmp_path, K, distortion, size, out, gpu=gpu)
        results.append((new_K, [cv2.imread(r['path']).astype(float) for r in manifest['frames']]))
    np.testing.assert_array_equal(results[0][0], results[1][0])
    for cpu, gpu in zip(results[0][1], results[1][1]):
        error = np.abs(cpu - gpu)
        # Same decoder (libjpeg); OpenCV interpolates in 1/32-pixel steps: measured 0.08 levels on average, at most 2
        assert error.mean() < 0.2 and error.max() <= 3


def test_bundle_adjustment_runs_on_the_gpu(ceres_cuda):
    devices = [r['device'] for r in ceres_cuda]
    if any(d['device'] != 'cuda' for d in devices):
        pytest.skip(f"pycolmap's Ceres was built without CUDA, the BA ran on the CPU ({devices[0]}): recon/docs/INSTALL.md")
    assert all(d['library'] in ('CUDA', 'CUDA_SPARSE') for d in devices)


def test_phone_video_through_fusion_on_the_gpu(tmp_path, monkeypatch, ceres_cuda):
    import phone_scene
    import recon.depth.backends as backends
    from recon.pipeline import run
    from recon.poses.vggt import mean_rotation, similarity

    video = phone_scene.write_video(tmp_path)
    cache = phone_scene.write_depth_cache(tmp_path / 'depth')
    monkeypatch.setattr(backends, 'infer_windows', lambda manifest, settings, folder, *, require_overlap: phone_scene.write_depth_cache(folder))
    config = phone_scene.config(tmp_path, video, cache)
    config['sfm']['gpu'] = True
    root = run(config, through='fuse')
    report = json.loads((root / 'pose/report.json').read_text())
    assert report['devices']['sift'] == 'cuda' and report['devices']['undistort'] == 'cuda'
    if all(r['device']['device'] == 'cuda' for r in ceres_cuda):
        assert report['devices']['ba'] == ['cuda']
    assert report['registered'] == phone_scene.FRAMES and report['frames_without_observations'] == []
    truth, K = phone_scene.cameras()
    with np.load(root / 'pose/cameras.npz') as z:
        found, found_K = z['c2w'], z['K'][0]
    scale, R, t = similarity(found[:, :3, 3], truth[:, :3, 3])
    error = np.linalg.norm(scale * found[:, :3, 3] @ R.T + t - truth[:, :3, 3], axis=1)
    offset = mean_rotation(np.einsum('nij,nkj->nik', truth[:, :3, :3], found[:, :3, :3]))
    turn = np.degrees(np.arccos(np.clip((np.einsum('ij,njk,nik->n', offset, found[:, :3, :3], truth[:, :3, :3]) - 1) / 2, -1, 1)))
    # The CPU path's limits (tests/test_phone_reference.py) except the rotation: GPU SIFT (SiftGPU) localises keypoints
    # less precisely on these small 320x180 frames, and differently from run to run. Measured 2026-12-03 on this scene,
    # two runs each: largest rotation error 0.248 / 0.248 deg with CPU SIFT, 0.552 / 0.525 deg with GPU SIFT (median
    # 0.12 against 0.29 deg). On the 4K lounge video GPU features gave 33.98 dB against 33.92 dB held-out PSNR.
    assert error.max() < 0.02 and turn.max() < 0.8 and abs(scale - 1) < 0.1
    assert abs(found_K[0, 0] / K[0, 0] - 1) < 0.02
    assert (root / 'fuse/initial.npz').is_file()


def test_fusion_on_the_gpu_gives_the_numpy_clouds(tmp_path, monkeypatch):
    """fusion.gpu: the same delivered and start clouds as the NumPy multiview check, bit for bit."""
    import phone_scene
    import recon.depth.backends as backends
    from recon.pipeline import run

    video = phone_scene.write_video(tmp_path)
    cache = phone_scene.write_depth_cache(tmp_path / 'depth')
    monkeypatch.setattr(backends, 'infer_windows', lambda manifest, settings, folder, *, require_overlap: phone_scene.write_depth_cache(folder))
    clouds = {}
    for gpu in (False, True):
        config = phone_scene.config(tmp_path, video, cache)
        config['output'] = str(tmp_path / f'fusion_gpu_{gpu}')
        config['fusion']['gpu'] = gpu
        root = run(config, through='fuse')
        clouds[gpu] = {name: dict(np.load(root / f'fuse/{name}.npz')) for name in ('initial', 'gaussian_init')}
    for name in ('initial', 'gaussian_init'):
        for key in ('points', 'colors'):
            assert len(clouds[True][name][key]) > 100
            np.testing.assert_array_equal(clouds[True][name][key], clouds[False][name][key])


def test_rotation_vector_matches_scipy_from_zero_to_a_half_turn():
    from scipy.spatial.transform import Rotation
    from recon.poses.graph_gpu import rotation, rotation_vector

    axis = np.array([0.36, -0.48, 0.8])
    angles = [0.0, 1e-9, 1e-3, 0.5, 2.0, np.pi - 1e-3, np.pi - 1e-7]
    vectors = np.array([a * axis for a in angles] + [[np.pi, 0, 0], [0, 0, np.pi]])
    R = Rotation.from_rotvec(vectors).as_matrix()
    found = rotation_vector(torch.as_tensor(R, dtype=torch.float64, device='cuda'), torch).cpu().numpy()
    expected = Rotation.from_matrix(R).as_rotvec()
    # A half-turn has two equal answers (axis or its negative); its length is what the residual needs.
    np.testing.assert_allclose(np.linalg.norm(found, axis=1), np.linalg.norm(expected, axis=1), atol=1e-6)
    np.testing.assert_allclose(found[:-3], expected[:-3], atol=1e-6)
    back = rotation(torch.as_tensor(vectors, dtype=torch.float64, device='cuda'), torch).cpu().numpy()
    np.testing.assert_allclose(back, R, atol=1e-12)


def test_pair_medians_follow_the_requested_order(monkeypatch):
    """Two pairs of different sizes asked for in reverse order: each median is its own pair's (numpy semantics)."""
    from recon.poses.graph_gpu import Problem

    rng = np.random.default_rng(0)
    links = [(0, 1, rng.normal(size=(n, 3)) + [0, 0, 5], rng.normal(size=(n, 3)) + [0, 0, 5], np.zeros(3), np.array([0.1, 0, 0]))
             for n in (3, 8)]
    windows = [dict(idx=[0]), dict(idx=[1])]
    problem = Problem(windows, None, links, [], [np.zeros(3), np.zeros(3)], 3.0, (0.02, 0.5, 0.02))
    x = np.zeros(7)
    both = problem.medians(x, [1, 0])
    from recon.poses import vggt

    for found, link in zip(both, (links[1], links[0])):
        expected = np.median(np.abs(vggt.link_residuals(link[2], link[3], np.repeat(link[4][None], len(link[2]), 0), np.repeat(link[5][None], len(link[2]), 0))))
        assert abs(found - expected) < 1e-9


@pytest.mark.parametrize('depth_range', [None, (0.3, 4.)])
def test_strided_projection_checks_full_neighbour_grid_without_edge_aliasing(depth_range):
    from recon_core.fusion import frame_points
    from recon.fusion.gpu import FramePoints

    # A one-pixel shift maps source even columns onto target odd columns. The first
    # column falls off the left edge; clamped edge pixels must not count as matches.
    height, width = 7, 9
    K = np.tile([[8., 0., 4.], [0., 8., 3.], [0., 0., 1.]], (3, 1, 1))
    poses = np.tile(np.eye(4), (3, 1, 1))
    poses[1, 0, 3] = .25
    poses[2, 2, 3] = 2.  # projection depth zero: never counts as a visible neighbour
    d = np.full((3, height, width), 2., np.float32)
    d[1, :, 2::2] = 3.
    good = np.ones_like(d, bool)
    good[0, 2, 2] = False
    adj = [[1, 2], [0], [0]]
    keep = np.ones((4, 5), bool)
    keep[:, 0] = False
    keep[1, 1] = False
    for project in (FramePoints(), frame_points):
        xyz, mask = project(0, poses, K, d, good, adj, depth_range)
        np.testing.assert_array_equal(mask, keep)
        np.testing.assert_array_equal(xyz[-1], [1., .75, 2.])


def test_fusion_on_the_gpu_rejects_the_depth_range_boundary_as_numpy_does():
    from recon_core.fusion import frame_points
    from recon.fusion.gpu import FramePoints

    H, W = 8, 10
    depth = np.full((2, H, W), 2.0, np.float32)
    depth[:, :, :3] = np.float32(0.3)  # exactly the bound: NumPy rejects it in float32
    depth[:, :, -2:] = np.float32(4.0)
    good = np.ones((2, H, W), bool)
    poses = np.tile(np.eye(4), (2, 1, 1))
    K = np.tile(np.array([[10.0, 0, 5], [0, 10.0, 4], [0, 0, 1]]), (2, 1, 1))
    neighbors = [[1], [0]]
    expected = frame_points(0, poses, K, depth, good, neighbors)
    found = FramePoints()(0, poses, K, depth, good, neighbors)
    np.testing.assert_array_equal(found[1], expected[1])
    np.testing.assert_array_equal(found[0], expected[0])
    assert expected[1].any() and not expected[1][:, :2].any()


def test_sparse_bundle_adjustment_runs_on_cudss(tmp_path, monkeypatch):
    """The six-camera probe is small enough for COLMAP's dense solver; with the dense limit at one camera the same
    problem goes to sparse Schur, which must run on cuDSS."""
    import recon.poses.options as O
    from test_vggt_poses import translating_cameras
    from recon.poses import vggt

    base = O.ba_options

    def sparse(gpu=True):
        options = base(gpu)
        options.ceres.max_num_images_direct_dense_gpu_solver = 1
        options.ceres.max_num_images_direct_dense_cpu_solver = 1
        return options

    monkeypatch.setattr(O, 'ba_options', sparse)
    start, names, _ = translating_cameras(tmp_path, turn_deg=30)
    rounds = vggt.refine(start, names, tmp_path / 'db', tmp_path / 'images', tmp_path / 'work', 0.02, 105.0, threads=1, gpu=True)[3]
    devices = [r['device'] for r in rounds]
    # Whether this Ceres can use cuDSS at all is asked separately (its option check); a build that can must run there.
    ceres = __import__('sys').modules[type(pc.CeresBundleAdjustmentOptions().solver_options).__module__]
    probe = pc.CeresBundleAdjustmentOptions().solver_options
    probe.num_threads, probe.linear_solver_type = 1, ceres.LinearSolverType.SPARSE_SCHUR
    probe.sparse_linear_algebra_library_type = ceres.SparseLinearAlgebraLibraryType.CUDA_SPARSE
    if not probe.IsValid()[0]:
        pytest.skip("pycolmap's Ceres was built without cuDSS: recon/docs/INSTALL.md")
    assert all(d['linear_solver'] == 'SPARSE_SCHUR' and d['library'] == 'CUDA_SPARSE' and d['device'] == 'cuda' for d in devices), devices


def test_the_chain_term_has_a_finite_jacobian_at_a_half_turn():
    """Consecutive corrections of -151 and +29 degrees about x: the rotation term must be large (as on the CPU) and its
    Jacobian finite (the small-angle series of the unused branch must not divide by w = 0)."""
    from torch.func import jacrev
    from recon.poses.graph_gpu import Problem

    problem = Problem([dict(idx=[0]), dict(idx=[1])], None, [], [(0, 1, np.zeros(3), 1.0)], [np.zeros(3), np.zeros(3)], 3.0,
                      (0.02, 0.5, 0.02))
    f64 = dict(dtype=torch.float64, device='cuda')
    va = torch.tensor([0, np.radians(-151), 0, 0, 0, 0, 0], **f64)
    vb = torch.tensor([0, np.radians(29), 0, 0, 0, 0, 0], **f64)
    args = (torch.zeros(3, **f64), torch.tensor(1.0, **f64), torch.zeros(3, **f64), torch.zeros(3, **f64))
    residual = problem.edge_residual(va, vb, *args)
    assert abs(float(residual[1])) > 300  # 180 degrees over a 0.5 degree sigma
    ja, jb = jacrev(problem.edge_residual, argnums=(0, 1))(va, vb, *args)
    assert torch.isfinite(ja).all() and torch.isfinite(jb).all()
