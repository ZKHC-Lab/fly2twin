"""lidar-onboard / lidar-landing on a small synthetic delivery package: the numbers are pinned.

The scene is a 4 x 3 x 2.5 m box seen by two windows of ten frames; the second window's depth is 4 % too deep and its
LIO poses are 3 cm off, so the revisit correction and the landing poses both change the result. Expected values were
recorded from this code; a change of fusion, revisit correction or scoring moves them and fails the test.
Everything runs on the CPU (the NumPy multiview check the onboard computer uses).
"""

import hashlib
import json
import sys

import numpy as np
import pytest

from recon.evaluation.package_eval import evaluate_package, load_package

W, H, F = 64, 48, 50.0
K_GRID = np.array([[F, 0, W / 2], [0, F, H / 2], [0, 0, 1.0]])
ROOM = np.array([4.0, 3.0, 2.5])
FORWARD_X = np.array([[0, 0, 1.0], [-1, 0, 0], [0, -1, 0]])
FAR = [(1.2, 0.9 + 0.12 * k, 0.04 * (k - 4.5)) for k in range(10)]
NEAR = [(2.9, 0.9 + 0.12 * k, 0.04 * (4.5 - k)) for k in range(10)]


def _pose(x, y, yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    T = np.eye(4)
    T[:3, :3] = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]]) @ FORWARD_X
    T[:3, 3] = [x, y, 1.2]
    return T


def _box_depth(T):
    v, u = np.mgrid[0:H, 0:W]
    ray = np.stack([(u - K_GRID[0, 2]) / F, (v - K_GRID[1, 2]) / F, np.ones((H, W))], -1) @ T[:3, :3].T
    c = T[:3, 3]
    with np.errstate(divide='ignore', invalid='ignore'):
        t = np.where(ray > 0, (ROOM - c) / ray, np.where(ray < 0, -c / ray, np.inf))
    return t.min(-1).astype(np.float32)


def _write_package(folder, revisit_in_package=False, shifted_ids=False):
    """Package in the layout of drone3d_onboard.export; returns the true poses (the 'BA' result)."""
    true = np.array([_pose(*p) for p in FAR + NEAR])
    depth = np.stack([_box_depth(T) for T in true])
    depth[10:] *= np.float32(np.exp(0.04))
    lio = true.copy()
    lio[10:, 0, 3] += 0.03
    window = np.r_[np.zeros(10, int), np.ones(10, int)]
    (folder / 'cache').mkdir(parents=True)
    (folder / 'windows').mkdir()
    extra = {}
    if revisit_in_package:
        from recon_core.revisit import frame_log_scale_corrections

        corrections, _ = frame_log_scale_corrections(lio, np.repeat(K_GRID[None], 20, 0), depth, depth > 0, window)
        depth = np.stack([d * np.float32(np.exp(c)) for d, c in zip(depth, corrections)])
        extra = dict(revisit_log_scale=corrections)
    np.save(folder / 'cache/depth_m.npy', depth)
    np.save(folder / 'cache/good.npy', depth > 0)
    np.savez(
        folder / 'poses.npz',
        frame_ids=np.arange(20),
        timestamp_ns=np.arange(20) * 10**9,
        c2w=lio,
        K=np.repeat(K_GRID[None], 20, 0),
        blur=np.zeros(20),
        **extra,
    )
    # Source frame ids: every frame without a pose takes an id and is not in the package, so ids run ahead of rows.
    # shifted_ids: three such frames (ids 4, 9, 14); a window file lists all the ids it owns, posed or not.
    source = (
        np.arange(20) + (np.arange(20) >= 4) + (np.arange(20) >= 8) + (np.arange(20) >= 12)
        if shifted_ids
        else np.arange(20)
    )
    windows = []
    for w, ids in enumerate((np.arange(0, source[9] + 1), np.arange(source[9] + 1, source[19] + 1))):
        name = 'windows/%06d.npz' % w
        np.savez(folder / name, frame_ids=ids, owned_indices=np.arange(len(ids)), K=K_GRID)
        windows.append(dict(window_id=w, path=name, depth_scale=1.0))
    manifest = dict(
        schema_version=1,
        units='meters',
        resolution=[W, H],
        frames=[dict(frame_id=i, source_frame_id=int(source[i]), path='keyframes/%06d.jpg' % i) for i in range(20)],
        windows=windows,
        hashes={},
    )
    (folder / 'manifest.json').write_text(json.dumps(manifest))
    return true


def _reference(path):
    """The box walls on a 5 cm grid, in the package's world frame."""
    points = []
    for axis in range(3):
        a, b = [k for k in range(3) if k != axis]
        u, v = np.meshgrid(np.arange(0.025, ROOM[a], 0.05), np.arange(0.025, ROOM[b], 0.05))
        for wall in (0.0, ROOM[axis]):
            p = np.zeros((u.size, 3))
            p[:, axis], p[:, a], p[:, b] = wall, u.ravel(), v.ravel()
            points.append(p)
    np.savez(path, points=np.concatenate(points).astype(np.float32))
    return path


def _ba_record(folder, cameras):
    """onboard_ba/record.json as drone3d_onboard.ba.publish_record writes it."""
    from recon.io.common import digest

    (folder / 'onboard_ba').mkdir()
    np.savez(folder / 'onboard_ba/cameras.npz', frame_ids=np.arange(20), c2w=cameras)
    record = dict(
        poses='onboard_ba/cameras.npz',
        completed=True,
        quality_checks={},
        manifest_sha256=digest(folder / 'manifest.json'),
        hashes={'onboard_ba/cameras.npz': digest(folder / 'onboard_ba/cameras.npz')},
    )
    (folder / 'onboard_ba/record.json').write_text(json.dumps(record))


@pytest.fixture(scope='module')
def scene(tmp_path_factory):
    root = tmp_path_factory.mktemp('package')
    package = root / 'package'
    true = _write_package(package)
    return dict(package=package, reference=_reference(root / 'reference.npz'), true=true, root=root)


def _run(scene, **kwargs):
    return evaluate_package(scene['package'], scene['reference'], gpu=False, **kwargs)


def _cameras(scene):
    path = scene['root'] / 'cameras.npz'
    np.savez(path, frame_ids=np.arange(20), c2w=scene['true'])
    return path


# Recorded from the code that added this test: the box scene above, CPU, then with a 1 000 000-point cap; the 2 cm cloud
# fits under it, so the uncapped default (since 2026-12-21) gives the same cloud.
ONBOARD = dict(  # LIO poses, revisit correction solved
    n=8487,
    p50=0.06576405465602875,
    p90=0.06971506029367447,
    within={'0.05': 0.22940968540120185, '0.1': 1.0, '0.2': 1.0},
    sha='c91208b7f89bfb6594d6929be89598e38e23bbdef9cc74659e06d6a67d2d69cf',
)
ONBOARD_WITHOUT_REVISIT = dict(
    n=9356,
    p50=0.025136742740869522,
    p90=0.07883194461464882,
    within={'0.05': 0.6349935870029927, '0.1': 1.0, '0.2': 1.0},
    sha='679e289d8537b5a5a6e4546afe9a6bfd82a77a4c5896fa687350559f9252166c',
)
LANDING = dict(  # true poses, revisit correction solved again
    n=8512,
    p50=0.04159434139728546,
    p90=0.0470097728073597,
    within={'0.05': 0.978265977443609, '0.1': 1.0, '0.2': 1.0},
    sha='4c72e3fe1c60ddbb8fb6867d54b7e1a9006ce01842f74a8fc2455b5d9dd65cd0',
)


def _assert_pinned(r, expected):
    assert r['n'] == expected['n'] == r['cloud']['points']
    assert (r['p50'], r['p90']) == (expected['p50'], expected['p90'])
    assert r['within_distance_fraction'] == expected['within']
    assert r['cloud']['xyz_float32_sha256'] == expected['sha']


def test_onboard_numbers_are_pinned(scene):
    r = _run(scene, path='onboard')
    _assert_pinned(r, ONBOARD)
    assert r['fusion']['revisit'] == 'solved here' and r['fusion']['device'] == 'cpu'
    assert r['fusion']['revisit_summary']['matches_per_round'] == [705, 788, 793]
    assert r['p50_cm'] == r['p50'] * 100
    _assert_pinned(_run(scene, path='onboard', revisit=False), ONBOARD_WITHOUT_REVISIT)


def test_landing_numbers_are_pinned_and_better(scene):
    r = _run(scene, path='landing', poses=_cameras(scene))
    _assert_pinned(r, LANDING)
    assert r['p90'] < ONBOARD['p90'] and r['within_distance_fraction']['0.05'] > ONBOARD['within']['0.05']
    assert r['inputs']['poses_file'] == 'cameras.npz'


def test_landing_takes_the_completed_ba_of_the_package(scene, tmp_path):
    import shutil

    package = tmp_path / 'package'
    shutil.copytree(scene['package'], package)
    with pytest.raises(ValueError, match='no completed landing BA'):
        evaluate_package(package, scene['reference'], path='landing', gpu=False)
    _ba_record(package, scene['true'])
    r = evaluate_package(package, scene['reference'], path='landing', gpu=False)
    _assert_pinned(r, LANDING)
    assert r['inputs']['landing_ba_record'] and r['inputs']['poses_file'] == 'cameras.npz'


def test_inputs_are_recorded(scene):
    r = _run(scene, path='onboard')
    manifest = (scene['package'] / 'manifest.json').read_bytes()
    assert r['inputs']['package_manifest_sha256'] == hashlib.sha256(manifest).hexdigest()
    assert r['inputs']['reference_sha256'] == hashlib.sha256(scene['reference'].read_bytes()).hexdigest()
    assert r['inputs']['poses_sha256'] == hashlib.sha256((scene['package'] / 'poses.npz').read_bytes()).hexdigest()
    assert len(r['inputs']['code']['commit'] or 'x' * 40) == 40
    assert [x['world_z_m'] for x in r['height_layers']] == ['<1', '1–2', '2–3', '3–4', '>=4']
    assert 'no registration' in r['scope']


def test_same_input_twice_is_bit_identical(scene):
    a, b = _run(scene, path='onboard'), _run(scene, path='onboard')
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def test_package_exported_with_revisit_is_not_corrected_twice(scene, tmp_path):
    package = tmp_path / 'package'
    _write_package(package, revisit_in_package=True)
    r = evaluate_package(package, scene['reference'], gpu=False)
    assert r['fusion']['revisit'] == 'in package'
    _assert_pinned(r, ONBOARD)  # the stored depth is what the solver gives for the raw package
    # landing poses: the old correction comes off and is solved again for the new poses
    landing = evaluate_package(package, scene['reference'], path='landing', poses=_cameras(scene), gpu=False)
    assert landing['fusion']['revisit'] == 'solved here'
    assert landing['n'] == LANDING['n']
    assert landing['p90'] == pytest.approx(LANDING['p90'], rel=1e-6)


def test_window_of_a_frame_follows_the_source_frame_id_not_the_row(tmp_path):
    package = tmp_path / 'package'
    _write_package(package, shifted_ids=True)
    ids = [r['source_frame_id'] for r in json.loads((package / 'manifest.json').read_text())['frames']]
    assert ids[:6] == [0, 1, 2, 3, 5, 6] and ids != list(range(20))
    data = load_package(package)
    # rows 10 and 11 carry source ids 12 and 13, which belong to window 1; as row numbers they would fall into window 0
    assert data['window'].tolist() == [0] * 10 + [1] * 10
    assert data['info']['frames_without_window'] == 0
    reference = _reference(tmp_path / 'reference.npz')
    r = evaluate_package(package, reference, gpu=False)
    _assert_pinned(r, ONBOARD)  # same frames, depth and poses as the package whose ids equal its rows


def _write_run(folder, true):
    """The inputs the fuse stage of an offline run leaves: BA cameras, depth cache, window lists, frame scales."""
    (folder / 'pose').mkdir(parents=True)
    (folder / 'fuse/cache').mkdir(parents=True)
    (folder / 'depth').mkdir()
    (folder / 'prepare').mkdir()
    depth = np.stack([_box_depth(T) for T in true])
    depth[10:] *= np.float32(np.exp(0.04))
    # camera slot 0 is a frame the run did not fuse: depth slots follow the cameras file, scales.npz lists the frames used
    cameras = np.concatenate([true[:1], true])
    depth = np.concatenate([np.zeros_like(depth[:1]), depth])
    full = np.array([[100.0, 0, 64.5], [0, 100.0, 48.5], [0, 0, 1.0]])  # resized to the 64 x 48 grid with half-pixel centres: K_GRID
    np.savez(folder / 'pose/cameras.npz', frame_ids=np.arange(21), c2w=cameras, K=np.repeat(full[None], 21, 0))
    np.save(folder / 'fuse/cache/depth_m.npy', depth)
    np.save(folder / 'fuse/cache/good.npy', depth > 0)
    np.savez(folder / 'fuse/scales.npz', frame_ids=np.arange(1, 21), scales=np.ones(20))
    windows = [
        dict(id='K000', idx=list(range(1, 11)), new=list(range(1, 11))),
        dict(id='K001', idx=list(range(11, 21)), new=list(range(11, 21))),
    ]
    (folder / 'depth/windows.json').write_text(json.dumps(dict(windows=windows)))
    (folder / 'prepare/manifest.json').write_text(json.dumps(dict(resolution=[128, 96], frames=[])))


def test_landing_from_an_offline_run(scene, tmp_path):
    run = tmp_path / 'run'
    _write_run(run, scene['true'])
    r = evaluate_package(None, scene['reference'], path='landing', run=run, gpu=False)
    _assert_pinned(r, LANDING)  # the same frames, depth, windows and K as the package with true poses
    assert r['fusion']['frames'] == 20 and r['fusion']['windows'] == 2 and 'offline run' in r['scope']
    assert set(r['inputs']['offline_run_files']) >= {'pose/cameras.npz', 'fuse/scales.npz', 'depth/windows.json'}
    sub = evaluate_package(None, scene['reference'], path='landing', run=run, gpu=False, frames=np.arange(3, 19))
    assert sub['fusion']['frames'] == 16
    for kwargs, message in [
        (dict(path='onboard', run=run), 'onboard path'),
        (dict(path='landing', run=run, package=scene['package']), 'replaces'),
        (dict(path='landing'), 'Give --package'),
    ]:
        with pytest.raises(ValueError, match=message):
            evaluate_package(kwargs.pop('package', None), scene['reference'], gpu=False, **kwargs)


@pytest.mark.parametrize('revisit', [False, True])
def test_run_undoes_saved_corrections_before_fusing_selected_frames(scene, tmp_path, revisit):
    run = tmp_path / 'run'
    _write_run(run, scene['true'])
    options = dict(path='landing', run=run, frames=np.arange(3, 19), revisit=revisit, gpu=False)
    original = evaluate_package(None, scene['reference'], **options)
    # Powers of two make this round trip exact. Corrections follow the 20 fused frames, not the 21 camera slots.
    factors = np.tile([0.5, 2.0], 10)
    cache = run / 'fuse/cache/depth_m.npy'
    depth = np.load(cache)
    depth[1:] *= factors[:, None, None]
    np.save(cache, depth)
    np.savez(run / 'fuse/scales.npz', frame_ids=np.arange(1, 21), scales=factors, revisit_log_scale=np.log(factors))
    restored = evaluate_package(None, scene['reference'], **options)
    assert restored['cloud'] == original['cloud']
    assert restored['p90_cm'] == original['p90_cm']
    assert restored['fusion']['revisit'] == ('solved here' if revisit else 'off (taken out of the offline depth)')
    np.testing.assert_array_equal(np.load(cache), depth)


def test_run_external_depth_uses_and_hashes_the_actual_window_index(scene, tmp_path):
    run = tmp_path / 'run'
    _write_run(run, scene['true'])
    source = tmp_path / 'predictions'
    source.mkdir()
    windows = source / 'windows.json'
    windows.write_bytes((run / 'depth/windows.json').read_bytes())
    (run / 'depth/windows.json').write_text('{"windows": []}')  # not the recorded source
    (run / 'depth/source.json').write_text(json.dumps(dict(folder=str(source), reused_predictions=True)))
    result = evaluate_package(None, scene['reference'], path='landing', run=run, gpu=False)
    _assert_pinned(result, LANDING)
    hashes = result['inputs']['offline_run_files']
    assert hashes['depth/windows.json'] == hashlib.sha256(windows.read_bytes()).hexdigest()
    assert 'depth/source.json' in hashes and 'prepare/manifest.json' in hashes


@pytest.mark.parametrize('corrections', [np.zeros(21), np.full(20, np.nan)])
def test_bad_run_corrections_rejected_before_fusion(scene, tmp_path, corrections):
    from recon.evaluation.package_eval import load_run

    run = tmp_path / 'run'
    _write_run(run, scene['true'])
    np.savez(run / 'fuse/scales.npz', frame_ids=np.arange(1, 21), revisit_log_scale=corrections)
    with pytest.raises(ValueError, match='revisit_log_scale'):
        load_run(run)


def test_frame_selection_and_unusable_input(scene, tmp_path):
    r = _run(scene, path='onboard', frames=np.arange(2, 18))
    assert r['fusion']['frames'] == 16 and r['fusion']['frame_selection'] == 16
    with pytest.raises(ValueError, match='Fewer than two'):
        load_package(scene['package'], frames=[3])
    with pytest.raises(ValueError, match='onboard path uses the poses'):
        _run(scene, path='onboard', poses=_cameras(scene))
    short = tmp_path / 'short.npz'
    np.savez(short, frame_ids=np.arange(5), c2w=scene['true'][:5])
    with pytest.raises(ValueError, match='lacks frames'):
        _run(scene, path='landing', poses=short)
    with pytest.raises(ValueError, match='max_points'):
        _run(scene, path='onboard', max_points=2)


def test_changed_package_file_is_found_by_verify(scene, tmp_path):
    import shutil

    from recon.io.common import digest

    package = tmp_path / 'package'
    shutil.copytree(scene['package'], package)
    manifest = json.loads((package / 'manifest.json').read_text())
    manifest['hashes'] = {'cache/depth_m.npy': digest(package / 'cache/depth_m.npy')}
    (package / 'manifest.json').write_text(json.dumps(manifest))
    assert evaluate_package(package, scene['reference'], gpu=False, verify=True)['inputs']['package_files_verified']
    with open(package / 'cache/depth_m.npy', 'r+b') as f:
        f.seek(-4, 2)
        f.write(b'\x00\x00\x80\x3f')
    with pytest.raises(ValueError, match='changed'):
        evaluate_package(package, scene['reference'], gpu=False, verify=True)


def test_cloud_out_cannot_replace_the_reference(tmp_path, monkeypatch, capsys):
    from recon.cli import main
    from recon.io.common import digest

    package = tmp_path / 'package'
    _write_package(package)
    ref = _reference(tmp_path / 'ref.npz')
    out = tmp_path / 'result.json'
    inputs = {p: digest(p) for p in tmp_path.rglob('*') if p.is_file()}
    argv = ['recon', 'lidar-onboard', '--package', str(package), '--reference', str(ref), '--out', str(out), '--cpu']
    monkeypatch.setattr(sys, 'argv', argv + ['--cloud-out', str(ref)])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2 and str(ref) in capsys.readouterr().err
    assert not out.exists()
    assert {p: digest(p) for p in inputs} == inputs
    monkeypatch.setattr(sys, 'argv', argv)
    main()
    _assert_pinned(json.loads(out.read_text()), ONBOARD)


@pytest.mark.parametrize('alias', ['hardlink', 'symlink', 'dangling'])
def test_python_cloud_out_checks_actual_npz_before_loading(tmp_path, monkeypatch, alias):
    ref, cloud = tmp_path / 'ref.npz', tmp_path / 'copy.v1.npz'
    ref.write_bytes(b'reference')
    if alias == 'hardlink':
        cloud.hardlink_to(ref)
    else:
        cloud.symlink_to(ref if alias == 'symlink' else tmp_path / 'missing')
    monkeypatch.setattr('recon.evaluation.package_eval.load_package', lambda *a, **kw: pytest.fail('loaded package'))
    with pytest.raises(ValueError, match='copy.v1.npz'):
        evaluate_package(tmp_path, ref, cloud_out=str(cloud.with_suffix('')), gpu=False)
    assert ref.read_bytes() == b'reference' and not (tmp_path / 'missing').exists()


@pytest.mark.parametrize(
    'out, cloud',
    [
        ('ref.npz', 'new'),
        ('result.json', 'pose/cameras'),
        ('prior.json', 'new'),
        ('new.npz', 'alias/new'),
        ('new.npz', 'alias/new.npz/cloud'),
    ],
)
def test_landing_run_rejects_output_conflicts_before_loading(tmp_path, monkeypatch, capsys, out, cloud):
    from recon.cli import main

    monkeypatch.chdir(tmp_path)
    (tmp_path / 'alias').symlink_to(tmp_path, target_is_directory=True)
    (tmp_path / 'pose').mkdir()
    for name in ('ref.npz', 'pose/cameras.npz', 'prior.json'):
        (tmp_path / name).write_bytes(b'original')
    argv = ['recon', 'lidar-landing', '--run', '.', '--reference', 'ref.npz', '--cpu']
    monkeypatch.setattr(sys, 'argv', argv + ['--out', out, '--cloud-out', cloud])
    monkeypatch.setattr('recon.evaluation.package_eval.load_run', lambda *a, **kw: pytest.fail('loaded run'))
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2 and 'Output' in capsys.readouterr().err
    assert not (tmp_path / 'new.npz').exists() and not (tmp_path / 'result.json').exists()


def test_cloud_created_during_fusion_is_not_replaced(scene, tmp_path, monkeypatch):
    from recon.evaluation import package_eval

    cloud = tmp_path / 'new.npz'
    fuse = package_eval.fuse_package

    def race(*args, **kwargs):
        cloud.write_bytes(b'other writer')
        return fuse(*args, **kwargs)

    monkeypatch.setattr(package_eval, 'fuse_package', race)
    with pytest.raises(FileExistsError):
        _run(scene, cloud_out=cloud)
    assert cloud.read_bytes() == b'other writer'


@pytest.mark.parametrize('command', ['lidar-onboard', 'lidar-landing'])
def test_commands_write_the_result_file(scene, tmp_path, monkeypatch, capsys, command):
    from recon.cli import main

    out = tmp_path / 'result.json'
    argv = [
        'recon',
        command,
        '--package',
        str(scene['package']),
        '--reference',
        str(scene['reference']),
        '--out',
        str(out),
        '--cpu',
    ]
    if command == 'lidar-landing':
        argv += ['--poses', str(_cameras(scene))]
    monkeypatch.setattr(sys, 'argv', argv)
    main()
    written = json.loads(out.read_text())
    _assert_pinned(written, LANDING if command == 'lidar-landing' else ONBOARD)
    assert json.loads(capsys.readouterr().out)['n'] == written['n']
    fresh = tmp_path / 'new' / 'off.json'
    argv[argv.index('--out') + 1] = str(fresh)
    monkeypatch.setattr(sys, 'argv', argv + ['--no-revisit', '--cloud-out', str(fresh.with_suffix(''))])
    main()
    off = json.loads(fresh.read_text())
    assert off['fusion']['revisit'] == 'off'
    with np.load(fresh.with_suffix('.npz')) as z:
        assert hashlib.sha256(z['points'].tobytes()).hexdigest() == off['cloud']['xyz_float32_sha256']
