"""Scene package (.f2t): builder, standard-library reader, `recon package` and `recon run --package --events`.

`python tests/test_scene_package.py` rewrites the sample package tests/data/scene_package_v1.f2t.
"""

import hashlib
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from recon.io.export import scene_bounds
from recon.io.ply import point_vertices, read_ply, write_ply
from recon.scenepkg import reader as R
from recon.scenepkg.writer import build_package, rotate_gaussians, sh_basis, sh_rotation, up_to_z

SAMPLE = Path(__file__).parent / 'data' / 'scene_package_v1.f2t'
FINGERPRINT = 'ab' * 32
TILTED_UP = [-0.0063, -0.9796, -0.2009]  # the fitted floor normal of a portrait phone export
PHONE_FIT = {'measured': False, 'assumed_median_speed_mps': 1.0, 'up_from': 'image x axes', 'up_uncertain': True}


def make_export(folder, up=(0.0, 0.0, 1.0), fit=None, name=None, run=False, n=40):
    """Synthetic recon export (n Gaussians of SH degree 3, a 200-point cloud, three cameras). With run=True it sits
    in <folder>/<fingerprint>/export of an output folder with latest.json and capture photos for the thumbnail."""
    rng = np.random.default_rng(1)
    root = folder / FINGERPRINT if run else None
    export = root / 'export' if run else folder
    export.mkdir(parents=True)
    columns = ['x', 'y', 'z', 'nx', 'ny', 'nz', 'f_dc_0', 'f_dc_1', 'f_dc_2', *[f'f_rest_{i}' for i in range(45)]]
    columns += ['opacity', 'scale_0', 'scale_1', 'scale_2', 'rot_0', 'rot_1', 'rot_2', 'rot_3']
    gaussians = np.empty(n, dtype=[(c, '<f4') for c in columns])
    for c in columns:
        gaussians[c] = rng.normal(size=n)
    for c in ('nx', 'ny', 'nz'):
        gaussians[c] = 0
    write_ply(export / 'gaussians.ply', gaussians)
    points = rng.uniform(-2, 2, size=(200, 3)).astype(np.float32)
    write_ply(export / 'cloud.ply', point_vertices(points, rng.uniform(0, 1, (200, 3))))
    c2w = np.tile(np.eye(4), (3, 1, 1))
    c2w[:, 0, 3] = [0.0, 1.0, 2.0]
    c2w[1, :3, :3] = Rotation.from_euler('zx', [30, 10], degrees=True).as_matrix()
    K = np.tile(np.array([[100.0, 0, 63.5], [0, 100, 47.5], [0, 0, 1]]), (3, 1, 1))
    ids = np.array([10, 20, 30])
    stamps = np.array([1, 2, 3], np.int64) * 10**18
    np.savez(export / 'cameras.npz', frame_ids=ids, c2w=c2w, K=K, timestamp_ns=stamps, resolution=np.array([128, 96]))
    meta = dict(
        schema_version=2,
        units='meters',
        world_up=list(up),
        bounds=scene_bounds(points),
        preferred_model=dict(path='gaussians.ply', sh_degree=3, full_sh=True),
        cameras='cameras.npz',
        cloud='cloud.ply',
        capture_corridor=dict(training_frame_ids=[10, 30]),
        initial_view=dict(position=[1.0, 0.0, 0.0], target=[1.0, 0.0, 1.0], frame_id=20),
    )
    if fit:
        meta['scale_assumption'] = fit
    if name:
        meta['name'] = name
    (export / 'scene.json').write_text(json.dumps(meta))
    if run:
        cv2 = pytest.importorskip('cv2')
        (root / 'prepare').mkdir()
        rows = []
        for i, frame in enumerate(ids):
            image = np.full((96, 128, 3), 40 + 60 * i, np.uint8)
            assert cv2.imwrite(str(root / 'prepare' / f'{frame}.png'), image)
            rows.append(dict(frame_id=int(frame), path=f'{frame}.png'))  # relative to the manifest
        (root / 'prepare/manifest.json').write_text(json.dumps(dict(resolution=[128, 96], frames=rows)))
        (folder / 'latest.json').write_text(json.dumps(dict(root=str(root), fingerprint=FINGERPRINT)))
    return export, gaussians


def colours(vertices, centres):
    """SH colour of every Gaussian seen from every camera centre, [cameras, gaussians, 3]."""
    means = np.stack([vertices['x'], vertices['y'], vertices['z']], 1).astype(float)
    coefficients = np.concatenate(
        [
            np.stack([vertices[f'f_dc_{c}'] for c in range(3)], 1)[:, None],
            np.stack([vertices[f'f_rest_{i}'] for i in range(45)], 1).reshape(-1, 3, 15).transpose(0, 2, 1),
        ],
        1,
    ).astype(float)
    out = []
    for centre in centres:
        d = means - centre
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        out.append(np.einsum('nk,nkc->nc', sh_basis(d, 3), coefficients))
    return np.array(out)


def rotation_matrices(vertices):
    q = np.stack([vertices[f'rot_{i}'] for i in range(4)], 1).astype(float)
    return Rotation.from_quat(q[:, [1, 2, 3, 0]]).as_matrix()


def members(path):
    with zipfile.ZipFile(path) as archive:
        return {info.filename: archive.read(info) for info in archive.infolist()}


def rewrite(source, target, manifest=None, drop=(), add=None, change=None):
    """Copy a package, optionally editing the manifest dict, dropping, adding or replacing members."""
    content = members(source)
    doc = json.loads(content.pop(R.MANIFEST))
    if manifest:
        manifest(doc)
    with zipfile.ZipFile(target, 'w') as archive:
        archive.writestr(R.MANIFEST, json.dumps(doc))
        for name, data in content.items():
            if name not in drop:
                archive.writestr(name, (change or {}).get(name, data))
        for name, data in (add or {}).items():
            archive.writestr(name, data)
    return target


@pytest.mark.parametrize('degree', [1, 2, 3])
def test_sh_rotation_keeps_the_colour_of_every_view(degree):
    rng = np.random.default_rng(degree)
    turn = Rotation.random(random_state=degree).as_matrix()
    coefficients = rng.normal(size=((degree + 1) ** 2, 3))
    directions = rng.normal(size=(100, 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    M = sh_rotation(turn, degree)
    # The turned scene seen along R d shows what the original showed along d.
    np.testing.assert_allclose(
        sh_basis(directions @ turn.T, degree) @ (M @ coefficients),
        sh_basis(directions, degree) @ coefficients,
        atol=1e-10,
    )
    assert np.allclose(M[0], np.eye(len(M))[0])  # DC does not change


@pytest.mark.parametrize('up', [[0, 0, 1], [0, 0, -1], [1, 0, 0], [0, -0.98, -0.2], [0.3, 0.4, 0.5]])
def test_up_to_z_is_the_smallest_proper_rotation(up):
    turn = up_to_z(up)
    unit = np.asarray(up, float) / np.linalg.norm(up)
    np.testing.assert_allclose(turn @ unit, [0, 0, 1], atol=1e-12)
    np.testing.assert_allclose(turn.T @ turn, np.eye(3), atol=1e-12)
    assert np.isclose(np.linalg.det(turn), 1)
    angle = np.degrees(np.arccos(np.clip(unit[2], -1, 1)))
    assert np.isclose(np.degrees(Rotation.from_matrix(turn).magnitude()), angle)
    if up == [0, 0, 1]:
        assert np.array_equal(turn, np.eye(3))


def test_rotate_gaussians_turns_centres_orientations_and_sh(tmp_path):
    _, source = make_export(tmp_path / 'e')
    turn = Rotation.from_euler('xyz', [20, -35, 70], degrees=True).as_matrix()
    turned = rotate_gaussians(source, turn)
    means = np.stack([source[k] for k in 'xyz'], 1).astype(float)
    np.testing.assert_allclose(np.stack([turned[k] for k in 'xyz'], 1), means @ turn.T, atol=1e-5)
    np.testing.assert_allclose(rotation_matrices(turned), turn @ rotation_matrices(source), atol=1e-5)
    for key in ('opacity', 'scale_0', 'scale_1', 'scale_2', 'f_dc_0', 'f_dc_1', 'f_dc_2'):
        assert np.array_equal(turned[key], source[key])
    cameras = np.array([[0.0, 0, 5], [3, -2, 1]])
    np.testing.assert_allclose(colours(turned, cameras @ turn.T), colours(source, cameras), atol=1e-4)


def test_z_up_export_is_copied_byte_for_byte(tmp_path):
    export, _ = make_export(tmp_path / 'office', name='办公室')
    result = build_package(export, tmp_path / 'office.f2t')
    source = (export / 'gaussians.ply').read_bytes()
    with zipfile.ZipFile(tmp_path / 'office.f2t') as archive:
        infos = archive.infolist()
        assert infos[0].filename == R.MANIFEST and all(i.compress_type == zipfile.ZIP_STORED for i in infos)
        assert archive.read(R.GAUSSIANS) == source
        assert archive.read(R.CLOUD) == (export / 'cloud.ply').read_bytes()
    with R.open_package(tmp_path / 'office.f2t') as package:
        assert package.verify() == []
        m = package.manifest
        assert package.scene_id() == 'GS_' + hashlib.sha256(source).hexdigest()[:24]
        assert package.import_args() == dict(title='办公室', up='z', scale=1.0)
        assert m['scale']['measured'] and m['up']['reliable'] and m['warnings'] == []
        assert m['frame']['package_from_export'] == np.eye(4).tolist() and m['frame']['rotation_deg'] == 0
        assert m['gaussians'] == dict(count=40, sh_degree=3) and m['cameras'] == dict(count=3, train_count=2)
        assert m['initial_view'] == dict(frame_id=20, position=[1.0, 0.0, 0.0], look_at=[1.0, 0.0, 1.0])
        assert 'thumbnail' not in m and any('no thumbnail' in note for note in result['notes'])
        cameras = package.read_json(R.CAMERAS, R.MAX_CAMERAS_BYTES)['frames']
    with np.load(export / 'cameras.npz') as z:
        np.testing.assert_array_equal([f['c2w'] for f in cameras], z['c2w'])
        assert [f['timestamp_ns'] for f in cameras] == z['timestamp_ns'].tolist()
    assert [f['split'] for f in cameras] == ['train', 'test', 'train']


def test_tilted_image_only_export_is_turned_onto_z(tmp_path):
    export, source = make_export(tmp_path / 'pantry', up=TILTED_UP, fit=PHONE_FIT)
    build_package(export, tmp_path / 'pantry.f2t', name='茶水间')
    content = members(tmp_path / 'pantry.f2t')
    (tmp_path / 'g.ply').write_bytes(content[R.GAUSSIANS])
    (tmp_path / 'c.ply').write_bytes(content[R.CLOUD])
    m = json.loads(content[R.MANIFEST])
    turn = up_to_z(TILTED_UP)
    up = np.asarray(TILTED_UP) / np.linalg.norm(TILTED_UP)
    assert np.allclose(np.asarray(m['frame']['package_from_export'])[:3, :3], turn)
    assert np.isclose(m['frame']['rotation_deg'], np.degrees(np.arccos(up[2])))
    assert [w['code'] for w in m['warnings']] == ['scale_assumed', 'up_uncertain']
    assert not m['scale']['measured'] and not m['up']['reliable'] and m['scale']['assumption'] == PHONE_FIT
    packaged = read_ply(tmp_path / 'g.ply')
    assert packaged.tobytes() == rotate_gaussians(source, turn).tobytes()
    with np.load(export / 'cameras.npz') as z:
        c2w = z['c2w']
    cameras = json.loads(content[R.CAMERAS])['frames']
    transform = np.asarray(m['frame']['package_from_export'])
    np.testing.assert_allclose([f['c2w'] for f in cameras], transform @ c2w, atol=1e-12)
    # Every camera sees every Gaussian in the colour it saw before the turn.
    centres = c2w[:, :3, 3]
    np.testing.assert_allclose(colours(packaged, centres @ turn.T), colours(source, centres), atol=1e-4)
    cloud = read_ply(tmp_path / 'c.ply')
    original = read_ply(export / 'cloud.ply')
    np.testing.assert_allclose(
        np.stack([cloud[k] for k in 'xyz'], 1), np.stack([original[k] for k in 'xyz'], 1) @ turn.T, atol=1e-5
    )
    assert np.array_equal(cloud['red'], original['red'])
    np.testing.assert_allclose(
        m['bounds']['min'], scene_bounds(np.stack([cloud[k] for k in 'xyz'], 1).astype(float))['min'], atol=1e-5
    )
    np.testing.assert_allclose(m['initial_view']['look_at'], turn @ [1.0, 0, 1], atol=1e-12)


def test_run_folder_gives_name_and_thumbnail(tmp_path):
    make_export(tmp_path / 'office_demo', run=True)
    result = build_package(tmp_path / 'office_demo', tmp_path / 'demo.f2t')
    m = result['manifest']
    assert m['scene']['name'] == 'office_demo' and m['source']['run_fingerprint'] == FINGERPRINT
    assert m['thumbnail'] == dict(frame_id=20, width=128, height=96)  # the initial view's photo
    assert members(tmp_path / 'demo.f2t')[R.THUMBNAIL][:3] == b'\xff\xd8\xff'
    with pytest.raises(FileExistsError):
        build_package(tmp_path / 'office_demo', tmp_path / 'demo.f2t')
    again = build_package(tmp_path / 'office_demo', tmp_path / 'demo.f2t', cloud=False, thumbnail=False, overwrite=True)
    assert R.CLOUD not in again['manifest']['files'] and 'cloud' not in again['manifest']
    with pytest.raises(ValueError, match='outside the export'):
        build_package(tmp_path / 'office_demo', tmp_path / 'office_demo' / FINGERPRINT / 'export' / 'x.f2t')


def test_scale_and_up_records_of_older_exports(tmp_path):
    # Before 2026-12-15 the export did not copy these records: they are read from the run next to it.
    export, _ = make_export(tmp_path / 'walk', up=TILTED_UP, run=True)
    (export.parent / 'pose').mkdir()
    (export.parent / 'pose/report.json').write_text(json.dumps({'units': 'meters', 'scale_assumption': PHONE_FIT}))
    result = build_package(export, tmp_path / 'walk.f2t')
    m = result['manifest']
    assert (
        m['scale']['assumption'] == PHONE_FIT
        and not m['up']['reliable']
        and any('pose/report.json' in n for n in result['notes'])
    )
    # No record anywhere: a scene that had to be turned upright was reconstructed from images, so its metres are assumed.
    bare, _ = make_export(tmp_path / 'bare', up=TILTED_UP)
    m = build_package(bare, tmp_path / 'bare.f2t')['manifest']
    assert (
        not m['scale']['measured'] and m['up']['reliable'] and [w['code'] for w in m['warnings']] == ['scale_assumed']
    )
    # +Z up without a record: metric poses of the pose source.
    lio, _ = make_export(tmp_path / 'lio')
    m = build_package(lio, tmp_path / 'lio.f2t')['manifest']
    assert m['scale']['measured'] and m['warnings'] == [] and 'pose source' in m['scale']['source']


def test_non_metric_export_is_refused(tmp_path):
    export, _ = make_export(tmp_path / 'e')
    meta = json.loads((export / 'scene.json').read_text())
    (export / 'scene.json').write_text(json.dumps(dict(meta, units='arbitrary')))
    with pytest.raises(ValueError, match='metres'):
        build_package(export, tmp_path / 'e.f2t')


@pytest.fixture
def package(tmp_path):
    export, _ = make_export(tmp_path / 'scene', up=TILTED_UP, fit=PHONE_FIT)
    return Path(build_package(export, tmp_path / 'scene.f2t')['path'])


@pytest.mark.parametrize(
    'edit, code',
    [
        (dict(manifest=lambda m: m.update(format='something-else')), 'bad_manifest'),
        (dict(manifest=lambda m: m.update(format_version='2.0')), 'unsupported_version'),
        (dict(manifest=lambda m: m['scene'].update(name=' padded ')), 'bad_manifest'),
        (dict(manifest=lambda m: m['frame'].update(up_axis='+Y')), 'bad_manifest'),
        (dict(manifest=lambda m: m['files'].pop(R.CAMERAS)), 'bad_manifest'),
        (dict(drop=[R.CAMERAS]), 'missing_member'),
        (dict(manifest=lambda m: m['files'][R.CLOUD].update(bytes=1)), 'size_mismatch'),
        (dict(add={'../escape': b'x'}), 'bad_container'),
        (dict(manifest=lambda m: m['gaussians'].update(count=41)), 'bad_gaussians'),
        (dict(manifest=lambda m: m['cameras'].update(train_count=3)), 'bad_cameras'),
        (dict(manifest=lambda m: m['initial_view'].update(frame_id=99)), 'bad_manifest'),
    ],
)
def test_reader_rejects_damaged_packages(package, tmp_path, edit, code):
    with pytest.raises(R.PackageError) as error:
        with R.open_package(rewrite(package, tmp_path / 'bad.f2t', **edit)) as damaged:
            damaged.verify()
    assert error.value.code == code


def test_reader_hashes_and_versions(package, tmp_path):
    data = bytearray(members(package)[R.GAUSSIANS])
    data[-1] ^= 1  # same size, one bit off: only the hash notices
    with R.open_package(rewrite(package, tmp_path / 'bit.f2t', change={R.GAUSSIANS: bytes(data)})) as damaged:
        damaged.verify(hashes=False)
        with pytest.raises(R.PackageError, match='hash_mismatch'):
            damaged.verify()
    newer = rewrite(
        package,
        tmp_path / 'newer.f2t',
        manifest=lambda m: m.update(format_version='1.7', future={'x': 1}),
        add={'extra.bin': b'1'},
    )
    with R.open_package(newer) as later:
        notes = later.verify()
    assert any('1.7' in n for n in notes) and any('extra.bin' in n for n in notes)
    (tmp_path / 'plain.txt').write_text('not a zip')
    for path, code in ((tmp_path / 'plain.txt', 'not_a_package'), (tmp_path / 'missing.f2t', 'not_found')):
        with pytest.raises(R.PackageError) as error:
            R.open_package(path)
        assert error.value.code == code
    with zipfile.ZipFile(tmp_path / 'empty.f2t', 'w') as archive:
        archive.writestr('gaussians.ply', b'')
    with pytest.raises(R.PackageError, match='not_a_package'):
        R.open_package(tmp_path / 'empty.f2t')


def test_directory_form_and_verified_extraction(package, tmp_path):
    with R.open_package(package) as p:
        p.extract_all(tmp_path / 'unpacked')
        with pytest.raises(FileExistsError):
            p.extract_all(tmp_path / 'unpacked')
        p.extract(R.GAUSSIANS, tmp_path / 'g.ply')
        assert (tmp_path / 'g.ply').read_bytes() == members(package)[R.GAUSSIANS]
    with R.open_package(tmp_path / 'unpacked') as folder:
        assert folder.verify() == [] and folder.names() == sorted([R.MANIFEST, *folder.manifest['files']])


def test_reader_runs_alone_with_the_standard_library(package, tmp_path):
    copy = tmp_path / 'fly2twin_scenepkg.py'
    shutil.copy(R.__file__, copy)
    command = [sys.executable, '-I', str(copy)]  # isolated: no repository on the path
    good = subprocess.run([*command, 'verify', str(package)], capture_output=True, text=True)
    assert good.returncode == 0, good.stderr
    summary = json.loads(good.stdout)
    assert (
        summary['ok']
        and summary['warnings'] == ['scale_assumed', 'up_uncertain']
        and summary['import_args']['up'] == 'z'
    )
    bad = subprocess.run(
        [*command, 'verify', str(rewrite(package, tmp_path / 'b.f2t', drop=[R.CAMERAS]))],
        capture_output=True,
        text=True,
    )
    assert bad.returncode == 1 and json.loads(bad.stdout)['code'] == 'missing_member'
    assert subprocess.run([*command, 'verify'], capture_output=True).returncode == 2


def test_recon_package_commands(tmp_path, monkeypatch, capsys):
    from recon import cli

    export, _ = make_export(tmp_path / 'hall', name='Hall')
    for argv, status in (
        (['recon', 'package', 'build', str(export), '-o', str(tmp_path / 'hall.f2t')], 0),
        (['recon', 'package', 'build', str(export), '-o', str(tmp_path / 'hall.f2t')], 1),  # exists
        (['recon', 'package', 'verify', str(tmp_path / 'hall.f2t')], 0),
        (['recon', 'package', 'info', str(tmp_path / 'hall.f2t')], 0),
    ):
        monkeypatch.setattr(sys, 'argv', argv)
        with pytest.raises(SystemExit) as end:
            cli.main()
        assert end.value.code == status
        output = json.loads(capsys.readouterr().out)
        assert output['ok'] == (status == 0)
    assert output['name'] == 'Hall' and output['scene_id'].startswith('GS_')


def fake_run(export_root):
    def run(cfg, through, only, progress=None):
        progress(dict(event='run', run=str(export_root), stages=['prepare', 'export']))
        for stage, index in (('prepare', 1), ('export', 2)):
            progress(dict(event='stage', stage=stage, index=index, count=2, state='running'))
            progress(dict(event='stage', stage=stage, index=index, count=2, state='done', seconds=1.0))
        return export_root

    return run


def test_run_writes_package_and_event_stream(tmp_path, monkeypatch, capsys):
    from recon import cli

    make_export(tmp_path / 'out', run=True)
    config = tmp_path / 'scene.yaml'
    config.write_text('output: out\n')
    events = tmp_path / 'events.jsonl'
    monkeypatch.setattr(cli, 'run', fake_run(tmp_path / 'out' / FINGERPRINT))
    argv = ['recon', 'run', '--config', str(config), '--package', str(tmp_path / 'scene.f2t'), '--events', str(events)]
    monkeypatch.setattr(sys, 'argv', argv)
    cli.main()
    records = [json.loads(line) for line in events.read_text().splitlines()]
    assert [r['event'] for r in records] == [
        'run',
        'stage',
        'stage',
        'stage',
        'stage',
        'package',
        'package',
        'finished',
    ]
    assert records[-1]['ok'] and records[-1]['package'] == str((tmp_path / 'scene.f2t').resolve())
    assert records[-2]['state'] == 'done' and records[-2]['scene_id'].startswith('GS_')
    assert all(r['time'].endswith('Z') for r in records)
    with R.open_package(tmp_path / 'scene.f2t') as p:
        assert p.verify() == [] and p.manifest['scene']['name'] == 'out'
    for extra in (['--through', 'fuse'], []):  # wrong stage; package exists
        monkeypatch.setattr(sys, 'argv', argv + extra)
        with pytest.raises(SystemExit) as end:
            cli.main()
        assert end.value.code == 2

    def broken(cfg, through, only, progress=None):
        raise RuntimeError('depth weights missing')

    monkeypatch.setattr(cli, 'run', broken)
    monkeypatch.setattr(sys, 'argv', ['recon', 'run', '--config', str(config), '--events', str(events)])
    with pytest.raises(RuntimeError):
        cli.main()
    last = json.loads(events.read_text().splitlines()[-1])
    assert last['event'] == 'finished' and not last['ok'] and 'depth weights missing' in last['error']


def test_pipeline_reports_stage_progress(tmp_path):
    cv2 = pytest.importorskip('cv2')
    from recon.pipeline import run
    from test_pipeline_cpu import scene

    cfg = scene(tmp_path, cv2)
    first, second = [], []
    root = run(cfg, through='pose', progress=first.append)
    assert first[0] == dict(event='run', run=str(root.resolve()), stages=['prepare', 'pose'])
    states = [(r['stage'], r['index'], r['count'], r['state']) for r in first[1:]]
    assert states == [
        ('prepare', 1, 2, 'running'),
        ('prepare', 1, 2, 'done'),
        ('pose', 2, 2, 'running'),
        ('pose', 2, 2, 'done'),
    ]
    assert all(r['seconds'] >= 0 for r in first if r.get('state') == 'done')
    run(cfg, through='pose', progress=second.append)
    assert [r.get('state') for r in second[1:]] == ['cached', 'cached']


def sample_manifest(folder):
    make_export(folder / 'sample_scene', up=TILTED_UP, fit=PHONE_FIT, name='示例场景', run=True)
    return build_package(folder / 'sample_scene', folder / 'sample.f2t')


def same(a, b):
    """Equal JSON values, numbers within 1e-6 (the last bits of a rotation may differ between BLAS builds)."""
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return isinstance(b, list) and len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    if isinstance(a, float) or isinstance(b, float):
        return type(b) in (int, float) and np.isclose(a, b, rtol=1e-6, atol=1e-6)
    return a == b


def test_sample_package_verifies_and_matches_the_builder(tmp_path):
    """The sample in tests/data is what the builder writes today, apart from time, producer and exact bytes."""
    with R.open_package(SAMPLE) as sample:
        assert sample.verify() == []
        stored = sample.manifest
        sample.extract(R.GAUSSIANS, tmp_path / 'stored.ply')
    built = sample_manifest(tmp_path)
    fresh = built['manifest']
    with R.open_package(built['path']) as package:
        package.extract(R.GAUSSIANS, tmp_path / 'fresh.ply')
    volatile = ('created_utc', 'producer', 'files')
    assert stored['files'].keys() == fresh['files'].keys()
    assert same(
        {k: v for k, v in stored.items() if k not in volatile}, {k: v for k, v in fresh.items() if k not in volatile}
    ), 'tests/data/scene_package_v1.f2t is out of date: run python tests/test_scene_package.py'
    old, new = read_ply(tmp_path / 'stored.ply'), read_ply(tmp_path / 'fresh.ply')
    for name in old.dtype.names:
        np.testing.assert_allclose(old[name], new[name], rtol=1e-5, atol=1e-6)


if __name__ == '__main__':
    import tempfile

    with tempfile.TemporaryDirectory() as scratch:
        result = sample_manifest(Path(scratch))
        shutil.copy(result['path'], SAMPLE)
    print(SAMPLE, SAMPLE.stat().st_size)
