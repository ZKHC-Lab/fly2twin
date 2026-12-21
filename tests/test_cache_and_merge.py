import json
import sqlite3
from contextlib import closing
import numpy as np
import pytest
from recon import pipeline
from recon.pipeline import fingerprint
from recon.poses.merge import merge
from recon.poses.database import MAX_IMAGE_ID


def test_only_pose_rejects_modified_prepared_camera(tmp_path):
    cv2 = pytest.importorskip('cv2')
    assert cv2.imwrite(str(tmp_path / 'image.png'), np.zeros((8, 8, 3), np.uint8))
    frames = [dict(frame_id=i, timestamp_ns=i, path='image.png', c2w=np.eye(4).tolist()) for i in range(3)]
    manifest = tmp_path / 'manifest.json'
    manifest.write_text(json.dumps(dict(resolution=[8, 8], K=np.eye(3).tolist(), frames=frames)))
    cfg = dict(manifest=str(manifest), output=str(tmp_path / 'out'), split=dict(exclude_blur=False))
    root = pipeline.run(cfg, through='prepare')
    path = root / 'prepare/inputs.npz'
    with np.load(path) as z:
        data = dict(z)
    data['c2w'][0, 0, 3] = 123
    np.savez(path, **data)
    for options in [dict(through='pose'), dict(only='pose')]:
        with pytest.raises(RuntimeError, match='Cached prepare artifact changed'):
            pipeline.run(cfg, **options)
        assert not (root / 'pose').exists()


@pytest.fixture
def staged(tmp_path, monkeypatch):
    cfg = dict(manifest='frames.json', output=str(tmp_path))
    monkeypatch.setattr(pipeline, 'fingerprint', lambda cfg: 'run')
    monkeypatch.setattr(pipeline, 'prepare', lambda cfg, out: (out / 'inputs.npz').write_bytes(b'inputs'))

    def pose(cfg, out, root):
        with closing(sqlite3.connect(out / 'matches.db')) as db:
            db.execute('PRAGMA journal_mode=WAL')
            db.execute('CREATE TABLE matches (x)')

    monkeypatch.setattr(pipeline, 'pose', pose)
    monkeypatch.setattr(pipeline, 'depth', lambda cfg, out, root: (out / 'source.json').write_text('{}'))
    return cfg, pipeline.run(cfg, through='pose')


@pytest.mark.parametrize('problem', ['missing_marker', 'missing_file', 'fingerprint', 'empty', 'malformed'])
def test_only_depth_checks_even_indirect_prerequisites(staged, problem):
    cfg, root = staged
    marker = root / 'prepare/complete.json'
    record = json.loads(marker.read_text())
    if problem == 'missing_marker':
        marker.unlink()
    elif problem == 'missing_file':
        (root / 'prepare/inputs.npz').unlink()
    elif problem == 'fingerprint':
        marker.write_text(json.dumps(dict(record, fingerprint='wrong')))
    elif problem == 'empty':
        marker.write_text(json.dumps(dict(record, outputs={})))
    else:
        marker.write_text('{')
    with pytest.raises(RuntimeError, match='prepare'):
        pipeline.run(cfg, only='depth')
    assert not (root / 'depth').exists()


@pytest.mark.parametrize('name', ['manifest.json', 'selection.json', 'subsets.json'])
def test_unrecorded_pose_file_cannot_shadow_prepared_input(staged, name):
    cfg, root = staged
    (root / 'pose' / name).write_text('{}')
    with pytest.raises(RuntimeError, match='pose'):
        pipeline.run(cfg, only='depth')


def test_only_checks_wal_without_checkpointing_even_for_cached_target(staged):
    cfg, root = staged
    (root / 'pose/notes.log').write_text('not an input')
    with closing(sqlite3.connect(root / 'pose/matches.db')) as writer:
        writer.execute('SELECT * FROM matches').fetchall()
        assert pipeline.run(cfg, through='prepare', only='depth') == root
        assert (root / 'depth/complete.json').is_file()
        writer.execute('INSERT INTO matches VALUES (1)')
        writer.commit()
        wal = root / 'pose/matches.db-wal'
        before = wal.read_bytes()
        assert before
        for options in [dict(only='depth'), dict(through='depth')]:
            with pytest.raises(RuntimeError, match='Cached pose artifact changed'):
                pipeline.run(cfg, **options)
            assert wal.read_bytes() == before


def test_fingerprint_checked_on_cached_target_and_regular_resume(staged):
    cfg, root = staged
    marker = root / 'pose/complete.json'
    marker.write_text(json.dumps(dict(json.loads(marker.read_text()), fingerprint='wrong')))
    for options in [dict(only='pose'), dict(through='pose')]:
        with pytest.raises(RuntimeError, match='pose'):
            pipeline.run(cfg, **options)


def test_cache_invalidates_bytes_and_config(tmp_path):
    image = tmp_path / 'image.png'
    image.write_bytes(b'not decoded by hash function')
    manifest = tmp_path / 'manifest.json'
    manifest.write_text(json.dumps({'frames': [{'path': 'image.png'}]}))
    cfg = {'manifest': str(manifest), 'output': str(tmp_path / 'out')}
    a = fingerprint(cfg)
    assert fingerprint(cfg) == a
    image.write_bytes(b'changed input bytes')
    assert fingerprint(cfg) != a
    b = fingerprint(cfg)
    assert fingerprint(dict(cfg, train={'seed': 43})) != b


def test_cache_invalidates_when_the_depth_model_code_changes(tmp_path):
    """The inference code lives outside the hashed packages; a run that infers depth has to notice its changes."""
    manifest = tmp_path / 'manifest.json'
    manifest.write_text(json.dumps({'frames': []}))
    weights = tmp_path / 'weights.pt'
    weights.write_bytes(b'weights')
    source = tmp_path / 'omega'
    source.mkdir()
    (source / 'reconstruct_omega.py').write_text('def f():\n    return 1\n')
    cfg = {'manifest': str(manifest), 'output': str(tmp_path / 'out'), 'depth': {'weights': str(weights), 'omega_source': str(source)}}
    a = fingerprint(cfg)
    (source / 'reconstruct_omega.py').write_text('def f():\n    return 1  # a comment changes nothing\n')
    assert fingerprint(cfg) == a
    (source / 'reconstruct_omega.py').write_text('def f():\n    return 2\n')
    assert fingerprint(cfg) != a
    with pytest.raises(FileNotFoundError, match='No depth model code'):
        fingerprint(dict(cfg, depth=dict(cfg['depth'], omega_source=str(tmp_path / 'missing'))))


def test_cache_invalidates_shared_core_source(tmp_path, monkeypatch):
    import recon_core

    core = tmp_path / 'recon_core'
    core.mkdir()
    init = core / '__init__.py'
    init.write_text('')
    source = core / 'scale.py'
    source.write_text('VALUE = 1\n')
    tests = core / 'tests'
    tests.mkdir()
    test = tests / 'test_scale.py'
    test.write_text('# first test\n')
    monkeypatch.setattr(recon_core, '__file__', str(init))
    manifest = tmp_path / 'manifest.json'
    manifest.write_text(json.dumps({'frames': []}))
    cfg = {'manifest': str(manifest), 'output': str(tmp_path / 'out')}
    original = fingerprint(cfg)
    test.write_text('# changed test\n')
    assert fingerprint(cfg) == original
    # Formatting and comments do not change the syntax tree.
    source.write_text('VALUE  =  (1)  # one\n')
    assert fingerprint(cfg) == original
    source.write_text('VALUE = 2\n')
    assert fingerprint(cfg) != original


def test_real_database_merge(tmp_path):
    pc = pytest.importorskip('pycolmap')
    source = tmp_path / 'sift.db'
    with pc.Database.open(source):
        pass
    K = np.array([100.0, 100.0, 20.0, 20.0], np.float64)
    with sqlite3.connect(source) as db:
        db.execute('INSERT INTO cameras VALUES (?,?,?,?,?,?)', (1, 1, 40, 40, K.tobytes(), 1))
        # Intentionally reversed image IDs relative to manifest ordering.
        db.executemany('INSERT INTO images VALUES (?,?,?)', [(2, 'a.png', 1), (1, 'b.png', 1)])
        for i in (1, 2):
            keys = np.array([[10, 11], [12, 13]], np.float32)
            db.execute('INSERT INTO keypoints VALUES (?,?,?,?)', (i, 2, 2, keys.tobytes()))
        m = np.array([[0, 1]], np.uint32)
        db.execute('INSERT INTO matches VALUES (?,?,?,?)', (MAX_IMAGE_ID + 2, 1, 2, m.tobytes()))
        db.execute(
            'INSERT INTO two_view_geometries VALUES (?,?,?,?,?,?,?,?,?,?,?,?)',
            (MAX_IMAGE_ID + 2, 1, 2, m.tobytes(), 3, np.eye(3).tobytes(), None, None, None, None, None, None),
        )
    x = tmp_path / 'xfeat.npz'
    F = np.arange(9, dtype=float).reshape(3, 3)
    np.savez(
        x,
        frame_ids=[101, 105],
        pair_indices=[[0, 1]],
        coords=np.array([[1, 2, 3, 4], [1, 2, 5, 6]], np.float32),
        offsets=[0, 2],
        F=F[None],
    )
    dst = tmp_path / 'mixed.db'
    merge({'frame_ids': np.array([101, 105]), 'image_names': ['a.png', 'b.png']}, source, x, dst)
    with sqlite3.connect(dst) as db:
        n = {i: rows for i, rows in db.execute('SELECT image_id,rows FROM keypoints')}
        assert n == {1: 4, 2: 3}
        rows, blob, f = db.execute('SELECT rows,data,F FROM two_view_geometries').fetchone()
        assert rows == 3
        np.testing.assert_array_equal(np.frombuffer(blob, np.uint32).reshape(-1, 2), [[0, 1], [2, 2], [3, 2]])
        np.testing.assert_array_equal(np.frombuffer(f, np.float64).reshape(3, 3), F.T)
        assert db.execute('SELECT COUNT(*) FROM descriptors').fetchone()[0] == 0
