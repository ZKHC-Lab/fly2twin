import json

import numpy as np
import pytest

from recon.io.delivery import load


def package(tmp_path, ba):
    K = np.array([[900.0, 0, 640], [0, 900, 360], [0, 0, 1]])
    lio = np.tile(np.eye(4), (2, 1, 1))
    lio[1, 0, 3] = 1.0
    np.savez(
        tmp_path / 'poses.npz',
        frame_ids=np.arange(2),
        timestamp_ns=np.array([10, 20]),
        c2w=lio,
        K=np.stack([K, K]),
        blur=np.ones(2),
    )
    meta = dict(
        schema_version=1,
        units='meters',
        resolution=[1280, 720],
        hashes={},
        frames=[dict(frame_id=i, path='keyframes/%06d.jpg' % i) for i in range(2)],
    )
    if ba:
        (tmp_path / 'onboard_ba').mkdir()
        refined = lio.copy()
        refined[1, 0, 3] = 1.02
        np.savez(tmp_path / 'onboard_ba/cameras.npz', frame_ids=np.arange(2), c2w=refined)
        meta['onboard_ba'] = dict(poses='onboard_ba/cameras.npz', completed=True)
    (tmp_path / 'manifest.json').write_text(json.dumps(meta))
    return tmp_path


def test_landing_ba_poses_are_preferred(tmp_path):
    manifest, source = load(package(tmp_path, ba=True))
    assert source == 'landing global BA'
    assert manifest['frames'][1]['c2w'][0][3] == 1.02
    assert manifest['K'][0][0] == 900.0 and manifest['resolution'] == [1280, 720]
    assert manifest['frames'][0]['path'].endswith('keyframes/000000.jpg')


def test_landing_ba_record_beside_an_unchanged_manifest(tmp_path):
    from recon.io.common import digest
    from recon.io.delivery import files

    root = package(tmp_path, ba=True)
    meta = json.loads((root / 'manifest.json').read_text())
    del meta['onboard_ba']  # drone3d_onboard.ba since 2026-12-01: manifest.json stays as exported
    (root / 'manifest.json').write_text(json.dumps(meta))
    record = dict(poses='onboard_ba/cameras.npz', completed=True, manifest_sha256=digest(root / 'manifest.json'),
                  hashes={'onboard_ba/cameras.npz': digest(root / 'onboard_ba/cameras.npz')})
    (root / 'onboard_ba/record.json').write_text(json.dumps(record))
    manifest, source = load(root)
    assert source == 'landing global BA' and manifest['frames'][1]['c2w'][0][3] == 1.02
    assert root / 'onboard_ba/cameras.npz' in files(root)  # a BA after a run changes the input fingerprint
    record['quality_checks'] = {'observed_at_least_97pct': True, 'sampson_p50_at_most_07px': False}
    (root / 'onboard_ba/record.json').write_text(json.dumps(record))
    assert load(root)[1] == 'landing global BA (quality checks failed: sampson_p50_at_most_07px)'
    record['quality_checks']['holdout_accepted'] = False
    (root / 'onboard_ba/record.json').write_text(json.dumps(record))
    restored, source = load(root)
    assert source == 'onboard LIO frame_pose' and restored['frames'][1]['c2w'][0][3] == 1.
    np.savez(root / 'onboard_ba/cameras.npz', frame_ids=np.arange(2), c2w=np.tile(np.eye(4), (2, 1, 1)))
    with pytest.raises(ValueError, match='does not match onboard_ba/record.json'):
        load(root)
    record['manifest_sha256'] = '0' * 64
    (root / 'onboard_ba/record.json').write_text(json.dumps(record))
    with pytest.raises(ValueError, match='another manifest.json'):
        load(root)


def test_lio_poses_without_ba(tmp_path):
    manifest, source = load(package(tmp_path, ba=False))
    assert source == 'onboard LIO frame_pose'
    assert manifest['frames'][1]['c2w'][0][3] == 1.0


def test_landing_ba_in_blocks_is_named_so(tmp_path):
    root = package(tmp_path, ba=True)
    meta = json.loads((root / 'manifest.json').read_text())
    meta['onboard_ba']['sparse_model'] = 'onboard_ba/chunks'
    (root / 'manifest.json').write_text(json.dumps(meta))
    assert load(root)[1] == 'landing BA in blocks'
    meta['onboard_ba']['sparse_model'] = 'onboard_ba/model_prior'
    (root / 'manifest.json').write_text(json.dumps(meta))
    assert load(root)[1] == 'landing global BA'
