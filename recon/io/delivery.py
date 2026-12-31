"""Onboard delivery package (drone3d_onboard.export) as a recon input.

Frames are the package keyframes in package order; K is the shared CameraInfo K.
Poses are the landing-BA cameras when the package holds a completed landing BA,
otherwise the onboard LIO frame_pose poses. Both are metric camera-to-world.
"""

from pathlib import Path
import json
import numpy as np

from .common import digest


def landing_ba(package, meta):
    """The completed landing BA of the package as a dict with its ``poses`` path, or None.

    Since 2026-12-01 drone3d_onboard.ba writes onboard_ba/record.json and leaves manifest.json as
    exported; earlier runs put an ``onboard_ba`` section into manifest.json.
    """
    record = Path(package) / 'onboard_ba' / 'record.json'
    if record.is_file():
        ba = json.loads(record.read_text())
        if ba.get('manifest_sha256') != digest(Path(package) / 'manifest.json'):
            raise ValueError('onboard_ba/record.json was written for another manifest.json')
        poses = ba.get('poses', '')
        if poses not in ba.get('hashes', {}) or digest(Path(package) / poses) != ba['hashes'][poses]:
            raise ValueError(f'{poses} does not match onboard_ba/record.json')
        # A completed quality check can explicitly reject the candidate. Older
        # diagnostics alone (coverage, in-sample residual) remain informational.
        if not (ba.get('quality_checks') or {}).get('holdout_accepted', True):
            return None
        return ba if ba.get('completed') else None
    ba = meta.get('onboard_ba')
    return ba if ba and ba.get('completed') else None


def files(package):
    package = Path(package)
    manifest = json.loads((package / 'manifest.json').read_text())
    paths = [package / 'manifest.json'] + [package / name for name in sorted(manifest['hashes'])]
    record = package / 'onboard_ba' / 'record.json'
    if record.is_file():
        paths += [record] + [package / name for name in sorted(json.loads(record.read_text())['hashes'])]
    return paths


def load(package):
    """Return (recon manifest dict with absolute paths and per-frame c2w, pose source name)."""
    package = Path(package).resolve()
    meta = json.loads((package / 'manifest.json').read_text())
    if meta.get('schema_version') != 1 or meta.get('units') != 'meters':
        raise ValueError('Expected a metric onboard delivery package, schema 1')
    with np.load(package / 'poses.npz', allow_pickle=False) as z:
        ids, stamps, c2w, K = z['frame_ids'], z['timestamp_ns'], z['c2w'], z['K']
    source = 'onboard LIO frame_pose'
    ba = landing_ba(package, meta)
    if ba is not None:
        with np.load(package / ba['poses'], allow_pickle=False) as z:
            if not np.array_equal(z['frame_ids'], ids):
                raise ValueError('Landing BA cameras do not match package frames')
            c2w = z['c2w']
        failed = sorted(k for k, ok in (ba.get('quality_checks') or {}).items() if not ok)
        blocks = str(ba.get('sparse_model', '')).endswith('/chunks')  # the onboard BA ran in blocks (recon/poses/chunks.py)
        source = ('landing BA in blocks' if blocks else 'landing global BA') + (' (quality checks failed: %s)' % ', '.join(failed) if failed else '')
    if not np.allclose(K, K[0]):
        raise ValueError('Delivery frames do not share one camera')
    width, height = meta['resolution']
    frames = [
        dict(frame_id=int(i), timestamp_ns=int(t), path=str(package / row['path']), c2w=pose.tolist())
        for i, t, row, pose in zip(ids, stamps, meta['frames'], c2w)
    ]
    return dict(K=K[0].tolist(), resolution=[width, height], frames=frames), source
