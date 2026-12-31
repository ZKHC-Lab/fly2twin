"""Landing-only SIFT+XFeat position-prior BA (no ROS dependency): one global BA up to CHUNK_ABOVE_FRAMES keyframes, above
that blocks of frames that keep the verified matches together (recon/poses/chunks.py); --chunk-frames and --chunk-by choose."""
import argparse
import importlib
import json
import os
from pathlib import Path
import resource
import sys
import time


# More than CHUNK_ABOVE_FRAMES keyframes: BA in blocks of CHUNK_FRAMES that keep the verified matches together. Measured on
# office_gs_04 (3470 frames): one global BA peaked at 23.7-31 GB, the whole process in blocks at 10.8 GB. The threshold is an
# estimate: no global BA of about 2000 frames was measured, nor anything on the NX.
CHUNK_ABOVE_FRAMES = 2000
CHUNK_FRAMES = 1200


def chunk_plan(frames, chunk_frames=None, chunk_overlap=None):
    """(block size, overlap) for a BA over `frames` keyframes, or (None, None) for one global BA.

    chunk_frames None (the default): blocks of CHUNK_FRAMES when there are more than CHUNK_ABOVE_FRAMES frames, else
    one global BA; 0: one global BA always; a positive number: blocks of at most that many frames when there are more
    frames than that. `chunk_overlap` defaults to a tenth of the block."""
    if chunk_frames is None:
        chunk_frames = CHUNK_FRAMES if frames > CHUNK_ABOVE_FRAMES else 0
    if not chunk_frames or frames <= chunk_frames:
        return None, None
    return int(chunk_frames), int(chunk_overlap or max(1, chunk_frames // 10))


def stage(name, start):
    row = dict(stage=name, seconds=time.perf_counter()-start,
               peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    print(json.dumps(row), flush=True)
    return row


def run(package, xfeat_source, xfeat_weights, chunk_frames=None, chunk_overlap=None, chunk_by='graph',
        ba_holdout=False, xfeat_debias=False):
    # Set before importing NumPy/Torch/COLMAP; CPU phases never hold the GPU lock.
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    for key in ('OMP_NUM_THREADS', 'OMP_THREAD_LIMIT'):
        os.environ[key] = '4'
    for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[key] = '1'
    sys.path.insert(0, str(Path(xfeat_source).resolve()))
    for name in ('numpy', 'cv2', 'torch', 'pycolmap', 'modules.xfeat'):
        try:
            importlib.import_module(name)
        except ImportError as exc:
            raise RuntimeError('Landing BA dependency unavailable: %s. Install it for this architecture; BA was NOT skipped.' % name) from exc
    if not Path(xfeat_weights).is_file():
        raise FileNotFoundError('XFeat weights unavailable: ' + str(xfeat_weights))
    import numpy as np
    import torch
    torch.set_num_threads(4)
    from .common import digest, dump
    from recon.poses.prior import reconstruct
    package = Path(package).resolve()
    manifest = json.loads((package/'manifest.json').read_text())
    if manifest.get('schema_version') != 1 or manifest.get('units') != 'meters':
        raise ValueError('Expected metric onboard delivery schema 1')
    for relative, expected in manifest['hashes'].items():
        path = (package/relative).resolve()
        if package not in path.parents or digest(path) != expected:
            raise ValueError('Package file changed or escaped: ' + relative)
    out = package/'onboard_ba'
    if out.exists():
        raise FileExistsError('Refusing to overwrite onboard_ba')
    with np.load(package/'poses.npz', allow_pickle=False) as f:
        data = {k: f[k] for k in ('frame_ids', 'timestamp_ns', 'c2w', 'K', 'blur')}
    # The reference method is PINHOLE. Never silently feed distorted images.
    if any(np.any(np.abs(ci.get('D', [])) > 1e-10) for ci in manifest['camera_info']):
        raise ValueError('Reference BA requires rectified images / zero distortion; rectify package first')
    out.mkdir(); images = out/'images'; images.mkdir()
    names = []
    for i, row in enumerate(manifest['frames']):
        name = '%08d.jpg' % i
        source = (package/row['path']).resolve()
        if package not in source.parents:
            raise ValueError('Keyframe path escapes delivery package')
        (images/name).symlink_to(os.path.relpath(source, images))
        names.append(name)
    data['image_names'] = names
    start = time.perf_counter()
    size, overlap = chunk_plan(len(names), chunk_frames, chunk_overlap)
    try:
        reconstruct(data, images, out, dict(position_sigma_m=.05, xfeat_weights=str(Path(xfeat_weights).resolve()), batch_size=8,
                                            gpu=False,  # CUDA_VISIBLE_DEVICES is empty above; a CUDA build of pycolmap must not ask for the card
                                            ba_chunk_frames=size, ba_chunk_overlap=overlap, ba_chunk_by=chunk_by,
                                            ba_holdout=ba_holdout, xfeat_debias=xfeat_debias))
    except Exception as exc:
        dump(out/'failure.json', dict(error=str(exc), **stage('failed', start)))
        raise
    candidate = out/'candidate' if ba_holdout else out
    with np.load(candidate/'cameras.npz', allow_pickle=False) as f:
        offsets = np.linalg.norm(f['c2w'][:, :3, 3]-data['c2w'][:, :3, 3], axis=1)
        report = dict(**stage('total', start), threads=4, input_frames=len(offsets),
            observed_fraction=float(np.mean(f['observations'] > 0)), center_offset_m_p50_p90=np.percentile(offsets,[50,90]).tolist(),
            ba_chunk_frames=size, ba_chunk_overlap=overlap, ba_chunk_by=chunk_by if size else None,
            method='SIFT+XFeat; Cartesian LIO prior sigma=.05m; %s 16/8/4px; no fixed cameras'
            % ('global' if size is None else 'blocks (%s) of <=%d frames, %d shared,' % (chunk_by, size, overlap)))
    from .quality import adjacent_sampson
    with np.load(candidate/'cameras.npz', allow_pickle=False) as f:
        epipolar = adjacent_sampson(out/'mixed.db', names, {'LIO':data['c2w'], 'BA':f['c2w']}, data['K'])
    dump(out/'epipolar.json', epipolar)
    report['sampson_p50_p90_px'] = epipolar['rows']['BA']['p50_p90_px']
    report['checks'] = dict(observed_at_least_97pct=report['observed_fraction'] >= .97,
        sampson_p50_at_most_07px=report['sampson_p50_p90_px'][0] is not None and report['sampson_p50_p90_px'][0] <= .7)
    if ba_holdout:
        report['holdout'] = json.loads((out/'report.json').read_text())['holdout']
        report['checks']['holdout_accepted'] = report['holdout']['accepted']
    dump(out/'timing_quality.json', report)
    publish_record(package, out, report['checks'])
    return report


def publish_record(package, out, checks):
    """Write onboard_ba/record.json last, in one step: the BA is complete when it exists.

    The package's manifest.json stays as the export wrote it. Automatic retention deletes the
    flight's source data only while manifest.json still has the SHA-256 recorded at export
    (storage_retention.export_verification); rewriting it here kept that data forever.
    """
    from .common import digest
    package, out = Path(package), Path(out)
    # images/ holds links to the package keyframes (already in manifest.json), not BA output.
    base = out/'candidate' if 'holdout_accepted' in checks else out
    sparse = base/('model_prior' if (base/'model_prior').exists() else 'chunks')
    record = dict(poses='onboard_ba/cameras.npz', sparse_model=str(sparse.relative_to(package)) if checks.get('holdout_accepted', True) else None,
        quality_report='onboard_ba/timing_quality.json', completed=True, quality_checks=checks,
        manifest_sha256=digest(package/'manifest.json'),
        hashes={str(p.relative_to(package)): digest(p) for p in sorted(out.rglob('*'))
                if p.is_file() and not p.is_symlink() and p.name not in ('record.json', 'record.json.tmp')})
    temporary = out/'record.json.tmp'
    with open(temporary, 'w', encoding='utf-8') as stream:
        stream.write(json.dumps(record, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, out/'record.json')
    return record


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('package', type=Path)
    p.add_argument('--xfeat-source', required=True, type=Path)
    p.add_argument('--xfeat-weights', required=True, type=Path)
    p.add_argument('--chunk-frames', type=int, default=None,
                   help='solve the BA in blocks of at most this many frames; 0 = one global BA; default: blocks of %d '
                        'above %d frames, one global BA below' % (CHUNK_FRAMES, CHUNK_ABOVE_FRAMES))
    p.add_argument('--chunk-overlap', type=int, default=None, help='frames shared by neighbouring blocks (default: 10%% of the block)')
    p.add_argument('--chunk-by', choices=('time', 'graph'), default='graph',
                   help='blocks that keep the verified matches together (default), or blocks of consecutive frames')
    p.add_argument('--ba-holdout', action='store_true', help='reject BA unless both held-out match sources improve')
    p.add_argument('--xfeat-debias', action='store_true', help='estimate and remove the XFeat directional offset')
    args = p.parse_args()
    try:
        run(args.package, args.xfeat_source, args.xfeat_weights, args.chunk_frames, args.chunk_overlap, args.chunk_by,
            ba_holdout=args.ba_holdout, xfeat_debias=args.xfeat_debias)
    except Exception as exc:
        p.exit(1, 'Landing BA failed: %s\n' % exc)


if __name__ == '__main__':
    main()
