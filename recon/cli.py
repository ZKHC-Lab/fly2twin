# SPDX-License-Identifier: Apache-2.0
import argparse
import json
from pathlib import Path
import sys
import yaml
from ._cli_events import EventLog
from .pipeline import file_inputs, run, STAGES


def _reserved(args, cfg):
    yield args.config
    if args.package:
        yield args.package
        yield args.package.with_name(args.package.name + '.partial')
    if cfg.get('output'):
        yield cfg['output']
        yield Path(cfg['output']) / 'latest.json'
    if any(cfg.get(k) for k in ('video', 'delivery', 'manifest')):
        yield from file_inputs(cfg)
    route = cfg.get('eval', {}).get('route_manifest')
    if route:
        from .io.common import load_manifest

        yield route
        for frame in load_manifest(route)['frames']:
            yield frame['path']


def main():
    p = argparse.ArgumentParser(description='Offline reconstruction and Gaussian splatting')
    commands = p.add_subparsers(dest='command', required=True)
    r = commands.add_parser('run')
    r.add_argument('--config', required=True, type=Path)
    r.add_argument('--through', choices=STAGES, default='export')
    r.add_argument('--only', choices=STAGES)
    r.add_argument(
        '--package', type=Path, help='after the export stage, write its scene package (.f2t) to this new file'
    )
    r.add_argument('--events', type=Path, help='write progress events to this file, one JSON object per line')
    ref = commands.add_parser('lidar-reference', help='Build clean global 5 cm Livox reference')
    ref.add_argument('--bag', required=True, type=Path)
    ref.add_argument('--out', required=True, type=Path)
    ref.add_argument('--lidar-topic', default='/livox/lidar')
    ref.add_argument('--odometry-topic', default='/Odometry')
    ref.add_argument('--body-from-lidar', type=Path, help='JSON rigid 4x4 T_BL (LiDAR to body)')
    dist = commands.add_parser('lidar-distance', help='Pooled nearest-reference distances, no alignment')
    dist.add_argument('--cloud', required=True, type=Path)
    dist.add_argument('--reference', required=True, type=Path)
    dist.add_argument('--out', required=True, type=Path)
    for name, text in (
        (
            'lidar-onboard',
            'Delivery package (LIO poses, revisit correction) fused as the onboard export does, scored against the LiDAR reference',
        ),
        (
            'lidar-landing',
            'The same fusion with landing-BA poses (the package onboard_ba, or --poses), scored against the LiDAR reference',
        ),
    ):
        pk = commands.add_parser(name, help=text)
        pk.add_argument('--package', type=Path, help='delivery package folder (manifest.json, poses.npz, cache/)')
        pk.add_argument(
            '--reference', required=True, type=Path, help='reference NPZ from lidar-reference, same recording'
        )
        pk.add_argument('--out', required=True, type=Path, help='result JSON')
        pk.add_argument('--no-revisit', action='store_true', help='skip the revisit correction')
        pk.add_argument(
            '--max-points',
            type=int,
            default=0,
            help='point cap of the evaluated cloud (default 0: every 2 cm voxel, as the export)',
        )
        pk.add_argument('--frames', type=Path, help='.npy/.npz (frame_ids) to keep only these package frames')
        pk.add_argument(
            '--cpu', action='store_true', help='NumPy multiview check, as on the onboard computer (default: GPU)'
        )
        pk.add_argument('--verify-package', action='store_true', help='check every file against manifest hashes first')
        pk.add_argument('--cloud-out', type=Path, help='also write the evaluated cloud (NPZ, points float32)')
        if name == 'lidar-landing':
            pk.add_argument(
                '--run',
                type=Path,
                help='instead of --package: offline recon run (fuse stage done) on the package with landing BA poses',
            )
            pk.add_argument('--poses', type=Path, help='cameras NPZ (frame_ids, c2w) instead of the package onboard_ba')
    times = commands.add_parser('times', help='Recorded wall seconds of runs: stages, pose steps, BA rounds')
    times.add_argument('runs', nargs='+', type=Path, help='run folder, or output folder (its latest.json run)')
    from .reel import cli as reel
    from .scenepkg import cli as package
    from .sim import cli as sim

    reel.register(commands)
    sim.register(commands)
    package.register(commands)
    args = p.parse_args()
    if args.command == 'package':
        sys.exit(package.dispatch(args))
    if args.command == 'times':
        from .pipeline import timings

        print(json.dumps([timings(r) for r in args.runs], indent=1))
        return
    if args.command in ('reel', 'sim'):
        try:
            (reel if args.command == 'reel' else sim).dispatch(args)
        except (ImportError, ValueError, RuntimeError, FileNotFoundError) as exc:
            p.error(str(exc))
        return
    if args.command in ('lidar-onboard', 'lidar-landing'):
        from .evaluation._lidar_outputs import check_outputs, cloud_path, write_json
        from .evaluation.package_eval import evaluate_package

        try:
            check_outputs(args.out, cloud_path(args.cloud_out))
            result = evaluate_package(
                args.package,
                args.reference,
                path=args.command.split('-')[1],
                poses=getattr(args, 'poses', None),
                run=getattr(args, 'run', None),
                revisit=not args.no_revisit,
                max_points=args.max_points,
                frames=args.frames,
                gpu=not args.cpu,
                verify=args.verify_package,
                cloud_out=args.cloud_out,
            )
            write_json(args.out, result)
        except (ImportError, ValueError, RuntimeError, OSError) as exc:
            p.error(str(exc))
        fields = ('path', 'n', 'p50_cm', 'p90_cm', 'within_distance_fraction', 'completeness', 'f_score')
        print(json.dumps({k: result[k] for k in fields}, indent=2))
        return
    if args.command.startswith('lidar-'):
        from .evaluation._lidar_outputs import check_outputs, write_json
        from .evaluation.lidar import build_reference, distances

        try:
            if args.command == 'lidar-reference':
                transform = json.loads(args.body_from_lidar.read_text()) if args.body_from_lidar else None
                result = build_reference(
                    args.bag,
                    args.out,
                    lidar_topic=args.lidar_topic,
                    odometry_topic=args.odometry_topic,
                    body_from_lidar=transform,
                )
            else:
                check_outputs(args.out)
                result = distances(args.cloud, args.reference)
                write_json(args.out, result)
        except (ImportError, ValueError, RuntimeError, OSError) as exc:
            p.error(str(exc))
        print(json.dumps(result, indent=2, allow_nan=False))
        return
    cfg = yaml.safe_load(args.config.read_text())
    base = args.config.resolve().parent
    for key in ('manifest', 'video', 'delivery', 'cameras', 'selection', 'normalization_file', 'body_poses', 'output'):
        if cfg.get(key):
            cfg[key] = str((base / Path(cfg[key]).expanduser()).resolve())
    for section, keys in [
        ('depth', ('cache', 'weights', 'omega_source')),
        ('pose', ('xfeat_source', 'xfeat_weights')),
        ('eval', ('omega_dir', 'route_manifest')),
    ]:
        for key in keys:
            if cfg.get(section, {}).get(key):
                cfg[section][key] = str((base / Path(cfg[section][key]).expanduser()).resolve())
    metric = cfg.get('pose', {}).get('metric', {})
    if isinstance(metric, dict) and isinstance(metric.get('position_track'), str) and metric['position_track'].strip():
        metric['position_track'] = str((base / Path(metric['position_track']).expanduser()).resolve())
    if args.package:
        if (args.only or args.through) != 'export':
            p.error('--package needs the export stage: drop --through, or use --only export')
        if args.package.exists():
            p.error(f'--package {args.package} exists; remove it or choose another file')
    try:
        events = EventLog(args.events, _reserved(args, cfg))
    except (OSError, ValueError, RuntimeError, TypeError, KeyError) as exc:
        p.error(f'--events {args.events}: {exc}')

    def progress(record):
        events(**record)

    try:
        root = run(cfg, args.through, args.only, progress)
        written = None
        if args.package:
            from .scenepkg.writer import build_package

            events('package', state='running', path=str(args.package.resolve()))
            result = build_package(root, args.package)
            files = result['manifest']['files']
            written = str(Path(result['path']).resolve())
            events(
                'package',
                state='done',
                path=written,
                bytes=Path(written).stat().st_size,
                scene_id='GS_' + files['gaussians.ply']['sha256'][:24],
                warnings=[w['code'] for w in result['manifest']['warnings']],
            )
        events('finished', ok=True, run=str(Path(root).resolve()) if root else None, package=written)
    except BaseException as exc:
        events('finished', ok=False, error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        events.close()
    print(root)


if __name__ == '__main__':
    main()
