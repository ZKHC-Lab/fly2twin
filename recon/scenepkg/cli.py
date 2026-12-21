# SPDX-License-Identifier: Apache-2.0
"""recon package build | verify | info. Each prints one JSON object; exit status 0 ok, 1 failed, 2 usage."""

import json
from pathlib import Path


def register(commands):
    p = commands.add_parser('package', help='Scene package (.f2t) for simulators and other platforms')
    sub = p.add_subparsers(dest='package_command', required=True)
    b = sub.add_parser('build', help='Write the scene package of a recon export')
    b.add_argument('source', type=Path, help='export folder, run folder, or output folder (its latest.json run)')
    b.add_argument('--out', '-o', required=True, type=Path, help='package file to write, e.g. office.f2t')
    b.add_argument('--name', help='scene name for the importer (default: export.name, else the output folder name)')
    b.add_argument('--no-cloud', action='store_true', help='leave out cloud.ply')
    b.add_argument('--no-thumbnail', action='store_true', help='leave out thumbnail.jpg')
    b.add_argument('--overwrite', action='store_true', help='replace an existing package file')
    for name, text in (('verify', 'every check including SHA-256'), ('info', 'manifest summary, no hashing')):
        sub.add_parser(name, help=text).add_argument('package', type=Path)


def dispatch(args):
    """Run one `recon package` command and return its exit status."""
    from . import reader

    if args.package_command != 'build':
        return reader.main([args.package_command, str(args.package)])
    from .writer import build_package

    try:
        result = build_package(
            args.source,
            args.out,
            name=args.name,
            cloud=not args.no_cloud,
            thumbnail=not args.no_thumbnail,
            overwrite=args.overwrite,
        )
        with reader.open_package(result['path']) as package:
            summary = dict(ok=True, **package.summary(), notes=result['notes'])
    except reader.PackageError as error:
        summary = dict(ok=False, code=error.code, message=error.message)
    except (ValueError, KeyError, OSError, RuntimeError) as error:
        summary = dict(ok=False, code='build_failed', message=f'{type(error).__name__}: {error}')
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    return 0 if summary['ok'] else 1
