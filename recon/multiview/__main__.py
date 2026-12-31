# SPDX-License-Identifier: Apache-2.0
"""Register every package to the first. Never fuse a partially registered set."""

import argparse
from pathlib import Path

import numpy as np

from recon.io.common import dump
from .joint import reconstruct
from .matches import extractor, features, load_route, match
from .registration import Similarity, register


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('packages', type=Path, nargs='+', help='reference first, then sources')
    parser.add_argument('--weights', type=Path, required=True, help='local XFeat weights')
    parser.add_argument('--out', type=Path, required=True, help='new directory')
    parser.add_argument('--views', type=int, default=108, help='registration views per package')
    parser.add_argument('--segment', type=float, nargs=2, action='append', metavar=('START', 'END'),
                        help='inclusive time interval in seconds; repeat once per package in order')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--fuse', action='store_true', help='build joint geometry and trainer inputs')
    mode.add_argument('--train-steps', type=int, help='also train one joint Gaussian model')
    args = parser.parse_args(argv)
    roots = [p.resolve() for p in args.packages]
    if len(roots) < 2 or len(set(roots)) != len(roots):
        parser.error('supply two or more distinct packages')
    if args.train_steps is not None and args.train_steps < 1:
        parser.error('--train-steps must be positive')
    if args.out.exists():
        parser.error('output must be new')
    routes = [load_route(path) for path in roots]
    if args.segment:
        if len(args.segment) != len(routes):
            parser.error('provide exactly one --segment START END per package or omit all')
        routes = [route.segment(*span) for route, span in zip(routes, args.segment)]
    sampled = [r.sample(args.views) for r in routes]
    model = extractor(args.weights)
    ref = features(model, routes[0], sampled[0])
    transforms = [Similarity(1.0, np.eye(3), np.zeros(3))]
    reports = []
    for route, indices in zip(routes[1:], sampled[1:]):
        rows = match(ref, features(model, route, indices))
        transform, report = register(routes[0], route, rows)
        transforms.append(transform)
        reports.append(report)
    del ref, model
    accepted = all(t is not None for t in transforms)
    args.out.mkdir(parents=True)
    dump(
        args.out / 'registration.json',
        dict(accepted=accepted, packages=list(map(str, roots)), segments_s=args.segment,
             samples=[x.tolist() for x in sampled], pairs=reports),
    )
    if not accepted:
        print('Registration rejected; see registration.json. No reconstruction written.')
        return 2
    if args.fuse or args.train_steps is not None:
        reconstruct(args.out, routes, transforms, args.train_steps)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
