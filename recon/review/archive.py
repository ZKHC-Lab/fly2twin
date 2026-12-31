# SPDX-License-Identifier: Apache-2.0
"""Read per-view evidence, check it against recorded counts and build a file:// report."""

import base64
import csv
import json
import os
from urllib.parse import quote

import numpy as np

from .page import TEMPLATE

MODES = ('forward', 'side', 'turn', 'back')


def masks(bits):
    """The archive packs five boolean predicates, not probabilities or ground truth."""
    import cv2

    opaque, direction, depth, confident, color = bits

    def majority(m):
        # Count actual neighbours only; a corner requires 3 of 4, not 5 of 9.
        votes = cv2.boxFilter(m.astype('float32') * 2 - 1, -1, (3, 3), normalize=False, borderType=cv2.BORDER_CONSTANT)
        return opaque & (votes > 0)

    return majority(direction & (depth | color)), majority(depth & confident & color)


def intervals(rows):
    """Runs of adjacent sampled positions, including isolated warnings, by direction."""
    result = []
    for i, row in enumerate(rows):
        if row['graded'] >= 0.8:
            continue
        if result and result[-1]['end'] == i - 1 and row['n'] - rows[i - 1]['n'] == row['step']:
            result[-1]['end'] = i
        else:
            result.append(dict(start=i, end=i))
    return result


def table(path, rows, columns=None):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=columns or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def records(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def _url(path, out):
    # Prefix a relative path so even a filename containing ':' is never a URL scheme.
    return './' + quote(os.path.relpath(path.resolve(strict=True), out))


def _image(base, row, out):
    import cv2

    raw = base.with_suffix('.jpg')
    archive = base.with_name(base.name + '_e.npz')
    png = base.with_name(base.name + '_m.png')
    if not (raw.exists() or archive.exists() or png.exists()):
        return  # A statistics-only position; do not borrow another frame's render.
    with np.load(archive, allow_pickle=False) as data:
        bits = np.unpackbits(data['evidence'], axis=2).astype(bool)
    graded, strict = masks(bits)
    if (strict & ~graded).any() or any(
        abs(row[k] - m.mean()) > 1e-6 for k, m in [('graded', graded), ('strict', strict)]
    ):
        raise ValueError(f'Inconsistent evidence or area: {archive}')
    if png.exists():
        # The earlier RGB archive stores graded in R and strict in B. OpenCV reads BGR.
        a = cv2.imread(str(png))
        if a is None or not np.array_equal(a[..., 2] > 0, graded) or not np.array_equal(a[..., 0] > 0, strict):
            raise ValueError(f'Inconsistent archived mask: {png}')
    # Inline the state image; a canvas cannot read pixels from sibling file:// URLs.
    ok, encoded = cv2.imencode('.png', graded.astype('uint8') * 127 + strict.astype('uint8') * 128)
    if not ok:
        raise ValueError(f'Cannot encode state map: {archive}')
    row.update(raw=_url(raw, out), mask='data:image/png;base64,' + base64.b64encode(encoded).decode())


def load_route(folder, out, originals):
    source = folder / 'sources.csv'
    refs = {} if not source.exists() else {int(r['frame']): source.parent / r['path'] for r in records(source)}
    rows = records(folder / 'graded.csv')
    if not rows or len({r['route'] for r in rows}) != 1:
        raise ValueError(f'Expected exactly one route: {folder}')
    name = rows[0]['route']
    info = originals.get(name, {})
    views = {}
    for r in rows:
        n, mode, frame = int(r['n']), r['mode'], int(r['frame'])
        graded, strict, seconds = map(float, (r['graded'], r['strict'], r['seconds']))
        if mode not in MODES or not 0 <= strict <= graded <= 1 or not np.isfinite(seconds) or n < 0:
            raise ValueError(f'Invalid position or coverage: {folder} #{n}')
        step = int(r.get('step', 1 if mode == 'forward' else 5))
        row = dict(n=n, frame=frame, seconds=seconds, graded=graded, strict=strict, step=step)
        path = info.get('paths', {}).get(frame, refs.get(frame, folder / f'{n:03d}_reference.jpg'))
        if path.is_file():
            row['ref'] = _url(path, out)
        _image(folder / f'{n:03d}_{mode}', row, out)
        views.setdefault(mode, []).append(row)
    if not any('raw' in r for items in views.values() for r in items):
        raise ValueError(f'No reviewable views: {folder}')
    result = {}
    for mode, items in views.items():
        items.sort(key=lambda r: r['n'])
        if len({r['n'] for r in items}) != len(items) or any(r['step'] <= 0 for r in items):
            raise ValueError(f'Duplicate position or invalid step: {folder} {mode}')
        result[mode] = dict(rows=items, alerts=intervals(items))
    video = _url(info['video'], out) if info.get('video') else None
    return dict(
        name=name, label=info.get('label', name), simulation=info.get('simulation', False), video=video, views=result
    )


def build_page(folders, out, originals=None):
    routes = [load_route(folder, out, originals or {}) for folder in folders]
    summary, alerts = [], []
    for route in routes:
        for mode, view in route['views'].items():
            rows = view['rows']
            g, s = np.mean([[r['graded'], r['strict']] for r in rows], axis=0)
            summary.append(
                dict(
                    route=route['name'],
                    mode=mode,
                    samples=len(rows),
                    images=sum('raw' in r for r in rows),
                    reliable=s,
                    weak=g - s,
                    unknown=1 - g,
                    warnings=sum(r['graded'] < 0.8 for r in rows),
                )
            )
            for span in view['alerts']:
                group = rows[span['start'] : span['end'] + 1]
                a, b = group[0], group[-1]
                times = ('', '') if route['simulation'] else (a['seconds'], b['seconds'])
                alerts.append(
                    [
                        route['name'],
                        mode,
                        a['frame'],
                        b['frame'],
                        *times,
                        len(group),
                        min(r['graded'] for r in group),
                        sum('raw' in r for r in group),
                    ]
                )
    table(out / 'summary.csv', summary)
    columns = ['route', 'mode', 'first_frame', 'last_frame', 'start_s', 'end_s', 'samples', 'min_visible', 'images']
    table(out / 'retake.csv', [dict(zip(columns, a)) for a in alerts], columns)
    payload = json.dumps(routes, ensure_ascii=False, allow_nan=False, separators=(',', ':')).replace('<', r'\u003c')
    (out / 'index.html').write_text(TEMPLATE.replace('@@ROUTES@@', payload), encoding='utf-8')
    return summary
