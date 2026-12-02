# SPDX-License-Identifier: Apache-2.0
"""The seven supported reel operations. GPU imports are local to rendering operations."""

from pathlib import Path

from .common import dump, resolve, specification


def shot(spec, out, *, preview=False, only=None):
    """Render a shot specification; return per-shot audits. See docs/REEL.md."""
    import cv2
    import numpy as np
    from recon.io.scene import load_scene
    from . import path as P, render as R
    from .coverage import Coverage, stats
    from .grade import grade
    from .templates import make

    cfg, base = specification(spec)
    sc = load_scene(resolve(base, cfg['scene']))
    cov = Coverage(sc)
    splats = cov.splats
    w, h = (640, 360) if preview else (cfg.get('width', 1920), cfg.get('height', 1080))
    fps = cfg.get('fps', 30)
    out = Path(out)
    results = {}
    points = None
    for entry in cfg['shots']:
        if only and entry['name'] not in only:
            continue
        s = dict(entry)
        if 'template' in s:
            s = dict(make(sc, dict(s['template'], name=s['name'])), **{k: v for k, v in s.items() if k != 'template'})
        name = s['name']
        if Path(name).name != name or name in ('.', '..'):
            raise ValueError('Shot name must be one directory component')
        path = P.Shot(name, s['keys'], speed=s.get('speed', 0.5), ease=s.get('ease', 1.2), fps=fps)
        t, pos, look = P.sample(path, sc.world_up)
        poses = P.c2w(pos, look, sc.world_up).astype(np.float32)
        motion = P.check(t, pos, look, fps, sc.world_up)
        K, hfov = R.intrinsics(sc, w, h, s.get('hfov_deg'))
        Kc = R.intrinsics(sc, sc.width, sc.height, s.get('hfov_deg'))[0]
        mode = s.get('mode', 'gs')
        if mode not in ('gs', 'points', 'match', 'dissolve'):
            raise ValueError(f'Unknown render mode: {mode}')
        if mode != 'gs':
            pts, rgb = sc.points()
            points = R.point_splats(dict(points=pts, colors=rgb), sc, s.get('point_size', 0.012))
        bg = s.get('background', cfg.get('background', [0.055, 0.067, 0.086]))
        d = out / name
        d.mkdir(parents=True, exist_ok=True)
        audit, tiles = [], []
        # Optional sparse selection is useful for bounded regression without changing the path timing.
        indices = s.get('frames', list(range(0, len(t), 3 if preview else 1)))
        for i in indices:
            ti = t[i]
            if mode == 'points' or (mode == 'match' and ti < s['cut_s']):
                rgb = R.draw(points, poses[i], K, w, h, degree=0, bg=bg)
            elif mode == 'dissolve' and ti < s['cut_s'] + s.get('fade_s', 0.6):
                a = np.clip((ti - s['cut_s']) / s.get('fade_s', 0.6), 0, 1)
                rgb = (1 - a) * R.draw(points, poses[i], K, w, h, degree=0, bg=bg) + a * R.draw(
                    splats, poses[i], K, w, h
                )
            else:
                rgb = R.draw(splats, poses[i], K, w, h)
            img = grade((rgb * 255).round().astype(np.uint8), s.get('grade', cfg.get('grade')))
            cv2.imwrite(str(d / f'{i:05d}.jpg'), cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
            if i % 10 == 0 or (preview and i % 9 == 0) or not audit:
                st = stats(cov.frame(poses[i], Kc, sc.width, sc.height)[0])
                audit.append(dict(frame=i, t=float(ti), tier=R.tier(st), **st))
            if i % fps == 0 or not tiles:
                tiles.append((img, f'{ti:.1f}s {audit[-1]["tier"]}'))
        counts = {k: sum(x['tier'] == k for x in audit) for k in 'ABC'}
        result = dict(
            shot=s,
            motion=motion,
            motion_ok=P.limits_ok(motion),
            hfov_deg=hfov,
            tiers=counts,
            frames=len(t),
            rendered_frames=len(indices),
            audit=audit,
        )
        dump(d / 'audit.json', result)
        contact(tiles, out / f'{name}_contact.jpg')
        results[name] = result
    return results


def contact(tiles, out, columns=5):
    import cv2
    import numpy as np

    if not tiles:
        return
    rows = []
    for img, label in tiles:
        im = cv2.cvtColor(cv2.resize(img, (384, 216)), cv2.COLOR_RGB2BGR)
        bar = np.full((24, 384, 3), 255, np.uint8)
        cv2.putText(bar, label, (4, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
        rows.append(np.vstack([im, bar]))
    while len(rows) % columns:
        rows.append(np.full_like(rows[0], 255))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(
        str(out),
        np.vstack([np.hstack(rows[i : i + columns]) for i in range(0, len(rows), columns)]),
        [cv2.IMWRITE_JPEG_QUALITY, 88],
    )


def search(scene, templates, out, *, step=6, min_score=0.9):
    """Search hero cameras, accepting only sampled paths without C and score >= min_score."""
    import numpy as np
    from recon.io.scene import load_scene
    from . import render as R, path as P
    from .coverage import Coverage
    from .templates import make
    from ._search import evaluate

    if step < 1 or not 0 <= min_score <= 1:
        raise ValueError('step must be positive and min_score in [0,1]')
    specs, _ = specification(templates)
    sc = load_scene(scene)
    cov = Coverage(sc)
    K = R.intrinsics(sc, sc.width, sc.height)[0]
    result, tiles = {}, []
    for spec in specs:
        candidates = []
        for hero in range(0, len(sc.train_c2w), step):
            s = make(sc, dict(spec, hero=hero))
            r = evaluate(sc, cov, s, K)
            if r is not None and r['C'] == 0 and r['score'] >= min_score:
                candidates.append(dict(hero=hero, **r))
        candidates.sort(key=lambda c: -c['score'])
        result[spec['name']] = dict(spec=spec, best=candidates, tried=len(range(0, len(sc.train_c2w), step)))
        for cand in candidates[:6]:
            s = make(sc, dict(spec, hero=cand['hero']))
            t, pos, look = P.sample(P.Shot('x', s['keys'], s['speed'], s['ease']), sc.world_up)
            poses = P.c2w(pos, look, sc.world_up).astype(np.float32)
            for i in (0, len(t) // 2, len(t) - 1):
                rgb = R.draw(cov.splats, poses[i], R.intrinsics(sc, 384, 216)[0], 384, 216)
                tiles.append(((rgb * 255).round().astype(np.uint8), f'{spec["name"]} hero {cand["hero"]} {i}'))
    dump(out, result)
    contact(tiles, Path(out).with_suffix('.jpg'), columns=3)
    return result


OFFPATH = (
    dict(name='side', type='truck', length=1.0),  # 0.5 m to either side of the start camera, looking level along its heading
    dict(name='back', type='push', back=1.0, forward=0.0),  # from 1 m behind the start camera forward to it
    dict(name='up', type='crane', forward=0.0, rise=0.5, drop=0.1),  # 0.5 m up, tilting down to 21 deg (limit 25)
    dict(name='turn', type='pan', a0=-30, a1=30),  # in place, 30 deg to either side
    dict(name='orbit', type='arc', a0=-30, a1=30),  # around the point 2 m ahead, 30 deg to either side
)


def tally(rows):
    """Per departure: starts tried, starts rejected (motion limits, or a start camera looking straight up or down),
    tier shares over the audited frames, and the share of the remaining starts with no audited frame in tier C."""
    out = {}
    for name in dict.fromkeys(r['departure'] for r in rows):
        mine = [r for r in rows if r['departure'] == name]
        kept = [r for r in mine if r['A'] is not None]
        frames = sum(r['A'] + r['B'] + r['C'] for r in kept)
        out[name] = dict(
            tried=len(mine),
            rejected=len(mine) - len(kept),
            **{k: (sum(r[k] for r in kept) / frames if frames else None) for k in 'ABC'},
            without_C=(sum(r['C'] == 0 for r in kept) / len(kept) if kept else None),
        )
    return out


def offpath(scene, out, *, step=None):
    """How the scene holds up off the capture path: the OFFPATH departures from evenly spaced training cameras.

    Each path is sampled and audited as in `search` (30 fps, every 10th frame, the same motion limits); `step` is the
    spacing of the start cameras (default: min(training cameras, 40) evenly spaced starts). Each start is audited
    with its own camera's lens. The departures look level along the start camera's heading
    (the templates' convention), not along its own pitch. Writes OUT (a .json: per-start rows and `tally`) and a
    contact sheet beside it with the middle frame of the three best and three worst starts of each departure.
    """
    import numpy as np
    from recon.io.scene import load_scene
    from . import render as R, path as P
    from .coverage import Coverage
    from .templates import make
    from ._search import evaluate

    if Path(out).suffix != '.json':
        raise ValueError('offpath writes JSON: give an output path ending in .json (the contact sheet goes beside it)')
    sc = load_scene(scene)
    if step is not None and step < 1:
        raise ValueError('step must be positive')
    n = len(sc.train_c2w)
    starts = range(0, n, step) if step else np.unique(np.linspace(0, n - 1, min(n, 40)).round().astype(int))
    up = sc.world_up / np.linalg.norm(sc.world_up)

    def lens(k, w, h):  # a start camera's own intrinsics at (w, h), pixel centres kept
        sx, sy = w / sc.width, h / sc.height
        return np.array([[k[0, 0] * sx, 0, (k[0, 2] + 0.5) * sx - 0.5], [0, k[1, 1] * sy, (k[1, 2] + 0.5) * sy - 0.5], [0, 0, 1]], np.float32)
    cov = Coverage(sc)
    rows, tiles = [], []
    for spec in OFFPATH:
        mine = []
        for hero in (int(i) for i in starts):
            forward = sc.train_c2w[hero, :3, 2]
            if np.linalg.norm(forward - up * (forward @ up)) < 1e-3:
                r = dict(score=None, A=None, B=None, C=None, rejected='start camera looks straight up or down')
            else:
                r = evaluate(sc, cov, make(sc, dict(spec, hero=hero)), sc.train_K[hero]) or dict(
                    score=None, A=None, B=None, C=None, rejected='motion limits'
                )
            mine.append(dict(departure=spec['name'], hero=hero, frame=int(sc.train_ids[hero]), **r))
        rows += mine
        ranked = sorted((r for r in mine if r['score'] is not None), key=lambda r: r['score'])
        for r in ranked[:3] + ranked[-3:] if len(ranked) > 6 else ranked:
            s = make(sc, dict(spec, hero=r['hero']))
            t, pos, look = P.sample(P.Shot('x', s['keys'], s['speed'], s['ease']), sc.world_up)
            pose = P.c2w(pos, look, sc.world_up).astype(np.float32)[len(t) // 2]
            rgb = R.draw(cov.splats, pose, lens(sc.train_K[r['hero']], 384, 216), 384, 216)
            tiles.append(((rgb * 255).round().astype(np.uint8), f"{spec['name']} frame {r['frame']} A{r['A']} B{r['B']} C{r['C']}"))
    result = dict(step=step, starts=[int(i) for i in starts], departures=list(OFFPATH), tally=tally(rows), rows=rows)
    dump(out, result)
    if not tiles:
        Path(out).with_suffix('.jpg').unlink(missing_ok=True)  # no stale sheet when no start is usable
    contact(tiles, Path(out).with_suffix('.jpg'), columns=6)
    return result['tally']


def growth(
    scene,
    out,
    *,
    start_frac=0.0,
    grow_s=5.3,
    dissolve_s=2.8,
    height=4.5,
    back=6.5,
    orbit_deg=40.0,
    trail_smooth=0.0,
    stable=False,
    point_size=0.012,
    grade=None,
    background=(0.055, 0.067, 0.086),
    trail_gain=1.0,
    width=1920,
    fps=30,
    frames=None,
):
    """Render first-visible cloud growth. dissolve_s holds the final cloud while the trail fades."""
    from ._growth import run

    return run(
        scene,
        out,
        start_frac=start_frac,
        grow_s=grow_s,
        dissolve_s=dissolve_s,
        height=height,
        back=back,
        orbit_deg=orbit_deg,
        trail_smooth=trail_smooth,
        stable=stable,
        point_size=point_size,
        grade_params=grade,
        background=background,
        trail_gain=trail_gain,
        width=width,
        fps=fps,
        frames=frames,
    )


def card(kind, out, **options):
    """Write a 1920x1080 RGBA card; kind-specific keywords are documented in REEL.md."""
    from . import cards

    if kind not in ('headline', 'title', 'label', 'number', 'endcard'):
        raise ValueError(f'Unknown card kind: {kind}')
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    getattr(cards, kind)(out=out, **options)
    return str(out)


def cut(storyboard, out):
    """Compose a user-slot storyboard to H.264/AAC and write its actual timeline JSON."""
    from .assemble import encode, timeline

    cfg, base = specification(storyboard)
    edl = timeline(cfg)
    for c in edl['clips']:
        for key in ('src', 'a', 'b'):
            if key in c:
                c[key] = resolve(base, c[key])
        for overlay in c.get('overlays', []):
            overlay['png'] = resolve(base, overlay['png'])
    if edl.get('music'):
        edl['music']['file'] = resolve(base, edl['music']['file'])
    return encode(edl, out)


def beats(music):
    """Return BPM, first beat, beat grid and per-second RMS loudness."""
    from ._beats import analyse

    return analyse(str(music))
