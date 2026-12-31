# SPDX-License-Identifier: Apache-2.0
"""A single global similarity per route, with a separate veto by unseen cameras."""

from dataclasses import dataclass

import numpy as np


@dataclass
class Similarity:
    scale: float
    R: np.ndarray
    t: np.ndarray

    def apply(self, xyz):
        return self.scale * (xyz @ self.R.T) + self.t

    def cameras(self, poses):
        out = poses.astype(float).copy()
        out[:, :3, :3] = self.R @ poses[:, :3, :3]
        out[:, :3, 3] = self.apply(poses[:, :3, 3])
        return out

    def record(self):
        return dict(scale=float(self.scale), R=self.R.tolist(), t=self.t.tolist())


def fit(src, ref, weights):
    """Weighted absolute orientation; three collinear points cannot fix rotation."""
    weights = weights / weights.sum()
    x, y = weights @ src, weights @ ref
    a, b = src - x, ref - y
    u, d, vt = np.linalg.svd((b * weights[:, None]).T @ a)
    if d[1] <= max(1e-10, 1e-5 * d[0]):
        return None
    sign = np.sign(np.linalg.det(u @ vt))
    u[:, 2] *= sign
    R = u @ vt
    s = (d[0] + d[1] + sign * d[2]) / (weights @ (a * a).sum(1))
    if not 0.25 <= s <= 4.0:
        return None
    return Similarity(s, R, y - s * (R @ x))


def _pairs(rows):
    """Choose disjoint cameras by appearance alone, before looking at residuals."""
    if not len(rows):
        return []
    keys = rows[:, 1:3]
    ordered = rows[np.lexsort((keys[:, 1], keys[:, 0]))]
    cuts = np.flatnonzero((np.diff(ordered[:, 1:3], axis=0) != 0).any(1)) + 1
    selected, a, b = [], set(), set()
    for pair in sorted(np.split(ordered, cuts), key=len, reverse=True):
        i, j = pair[0, 1:3]
        if len(pair) >= 12 and i not in a and j not in b:
            selected.append(pair[np.argsort(-pair[:, 9])[:64]])
            a.add(i)
            b.add(j)
    return selected


def _world(route, ids, pixels):
    K, T = route.K[ids], route.poses[ids]
    uv1 = np.column_stack([pixels[:, :2], np.ones(len(ids))])
    rays = (np.linalg.inv(K) @ uv1[:, :, None])[:, :, 0]
    return T[:, :3, 3] + (T[:, :3, :3] @ rays[:, :, None])[:, :, 0] * pixels[:, 2:3]


def _project(route, ids, xyz, uv):
    T = route.poses[ids]
    cam = T[:, :3, :3].transpose(0, 2, 1) @ (xyz - T[:, :3, 3])[:, :, None]
    xy = (route.K[ids] @ cam)[:, :, 0]
    projected = xy[:, :2] / np.maximum(1.0e-9, xy[:, 2:])
    return np.where(xy[:, 2] > 0, np.linalg.norm(projected - uv, axis=1), np.inf)


def _pixel_summary(px):
    finite = np.isfinite(px)
    return dict(median_px=float(np.median(px[finite])) if finite.any() else None, behind_camera=int((~finite).sum()))


class Observations:
    def __init__(self, a, b, pairs):
        self.a, self.b = a, b
        self.rows = rows = np.concatenate(pairs)
        self.i, self.j = rows[:, 1:3].astype(int).T
        self.ref = _world(a, self.i, rows[:, 3:6])
        self.src = _world(b, self.j, rows[:, 6:9])
        self.limit = np.clip(0.06 * rows[:, 5], 0.08, 0.5)
        self.weight = np.repeat([1 / len(p) for p in pairs], [len(p) for p in pairs])
        self.offsets = np.cumsum([0] + list(map(len, pairs)))

    def error(self, transform):
        return np.linalg.norm(transform.apply(self.src) - self.ref, axis=1)

    def solve(self):
        # Draw triples across views; score truncated error with equal mass per pair.
        rng = np.random.default_rng(42)
        best, loss = None, np.inf
        for triple in rng.integers(len(self.src), size=(512, 3)):
            t = fit(self.src[triple], self.ref[triple], np.ones(3))
            if t is None:
                continue
            candidate = self.weight @ np.minimum((self.error(t) / self.limit) ** 2, 1.0)
            if candidate < loss:
                best, loss = t, candidate
        for _ in range(5):
            if best is None:
                break
            ok = self.error(best) <= self.limit
            if ok.sum() < 12:
                return None
            best = fit(self.src[ok], self.ref[ok], self.weight[ok] / self.limit[ok] ** 2)
        return best

    def verify(self, t):
        d = self.error(t)
        fwd = _project(self.a, self.i, t.apply(self.src), self.rows[:, 3:5])
        rev = _project(self.b, self.j, (self.ref - t.t) @ t.R / t.scale, self.rows[:, 6:8])
        px = np.maximum(fwd, rev)
        ok = (d <= self.limit) & (px <= 6.0)
        places, details = [], []
        for start, stop in zip(self.offsets, self.offsets[1:]):
            i, j = int(self.i[start]), int(self.j[start])
            count = int(ok[start:stop].sum())
            passed = count >= 8 and count * 2 >= stop - start
            if passed:
                a = self.a.poses[i, :3, 3]
                b = t.apply(self.b.poses[j, :3, 3])
                if all(min(np.linalg.norm(a - x), np.linalg.norm(b - y)) >= 1 for x, y in places):
                    places.append((a, b))
            details.append(
                dict(
                    ref=i,
                    src=j,
                    matches=int(stop - start),
                    inliers=count,
                    **_pixel_summary(px[start:stop]),
                    median_distance=float(np.median(d[start:stop])),
                    passed=bool(passed),
                )
            )
        good = sum(p['passed'] for p in details)
        return dict(
            pairs=len(details),
            passing=good,
            places=len(places),
            matches=len(d),
            inliers=int(ok.sum()),
            **_pixel_summary(px),
            median_distance=float(np.median(d)),
            details=details,
            passed=len(places) >= 3 and good * 2 >= len(details) and int(ok.sum()) * 2 >= len(d),
        )


def _check_extent(route, pairs, key):
    """Several nearby checks can all come from a single doorway on a much longer route."""
    centers = route.poses[:, :3, 3]
    used = centers[route.train & route.usable]
    checked = centers[[p[key] for p in pairs if p['passed']]]
    span = 2 * np.percentile(np.linalg.norm(used - used.mean(axis=0), axis=1), 90)
    baseline = max(float(np.linalg.norm(checked - x, axis=1).max()) for x in checked)
    return float(baseline / span) if span > 0 else 0.0


def register(a, b, rows):
    """Map b to a. No usable transform is returned for a rejected candidate."""
    train, held = rows[rows[:, 0] == 0], rows[rows[:, 0] == 1]
    if any(np.intersect1d(train[:, col], held[:, col]).size for col in (1, 2)):
        raise ValueError('Fit and check cameras must be disjoint on both routes')
    fit_pairs, checks = _pairs(train), _pairs(held)
    report = dict(accepted=False, fit_pairs=len(fit_pairs), check_pairs=len(checks))

    def rejected(reason):
        # Preserve the evidence for inspection even when no transform could be scored.
        for name, pairs in [('fit_candidates', fit_pairs), ('check_candidates', checks)]:
            report[name] = [dict(ref=int(p[0, 1]), src=int(p[0, 2]), matches=len(p)) for p in pairs]
        return None, dict(report, reason=reason)

    if len(fit_pairs) < 3:
        return rejected('insufficient fit matches')
    obs = Observations(a, b, fit_pairs)
    t = obs.solve()
    if t is None:
        return rejected('no stable similarity')
    report['fit'] = obs.verify(t)
    if checks:
        report['check'] = Observations(a, b, checks).verify(t)
    if not report['fit']['passed']:
        return None, dict(report, reason='inconsistent fit or insufficient spatial spread')
    if len(checks) < 3 or not report['check']['passed']:
        return None, dict(report, reason='independent camera check failed')
    details = report['check']['details']
    extent = report['check_extent'] = {key: _check_extent(route, details, key) for route, key in [(a, 'ref'), (b, 'src')]}
    if min(extent.values()) < 0.25:
        return None, dict(report, reason='check cameras cover only a local part of the route')
    return t, dict(report, accepted=True, source_to_reference=t.record())
