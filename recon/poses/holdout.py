# SPDX-License-Identifier: Apache-2.0
"""Check a landing BA on direct matches excluded from the solver, not on unseen images."""

import shutil

import numpy as np

from recon.io.common import dump
from .database import MAX_IMAGE_ID


def reserved_pairs(count):
    return [(i, i + 1) for i in range(0, count - 1, 4)]


def reserve(image_ids, sift_keys, xfeat_keys, raw, verified, dense):
    """Remove both sources before merging the training graph. Preserve manifest order."""
    samples = []
    for i, j in reserved_pairs(len(image_ids)):
        a, b = image_ids[i], image_ids[j]
        key = min(a, b) * MAX_IMAGE_ID + max(a, b)
        raw.pop(key, None)
        for source, matches, points in [('sift', verified, sift_keys), ('xfeat', dense, xfeat_keys)]:
            ids = matches.pop(key, None)
            if ids is None or len(ids) < 8:
                continue
            if a > b:
                ids = ids[:, ::-1]
            xy = np.column_stack((points[a][ids[:, 0]], points[b][ids[:, 1]])).astype(float)
            if source == 'sift':
                xy -= .5  # COLMAP pixel corners -> image pixel centres
            samples.append((i, j, source, xy))
    return samples


def _median(poses, inv_k, i, j, xy):
    rot = poses[j, :3, :3].T
    t = rot @ (poses[i, :3, 3] - poses[j, :3, 3])
    length = np.linalg.norm(t)
    if length < 1e-6:
        return None
    x, y, z = t / length
    skew = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
    F = inv_k[j].T @ skew @ rot @ poses[i, :3, :3] @ inv_k[i]
    a = np.column_stack((xy[:, :2], np.ones(len(xy))))
    b = np.column_stack((xy[:, 2:], np.ones(len(xy))))
    u, v = a @ F.T, b @ F
    norm = np.sqrt(np.sum(u[:, :2] ** 2 + v[:, :2] ** 2, axis=1))
    if not np.all(norm > 1e-12):
        return None
    error = np.abs(np.sum(b * u, axis=1)) / norm
    return float(np.median(error)) if np.isfinite(error).all() else None


def frame_disagreement(before, after):
    """Diagnostic only: global rotation to match input axes, not an absolute reference.

    Fitting directions around a nearly straight path can tilt an entire scene
    while moving its centres very little. Do not use this fit to rotate the map.
    """
    cross = (before[:, :3, :3] @ after[:, :3, :3].transpose(0, 2, 1)).sum(0)
    u, _, vt = np.linalg.svd(cross)
    rot = u @ np.diag([1., 1., np.linalg.det(u @ vt)]) @ vt
    xyz = after[:, :3, 3]
    shift = before[:, :3, 3].mean(0) - rot @ xyz.mean(0)
    displacement = xyz @ rot.T + shift - xyz
    angle = np.arccos(np.clip((np.trace(rot) - 1.) / 2., -1., 1.))
    return dict(input_axes_rotation_deg=float(np.degrees(angle)),
                implied_center_shift_rms_m=float(np.sqrt(np.mean(np.sum(displacement ** 2, axis=1)))),
                absolute_frame_verified=False)


def evaluate(data, candidate, samples):
    before, after = data['c2w'], candidate['c2w']
    if not np.array_equal(data['frame_ids'], candidate['frame_ids']) or after.shape != before.shape:
        raise ValueError('BA candidate does not match input frame order or shape')
    if not np.isfinite(after).all():
        raise ValueError('Non-finite BA candidate')
    inv_k = np.linalg.inv(data['K'])
    planned = len(reserved_pairs(len(before)))
    minimum = max(8, (planned + 1) // 2)
    sources = {}
    for name in ('sift', 'xfeat'):
        rows = []
        for i, j, source, xy in samples:
            if source != name:
                continue
            old, new = (_median(p, inv_k, i, j, xy) for p in (before, after))
            if old is not None and new is not None:
                rows.append(dict(pair=[i, j], matches=len(xy), input_px=old, ba_px=new))
        old = float(np.median([r['input_px'] for r in rows])) if rows else None
        new = float(np.median([r['ba_px'] for r in rows])) if rows else None
        wins = sum(r['ba_px'] < r['input_px'] for r in rows)
        reason = 'accepted'
        if len(rows) < minimum:
            reason = 'insufficient_pairs'
        elif new >= old or wins * 2 <= len(rows):
            reason = 'no_consistent_gain'
        sources[name] = dict(reason=reason, usable=len(rows), improved=wins, input_px=old, ba_px=new, pairs=rows)
    accepted = all(r['reason'] == 'accepted' for r in sources.values())
    return dict(accepted=accepted, selected='ba' if accepted else 'input', planned=planned,
                minimum=minimum, sources=sources, frame_disagreement=frame_disagreement(before, after))


def select(data, out, samples):
    """Publish just one consistent set of poses, retaining the candidate for diagnostics."""
    path = out / 'candidate/cameras.npz'
    with np.load(path, allow_pickle=False) as candidate:
        verdict = evaluate(data, candidate, samples)
    dump(out / 'holdout.json', verdict)
    if verdict['accepted']:
        shutil.copyfile(path, out / 'cameras.npz')
    else:
        # Never attach rejected sparse points or observation counts to the input trajectory.
        np.savez(out / 'cameras.npz', **{k: data[k] for k in ('frame_ids', 'timestamp_ns', 'c2w', 'K', 'blur')})
    return dict(accepted=verdict['accepted'], selected=verdict['selected'],
                frame_disagreement=verdict['frame_disagreement'],
                reasons={k: v['reason'] for k, v in verdict['sources'].items()})
