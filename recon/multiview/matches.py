# SPDX-License-Identifier: Apache-2.0
"""Phone RGB-D packages and disjoint fit/check XFeat matches."""

import csv
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np


@dataclass
class Route:
    root: Path
    rows: list
    K: np.ndarray
    poses: np.ndarray
    train: np.ndarray
    usable: np.ndarray
    depth_scale: float = 1.0

    def segment(self, start, end):
        """Restrict fitting, checking and all downstream work, keeping original package row numbers."""
        if not 0 <= start < end < float('inf'):
            raise ValueError('Expected a finite time interval with 0 <= start < end')
        if not self.rows or 'pts_s' not in self.rows[0]:
            raise ValueError('Selecting a segment requires pts_s in frames.csv')
        seconds = np.array([float(row['pts_s']) for row in self.rows])
        if not np.isfinite(seconds).all() or np.any(np.diff(seconds) <= 0):
            raise ValueError('Expected finite, increasing pts_s in frames.csv')
        return replace(self, usable=self.usable & (seconds >= start) & (seconds <= end))

    def sample(self, count):
        ids = np.flatnonzero(self.train & self.usable)
        if count < 12 or len(ids) < 12:
            raise ValueError('Need at least 12 usable training views per route')
        return ids[np.linspace(0, len(ids) - 1, min(count, len(ids))).round().astype(int)]

    def image(self, i):
        import cv2

        def read(key, mode):
            path = self.root / self.rows[i][key]
            image = cv2.imread(str(path), mode)
            if image is None:
                raise ValueError(f'Unreadable image: {path}')
            return image

        rgb = read('rgb', cv2.IMREAD_COLOR)
        mask = read('mask', cv2.IMREAD_GRAYSCALE) > 0
        z = np.load(self.root / self.rows[i]['depth']) * self.depth_scale
        if rgb.shape[:2] != mask.shape or mask.shape != z.shape:
            raise ValueError('RGB, depth and mask must have the same grid')
        return rgb[:, :, ::-1].copy(), z, mask & np.isfinite(z) & (z > 0)


def load_route(root):
    root = Path(root).resolve()
    with (root / 'frames.csv').open(newline='') as f:
        rows = list(csv.DictReader(f))
    with np.load(root / 'cameras.npz') as archive:
        n = len(rows)
        K, poses = archive['K_depth'], archive['c2w']
        ids = np.array([int(r['frame_id']) for r in rows])
        if (
            not n
            or not np.array_equal(ids, archive['frame_id'])
            or np.any(np.diff(ids) <= 0)
            or any(int(r['index']) != i for i, r in enumerate(rows))
        ):
            raise ValueError(f'{root}: frame IDs or order do not match')
        if (
            K.shape != (n, 3, 3)
            or poses.shape != (n, 4, 4)
            or not np.isfinite(K).all()
            or not np.isfinite(poses).all()
            or not np.allclose(poses[:, 3], [0, 0, 0, 1])
            or not np.allclose(K[:, 2], [0, 0, 1])
            or not np.allclose(K[:, [0, 1], [1, 0]], 0.0)
            or (K[:, [0, 1], [0, 1]] <= 0).any()
            or not np.allclose(poses[:, :3, :3] @ poses[:, :3, :3].transpose(0, 2, 1), np.eye(3), atol=1e-5)
            or (np.linalg.det(poses[:, :3, :3]) < 0).any()
        ):
            raise ValueError(f'{root}: invalid calibration or pose')
        flags = []
        for key, column, yes, no in [
            ('train', 'split', 'train', 'test'),
            ('weak', 'weak', '1', '0'),
            ('jump', 'jump', '1', '0'),
        ]:
            values = np.array([{yes: True, no: False}[r[column]] for r in rows])
            if not np.array_equal(values, archive[key]):
                raise ValueError(f'{root}: inconsistent {key} flags')
            flags.append(values)
    train, weak, jump = flags
    return Route(root, rows, K, poses, train, ~(weak | jump))


def extractor(weights):
    import torch
    from modules.xfeat import XFeat

    if not torch.cuda.is_available():
        raise RuntimeError('XFeat registration requires CUDA')
    return XFeat(weights=str(weights), top_k=2048)


def features(model, route, indices):
    """Select up to 512 reliable non-edge keypoints with valid Z per view."""
    import torch

    descriptors = torch.zeros((len(indices), 512, 64), device='cuda')
    pixels = np.zeros((len(indices), 512, 3), np.float32)
    for j, i in enumerate(indices):
        rgb, z, valid = route.image(i)
        image = torch.as_tensor(rgb, device='cuda').permute(2, 0, 1)[None].float() / 255
        data = model.detectAndCompute(image)[0]
        x, y = data['keypoints'].round().long().cpu().numpy().T
        x, y = x.clip(0, z.shape[1] - 1), y.clip(0, z.shape[0] - 1)
        keep = np.flatnonzero(valid[y, x])[:512]
        pixels[j, : len(keep)] = np.column_stack([x[keep], y[keep], z[y[keep], x[keep]]])
        descriptors[j, : len(keep)] = data['descriptors'][torch.as_tensor(keep, device='cuda')]
    return indices, descriptors, pixels


def match(left, right):
    """Rows: fit/check flag, reference/source index, reference uvZ, source uvZ, cosine."""
    import torch

    a, A, pa = left
    b, B, pb = right
    check_a = np.arange(len(a)) % 3 == 1
    check_b = np.arange(len(b)) % 3 == 1
    pairs = np.argwhere(check_a[:, None] == check_b[None, :])
    rows = []
    for start in range(0, len(pairs), 48):
        i, j = pairs[start : start + 48].T
        score = torch.bmm(A[i], B[j].transpose(1, 2))
        best, ids = score.topk(2, dim=-1)
        nearest = ids[:, :, 0]
        mutual = score.argmax(1).gather(1, nearest) == torch.arange(A.shape[1], device='cuda')
        ok = mutual & (best[:, :, 0] > 0.65) & (1 - best[:, :, 0] < 0.8**2 * (1 - best[:, :, 1]))
        u, v = torch.where(ok & (ok.sum(1, keepdim=True) >= 12))
        w = nearest[u, v].cpu().numpy()
        cos = best[u, v, 0].cpu().numpy()
        u, v = u.cpu().numpy(), v.cpu().numpy()
        p, q = i[u], j[u]
        rows.append(np.column_stack([check_a[p], a[p], b[q], pa[p, v], pb[q, w], cos]))
    return np.concatenate(rows)
