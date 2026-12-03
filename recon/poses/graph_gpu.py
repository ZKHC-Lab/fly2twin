# SPDX-License-Identifier: Apache-2.0
"""The loop-closure solve of recon.poses.vggt.pose_graph on the GPU.

Same parameters (one similarity correction per window, window 0 fixed), same residuals (``link_residuals`` with the
Cauchy-shaped transform and PAIR_WEIGHT per pair, the chain terms of consecutive windows), same objective
(half the sum of squares). What differs is the solver: scipy's trust-region method with a finite-difference Jacobian
evaluated one pair at a time in Python becomes Levenberg-Marquardt with the exact Jacobian from automatic
differentiation, every residual of every pair evaluated at once in float64 on the GPU. The normal equations are
7 (W-1) unknowns for W windows (280 for 41 windows): they are formed from per-point Jacobian blocks and solved densely.
Both stop at a minimum of the same function; they reach it along different paths, so the results agree to the
solvers' tolerances, not bit for bit.
"""

import numpy as np

from .vggt import BEARING_SIGMA, DEPTH_SIGMA, PAIR_WEIGHT

SMALL = 1e-8  # below this squared angle the rotation formulas use their series


def rotation(v, torch):
    """Rotation matrices (N, 3, 3) of rotation vectors (N, 3); smooth at zero."""
    t2 = (v * v).sum(-1)
    small = t2 < SMALL
    safe = torch.where(small, torch.ones_like(t2), t2)
    theta = torch.sqrt(safe)
    a = torch.where(small, 1 - t2 / 6 + t2 * t2 / 120, torch.sin(theta) / theta)
    b = torch.where(small, 0.5 - t2 / 24 + t2 * t2 / 720, (1 - torch.cos(theta)) / safe)
    zero = torch.zeros_like(v[..., 0])
    K = torch.stack(
        [zero, -v[..., 2], v[..., 1], v[..., 2], zero, -v[..., 0], -v[..., 1], v[..., 0], zero], -1
    ).reshape(*v.shape[:-1], 3, 3)
    eye = torch.eye(3, dtype=v.dtype, device=v.device).expand_as(K)
    return eye + a[..., None, None] * K + b[..., None, None] * (K @ K)


def quaternion(M, torch):
    """Unit quaternions (N, 4) as (w, x, y, z) with w >= 0 of rotation matrices (N, 3, 3), Shepperd's method: of the
    four ways to read the quaternion off the matrix the one with the largest pivot, so no branch divides by ~0."""
    m00, m11, m22 = M[..., 0, 0], M[..., 1, 1], M[..., 2, 2]
    trace = m00 + m11 + m22
    pivots = torch.stack([trace, m00, m11, m22], -1)
    choice = pivots.argmax(-1)
    # Each candidate is valid where its pivot is the largest (then the square root is at least 1/2).
    r = [torch.sqrt(torch.clamp(1 + x, min=1e-12)) for x in (trace, m00 - m11 - m22, m11 - m00 - m22, m22 - m00 - m11)]
    d01, d02, d12 = M[..., 0, 1], M[..., 0, 2], M[..., 1, 2]
    s01, s02, s12 = M[..., 1, 0], M[..., 2, 0], M[..., 2, 1]
    candidates = torch.stack(
        [
            torch.stack([0.5 * r[0], (s12 - d12) / (2 * r[0]), (d02 - s02) / (2 * r[0]), (s01 - d01) / (2 * r[0])], -1),
            torch.stack([(s12 - d12) / (2 * r[1]), 0.5 * r[1], (d01 + s01) / (2 * r[1]), (d02 + s02) / (2 * r[1])], -1),
            torch.stack([(d02 - s02) / (2 * r[2]), (d01 + s01) / (2 * r[2]), 0.5 * r[2], (d12 + s12) / (2 * r[2])], -1),
            torch.stack([(s01 - d01) / (2 * r[3]), (d02 + s02) / (2 * r[3]), (d12 + s12) / (2 * r[3]), 0.5 * r[3]], -1),
        ],
        -2,
    )
    q = torch.gather(candidates, -2, choice[..., None, None].expand(*choice.shape, 1, 4))[..., 0, :]
    q = q / torch.linalg.norm(q, dim=-1, keepdim=True)
    return torch.where(q[..., :1] < 0, -q, q)


def rotation_vector(M, torch):
    """Rotation vectors (N, 3) of rotation matrices (N, 3, 3), as scipy's as_rotvec (angle in [0, pi]); smooth at
    the identity. Through the quaternion, so a half-turn keeps its full angle (axis sign as the quaternion's)."""
    q = quaternion(M, torch)
    w, v = q[..., 0], q[..., 1:]
    n2 = (v * v).sum(-1)
    small = n2 < SMALL
    safe = torch.where(small, torch.ones_like(n2), n2)
    n = torch.sqrt(safe)
    # Both branches are evaluated (and differentiated): each gets inputs that are safe where the other is chosen,
    # so a half-turn (w = 0, not small) does not put an infinite slope into the Jacobian through the series.
    w_safe = torch.where(small, w, torch.ones_like(w))
    factor = torch.where(small, 2 / w_safe - (2 / 3) * n2 / w_safe**3, 2 * torch.atan2(n, w) / n)  # angle / |v|
    return v * factor[..., None]


class Problem:
    """The pose-graph problem with its data on the GPU; `solve(x, active)` and `medians(x, active)` as in pose_graph."""

    def __init__(self, windows, placed, links, edges, pivots, loss_scale, chain_sigma, device='cuda'):
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError('sfm.gpu (on by default) solves the loop closure on the GPU, but torch sees no CUDA device')
        self.torch, self.device, self.loss_scale = torch, device, float(loss_scale)
        self.W = len(windows)
        f64 = dict(dtype=torch.float64, device=device)
        self.pivots = torch.as_tensor(np.asarray(pivots, float), **f64)
        counts = np.array([len(link[2]) for link in links], int)
        self.counts = counts
        self.link_of_point = torch.as_tensor(np.repeat(np.arange(len(links)), counts), device=device)
        self.a = torch.as_tensor(np.repeat([link[0] for link in links], counts), device=device)
        self.b = torch.as_tensor(np.repeat([link[1] for link in links], counts), device=device)
        cat = lambda k: torch.as_tensor(np.concatenate([np.asarray(link[k], float) for link in links]), **f64)
        self.Pa, self.Pb = (cat(2), cat(3)) if len(links) else (torch.zeros(0, 3, **f64),) * 2
        rep = lambda k: torch.as_tensor(np.repeat(np.array([link[k] for link in links], float).reshape(-1, 3), counts, axis=0), **f64)
        self.Ca, self.Cb = (rep(4), rep(5)) if len(links) else (torch.zeros(0, 3, **f64),) * 2
        self.weight = torch.as_tensor(np.repeat(np.sqrt(PAIR_WEIGHT / (8 * np.maximum(counts, 1))), counts), **f64)
        self.ea = torch.as_tensor([e[0] for e in edges], device=device, dtype=torch.int64)
        self.eb = torch.as_tensor([e[1] for e in edges], device=device, dtype=torch.int64)
        self.centre = torch.as_tensor(np.array([e[2] for e in edges], float).reshape(-1, 3), **f64)
        self.depth = torch.as_tensor(np.array([e[3] for e in edges], float), **f64)
        self.sigma = (chain_sigma[0], np.radians(chain_sigma[1]), chain_sigma[2])

    # Residuals of single points and single edges as functions of the two windows' 7-vectors, for vmap and jacrev.
    def _point(self, X, v, pivot):
        torch = self.torch
        R = rotation(v[1:4][None], torch)[0]
        return torch.exp(v[0]) * (R @ (X - pivot)) + pivot + v[4:7]

    def point_residual(self, va, vb, pa, pb, ca, cb, piva, pivb, w):
        """The 8 residuals of one point of a pair (link_residuals), Cauchy-shaped and weighted, as in pose_graph."""
        torch = self.torch
        Xa, Xb = self._point(pa, va, piva), self._point(pb, vb, pivb)
        Ca, Cb = self._point(ca, va, piva), self._point(cb, vb, pivb)
        out = []
        for C in (Ca, Cb):
            u, v = Xa - C, Xb - C
            du, dv = torch.linalg.norm(u), torch.linalg.norm(v)
            out.append((torch.log(du / dv) / (DEPTH_SIGMA * np.sqrt(2)))[None])
            out.append((u / du - v / dv) / BEARING_SIGMA)
        r = torch.cat(out)
        # sign(r) s sqrt(log1p((r/s)^2)), written as r sqrt(log1p(q)/q) so that it is smooth at r = 0
        q = (r / self.loss_scale) ** 2
        small = q < SMALL
        safe = torch.where(small, torch.ones_like(q), q)
        factor = torch.where(small, 1 - q / 4, torch.sqrt(torch.log1p(safe) / safe))
        return r * factor * w

    def raw_point_residual(self, va, vb, pa, pb, ca, cb, piva, pivb):
        torch = self.torch
        Xa, Xb = self._point(pa, va, piva), self._point(pb, vb, pivb)
        Ca, Cb = self._point(ca, va, piva), self._point(cb, vb, pivb)
        out = []
        for C in (Ca, Cb):
            u, v = Xa - C, Xb - C
            du, dv = torch.linalg.norm(u), torch.linalg.norm(v)
            out.append((torch.log(du / dv) / (DEPTH_SIGMA * np.sqrt(2)))[None])
            out.append((u / du - v / dv) / BEARING_SIGMA)
        return torch.cat(out)

    def edge_residual(self, va, vb, centre, depth, piva, pivb):
        """The 7 chain residuals of consecutive windows (scale, rotation, position), as in pose_graph."""
        torch = self.torch
        s_sigma, r_sigma, t_sigma = self.sigma
        Ra, Rb = rotation(va[1:4][None], torch)[0], rotation(vb[1:4][None], torch)[0]
        scale = (va[0] - vb[0])[None] / s_sigma  # log(sa / sb)
        turn = rotation_vector((Ra.T @ Rb)[None], torch)[0] / r_sigma
        unit = t_sigma * torch.exp(0.5 * (va[0] + vb[0])) * depth
        gap = (self._point(centre, va, piva) - self._point(centre, vb, pivb)) / unit
        return torch.cat([scale, turn, gap])

    def vectors(self, x):
        torch = self.torch
        return torch.cat([torch.zeros(7, dtype=x.dtype, device=x.device), x]).reshape(self.W, 7)

    def evaluate(self, x, mask, jacobian):
        """Residual vector and, with `jacobian`, the normal equations (J^T J, J^T r) over the free windows."""
        from torch.func import jacrev, vmap

        torch = self.torch
        V = self.vectors(x)
        P = mask
        args = (V[self.a[P]], V[self.b[P]], self.Pa[P], self.Pb[P], self.Ca[P], self.Cb[P], self.pivots[self.a[P]], self.pivots[self.b[P]])
        r_points = vmap(self.point_residual)(*args, self.weight[P])
        eargs = (V[self.ea], V[self.eb], self.centre, self.depth, self.pivots[self.ea], self.pivots[self.eb])
        r_edges = vmap(self.edge_residual)(*eargs) if len(self.ea) else torch.zeros(0, 7, dtype=x.dtype, device=x.device)
        r = torch.cat([r_points.reshape(-1), r_edges.reshape(-1)])
        if not jacobian:
            return r, None, None
        n = 7 * self.W
        H = torch.zeros(n, n, dtype=x.dtype, device=x.device)
        g = torch.zeros(n, dtype=x.dtype, device=x.device)
        for res, (Ja, Jb), ia, ib in (
            (r_points, vmap(jacrev(self.point_residual, argnums=(0, 1)))(*args, self.weight[P]), self.a[P], self.b[P]),
            (r_edges, vmap(jacrev(self.edge_residual, argnums=(0, 1)))(*eargs) if len(self.ea) else (None, None), self.ea, self.eb),
        ):
            if Ja is None or not len(res):
                continue
            J = torch.cat([Ja, Jb], -1)  # (m, k, 14)
            JtJ = J.transpose(1, 2) @ J  # (m, 14, 14)
            Jtr = (J.transpose(1, 2) @ res[..., None])[..., 0]  # (m, 14)
            cols = torch.cat([7 * ia[:, None] + torch.arange(7, device=x.device), 7 * ib[:, None] + torch.arange(7, device=x.device)], -1)
            H.index_put_((cols[:, :, None].expand(-1, 14, 14), cols[:, None, :].expand(-1, 14, 14)), JtJ, accumulate=True)
            g.index_put_((cols,), Jtr, accumulate=True)
        return r, H[7:, 7:], g[7:]  # window 0 is fixed

    def point_mask(self, active):
        torch = self.torch
        keep = torch.zeros(len(self.counts), dtype=torch.bool, device=self.device)
        keep[torch.as_tensor(np.asarray(active, int), device=self.device, dtype=torch.int64)] = True
        return keep[self.link_of_point]

    def solve(self, x0, active, max_evaluations=200, ftol=1e-8, xtol=1e-8, gtol=1e-8):
        """Levenberg-Marquardt from x0 over the links `active` (indices); returns (x, dict(status, evaluations, cost)).

        status as scipy's least_squares: 1 gradient, 2 cost change, 3 step size below its tolerance; 0 the evaluation
        budget ran out; -2 stalled: no step lowered the cost even with the damping at its limit.
        """
        torch = self.torch
        if max_evaluations < 1:
            raise ValueError('max_evaluations must be at least 1')
        mask = self.point_mask(active)
        x = torch.as_tensor(x0, dtype=torch.float64, device=self.device)
        r, H, g = self.evaluate(x, mask, True)
        cost, evaluations, lam, status = 0.5 * float(r @ r), 1, 1e-3, 0
        while True:
            if float(g.abs().max()) < gtol:
                status = 1
                break
            if evaluations >= max_evaluations:
                break  # budget spent: status 0
            D = torch.clamp(torch.diagonal(H), min=1e-12)
            step = torch.linalg.solve(H + lam * torch.diag(D), -g)
            r_new, _, _ = self.evaluate(x + step, mask, False)
            evaluations += 1
            new = 0.5 * float(r_new @ r_new)
            if new < cost:
                x = x + step
                decrease, cost = cost - new, new
                lam = max(lam / 3, 1e-12)
                if decrease < ftol * cost:
                    status = 2
                    break
                if float(step.norm()) < xtol * (xtol + float(x.norm())):
                    status = 3
                    break
                if evaluations >= max_evaluations:
                    break  # budget spent: status 0
                r, H, g = self.evaluate(x, mask, True)
                evaluations += 1
            else:
                lam *= 4
                if lam > 1e12:
                    status = -2
                    break
        return x.cpu().numpy(), dict(status=status, evaluations=evaluations, cost=cost, solver='lm-gpu')

    def medians(self, x, active):
        """Median |raw residual| of each link in `active`, in that order, as numpy's median (the mean of the two
        middle values for an even count); computed on the GPU."""
        from torch.func import vmap

        torch = self.torch
        mask = self.point_mask(active)
        V = self.vectors(torch.as_tensor(x, dtype=torch.float64, device=self.device))
        args = (V[self.a[mask]], V[self.b[mask]], self.Pa[mask], self.Pb[mask], self.Ca[mask], self.Cb[mask],
                self.pivots[self.a[mask]], self.pivots[self.b[mask]])
        values = vmap(self.raw_point_residual)(*args).abs().reshape(-1)
        link = self.link_of_point[mask].repeat_interleave(8)
        values, order = torch.sort(values, stable=True)
        link = link[order]
        link, order = torch.sort(link, stable=True)  # grouped by link, ascending values within each
        values = values[order]
        count = torch.bincount(link, minlength=len(self.counts))
        start = torch.cumsum(count, 0) - count
        ids = torch.as_tensor(np.asarray(active, int), device=self.device, dtype=torch.int64)
        lo, hi = start[ids] + (count[ids] - 1) // 2, start[ids] + count[ids] // 2
        median = 0.5 * (values[lo] + values[hi])
        undefined = torch.zeros(len(self.counts), dtype=torch.int64, device=self.device).index_add_(0, link, torch.isnan(values).long())
        return torch.where(undefined[ids] > 0, torch.full_like(median, float('nan')), median).cpu().numpy()
