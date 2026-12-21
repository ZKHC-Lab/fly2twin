# SPDX-License-Identifier: Apache-2.0
"""GPU versions of the per-frame work of the fused clouds (recon_core.fusion), for the offline pipeline.

recon_core stays NumPy-only (it also runs on the onboard Python 3.8); these drop into its ``points_of`` and
``image_of`` parameters with the same arguments and results:

* ``FramePoints``: the multiview check of ``recon_core.fusion.frame_points`` in float64 on the GPU, the depth
  maps and masks uploaded once. The decisions are those of the NumPy version: same operations in the same order,
  round half to even. The matrix products may differ in the last bit, so a projection that lands exactly on a
  half pixel could round the other way (none on the tests).
* ``ImageReader``: ``frame_image`` for every frame at once, read ahead in threads and kept for the second cloud,
  so each frame is decoded once instead of twice. PNG decoding has no GPU version (torchvision and nvImageCodec
  decode PNG on the CPU), so it stays on CPU threads; the resize stays OpenCV's INTER_AREA so the colours are
  those of the NumPy version.
"""

from concurrent.futures import ThreadPoolExecutor

import numpy as np

from recon_core.fusion import DEPTH_RANGE_M, STRIDE, SUPPORT_LOG_RATIO, frame_image


class FramePoints:
    """``frame_points(i, poses, K, depth, good, neighbors, depth_range)`` on the GPU.

    Frames are uploaded when a check needs them (the frame and its neighbours) and kept in a small cache, so the GPU
    memory does not grow with the length of the sequence. Depth keeps its own dtype: geometry is computed in float64 as
    in NumPy, and the depth range is tested in the depth's dtype, as NumPy compares a float32 array with a Python float.
    """

    def __init__(self, device='cuda', cache_frames=64):
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError('fusion.gpu (on by default) needs a CUDA device for torch')
        from collections import OrderedDict

        self.torch, self.device, self.limit, self.frames = torch, device, int(cache_frames), OrderedDict()

    def frame(self, array, index):
        key = (id(array), index)
        hit = self.frames.get(key)
        if hit is not None and hit[0] is array:
            self.frames.move_to_end(key)
            return hit[1]
        value = self.torch.from_numpy(np.ascontiguousarray(array[index])).to(self.device)
        self.frames[key] = (array, value)
        while len(self.frames) > self.limit:
            self.frames.popitem(last=False)
        return value

    def __call__(self, i, poses, K, depth, good, neighbors, depth_range=DEPTH_RANGE_M):
        torch = self.torch
        f64 = dict(dtype=torch.float64, device=self.device)
        depth_raw = self.frame(depth, i)
        H, W = depth_raw.shape
        depth_raw = depth_raw[::STRIDE, ::STRIDE]
        depth_i = depth_raw.double()
        v, u = torch.meshgrid(torch.arange(0, H, STRIDE, **f64), torch.arange(0, W, STRIDE, **f64), indexing='ij')
        fx, fy, cx, cy = (float(K[i, a, b]) for a, b in ((0, 0), (1, 1), (0, 2), (1, 2)))
        ray = torch.stack([(u - cx) / fx, (v - cy) / fy, torch.ones_like(u)], -1)
        Ri, ti = (torch.as_tensor(poses[i, :3, :3], **f64), torch.as_tensor(poses[i, :3, 3], **f64))
        world = (ray * depth_i[..., None]).reshape(-1, 3) @ Ri.T + ti
        support = torch.zeros(len(world), dtype=torch.int16, device=self.device)
        seen = torch.zeros_like(support)
        for j in neighbors[i]:
            depth_j = self.frame(depth, j)
            Rj, tj = (torch.as_tensor(poses[j, :3, :3], **f64), torch.as_tensor(poses[j, :3, 3], **f64))
            xyz = (world - tj) @ Rj
            z = xyz[:, 2]
            front = z > 0.1
            fx, fy, cx, cy = (float(K[j, a, b]) for a, b in ((0, 0), (1, 1), (0, 2), (1, 2)))
            safe_z = z.clamp_min(0.1)
            uu = torch.round(fx * xyz[:, 0] / safe_z + cx).long()
            vv = torch.round(fy * xyz[:, 1] / safe_z + cy).long()
            inside = front & (uu >= 0) & (uu < W) & (vv >= 0) & (vv < H)
            # Keep the gather shape fixed. Clamped out-of-image reads are excluded by inside below.
            observed = depth_j[vv.clamp(0, H - 1), uu.clamp(0, W - 1)].double()
            seen += inside
            ratio = torch.clamp(observed, min=1e-6) / torch.clamp(z, min=1e-6)
            support += inside & (torch.abs(torch.log(ratio)) < SUPPORT_LOG_RATIO)
        keep = self.frame(good, i)[::STRIDE, ::STRIDE] & (support >= seen.clamp(1, 2)).reshape(depth_i.shape)
        if depth_range is not None:
            # In the depth's own dtype: NumPy (1.x) compares a float32 array with the float32 nearest to the bound.
            keep &= (depth_raw > depth_range[0]) & (depth_raw < depth_range[1])
        return world[keep.reshape(-1)].cpu().numpy(), keep.cpu().numpy()


class ImageReader:
    """``frame_image(path, H, W)`` with every frame of ``paths`` decoded and resized ahead in threads, once."""

    def __init__(self, paths, H, W, threads=8):
        self.size, self.pool = (H, W), ThreadPoolExecutor(threads)
        self.pending = {str(p): self.pool.submit(frame_image, p, H, W) for p in paths}

    def __call__(self, path, H, W):
        if (H, W) != self.size or str(path) not in self.pending:
            return frame_image(path, H, W)
        return self.pending[str(path)].result()

    def close(self):
        self.pool.shutdown(wait=False, cancel_futures=True)
        self.pending.clear()
