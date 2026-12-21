# SPDX-License-Identifier: Apache-2.0
import numpy as np
from recon_core.fusion import INIT_CONFIDENCE_PERCENTILE, confidence_mask


def frame_scale_factors(frame_ids, poses, K, depth, owner, window_scales, trajectory, edges):
    """One offline solve on the final neighbour graph, linearised at the window-scaled depths.

    Inputs and returned factors use training order. The temporal regulariser instead follows
    capture order, and links consecutive observations only inside their owning window.
    """
    from recon_core.fusion import partners
    from recon_core.scale import cross_view_log_ratio, solve_frame_scales

    names = [p['id'] for p in trajectory]
    priors = {p['id']: p for p in trajectory}
    links = [(e['a'], e['b'], e['depth_ratio']) for e in edges]
    original = window_scales[owner]
    log_scale = np.log(original)
    order = np.argsort(frame_ids)
    temporal = [(a, b) for a, b in zip(order, order[1:]) if owner[a] == owner[b]]
    # As for the onboard solve, each direction measures its own projected depth ratio.
    stride = 4
    sampled = depth[:, ::stride, ::stride]
    rows = []
    for a, neighbors in enumerate(partners(poses[order])):
        i = order[a]
        for b in neighbors:
            j = order[b]
            delta, _ = cross_view_log_ratio(sampled[i], K[i], poses[i], sampled[j], K[j], poses[j], stride=stride)
            if delta is not None:
                rows.append((i, j, log_scale[i] - log_scale[j] - delta))
    _, solved, anchored = solve_frame_scales(names, priors, links, [names[k] for k in owner], rows, temporal)
    factors = solved / original
    if len(anchored) != len(names) or not np.isfinite(factors).all() or np.any(factors <= 0):
        raise ValueError('Frame scale system has no finite anchored solution')
    return factors, dict(directed_constraints=len(rows), temporal_pairs=len(temporal), stride=stride)


def cache_depths(windows, scales, ids, folder, width=512, height=288):
    W, H = width, height
    folder.mkdir(parents=True, exist_ok=True)
    depths = np.lib.format.open_memmap(folder / 'depth_m.npy', mode='w+', dtype='float32', shape=(len(ids), H, W))
    good = np.lib.format.open_memmap(folder / 'good.npy', mode='w+', dtype='bool', shape=depths.shape)
    # Wider mask of the cloud Gaussians start from (recon_core.fusion.gaussian_init_cloud).
    loose = np.lib.format.open_memmap(folder / 'good_init.npy', mode='w+', dtype='bool', shape=depths.shape)
    depths[:] = 0
    good[:] = False
    loose[:] = False
    frame_scales = np.full(len(ids), np.nan, np.float64)
    for win, scale in zip(windows, scales):
        for frame in win['new']:
            i, j = int(np.searchsorted(ids, frame)), int(np.searchsorted(win['idx'], frame))
            d, c = win['depth'][j], win['conf'][j]
            depths[i] = d * scale
            good[i] = confidence_mask(d, c)
            loose[i] = confidence_mask(d, c, INIT_CONFIDENCE_PERCENTILE)
            frame_scales[i] = scale
    depths.flush()
    good.flush()
    loose.flush()
    np.savez(folder / 'frames.npz', frame_ids=ids)
    return depths, good, loose, frame_scales
