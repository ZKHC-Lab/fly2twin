# SPDX-License-Identifier: Apache-2.0
"""User-installed XFeat dense/refined matching, fixed pixel-space RANSAC."""

import sys
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from recon.io.common import dump


def _fundamental(xy):
    import cv2

    return cv2.findFundamentalMat(xy[:, :2], xy[:, 2:], cv2.FM_RANSAC, 1.0, 0.999, 10000)


def _pair_bias(model, left, right, indices, batch):
    """Estimate the part of XFeat's first-endpoint refinement that survives reversal."""
    import torch

    i, j = indices
    if len(i) < 8:
        return None
    a, b = left['descriptors'][batch, i], right['descriptors'][batch, j]

    def refine(x, y, scale):
        logits = model.net.fine_matcher(torch.cat([x, y], dim=-1))
        confident = (logits * 3).softmax(-1).amax(-1) > .25
        offset = model.subpix_softmax2d(logits.reshape(-1, 8, 8))
        return offset * scale[:, None], confident

    forward, ok = refine(a, b, left['scales'][batch, i])
    reverse, other = refine(b, a, right['scales'][batch, j])
    both = (forward + reverse)[ok & other] * .5
    # One vote per pair keeps memory bounded even for long flights.
    return both.median(0).values.cpu().numpy() if len(both) >= 8 else None


def _correct(chunks, matrices, retained_pairs, reserved, biases):
    if not biases:
        raise ValueError('No usable bidirectional XFeat matches for xfeat_debias')
    bias = np.median(biases, axis=0)
    if not np.isfinite(bias).all():
        raise ValueError('Non-finite XFeat offset')
    # The original fundamental matrix maps an uncorrected first endpoint.
    undo = np.eye(3)
    undo[:2, 2] = bias
    for n, pair in enumerate(retained_pairs):
        if tuple(pair) not in reserved:
            chunks[n][:, :2] -= bias
            matrices[n] = matrices[n] @ undo
    return dict(bias_px=bias.tolist(), contributing_pairs=len(biases))


def match(data, images, pairs, path, settings):
    import cv2
    import torch

    # XFeat must be installed by the user; no torch.hub download or main-branch fallback.
    source = settings.get('xfeat_source')
    if source:
        if not (Path(source) / 'modules' / 'xfeat.py').is_file():
            raise FileNotFoundError(f'pose.xfeat_source has no modules/xfeat.py: {source}')
        sys.path.insert(0, source)
    import modules.xfeat

    # An earlier import in this process wins over sys.path: never match with another checkout than the configured one.
    if source and Path(modules.xfeat.__file__).resolve() != (Path(source) / 'modules' / 'xfeat.py').resolve():
        raise ImportError(
            f'pose.xfeat_source is {source} but modules.xfeat is already imported from {modules.xfeat.__file__}'
        )
    XFeat = modules.xfeat.XFeat
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    model = XFeat(weights=settings['xfeat_weights'], top_k=4096)
    batch_size = int(settings.get('batch_size', 8))
    # OpenCV's FM_RANSAC (4.x) seeds itself per call: the result of a pair does not depend on
    # the order or thread it runs in, so pairs verify in parallel while the next batch matches.
    threads = int(settings.get('ransac_threads', 4))
    features = []
    retained, chunks, matrices = [], [], []
    raw = np.zeros(len(pairs), np.int64)
    inliers = np.zeros_like(raw)
    pending = deque()
    debias = settings.get('xfeat_debias', False)
    biases, reserved = [], set()
    if debias and settings.get('ba_holdout'):
        from .holdout import reserved_pairs

        reserved = set(reserved_pairs(len(data['frame_ids'])))

    def collect(limit):
        while len(pending) > limit:
            i, xy, future = pending.popleft()
            F, mask = future.result()
            if F is None or mask is None or F.shape != (3, 3):
                continue
            keep = mask.ravel().astype(bool)
            inliers[i] = keep.sum()
            if inliers[i] >= 30:
                retained.append(i)
                chunks.append(xy[keep])
                matrices.append(F)

    with torch.inference_mode(), ThreadPoolExecutor(threads) as pool:
        for name in data['image_names']:
            image = cv2.imread(str(images / name))
            if image is None:
                raise ValueError(f'Cannot decode {name}')
            tensor = torch.from_numpy(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)).permute(2, 0, 1)
            result = model.detectAndComputeDense(tensor[None].float() / 255, top_k=4096)
            features.append({k: v[0].cpu() for k, v in result.items()})
        for begin in range(0, len(pairs), batch_size):
            selected = pairs[begin : begin + batch_size]
            left, right = [
                {k: torch.stack([features[i][k] for i in indices]).to(model.dev) for k in features[0]}
                for indices in selected.T
            ]
            matches = model.batch_match(left['descriptors'], right['descriptors'])
            for b in range(len(selected)):
                i = begin + b
                xy = model.refine_matches(left, right, matches, b).cpu().numpy().astype(np.float32)
                if debias and tuple(pairs[i]) not in reserved:
                    bias = _pair_bias(model, left, right, matches[b], b)
                    if bias is not None:
                        biases.append(bias)
                raw[i] = len(xy)
                if len(xy) < 8:
                    continue
                pending.append((i, xy, pool.submit(_fundamental, xy)))
            collect(4 * threads * batch_size)  # bounded queue: matches of at most a few batches in memory
        collect(0)
    retained = np.asarray(retained, np.int64)
    diagnostics = {}
    if debias:
        diagnostics['debias'] = _correct(chunks, matrices, pairs[retained], reserved, biases)
    np.savez(
        path,
        frame_ids=data['frame_ids'],
        pair_indices=pairs[retained],
        offsets=np.r_[0, np.cumsum([len(x) for x in chunks])],
        coords=np.concatenate(chunks) if chunks else np.empty((0, 4), np.float32),
        F=np.asarray(matrices).reshape(-1, 3, 3),
    )
    dump(
        path.with_suffix('.json'),
        dict(
            top_k=4096,
            threshold_px=1.0,
            confidence=0.999,
            minimum_inliers=30,
            candidate_pairs=len(pairs),
            retained_pairs=len(retained),
            raw_matches=int(raw.sum()),
            retained_inliers=int(inliers[retained].sum()),
            **diagnostics,
        ),
    )
