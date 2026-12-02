# SPDX-License-Identifier: Apache-2.0
"""Up direction from the images: single-image gravity (GeoCalib) over rigs of frames with known rotations.

GeoCalib (Veicht et al., ECCV 2024; code Apache-2.0, weights CC BY 4.0) estimates a camera's gravity direction
from one image. Given the rotations between several frames it estimates one direction for all of them (its rig
mode), and the pose stage has those rotations. So up needs no visible floor, no walking direction and no turning
camera, unlike recon.poses.metric.walk_up.

Measured 2026-12-02 on the office drone flight, whose LIO world is gravity-aligned: the result of four rigs of ten frames
came 0.60 deg from the LIO vertical (single rigs 0.39-1.51 deg); single frames 1.9 deg median, 4.8 deg P90, 15 deg worst.

GeoCalib is optional (``pip install "geocalib @ git+https://github.com/cvg/GeoCalib"``); its weights download on
first use.
"""

import numpy as np

RIG_FRAMES = 10  # frames per rig (fits an 8 GB card)
RIGS = 4  # rigs at different offsets along the sequence
SPREAD_DEG = 3.0  # a rig estimate further than this from the mean makes the result uncertain
# GeoCalib models a centred principal point and square pixels; the centre ray of the given camera may be at most this
# far off its axis (a drone D435i colour camera: 0.75 deg) and the pixels this far from square.
OFF_AXIS_DEG, ANISOTROPY = 1.0, 0.01


def rig_frames(n, rigs=RIGS, frames=RIG_FRAMES):
    """Frame indices of each rig: `frames` evenly spaced over the sequence, rig r shifted by r/rigs of a spacing."""
    step = n / frames
    return [np.unique(np.minimum((np.arange(frames) * step + r * step / rigs).astype(int), n - 1)) for r in range(rigs)]


def combine(ups):
    """Mean of unit up vectors and the largest angle (deg) of one of them to it. Vectors that are not finite or
    have no length are left out; (None, 180) when none is left or they cancel out (resultant shorter than half the
    count: the estimates point in clearly different directions)."""
    ups = np.asarray(ups, float).reshape(-1, 3)
    norms = np.linalg.norm(ups, axis=1)
    keep = np.isfinite(ups).all(1) & (norms > 1e-9)
    if not keep.any():
        return None, 180.0
    ups = ups[keep] / norms[keep, None]
    mean = ups.mean(0)
    if np.linalg.norm(mean) < 0.5:
        return None, 180.0
    mean /= np.linalg.norm(mean)
    return mean, float(np.degrees(np.arccos(np.clip(ups @ mean, -1, 1))).max())


def image_up(c2w, K, paths, rigs=RIGS, frames=RIG_FRAMES, device='cuda'):
    """World up (unit vector) and a record, from GeoCalib rigs over the frames.

    c2w camera-to-world (N, 4, 4) in any units, OpenCV camera axes; K (N, 3, 3) pinhole intrinsics of the
    images at `paths` (GeoCalib takes the vertical focal length as its prior and assumes a centred principal
    point). The result is the normalised mean of the rig estimates, or None when they cancel out.
    """
    import cv2
    import torch
    from geocalib import GeoCalib

    model = GeoCalib(weights='pinhole').to(device)
    ups = []
    for pick in rig_frames(len(c2w), rigs, frames):
        images = torch.stack(
            [torch.from_numpy(cv2.cvtColor(cv2.imread(str(paths[i])), cv2.COLOR_BGR2RGB)).permute(2, 0, 1) for i in pick]
        ).to(device).float() / 255
        h, w = images.shape[-2:]
        k = K[pick].astype(np.float64)
        offset = np.hypot((k[:, 0, 2] + 0.5 - w / 2) / k[:, 0, 0], (k[:, 1, 2] + 0.5 - h / 2) / k[:, 1, 1])  # tan of the angle
        if (np.abs(k[:, 0, 0] / k[:, 1, 1] - 1) > ANISOTROPY).any() or (np.degrees(np.arctan(offset)) > OFF_AXIS_DEG).any():
            raise ValueError(
                f'pose.metric.up_from: images needs square pixels (within {ANISOTROPY:.0%}) and a principal point within '
                f'{OFF_AXIS_DEG} deg of the image centre'
            )
        R = c2w[pick, :3, :3].astype(np.float64)
        # Rig = the first frame: rotation from it to each frame, cam_i <- world <- cam_0.
        rig = torch.from_numpy(np.einsum('nji,jk->nik', R, R[0]).astype(np.float32)).to(device)
        focal = torch.from_numpy(K[pick, 1, 1].astype(np.float32)).to(device)
        with torch.no_grad():
            out = model.calibrate(images, priors={'focal': focal}, shared_intrinsics=True, camera_R_rig=rig.contiguous())
        # GeoCalib's vector points up in the first camera's frame (its y axis points down).
        ups.append(c2w[pick[0], :3, :3] @ out['gravity'].vec3d[0].cpu().numpy().astype(np.float64))
        del images, out
        torch.cuda.empty_cache()
    up, spread = combine(ups)
    return up, dict(
        up_from=f'gravity seen in the images (GeoCalib, {rigs} rigs of {frames} frames)',
        up_uncertain=spread > SPREAD_DEG,
        rig_spread_deg=spread,
        rig_ups=[u.tolist() if np.isfinite(u).all() else None for u in np.asarray(ups, float)],  # None: not usable
    )


def replace_walk_up(diagnostic, c2w, K, paths, **options):
    """The speed-scale diagnostic with its walk-based up replaced by the image gravity (the walk's kept beside it).
    When the rig estimates cancel out, the walk-based up stays and the report says so."""
    up, record = image_up(c2w, K, paths, **options)
    walk = np.asarray(diagnostic['up_direction'], float)
    usable = bool(np.isfinite(walk).all() and np.linalg.norm(walk) > 1e-9)
    if up is None:
        if not usable:
            raise ValueError('No usable up direction: the image rigs disagree and the walk-based estimate failed')
        return dict(diagnostic, gravity_failed='no usable rig estimate, or they point in clearly different directions', gravity_rig_ups=record['rig_ups'])
    return dict(
        diagnostic,
        up_direction=up.tolist(),
        up_from=record['up_from'],
        up_uncertain=record['up_uncertain'],
        gravity_rig_spread_deg=record['rig_spread_deg'],
        gravity_rig_ups=record['rig_ups'],
        walk_up_direction=walk.tolist() if usable else None,
        walk_up_from=diagnostic['up_from'],
        walk_up_uncertain=diagnostic['up_uncertain'],
        gravity_to_walk_up_deg=float(np.degrees(np.arccos(np.clip(up @ walk / np.linalg.norm(walk), -1, 1)))) if usable else None,
    )
