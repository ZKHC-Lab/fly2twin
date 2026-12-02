# SPDX-License-Identifier: Apache-2.0
"""CPU-side display contract; external viewers must consume/validate these fields."""

import warnings
import numpy as np
from scipy.spatial.transform import Rotation
from recon.geometry.transforms import resize_K

PREVIEW_WARNING = '仅 DC 颜色的轻量预览，视角相关颜色丢失，细节明显发软'


def field_of_view(K, width, height):
    """Full sensor-edge angles; pixel centers use [-.5, size-.5] boundaries.

    Off-center principal points need asymmetric frusta; scalar FOV alone is not
    sufficient. Keep K authoritative rather than silently assuming a centered lens.
    """
    K = np.asarray(K, float)
    if (
        K.shape != (3, 3)
        or not np.isfinite(K).all()
        or width <= 0
        or height <= 0
        or K[0, 0] <= 0
        or K[1, 1] <= 0
        or not np.allclose(K[2], [0, 0, 1])
        or not np.allclose([K[0, 1], K[1, 0]], 0)
    ):
        raise ValueError('Need finite zero-skew pinhole K and positive resolution')
    angles = []
    for size, focal, principal in ((width, K[0, 0], K[0, 2]), (height, K[1, 1], K[1, 2])):
        angles.append(
            float(np.degrees(np.arctan((size - 0.5 - principal) / focal) - np.arctan((-0.5 - principal) / focal)))
        )
    return dict(horizontal_deg=angles[0], vertical_deg=angles[1])


def camera_records(data):
    width, height = map(int, data['manifest']['resolution'])
    return [
        dict(
            frame_id=int(frame),
            resolution=[width, height],
            K=np.asarray(K).tolist(),
            fov=field_of_view(K, width, height),
        )
        for frame, K in zip(data['frame_ids'], data['K_native'])
    ]


def viewer_intrinsics(scene, frame_id, width, height, supplied_fov=None):
    """Return the calibrated viewport K, rejecting guessed FOV or stretched views.

    Use the returned off-axis projection; letterbox the viewport if necessary.
    """
    record = next(r for r in scene['capture_cameras'] if r['frame_id'] == frame_id)
    sw, sh = record['resolution']
    if width <= 0 or height <= 0 or not np.isclose(width / height, sw / sh, rtol=1e-6):
        raise ValueError('Preserve capture aspect ratio; letterbox instead of stretching/cropping')
    if supplied_fov is not None:
        for key in ('horizontal_deg', 'vertical_deg'):
            if key in supplied_fov and not np.isclose(supplied_fov[key], record['fov'][key], atol=1e-6, rtol=0):
                raise ValueError('Viewer FOV differs from capture calibration; do not use a guessed FOV')
    return resize_K(np.asarray(record['K']), width, height, sw, sh)


def capture_corridor(data):
    poses = np.asarray(data['c2w_m'])
    units = 'scene_units' if data.get('arbitrary_scale', False) else 'meters'
    return dict(
        frame_ids=np.asarray(data['frame_ids']).tolist(),
        centers=poses[:, :3, 3].tolist(),
        rotations_c2w=poses[:, :3, :3].tolist(),
        forward_axes=poses[:, :3, 2].tolist(),
        training_frame_ids=np.asarray(data['frame_ids'])[data['train_indices']].tolist(),
        recommended_max_distance=0.15,
        distance_units=units,
        normalized_max_distance=0.15 / float(data['meters_per_unit']),
        recommended_max_angle_deg=15.0,
        angle_metric='full SO(3) relative rotation',
        constraint='Both limits relative to the same training camera; no artificial altitude increase',
        guarantee='Conservative navigation recommendation, not a visual-quality guarantee',
    )


class UnreadableImage(ValueError):
    """A frame that is missing or does not decode."""


def image_detail(path, width=320, block=10, threshold=6.0):
    """Share of the picture with something in it: blocks of `block` px of the image at `width` (grey, 0-255)
    whose standard deviation exceeds `threshold`. A blank wall scores about 0.3, a room with furniture 0.5-0.8."""
    import cv2

    try:
        grey = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    except cv2.error as error:  # e.g. beyond OpenCV's pixel limit
        raise UnreadableImage(f'Cannot decode image: {path}: {error}') from error
    if grey is None:
        raise UnreadableImage(f'Cannot decode image: {path}')
    grey = cv2.resize(grey, (width, max(block, round(grey.shape[0] * width / grey.shape[1]))), interpolation=cv2.INTER_AREA)
    h, w = grey.shape[0] // block * block, grey.shape[1] // block * block
    blocks = grey[:h, :w].astype(np.float32).reshape(h // block, block, w // block, block)
    return float((blocks.std(axis=(1, 3)) > threshold).mean())


def opening_view(frame_ids, c2w, detail=None, near=1.0, far=6.0, cone_deg=25.0):
    """The opening view for scene.json's initial_view: the viewer's own rule, weighted by what the view shows.

    Without initial_view the viewer opens on the training camera with the most other training cameras `near` to
    `far` ahead within `cone_deg`, i.e. a view down the path the capture walked. On the pantry video that view
    faced a white wall: the capture had walked towards it. Here that count is multiplied by `detail(i)`, the
    share of training view i's picture with something in it (image_detail of its frame). On the six showcase
    scenes of 2026-12-02 this kept or improved four picks, replaced the wall by the armchairs, and on the lounge
    traded the sofa for the bar table (both furnished views). Views are tried in order of their count, which
    bounds the product, so only the frames that could still win are read. Lengths in export units (metres), as
    in the viewer. detail=None gives the viewer's pick. Returns {position, target, frame_id} in the export
    world, target one unit along the camera's forward axis and the camera's orientation as the viewer's views carry
    it (`quaternion`, x y z w, of the camera with y up and looking along -z), so the opening does not depend on where
    the viewer clamps the position; None without cameras.
    """
    c2w = np.asarray(c2w, float)
    if not len(c2w):
        return None
    centres, forward = c2w[:, :3, 3], c2w[:, :3, 2]
    cosine = np.cos(np.radians(cone_deg))
    count = np.zeros(len(c2w))
    for i in range(len(c2w)):
        d = centres - centres[i]
        r = np.linalg.norm(d, axis=1)
        with np.errstate(divide='ignore', invalid='ignore'):
            count[i] = ((r >= near) & (r <= far) & ((d @ forward[i]) / r > cosine)).sum()
    pick = int(np.argmax(count))  # the viewer's pick: first of the largest
    if detail is not None and count[pick] > 0:
        best = -1.0
        for i in np.argsort(-count, kind='stable'):
            if count[i] <= best:  # count x detail cannot beat it
                break
            score = count[i] * detail(int(i))
            if score > best:
                best, pick = score, int(i)
    gl = c2w[pick, :3, :3] * [1, -1, -1]  # optical (right, down, forward) to viewer (right, up, back) axes
    return dict(
        position=centres[pick].tolist(),
        target=(centres[pick] + forward[pick]).tolist(),
        quaternion=Rotation.from_matrix(gl).as_quat().tolist(),
        frame_id=int(np.asarray(frame_ids)[pick]),
    )


def within_capture_corridor(scene, position, rotation_c2w):
    """Check both bounds against the SAME training camera in exported coordinates."""
    corridor = scene['capture_corridor']
    train = np.isin(corridor['frame_ids'], corridor['training_frame_ids'])
    centers = np.asarray(corridor['centers'])[train]
    rotations = np.asarray(corridor['rotations_c2w'])[train]
    relative = np.asarray(rotation_c2w).T @ rotations
    angles = np.degrees(np.arccos(np.clip((np.trace(relative, axis1=1, axis2=2) - 1) / 2, -1, 1)))
    distances = np.linalg.norm(centers - np.asarray(position), axis=1)
    return bool(
        np.any(
            (distances <= corridor['recommended_max_distance'] + 1e-12)
            & (angles <= corridor['recommended_max_angle_deg'] + 1e-10)
        )
    )


def transform_scene_coordinates(points, quaternions_wxyz, c2w, target_from_source):
    """Rigid display-basis conversion: positions, ellipsoid axes AND cameras together.

    SH coefficients are expressed in the source-world basis. A scene-graph viewer
    must inverse-rotate its SH lookup directions, or rotate all SH bands before
    baking this transform into a standalone PLY. This helper does not rotate SH.
    """
    T = np.asarray(target_from_source, float)
    if T.shape != (4, 4):
        raise ValueError('Coordinate conversion requires a 4x4 proper rigid transform')
    R = T[:3, :3]
    if (
        not np.isfinite(T).all()
        or not np.allclose(T[3], [0, 0, 0, 1])
        or not np.allclose(R.T @ R, np.eye(3), atol=1e-7)
        or not np.isclose(np.linalg.det(R), 1)
    ):
        raise ValueError('Coordinate conversion must be a proper rigid transform, not a reflection/axis-only flip')
    q = np.asarray(quaternions_wxyz)
    orientations = Rotation.from_quat(q[:, [1, 2, 3, 0]]).as_matrix()
    xyzw = Rotation.from_matrix(R @ orientations).as_quat()
    return np.asarray(points) @ R.T + T[:3, 3], xyzw[:, [3, 0, 1, 2]], T @ np.asarray(c2w)


def require_full_sh_model(out):
    """Never silently declare a DC-only preview to be a complete export."""
    if not (out / 'gaussians.ply').is_file():
        if (out / 'preview.splat').is_file():
            warnings.warn('Only preview.splat exists: ' + PREVIEW_WARNING, RuntimeWarning, stacklevel=2)
        raise RuntimeError('Complete export requires full-SH gaussians.ply')
