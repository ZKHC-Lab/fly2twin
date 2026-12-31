# SPDX-License-Identifier: Apache-2.0
"""Build a Fly2Twin scene package (.f2t) from a recon export. The format is specified in recon/docs/SCENE_PACKAGE.md.

The package frame is metres with +Z up. An export whose world_up is not +Z (image-only scenes, whose up is the
fitted floor normal) is turned onto +Z by the smallest rotation about the origin: Gaussian centres, orientations,
spherical-harmonic (SH) colour coefficients, cameras and the cloud turn together, so every view renders as before.
A +Z-up export is copied byte for byte.
"""

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import unicodedata
import zipfile

import numpy as np

from . import reader as R
from ..io.common import load_json, stage_file
from ..io.export import scene_bounds, unit_world_up
from ..io.ply import read_ply

FORMAT_VERSION = '%d.%d' % R.VERSION
THUMBNAIL_EDGE = 640
THUMBNAIL_QUALITY = 85
SPACE_MARGIN = 256 << 20
SH_CHUNK = 1 << 18
FINGERPRINT = re.compile(r'[0-9a-f]{64}\Z')
# Real SH basis of 3DGS / gsplat (degree 0-3), in their coefficient order and signs.
C0 = 0.28209479177387814
C1 = 0.4886025119029199
C2 = (1.0925484305920792, -1.0925484305920792, 0.31539156525252005, -1.0925484305920792, 0.5462742152960396)
C3 = (
    -0.5900435899266435,
    2.890611442640554,
    -0.4570457994644658,
    0.3731763325901154,
    -0.4570457994644658,
    1.445305721320277,
    -0.5900435899266435,
)
PLY_TYPES = {
    'f4': 'float',
    'f8': 'double',
    'u1': 'uchar',
    'i1': 'char',
    'u2': 'ushort',
    'i2': 'short',
    'u4': 'uint',
    'i4': 'int',
}


def sh_basis(directions, degree):
    """[N, (degree+1)^2] SH basis at unit directions, as 3DGS evaluates colour (direction from camera to Gaussian)."""
    x, y, z = np.asarray(directions, float).T
    columns = [np.full_like(x, C0)]
    if degree >= 1:
        columns += [-C1 * y, C1 * z, -C1 * x]
    if degree >= 2:
        xx, yy, zz, xy, yz, xz = x * x, y * y, z * z, x * y, y * z, x * z
        columns += [C2[0] * xy, C2[1] * yz, C2[2] * (2 * zz - xx - yy), C2[3] * xz, C2[4] * (xx - yy)]
    if degree >= 3:
        columns += [
            C3[0] * y * (3 * xx - yy),
            C3[1] * xy * z,
            C3[2] * y * (4 * zz - xx - yy),
            C3[3] * z * (2 * zz - 3 * xx - 3 * yy),
            C3[4] * x * (4 * zz - xx - yy),
            C3[5] * z * (xx - yy),
            C3[6] * x * (xx - 3 * yy),
        ]
    return np.stack(columns, 1)


def sh_rotation(rotation, degree):
    """Matrix M with basis(R^T d) = basis(d) @ M for every unit d: when the scene turns by R, each colour channel's
    coefficient vector c becomes M @ c and every view keeps its colour. Solved by least squares on 512 directions;
    exact up to rounding because each SH band is closed under rotation. Entries between different bands are zeroed."""
    rotation = np.asarray(rotation, float)
    i = np.arange(512) + 0.5
    z = 1 - 2 * i / 512
    r = np.sqrt(1 - z * z)
    phi = np.pi * (1 + 5**0.5) * i
    directions = np.stack([r * np.cos(phi), r * np.sin(phi), z], 1)
    M = np.linalg.lstsq(sh_basis(directions, degree), sh_basis(directions @ rotation, degree), rcond=None)[0]
    band = np.concatenate([[n] * (2 * n + 1) for n in range(degree + 1)])
    M[band[:, None] != band[None, :]] = 0
    return M


def up_to_z(up):
    """Smallest proper rotation that maps the unit vector `up` onto +Z (180 degrees about X for -Z)."""
    up = unit_world_up(list(map(float, up)))
    axis = np.cross(up, [0.0, 0.0, 1.0])
    s, c = np.linalg.norm(axis), up[2]
    if s < 1e-12:
        return np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    k = axis / s
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + s * K + (1 - c) * K @ K


def _quaternion_wxyz(rotation):
    from scipy.spatial.transform import Rotation

    x, y, z, w = Rotation.from_matrix(rotation).as_quat()
    return np.array([w, x, y, z])


def rotate_gaussians(vertices, rotation):
    """Copy of a Gaussian PLY vertex array turned by `rotation` about the origin: centres (and normals), wxyz
    orientations (left-multiplied, magnitude kept) and the f_rest_* SH coefficients; scales, opacity and DC stay."""
    rotation = np.asarray(rotation, float)
    out = vertices.copy()
    names = vertices.dtype.names
    for keys in (('x', 'y', 'z'), ('nx', 'ny', 'nz')):
        if all(k in names for k in keys):
            turned = np.stack([vertices[k] for k in keys], 1).astype(float) @ rotation.T
            for j, k in enumerate(keys):
                out[k] = turned[:, j]
    w1, x1, y1, z1 = _quaternion_wxyz(rotation)
    w2, x2, y2, z2 = (vertices['rot_%d' % i].astype(float) for i in range(4))
    out['rot_0'] = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
    out['rot_1'] = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
    out['rot_2'] = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
    out['rot_3'] = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2
    rest = [n for n in names if n.startswith('f_rest_')]
    if rest:
        per_channel = len(rest) // 3
        degree = int(round(np.sqrt(per_channel + 1))) - 1
        M = sh_rotation(rotation, degree)[1:, 1:]
        fields = ['f_rest_%d' % i for i in range(len(rest))]
        for start in range(0, len(vertices), SH_CHUNK):
            part = vertices[start : start + SH_CHUNK]
            coefficients = np.stack([part[f] for f in fields], 1).astype(float).reshape(len(part), 3, per_channel)
            turned = np.einsum('ij,ncj->nci', M, coefficients).reshape(len(part), -1)
            for j, f in enumerate(fields):
                out[f][start : start + SH_CHUNK] = turned[:, j]
    return out


def ply_chunks(vertices):
    """Binary little-endian PLY of a structured vertex array, as (header bytes, body buffer)."""
    names = vertices.dtype.names
    kinds = []
    for name in names:
        dt = vertices.dtype[name]
        kinds.append(PLY_TYPES[dt.kind + str(dt.itemsize)])
    header = 'ply\nformat binary_little_endian 1.0\nelement vertex %d\n' % len(vertices)
    header += ''.join('property %s %s\n' % (kind, name) for kind, name in zip(kinds, names)) + 'end_header\n'
    body = np.ascontiguousarray(vertices.astype(np.dtype([(n, vertices.dtype[n].newbyteorder('<')) for n in names])))
    return [header.encode('ascii'), memoryview(body.view(np.uint8))]


class _Member:
    """One file of the package: from a path (copied as it is) or from buffers built here."""

    def __init__(self, name, path=None, buffers=None):
        self.name, self.path, self.buffers = name, path, buffers
        digest, size = hashlib.sha256(), 0
        for block in self.blocks():
            digest.update(block)
            size += len(block)
        self.size, self.sha256 = size, digest.hexdigest()

    def blocks(self):
        if self.path is None:
            yield from self.buffers
            return
        with open(self.path, 'rb') as f:
            while block := f.read(R.CHUNK):
                yield block


def locate(source):
    """(export folder, run folder or None) for an export folder, a run folder or an output folder (latest.json)."""
    source = Path(source)
    if (source / 'scene.json').is_file():
        run = source.parent if (source.parent / 'prepare').is_dir() else None
        return source, run
    if (source / 'export/scene.json').is_file():
        return source / 'export', source
    if (source / 'latest.json').is_file():
        latest = load_json(source / 'latest.json')
        root = source / latest['fingerprint'] if (source / latest['fingerprint']).is_dir() else Path(latest['root'])
        if (root / 'export/scene.json').is_file():
            return root / 'export', root
    raise ValueError(f'No recon export (scene.json) in {source}, its export/ folder or the run named by latest.json')


def default_name(export):
    """The first folder name above the export that is neither `export` nor a run fingerprint."""
    for part in [Path(export).resolve(), *Path(export).resolve().parents]:
        if part.name and part.name != 'export' and not FINGERPRINT.match(part.name):
            return part.name
    return 'scene'


def scene_name(name):
    name = ' '.join(unicodedata.normalize('NFC', str(name)).split())[: R.MAX_NAME_CHARS].strip()
    if not name or not name.isprintable():
        raise ValueError('Scene name must have 1-%d printable characters' % R.MAX_NAME_CHARS)
    return name


def _revision():
    root = Path(__file__).resolve().parents[2]
    try:
        result = subprocess.run(
            ['git', '-C', str(root), 'rev-parse', '--short=12', 'HEAD'], capture_output=True, text=True, timeout=10
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() if result.returncode == 0 and (root / 'recon').is_dir() else None


def _provenance(meta, rotated):
    """scale, up and warnings blocks from the export's scale_assumption / up_uncertain records."""
    fit = meta.get('scale_assumption') or {}
    coordinates = meta.get('coordinates') or {}
    if not all(isinstance(x, dict) for x in (fit, coordinates)):
        raise ValueError('scene.json scale_assumption and coordinates must be JSON objects when present')
    uncertain = bool(meta.get('up_uncertain') or fit.get('up_uncertain') or coordinates.get('up_uncertain'))
    if fit:
        measured = fit.get('measured') is True
        if fit.get('reference') == 'luma_imu':
            detail = 'inertial scale from visual motion and LumaVIO IMU (unverified)'
            text = '由视觉运动与手机惯性数据估算，未用独立长度核验'
        elif fit.get('reference') == 'position_track':
            detail = 'global scale fitted to synchronized camera positions (unverified sensor scale)'
            text = '按同步相机位置拟合整体尺度，未独立验证传感器尺度'
        elif 'assumed_median_speed_mps' in fit:
            detail = 'median walking speed %g m/s' % fit['assumed_median_speed_mps']
            text = '按走动中位速度 %g m/s 换算' % fit['assumed_median_speed_mps']
        elif 'assumed_median_camera_height_m' in fit:
            detail = 'median camera height %g m' % fit['assumed_median_camera_height_m']
            text = '按相机离地中位高度 %g m 换算' % fit['assumed_median_camera_height_m']
        else:
            detail, text = 'scale assumption recorded by the pose stage', '按位姿阶段记录的尺度假设换算'
        scale = dict(measured=measured, source=('measured: ' if measured else 'assumed: ') + detail, assumption=fit)
    elif rotated:
        text = '导出没有记录尺度来源，场景只由图像重建'
        scale = dict(measured=False, source='image-only scene whose export predates scale provenance; treat as assumed')
    else:
        text = None
        scale = dict(measured=True, source='metric poses of the pose source (e.g. LIO); no scale assumption recorded')
    if fit.get('inertial', {}).get('up_accepted'):
        up_source = 'estimated from LumaVIO accelerometer and visual rotations'
    elif fit.get('up_from'):
        up_source = 'estimated from images: %s' % fit['up_from']
    elif fit.get('plane_normal') is not None:
        up_source = 'estimated from images: fitted floor plane'
    elif rotated:
        up_source = 'estimated from images (export predates provenance)'
    else:
        up_source = 'z axis of the pose source frame; not re-estimated from images'
    warnings = []
    if not scale['measured']:
        warnings.append(
            dict(
                code='scale_assumed',
                message='米制尺度来自假设（%s），不是测量值。导入前请用已知尺寸核对，必要时在导入设置里改尺度。' % text,
            )
        )
    if uncertain:
        warnings.append(
            dict(
                code='up_uncertain', message='上方向由图像估计，结果不可靠，场景可能是斜的。导入后请检查地面是否水平。'
            )
        )
    return scale, dict(reliable=not uncertain, source=up_source), warnings


def manifest_json(manifest):
    """Indented JSON with every array of plain numbers on one line (matrices one row per line)."""
    text = json.dumps(manifest, indent=1, ensure_ascii=False, allow_nan=False)
    number = r'-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?'
    flat = re.compile(r'\[\s*(%s(?:,\s*%s)*)\s*\]' % (number, number))

    def join(match):  # JSON strings hold no raw newline, so a match spanning lines is an array, never string text
        if '\n' not in match.group(0):
            return match.group(0)
        return '[' + ', '.join(x.strip() for x in match.group(1).split(',')) + ']'

    return flat.sub(join, text) + '\n'


def _thumbnail(run, frame_id):
    """JPEG bytes of the capture photo of `frame_id`, long edge at most THUMBNAIL_EDGE."""
    import cv2

    path = stage_file(run, 'manifest.json')
    rows = {int(r['frame_id']): r['path'] for r in load_json(path).get('frames', [])}
    image_path = Path(rows[int(frame_id)])
    if not image_path.is_absolute():
        image_path = path.parent / image_path
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f'Cannot decode {image_path}')
    h, w = image.shape[:2]
    factor = min(1.0, THUMBNAIL_EDGE / max(h, w))
    if factor < 1:
        image = cv2.resize(image, (max(1, round(w * factor)), max(1, round(h * factor))), interpolation=cv2.INTER_AREA)
    ok, data = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, THUMBNAIL_QUALITY])
    if not ok:
        raise ValueError('JPEG encoding failed')
    return data.tobytes(), image.shape[1], image.shape[0]


def build_package(source, out, name=None, cloud=True, thumbnail=True, overwrite=False):
    """Write the package of a recon export to `out`. Returns dict(path, manifest, notes)."""
    from .. import __version__

    export, run = locate(source)
    out = Path(out)
    if out.exists() and not overwrite:
        raise FileExistsError(f'{out} exists (pass overwrite to replace it)')
    if out.resolve().is_relative_to(export.resolve()):
        raise ValueError('Write the package outside the export folder')
    meta = load_json(export / 'scene.json')
    notes = []
    report = run / 'pose/report.json' if run is not None else None
    if 'scale_assumption' not in meta and report is not None and report.is_file():
        # Exports before 2026-12-15 did not copy these records from the pose report into scene.json.
        recorded = {k: v for k, v in load_json(report).items() if k in ('scale_assumption', 'up_uncertain')}
        if recorded:
            meta.update(recorded)
            notes.append('scale and up records taken from the run pose/report.json (the export predates copying them)')
    if meta.get('units', 'meters') != 'meters':
        raise ValueError(
            f'Scene units are {meta["units"]!r}; a package needs metres (reconstruct with metric poses or pose.metric)'
        )
    coordinates = meta.get('coordinates') or {}
    up = unit_world_up(meta.get('world_up', coordinates.get('world_up', [0, 0, 1])))
    angle = float(np.degrees(np.arccos(np.clip(up[2], -1.0, 1.0))))
    rotated = angle > 1e-6
    rotation = up_to_z(up) if rotated else np.eye(3)
    transform = np.eye(4)
    transform[:3, :3] = rotation
    scale, up_block, warnings = _provenance(meta, rotated)

    gaussian_path = export / (meta.get('preferred_model') or {}).get('path', 'gaussians.ply')
    with open(gaussian_path, 'rb') as f:
        count, properties, _ = R.ply_header(f, gaussian_path.stat().st_size)
    degree = R.gaussian_sh_degree(properties)
    gaussians = None  # the turned vertex array, when the scene is turned
    if rotated:
        gaussians = rotate_gaussians(read_ply(gaussian_path), rotation)
        members = [_Member(R.GAUSSIANS, buffers=ply_chunks(gaussians))]
        notes.append('turned the scene by %.3f degrees about the origin so that its up direction is +Z' % angle)
    else:
        members = [_Member(R.GAUSSIANS, path=gaussian_path)]

    with np.load(export / meta.get('cameras', 'cameras.npz'), allow_pickle=False) as z:
        ids, c2w, K, resolution = z['frame_ids'], z['c2w'].astype(float), z['K'].astype(float), z['resolution']
        stamps = z['timestamp_ns'] if 'timestamp_ns' in z.files else None
    training = {int(i) for i in (meta.get('capture_corridor') or {}).get('training_frame_ids', ids)}
    frames = []
    for i, frame in enumerate(ids):
        pose = transform @ c2w[i]
        pose[3] = [0.0, 0.0, 0.0, 1.0]
        row = dict(frame_id=int(frame), split='train' if int(frame) in training else 'test')
        if stamps is not None:
            row['timestamp_ns'] = int(stamps[i])
        row.update(width=int(resolution[0]), height=int(resolution[1]), K=K[i].tolist(), c2w=pose.tolist())
        frames.append(row)
    cameras_doc = dict(
        convention='c2w: 4x4 row-major, camera axes x right, y down, z forward (OpenCV), into the package frame (metres, '
        '+Z up). K: pinhole intrinsics in pixels of the width x height capture image, as used for training and rendering '
        '(gsplat samples pixel (u, v) at (u + 0.5, v + 0.5)); no distortion',
        frames=frames,
    )
    members.append(_Member(R.CAMERAS, buffers=[json.dumps(cameras_doc, separators=(',', ':')).encode()]))

    cloud_path = export / meta.get('cloud', 'cloud.ply')
    cloud_block = None
    if cloud_path.is_file():
        points = read_ply(cloud_path)
        xyz = np.stack([points['x'], points['y'], points['z']], 1).astype(float) @ rotation.T
        bounds = scene_bounds(xyz) if rotated or 'bounds' not in meta else dict(meta['bounds'], source=R.CLOUD)
        if cloud:
            if rotated:
                points = points.copy()
                for j, k in enumerate('xyz'):
                    points[k] = xyz[:, j]
                members.append(_Member(R.CLOUD, buffers=ply_chunks(points)))
            else:
                members.append(_Member(R.CLOUD, path=cloud_path))
            cloud_block = dict(count=len(points))
    else:
        centres = gaussians if gaussians is not None else read_ply(gaussian_path)
        bounds = dict(scene_bounds(np.stack([centres['x'], centres['y'], centres['z']], 1)), source=R.GAUSSIANS)
        notes.append('the export has no cloud.ply: bounds come from the Gaussian centres')

    view = meta.get('initial_view')
    view_block = None
    if isinstance(view, dict) and int(view.get('frame_id', -1)) in {int(f) for f in ids}:
        view_block = dict(
            frame_id=int(view['frame_id']),
            position=(rotation @ np.asarray(view['position'], float)).tolist(),
            look_at=(rotation @ np.asarray(view['target'], float)).tolist(),
        )
    thumb_block = None
    if thumbnail:
        frame = view_block['frame_id'] if view_block else next((int(f) for f in ids if int(f) in training), int(ids[0]))
        if run is None:
            notes.append('no thumbnail: the run folder with the capture photos was not found next to the export')
        else:
            try:
                data, width, height = _thumbnail(run, frame)
                members.append(_Member(R.THUMBNAIL, buffers=[data]))
                thumb_block = dict(frame_id=frame, width=width, height=height)
            except (ImportError, KeyError, OSError, ValueError) as error:
                notes.append(f'no thumbnail: {error}')

    fingerprint = export.parent.name if FINGERPRINT.match(export.parent.name) else None
    manifest = dict(
        format=R.FORMAT,
        format_version=FORMAT_VERSION,
        created_utc=datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
        producer=dict(name='Fly2Twin', command='recon package build', version=__version__),
        scene=dict(name=scene_name(name or meta.get('name') or default_name(export))),
        source=dict(kind='recon export', export_schema_version=meta.get('schema_version'), run_fingerprint=fingerprint),
        frame=dict(
            units='meters',
            up_axis='+Z',
            handedness='right',
            package_from_export=transform.tolist(),
            export_world_up=up.tolist(),
            rotation_deg=angle if rotated else 0.0,
        ),
        scale=scale,
        up=up_block,
        warnings=warnings,
        bounds=bounds,
        gaussians=dict(count=count, sh_degree=degree),
        cameras=dict(count=len(frames), train_count=sum(r['split'] == 'train' for r in frames)),
    )
    revision = _revision()
    if revision:
        manifest['producer']['revision'] = revision
    if meta.get('subtitle'):
        manifest['scene']['subtitle'] = str(meta['subtitle'])
    for key, block in (('cloud', cloud_block), ('thumbnail', thumb_block), ('initial_view', view_block)):
        if block is not None:
            manifest[key] = block
    manifest['files'] = {m.name: dict(bytes=m.size, sha256=m.sha256) for m in members}
    manifest_bytes = manifest_json(manifest).encode()

    out.parent.mkdir(parents=True, exist_ok=True)
    partial = out.with_name(out.name + '.partial')
    if partial.exists():
        partial.unlink()
    need = len(manifest_bytes) + sum(m.size for m in members) + SPACE_MARGIN
    free = shutil.disk_usage(out.parent).free
    if free < need:
        raise OSError(f'{out.parent} has {free / 2**30:.2f} GiB free; the package needs {need / 2**30:.2f} GiB')
    when = datetime.now(timezone.utc).timetuple()[:6]
    try:
        with zipfile.ZipFile(partial, 'x', compression=zipfile.ZIP_STORED, allowZip64=True) as archive:
            for member in [_Member(R.MANIFEST, buffers=[manifest_bytes]), *members]:
                info = zipfile.ZipInfo(member.name, date_time=when)
                info.compress_type = zipfile.ZIP_STORED
                info.external_attr = 0o100644 << 16
                info.file_size = member.size
                with archive.open(info, 'w', force_zip64=member.size >= 1 << 31) as stream:
                    for block in member.blocks():
                        stream.write(block)
        with R.open_package(partial) as package:
            notes += package.verify()
        os.replace(partial, out)
    finally:
        if partial.exists():
            partial.unlink()
    return dict(path=str(out), manifest=manifest, notes=notes)
