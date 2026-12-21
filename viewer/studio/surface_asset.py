"""只读表面输入：大文件只查头和长度；查询相机在这里解码，不执行包内代码。"""
import ast
import json
import math
import os
import stat
import struct
import zipfile
import zlib


MAX_RESOURCE = 512 * 1024 * 1024
MAX_QUERIES = 8192
MAX_NPY_HEADER = 4096


def _regular(path, limit=MAX_RESOURCE):
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= limit:
        raise ValueError(f"{path.name} 必须是非空普通文件，且不超过 {limit} 字节")
    return info


def inspect_mesh(path):
    """只接收固定步长的三角网格。无 face 声明时交回已有的点云/高斯入口。"""
    info = _regular(path)
    lines = []
    with path.open('rb') as src:
        while src.tell() < 65536:
            line = src.readline(65536 - src.tell())
            if not line:
                break
            words = line.split()
            if words == [b'end_header']:
                break
            if words and words[0] not in (b'comment', b'obj_info'):
                lines.append(words)
        else:
            raise ValueError('PLY 头部超过 64 KiB')
        offset = src.tell()
    if not any(row[:2] == [b'element', b'face'] for row in lines):
        return None
    if (not line.startswith(b'end_header') or not line.endswith(b'\n')
            or lines[:2] != [[b'ply'], [b'format', b'binary_little_endian', b'1.0']]
            or len(lines) not in (8, 11)
            or lines[2][:2] != [b'element', b'vertex'] or lines[-2][:2] != [b'element', b'face']
            or any(len(row) != 3 or not row[2].isdigit() or len(row[2]) > 10 or row[2].startswith(b'0')
                   for row in (lines[2], lines[-2]))):
        raise ValueError('需要 binary_little_endian PLY，依次包含 vertex 和 face')
    vertices, faces = int(lines[2][2]), int(lines[-2][2])
    names = (b'x', b'y', b'z', b'red', b'green', b'blue')
    for i, row in enumerate(lines[3:-2]):
        kinds = (b'float', b'float32') if i < 3 else (b'uchar', b'uint8')
        if len(row) != 3 or row[0] != b'property' or row[1] not in kinds or row[2] != names[i]:
            raise ValueError('网格顶点需要按顺序排列的 float XYZ，可附带 uchar RGB')
    face = lines[-1]
    if (len(face) != 5 or face[:2] != [b'property', b'list'] or face[2] not in (b'uchar', b'uint8')
            or face[3] not in (b'int', b'uint', b'int32', b'uint32')
            or face[4] not in (b'vertex_indices', b'vertex_index')):
        raise ValueError('网格需要 property list uchar int vertex_indices')
    stride = 12 if len(lines) == 8 else 15
    if vertices < 3 or faces < 1 or info.st_size != offset + vertices * stride + faces * 13:
        raise ValueError('三角网格顶点数、面数或文件长度不符')
    return vertices, faces, info


def _npy(src, size, shape, types):
    """只解释数值 NPY 的有限长度字面量头；绝不反序列化对象数组。"""
    magic = src.read(8)
    if magic[:6] != b'\x93NUMPY' or magic[6:] not in (b'\x01\x00', b'\x02\x00', b'\x03\x00'):
        raise ValueError('不支持的 NPY 格式')
    length = int.from_bytes(src.read(2 if magic[6] == 1 else 4), 'little')
    if not 0 < length <= MAX_NPY_HEADER:
        raise ValueError('NPY 头部长度无效')
    raw = src.read(length)
    if len(raw) != length or not raw.endswith(b'\n') or src.tell() % 4:
        raise ValueError('NPY 头部不完整或未对齐')
    try:
        header = ast.literal_eval(raw.decode('ascii').strip())
    except (SyntaxError, ValueError, TypeError, RecursionError):
        raise ValueError('NPY 头部无效') from None
    if (not isinstance(header, dict) or set(header) != {'descr', 'fortran_order', 'shape'}
            or header['fortran_order'] is not False or header['shape'] != shape
            or any(type(dim) is not int for dim in header['shape'])
            or not isinstance(header['descr'], str) or header['descr'] not in types):
        raise ValueError(f'需要 C 顺序、形状为 {shape}、类型为 {tuple(types)} 的 NPY')
    dtype = types[header['descr']]
    if size != src.tell() + math.prod(shape) * struct.calcsize('<' + dtype):
        raise ValueError('NPY 长度与形状不符')
    return dtype


def _pose(values):
    # OpenCV 相机到世界的刚体变换：三轴正交且右手，末行为 [0, 0, 0, 1]。
    rows = [list(values[i:i + 4]) for i in range(0, 16, 4)]
    x, y, z = rows[:3]
    cross = (x[1] * y[2] - x[2] * y[1], x[2] * y[0] - x[0] * y[2], x[0] * y[1] - x[1] * y[0])
    if (not all(math.isfinite(v) for v in values) or rows[3] != [0, 0, 0, 1]
            or any(abs(sum(a[k] * b[k] for k in range(3)) - (i == j)) > 1e-5
                   for i, a in enumerate(rows[:3]) for j, b in enumerate(rows[:3]))
            or any(abs(cross[i] - z[i]) > 1e-5 for i in range(3))):
        raise ValueError('c2w 需要有限的右手刚体变换')
    return rows


def _queries(path, count):
    _regular(path, 2 * 1024 * 1024)
    try:
        with zipfile.ZipFile(path) as archive:
            if sorted(archive.namelist()) != ['c2w.npy', 'frame.npy']:
                raise ValueError('poses.npz 仅支持 c2w 和 frame')

            def records(name, shape, types):
                info = archive.getinfo(name)
                if (info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)
                        or info.file_size > 8 * math.prod(shape) + MAX_NPY_HEADER + 12 or info.flag_bits & 1):
                    raise ValueError(f'poses.npz 中的 {name} 大小或压缩方式无效')
                with archive.open(info) as src:
                    dtype = _npy(src, info.file_size, shape, types)
                    data = src.read(info.file_size)
                    if len(data) != math.prod(shape) * struct.calcsize('<' + dtype):
                        raise ValueError('poses.npz 中的数组不完整')
                    return struct.iter_unpack('<' + str(math.prod(shape[1:])) + dtype, data)

            poses = records('c2w.npy', (count, 4, 4), {'<f4': 'f', '<f8': 'd'})
            frames = records('frame.npy', (count,), {'<i4': 'i', '<i8': 'q', '<u4': 'I', '<u8': 'Q'})
            result = []
            for (frame,), pose in zip(frames, poses):
                if not 0 <= frame < 2 ** 53:
                    raise ValueError('查询帧号超出范围')
                result.append({'frame': frame, 'c2w': _pose(pose)})
            return result
    except (zipfile.BadZipFile, EOFError, NotImplementedError, zlib.error, struct.error) as exc:
        raise ValueError('poses.npz 格式无效') from exc


def _manifest(path):
    _regular(path, 65536)
    try:
        with path.open('rb') as src:
            doc = json.loads(src.read(65536).decode('utf-8'))
    except RecursionError:
        raise ValueError('manifest.json 嵌套过深') from None
    if (not isinstance(doc, dict) or doc.get('version') != 3 or doc.get('units') != 'm'
            or doc.get('camera') != 'OpenCV C2W, integer pixel centres'):
        raise ValueError('需要 v3 米制表面包及 OpenCV C2W 相机')
    counts = ('mesh_vertices', 'mesh_faces', 'patch_count', 'queries', 'route_count')
    if (any(type(doc.get(k)) is not int or doc[k] < 1 for k in counts)
            or not doc['route_count'] <= doc['queries'] <= MAX_QUERIES):
        raise ValueError('manifest.json 网格、面片或查询数量无效')
    K, resolution = doc.get('K'), doc.get('resolution')
    if (not isinstance(resolution, list) or len(resolution) != 2
            or any(type(v) is not int or not 0 < v <= 65536 for v in resolution)
            or not isinstance(K, list) or len(K) != 3
            or any(not isinstance(row, list) or len(row) != 3 for row in K)
            or any(type(v) not in (int, float) or not -1e9 < v < 1e9 for row in K for v in row)
            or K[0][0] <= 0 or K[1][1] <= 0 or K[0][1] or K[1][0] or K[2] != [0, 0, 1]):
        raise ValueError('manifest.json 的 K 或 resolution 无效')
    return doc


def load(path, asset_id, mesh=None):
    """只登记两个固定 URL，不把清单内的文件名、散列目录或代码交给浏览器。"""
    base = f'/surface/{asset_id}/'
    package = mesh is None
    if package:
        doc = _manifest(path / 'manifest.json')
        mesh_path = path / 'surface.ply'
        mesh = inspect_mesh(mesh_path)
        if not mesh or mesh[:2] != (doc['mesh_vertices'], doc['mesh_faces']):
            raise ValueError('surface.ply 和 manifest.json 声明的网格不一致')
    else:
        mesh_path = path
    vertices, faces, info = mesh
    surface = dict(mesh=base + 'surface.ply', vertices=vertices, faces=faces, upAxis='z',
                   patches=None, patchCount=0, K=None, resolution=None, queries=[], routeCount=0)
    files = {surface['mesh']: (mesh_path, info)}
    if package:
        patches = path / 'patches.npy'
        info = _regular(patches)
        with patches.open('rb') as src:
            _npy(src, info.st_size, (doc['patch_count'], 22), {'<f4': 'f'})
        surface.update(patches=base + 'patches.npy', patchCount=doc['patch_count'], K=doc['K'],
                       resolution=doc['resolution'], routeCount=doc['route_count'],
                       queries=_queries(path / 'poses.npz', doc['queries']))
        files[surface['patches']] = (patches, info)
    return surface, files


def unchanged(actual, expected):
    """在已打开的句柄上比对，避免目录构建后文件被换成指向别处的链接。"""
    return (os.path.samestat(expected, actual) and expected.st_size == actual.st_size
            and expected.st_mtime_ns == actual.st_mtime_ns)
