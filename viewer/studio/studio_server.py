#!/usr/bin/env python3
"""工作台目录与只读 HTTP 服务：点云、导出场景、表面和旧配置共用一个入口。

本模块只使用 Python 标准库。它复用 serve.py 的点云校验、来源/轨迹路由和
make_handler，以及导出目录的 scene.json 合约；不写输入文件，不重新排列点。
对外接口：

    catalog, resources = build_catalog(inputs, ...)
    Handler = make_studio_handler(catalog, resources)

catalog 是 JSON 可序列化目录（title/default/cache_mib/methods/assets）。
resources 只给服务端用，含真实路径和已登记的场景资源。
"""
import copy
import json
import math
import os
import re
import shutil
from pathlib import Path, PurePosixPath
from types import SimpleNamespace
from urllib.parse import unquote, urlsplit

try:  # 作为包导入时用相对导入；直接运行时退回同目录导入
    from . import serve, surface_asset
    from .provenance_store import ProvenanceStore, fingerprint
except ImportError:
    import serve
    import surface_asset
    from provenance_store import ProvenanceStore, fingerprint


ROOT = Path(__file__).resolve().parent
WEB_ROOT = ROOT / "web"
REPO_ROOT = ROOT.parents[1]
VIEWER_ROOT = REPO_ROOT / "viewer"
MANIFEST_SCHEMA = "studio-catalog/v1"

# 工作台自己的静态文件；只按文件名登记，不做目录遍历。
STUDIO_FILES = {"studio.html", "studio.mjs", "studio.css", "studio-ui.mjs",
                "surface.html", "surface.mjs", "surface-core.mjs", "surface-render.mjs",
                "tour-core.mjs", "studio-tour.mjs", "studio-tour.css", "scene-navigation.mjs"}
# 旧点云视口的模块仍从根路径取；/points.html 用旧 index.html，旧入口继续可用。
LEGACY_FILES = {"index.html", "compare.html", "compare.js", "ply-core.mjs", "ply-worker.js",
                "points-camera.mjs", "points-coords.mjs",
                "scene-cache.mjs", "source-core.mjs", "pick.js", "trajectory-core.mjs", "viewer.js"}
MIME_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".mjs": "text/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".svg": "image/svg+xml",
    ".ico": "image/x-icon",
    ".glb": "model/gltf-binary",
    ".gltf": "model/gltf+json",
    ".bin": "application/octet-stream",
    ".ply": "application/octet-stream",
    ".spz": "application/octet-stream",
    ".splat": "application/octet-stream",
    ".npz": "application/octet-stream",
    ".wasm": "application/wasm",
    ".ktx2": "image/ktx2",
    ".hdr": "image/vnd.radiance",
    ".exr": "image/x-exr",
    ".woff2": "font/woff2",
    ".txt": "text/plain; charset=utf-8",
}
SCENE_SUFFIXES = {".ply", ".spz", ".splat", ".glb", ".gltf", ".bin", ".json", ".npz",
                  ".png", ".jpg", ".jpeg", ".webp", ".ktx2", ".hdr", ".exr", ".wasm"}
VIEWER_PREFIXES = ("src/", "vendor/", "assets/")
ID_RE = re.compile(r"[A-Za-z0-9_-]+")


def _positive(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} 需要为正整数")
    return value


def _slug(text, fallback):
    text = re.sub(r"[^A-Za-z0-9_-]+", "-", str(text)).strip("-")
    return text or fallback


def _unique(base, used):
    key, n = base, 2
    while key in used:
        key = f"{base}-{n}"
        n += 1
    used.add(key)
    return key


def _unique_avoid(base, used, forbidden):
    key, n = base, 2
    while key in used or key in forbidden:
        key = f"{base}-{n}"
        n += 1
    used.add(key)
    return key


def _inside(root, path):
    root, path = Path(root).resolve(), Path(path).resolve()
    return os.path.commonpath([str(root), str(path)]) == str(root)


def _resolve_under(root, value):
    if not isinstance(value, str) or not value:
        raise ValueError("场景资源路径需要为非空字符串")
    if value.startswith(("http://", "https://", "data:")):
        raise ValueError(f"场景资源必须是同源本地文件：{value}")
    path = Path(value).expanduser()
    path = (root / path).resolve() if not path.is_absolute() else path.resolve()
    if not _inside(root, path):
        raise ValueError(f"场景资源超出导出目录：{value}")
    return path


def _safe_relative(value):
    if not isinstance(value, str) or not value or "\\" in value:
        return None
    rel = PurePosixPath(value)
    if rel.is_absolute() or any(part in ("", ".", "..") for part in rel.parts):
        return None
    return rel.as_posix()


def _world_up(document):
    raw = document.get("world_up")
    if raw is None:
        coordinates = document.get("coordinates")
        raw = coordinates.get("world_up") if isinstance(coordinates, dict) else None
    if raw is None:
        return [0.0, 0.0, 1.0]
    if (not isinstance(raw, (list, tuple)) or len(raw) != 3
            or any(type(v) not in (int, float) or not math.isfinite(v) for v in raw)):
        raise ValueError("scene.json 的 world_up 需要三个有限数")
    norm = math.sqrt(sum(float(v) ** 2 for v in raw))
    if norm < 1e-9:
        raise ValueError("scene.json 的 world_up 不能为零向量")
    return [float(v) / norm for v in raw]


def _axis_from_up(up):
    return "y" if abs(float(up[1])) > abs(float(up[2])) else "z"


def _up_from_axis(axis):
    return [0.0, 1.0, 0.0] if axis == "y" else [0.0, 0.0, 1.0]


PATH_KEYS = {"path", "image_path", "rgb_path", "depth_path", "mask_path", "source",
             "file", "file_path", "filename", "dir", "directory", "root", "checkpoint",
             "checkpoint_path", "cache_path", "log_path", "thumbnail_path"}


def _looks_like_path(value):
    return value.startswith(("/", "~")) or bool(re.match(r"^[A-Za-z]:[\\/]", value))


def _sanitize_public(value):
    """目录 JSON 与 manifest 只放显示名/相对资源，绝不带本机绝对路径。"""
    if isinstance(value, dict):
        out = {}
        for key, item in value.items():
            if key in PATH_KEYS or key.lower().endswith("_path"):
                continue
            out[key] = _sanitize_public(item)
        return out
    if isinstance(value, list):
        return [_sanitize_public(item) for item in value]
    if isinstance(value, str) and _looks_like_path(value):
        return PurePosixPath(value.replace("\\", "/")).name or "."
    return value


def _number_matrix(matrix, rows, cols):
    if (not isinstance(matrix, (list, tuple)) or len(matrix) != rows
            or any(not isinstance(row, (list, tuple)) or len(row) != cols for row in matrix)
            or any(type(v) not in (int, float) or not math.isfinite(v) for row in matrix for v in row)):
        return None
    return [[float(v) for v in row] for row in matrix]


def _capture_calibration(document):
    """把导出 scene.json 的 capture_cameras 缩成前端够用的单条标定。"""
    cameras = document.get("capture_cameras")
    if not isinstance(cameras, list) or not cameras:
        return None
    opening = document.get("initial_view")
    frame = opening.get("frame_id") if isinstance(opening, dict) else None
    record = next((c for c in cameras if isinstance(c, dict) and c.get("frame_id") == frame), None)
    record = record or next((c for c in cameras if isinstance(c, dict)), None)
    if not record:
        return None
    K = _number_matrix(record.get("K"), 3, 3)
    resolution = record.get("resolution")
    if (K is None or not isinstance(resolution, (list, tuple)) or len(resolution) != 2
            or any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0 for v in resolution)):
        return None
    out = {"K": K, "resolution": [float(resolution[0]), float(resolution[1])]}
    if isinstance(record.get("frame_id"), (int, str)):
        out["frame_id"] = record["frame_id"]
    if isinstance(record.get("fov"), dict):
        out["fov"] = copy.deepcopy(record["fov"])
    return out


def inspect_gaussian_ply(path, declared_degree=None):
    """核验完整 SH Gaussian PLY 的头部、列数和文件长度。

    不接受只有 f_dc 的预览模型；f_rest 必须是 3×((d+1)^2−1) 列且编号连续。
    """
    info = serve.inspect_ply_header(path)
    kinds = dict(zip(info["names"], info["types"]))
    for name in ("x", "y", "z", "opacity",
                 "f_dc_0", "f_dc_1", "f_dc_2",
                 "scale_0", "scale_1", "scale_2",
                 "rot_0", "rot_1", "rot_2", "rot_3"):
        if kinds.get(name) != "float":
            raise ValueError(f"Gaussian PLY 缺少 float 属性 {name}：{path}")
    rest = []
    for name in info["names"]:
        match = re.fullmatch(r"f_rest_(\d+)", name)
        if match:
            rest.append(int(match.group(1)))
    if sorted(rest) != list(range(len(rest))):
        raise ValueError(f"Gaussian PLY 的 f_rest 编号不连续：{path}")
    for index in rest:
        if kinds.get(f"f_rest_{index}") != "float":
            raise ValueError(f"Gaussian PLY 的 f_rest_{index} 需要 float：{path}")
    if len(rest) % 3:
        raise ValueError(f"Gaussian PLY 的 f_rest 列数不能被 3 整除：{path}")
    coefficients = len(rest) // 3
    if coefficients < 1:
        raise ValueError(f"只有 DC 颜色，不是完整 SH 模型：{path}")
    total = coefficients + 1
    degree = math.isqrt(total) - 1
    if (degree + 1) ** 2 != total:
        raise ValueError(f"Gaussian PLY 的 SH 列数不是平方数：{path}")
    if declared_degree is not None:
        if type(declared_degree) is not int or declared_degree != degree:
            raise ValueError(f"scene.json 声明 SH 阶数 {declared_degree}，头部实际为 {degree}：{path}")
    return {"count": info["count"], "stride": info["stride"], "degree": degree,
            "rest_count": len(rest), "offset": info["offset"]}


def _register_scene_file(root, files, value, *, required=False):
    """登记 scene.json 引用的同目录文件，返回可写进 manifest 的相对路径。"""
    if value is None or value == "":
        return None
    if not isinstance(value, str):
        if required:
            raise ValueError("场景模型路径需要为字符串")
        return None
    try:
        path = _resolve_under(root, value)
    except ValueError:
        if required:
            raise
        return None
    if not path.is_file():
        if required:
            raise ValueError(f"场景引用的文件不存在：{value}")
        return None
    if path.suffix.lower() not in SCENE_SUFFIXES:
        if required:
            raise ValueError(f"场景引用的文件类型不支持：{value}")
        return None
    rel = path.relative_to(Path(root).resolve()).as_posix()
    files[rel] = path
    return rel


def _scene_manifest(document, root, files, preferred_rel, preferred, gauss, cloud_rel):
    """从导出 scene.json 生成脱敏、同源、只含已登记资源的 manifest。"""
    manifest = {}
    for key in ("schema_version", "id", "name", "subtitle", "units", "coordinate_system",
                "bounds", "coordinates", "capture_cameras", "capture_corridor", "initial_view",
                "viewer_requirements", "training_sh_degree", "preview_sh_degree", "gaussian_count"):
        if key in document:
            manifest[key] = _sanitize_public(copy.deepcopy(document[key]))
    manifest["world_up"] = _world_up(document)
    manifest["preferred_model"] = {
        "path": preferred_rel,
        "format": str(preferred.get("format", "INRIA Gaussian PLY")),
        "sh_degree": gauss["degree"],
        "full_sh": True,
    }
    manifest["training_sh_degree"] = gauss["degree"]
    manifest["gaussian_count"] = gauss["count"]
    if "units" not in manifest:
        manifest["units"] = "unknown"

    preview_model = document.get("preview_model")
    if isinstance(preview_model, dict):
        preview_rel = _register_scene_file(root, files, preview_model.get("path"))
        if preview_rel:
            preview = {k: _sanitize_public(copy.deepcopy(v))
                       for k, v in preview_model.items() if k != "path"}
            preview.update(path=preview_rel, sh_degree=0, full_sh=False)
            manifest["preview_model"] = preview
    preview_rel = _register_scene_file(root, files, document.get("preview"))
    if preview_rel:
        manifest["preview"] = preview_rel
    if cloud_rel:
        manifest["cloud"] = cloud_rel
    gaussians_rel = _register_scene_file(root, files, document.get("gaussians"))
    if gaussians_rel:
        manifest["gaussians"] = gaussians_rel
    cameras_rel = _register_scene_file(root, files, document.get("cameras"))
    if cameras_rel:
        manifest["cameras"] = cameras_rel
    web_assets = document.get("web_assets")
    if isinstance(web_assets, dict):
        kept = {}
        for name, value in web_assets.items():
            rel = _register_scene_file(root, files, value)
            if rel:
                kept[name] = rel
        if kept:
            manifest["web_assets"] = kept
    for key in ("droneModel", "drone_model"):
        value = document.get(key)
        if isinstance(value, dict):
            rel = _register_scene_file(root, files, value.get("url"))
            if rel:
                drone = {k: _sanitize_public(copy.deepcopy(v))
                         for k, v in value.items() if k != "url"}
                drone["url"] = rel
                manifest[key] = drone
        else:
            rel = _register_scene_file(root, files, value)
            if rel:
                manifest[key] = rel
    return manifest


def _load_export(directory, *, preview_points, up_axis, used_methods, used_assets,
                 identity=None, title=None, units=None, frame=None, provenance=None,
                 cloud_override=None, trajectory=None, window_id=1, entry=None, image_dirs=()):
    """读取一个导出目录，返回 (点云方法或 None, asset, 场景资源记录, 点云记录或 None)。

    config 里的 scene/manifest 条目可以覆盖 id/title/独立 cloud/provenance/trajectory，
    这样旧配置和新导出目录能在一个工作台里组合使用。
    """
    entry = entry or {}
    directory = Path(directory).resolve()
    scene_path = directory / "scene.json"
    if not scene_path.is_file():
        raise ValueError(f"导出目录缺少 scene.json：{directory}")
    document = json.loads(scene_path.read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise ValueError(f"scene.json 需要 JSON 对象：{scene_path}")

    preferred = document.get("preferred_model")
    if not isinstance(preferred, dict):
        preferred = {"path": document.get("gaussians", "gaussians.ply")}
    preferred_path = _resolve_under(directory, preferred.get("path", ""))
    if not preferred_path.is_file():
        if (directory / "preview.splat").is_file():
            raise ValueError(f"只有 preview.splat，没有完整 SH gaussians.ply：{directory}")
        raise ValueError(f"导出目录缺少完整 SH 模型：{preferred_path}")
    if preferred_path.suffix.lower() != ".ply":
        raise ValueError("完整模型需要 SH PLY；SPZ 只能作为可选 web 资源")
    declared_degree = preferred.get("sh_degree")
    if declared_degree is not None and type(declared_degree) is not int:
        raise ValueError("scene.json 的 preferred_model.sh_degree 需要整数")
    if preferred.get("full_sh") is False:
        raise ValueError("scene.json 声明 preferred_model 不是完整 SH 模型")
    gauss = inspect_gaussian_ply(preferred_path, declared_degree)

    files = {}
    preferred_rel = _register_scene_file(directory, files, str(preferred_path), required=True)
    cloud_rel = _register_scene_file(directory, files, document.get("cloud"))
    world_up = _world_up(document)
    configured_up = entry.get("world_up")
    if (isinstance(configured_up, (list, tuple)) and len(configured_up) == 3
            and all(type(v) in (int, float) and math.isfinite(v) for v in configured_up)
            and any(float(v) for v in configured_up)):
        norm = math.sqrt(sum(float(v) ** 2 for v in configured_up))
        world_up = [float(v) / norm for v in configured_up]
    scene_name = str(document.get("name") or directory.name)
    base = str(document.get("id") or directory.name)
    if identity is not None:
        if not ID_RE.fullmatch(identity):
            raise ValueError(f"场景方法 id 只允许英文字母、数字、下划线和连字符：{identity}")
        if identity in used_methods:
            raise ValueError(f"方法 id 重复：{identity}")
        method_id = identity
        used_methods.add(method_id)
    elif cloud_override is not None or cloud_rel:
        method_id = _unique(_slug(identity or base, "scene"), used_methods)
    else:
        method_id = None

    cloud_path = None
    if cloud_override is not None:
        cloud_path = Path(cloud_override).resolve()
        if not cloud_path.is_file():
            raise ValueError(f"配置的独立点云不存在：{cloud_path}")
    elif cloud_rel:
        cloud_path = _resolve_under(directory, cloud_rel)
    cloud_method, cloud_record = None, None
    if cloud_path is None:
        if provenance is not None:
            raise ValueError("provenance 需要对应的点云，当前场景没有 cloud 也没有 ply")
        if trajectory is not None:
            raise ValueError("trajectory 需要对应的点云，当前场景没有 cloud 也没有 ply")
        if identity is not None and method_id is not None:
            used_methods.discard(method_id)
    if cloud_path is not None:
        info = serve.inspect_ply(cloud_path)
        step = max(1, math.ceil(info["count"] / preview_points))
        calibration = entry.get("captureCalibration")
        if calibration is None:
            calibration = _capture_calibration(document)
        cloud_method = {
            "id": method_id,
            "title": str(_sanitize_public(title or f"{scene_name} · 点云")),
            "description": str(_sanitize_public(entry.get("description", document.get("subtitle", "")))),
            "filter_note": str(_sanitize_public(entry.get("filter_note", "保留点云文件中的全部点"))),
            "ply": f"/cloud/{method_id}/full.ply",
            "full": f"/cloud/{method_id}/full.ply",
            "full_points": info["count"],
            "preview": f"/cloud/{method_id}/preview.ply",
            "preview_points": math.ceil(info["count"] / step),
            "preview_stride": step,
            "up_axis": entry.get("up_axis") or up_axis or _axis_from_up(world_up),
            "native_window_ids": bool(info.get("native_window_ids")),
            "bounds_yup": entry.get("bounds_yup"),
            "source": cloud_path.name,
            "world_up": world_up,
        }
        if calibration is not None:
            cloud_method["captureCalibration"] = calibration
        cloud_record = {"path": cloud_path, "info": info, "step": step,
                        "window_id": int(entry.get("window_id", window_id))}
        if not 0 <= cloud_record["window_id"] <= 255:
            raise ValueError("window_id 范围为 0 到 255")
        if provenance is not None:
            sidecar = Path(provenance).resolve()
            cloud_record["provenance"] = ProvenanceStore(
                sidecar, cloud_path, info, cloud_record["window_id"], method_id, image_dirs)
            cloud_method["provenance"] = f"/cloud/{method_id}/sources.json"
        if trajectory is not None:
            document_trajectory = serve.read_trajectory(Path(trajectory).resolve())
            cloud_record["trajectory"] = {"path": Path(trajectory).resolve(),
                                          "revision": fingerprint(Path(trajectory).resolve()),
                                          "document": document_trajectory}
            cloud_method["trajectory"] = f"/cloud/{method_id}/trajectory.json"
            cloud_method["trajectory_counts"] = serve.trajectory_counts(document_trajectory)

    manifest = _scene_manifest(document, directory, files, preferred_rel, preferred, gauss, cloud_rel)
    # Only a per-viewer override. Never rewrite the export or invent a camera pose.
    if 'opening_frame' in entry:
        first = entry['opening_frame']
        corridor = manifest.get('capture_corridor', {})
        if (type(first) is not int or first not in corridor.get('training_frame_ids', [])
                or first not in corridor.get('frame_ids', [])):
            raise ValueError('opening_frame 必须是该场景已有的训练帧号')
        manifest['studio_opening_frame'] = first
    if identity is not None and not cloud_method:
        if identity in used_assets:
            raise ValueError(f"asset id 重复：{identity}")
        asset_id = identity
        used_assets.add(asset_id)
    elif cloud_method and cloud_method["id"] not in used_assets:
        # 场景有点云时让 asset id 与点云方法 id 相同；两者都已在各自命名空间唯一。
        asset_id = cloud_method["id"]
        used_assets.add(asset_id)
    else:
        asset_id = _unique_avoid(_slug(base, "scene"), used_assets, used_methods)
    asset = {
        "id": asset_id,
        "title": str(_sanitize_public(title or document.get("name") or base)),
        "points": cloud_method["id"] if cloud_method else None,
        "manifest": f"/scene/{asset_id}/scene.json",
        "units": str(_sanitize_public(units or document.get("units") or "unknown")),
        "frame": str(_sanitize_public(frame or entry.get("frame") or _scene_frame(document) or asset_id)),
        "world_up": world_up,
    }
    summary = entry.get("summary") or document.get("subtitle")
    if summary:
        asset["summary"] = str(_sanitize_public(summary))
    if cloud_rel:
        files[cloud_rel] = _resolve_under(directory, cloud_rel)
    record = {"root": directory, "manifest_path": scene_path, "document": manifest,
              "files": files, "revision": fingerprint(scene_path)}
    return cloud_method, asset, record, cloud_record

def _legacy_catalog(config, plys, labels, *, preview_points, cache_mib, up_axis, no_provenance):
    """调用旧 load_catalog，保留 --config 的 id/轨迹/来源语义。"""
    if config is None and not plys:
        return None, {}
    args = SimpleNamespace(
        config=config, ply=[str(p) for p in plys] if plys else None,
        label=list(labels) if labels else None, provenance=None,
        no_provenance=no_provenance, default=None, cache_mib=cache_mib,
        up_axis=up_axis, preview_points=preview_points,
    )
    return serve.load_catalog(args)


def _legacy_assets(catalog, units="unknown", frame="ply", frames=None, method_units=None):
    assets = []
    for method in catalog["methods"]:
        asset = {"id": method["id"], "title": method["title"], "points": method["id"],
                 "manifest": None,
                 "units": (method_units or {}).get(method["id"], units),
                 "frame": (frames or {}).get(method["id"], frame),
                 "world_up": list(method.get("world_up", _up_from_axis(method.get("up_axis", "z"))))}
        if method.get("description"):
            asset["summary"] = method["description"]
        assets.append(asset)
    return assets


def _scene_frame(document):
    """显式声明的共同坐标标识；没有就不猜测，调用方用唯一 asset id 代表独立空间。"""
    for key in ("frame", "coordinate_frame", "world_frame"):
        value = document.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    coordinates = document.get("coordinates")
    if isinstance(coordinates, dict):
        value = coordinates.get("frame")
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def _find_scene_for(path):
    scene = path.parent / "scene.json"
    if not scene.is_file():
        return None
    try:
        document = json.loads(scene.read_text(encoding="utf-8"))
        if not isinstance(document, dict):
            return None
        preferred = document.get("preferred_model")
        references = [
            preferred.get("path") if isinstance(preferred, dict) else None,
            document.get("gaussians"), document.get("cloud"), document.get("preview"),
            document.get("cameras"),
        ]
        preview = document.get("preview_model")
        if isinstance(preview, dict):
            references.append(preview.get("path"))
        web_assets = document.get("web_assets")
        if isinstance(web_assets, dict):
            references.extend(web_assets.values())
        for key in ("droneModel", "drone_model"):
            value = document.get(key)
            references.append(value.get("url") if isinstance(value, dict) else value)
        for value in references:
            if isinstance(value, str) and value and (path.parent / value).resolve() == path.resolve():
                return path.parent
    except (OSError, ValueError):
        return None
    return None


def build_catalog(inputs, *, config=None, labels=None, preview_points=2_000_000,
                  cache_mib=640, up_axis=None, default=None,
                  no_provenance=False, web_root=None, viewer_root=None):
    """从混合输入构建工作台目录。

    inputs 可含：RGB 或三角网格 PLY、表面包目录、导出目录、scene.json、旧 JSON 配置。
    config 可另给旧 --config 路径或已解析对象。返回 (catalog, resources)。
    """
    _positive(preview_points, "preview_points")
    if type(cache_mib) is not int or cache_mib < 0:
        raise ValueError("cache_mib 不能为负数")
    if up_axis not in (None, "y", "z"):
        raise ValueError("up_axis 只支持 y 或 z")
    if labels is not None and not isinstance(labels, (list, tuple)):
        raise ValueError("labels 需要是列表")
    if inputs is None:
        inputs = []
    if isinstance(inputs, (str, Path)):
        inputs = [inputs]
    inputs = list(inputs)
    if labels is not None and len(labels) != len(inputs):
        raise ValueError("labels 的数量需要与 inputs 一致")

    legacy_plys, legacy_labels, export_dirs = [], [], []
    surface_inputs = []
    configs = []
    if config is not None:
        configs.append(config)
    seen_exports = set()
    for index, item in enumerate(inputs):
        path = Path(item).expanduser().resolve()
        if not path.exists():
            raise ValueError(f"输入不存在：{path}")
        if path.is_dir():
            is_export = (path / "scene.json").is_file()
            # 表面包中的其他文件（包括 scene.json）不参与资源登记。
            if (path / "manifest.json").is_file() and (not is_export or (path / "patches.npy").exists()):
                surface_inputs.append((index, path, None))
                continue
            if not is_export:
                raise ValueError(f"目录缺少 scene.json 或表面包 manifest.json：{path}")
            if path not in seen_exports:
                seen_exports.add(path)
                export_dirs.append(path)
            continue
        suffix = path.suffix.lower()
        if suffix == ".json":
            document = json.loads(path.read_text(encoding="utf-8"))
            if path.name == "scene.json" or (isinstance(document, dict) and "preferred_model" in document):
                if path.parent not in seen_exports:
                    seen_exports.add(path.parent)
                    export_dirs.append(path.parent)
            elif isinstance(document, dict) and "methods" in document:
                configs.append(path)
            else:
                raise ValueError(f"无法识别的 JSON 输入：{path}")
        elif suffix == ".ply":
            if not path.is_file():
                raise ValueError(f"需要普通 PLY 文件：{path}")
            try:
                names = serve.inspect_ply_header(path)["names"]
            except ValueError:
                # 旧入口只允许 vertex；有面时单独核验，不能把网格当成顶点云。
                mesh = surface_asset.inspect_mesh(path)
                if mesh is None:
                    raise
                surface_inputs.append((index, path, mesh))
                continue
            if "f_dc_0" in names:
                scene = _find_scene_for(path)
                if scene is None:
                    raise ValueError(
                        f"Gaussian PLY 没有采集包（同目录 scene.json / 相机标定）；"
                        f"不会猜相机，请提供导出目录或 scene.json：{path}")
                if scene not in seen_exports:
                    seen_exports.add(scene)
                    export_dirs.append(scene)
            else:
                legacy_plys.append(path)
                legacy_labels.append(labels[index] if labels is not None else None)
        elif suffix in (".spz", ".splat"):
            scene = _find_scene_for(path)
            if scene is None:
                raise ValueError(
                    f"{suffix} 只是场景资源或预览，缺少同目录 scene.json 与完整 SH PLY；"
                    f"不会猜相机，请提供导出目录：{path}")
            if scene not in seen_exports:
                seen_exports.add(scene)
                export_dirs.append(scene)
        else:
            raise ValueError(f"不支持的输入类型：{path}")
    if len(configs) > 1:
        raise ValueError("一次只能指定一个 --config")

    config_doc, config_base = None, Path.cwd()
    if configs:
        if isinstance(configs[0], dict):
            config_doc = copy.deepcopy(configs[0])
        else:
            config_path = Path(configs[0]).resolve()
            config_doc = json.loads(config_path.read_text(encoding="utf-8"))
            config_base = config_path.parent
        if not isinstance(config_doc, dict) or not isinstance(config_doc.get("methods"), list):
            raise ValueError("配置需要包含 methods 数组")
        config_doc.setdefault("title", "RGB 点云对照")
        config_doc["image_dirs"] = [str(d) for d in serve.image_dirs(config_base, config_doc.get("image_dirs", []))]
        raw_entries = config_doc["methods"]
        legacy_entries, scene_entries = [], []
        for index, entry in enumerate(raw_entries):
            if not isinstance(entry, dict):
                raise ValueError("配置的每个 method 需要 JSON 对象")
            entry = copy.deepcopy(entry)
            entry.setdefault("id", f"cloud_{index + 1}")
            raw_entries[index] = entry
            if entry.get("scene") or entry.get("manifest"):
                scene_entries.append(entry)
            elif entry.get("ply"):
                legacy_entries.append(entry)
            else:
                raise ValueError("每个 method 需要 ply，或 scene/manifest 指向导出目录")
        config_doc["methods"] = raw_entries
        # 旧 load_catalog 接受配置对象时以当前目录为基准；这里先按配置文件目录解析，
        # 保留 --config 文件中相对路径的原语义。
        for entry in legacy_entries:
            for key in ("ply", "trajectory", "provenance"):
                value = entry.get(key)
                if isinstance(value, str) and value and value != "-":
                    entry[key] = str(serve.resolve_file(config_base, value))
    else:
        legacy_entries, scene_entries = [], []

    legacy_catalog, legacy_files = None, {}
    if legacy_entries:
        legacy_config = copy.deepcopy(config_doc)
        legacy_config["methods"] = legacy_entries
        legacy_ids = {entry["id"] for entry in legacy_entries}
        if legacy_config.get("default") not in legacy_ids:
            legacy_config["default"] = legacy_entries[0]["id"]
        legacy_catalog, legacy_files = _legacy_catalog(
            legacy_config, [], [], preview_points=preview_points, cache_mib=cache_mib,
            up_axis=up_axis, no_provenance=no_provenance)
    if legacy_plys:
        if any(label is not None for label in legacy_labels):
            ply_labels = [label if label is not None else path.stem
                          for label, path in zip(legacy_labels, legacy_plys)]
        else:
            ply_labels = None
        ply_catalog, ply_files = _legacy_catalog(
            None, legacy_plys, ply_labels,
            preview_points=preview_points, cache_mib=cache_mib, up_axis=up_axis, no_provenance=True)
        if legacy_catalog is None:
            legacy_catalog, legacy_files = ply_catalog, ply_files
        else:
            legacy_catalog["methods"].extend(ply_catalog["methods"])
            legacy_files.update(ply_files)

    methods, files, assets = [], {}, []
    used_methods, used_assets = set(), set()
    config_units = str(config_doc.get("units", "unknown")) if config_doc else "unknown"
    config_frame = str(config_doc.get("frame") or config_doc.get("world_frame") or "ply") if config_doc else "ply"
    # A naked PLY declares no shared origin or scale. Retain the legacy comparison
    # config's common frame, but never apply it to unrelated positional inputs.
    # Reopening the very same file twice is safe; never expose its filesystem path.
    raw_frames, frames, method_units = {}, {}, {}
    if legacy_plys:
        for method, path in zip(ply_catalog['methods'], legacy_plys):
            frames[method['id']] = raw_frames.setdefault(path.resolve(), f'input-ply:{len(raw_frames) + 1}')
            method_units[method['id']] = 'unknown'
    if config_doc:
        for entry in config_doc.get("methods", []):
            if isinstance(entry, dict) and isinstance(entry.get("frame"), str):
                frames[str(entry.get("id", ""))] = entry["frame"]
            if isinstance(entry, dict) and isinstance(entry.get("units"), str):
                method_units[str(entry.get("id", ""))] = entry["units"]
    if legacy_catalog is not None:
        for method in legacy_catalog["methods"]:
            if method["id"] in used_methods:
                raise ValueError(f"方法 id 重复：{method['id']}")
            used_methods.add(method["id"])
            method["full"] = method.get("full", method["ply"])
            if method.get("source"):
                method["source"] = PurePosixPath(str(method["source"]).replace("\\", "/")).name
            if method.get("captureCalibration") is not None:
                method["captureCalibration"] = _sanitize_public(method["captureCalibration"])
            for key in ("title", "description", "filter_note"):
                if method.get(key):
                    method[key] = str(_sanitize_public(method[key]))
            configured_up = method.get("world_up")
            if (isinstance(configured_up, (list, tuple)) and len(configured_up) == 3
                    and all(type(v) in (int, float) and math.isfinite(v) for v in configured_up)
                    and any(float(v) for v in configured_up)):
                norm = math.sqrt(sum(float(v) ** 2 for v in configured_up))
                method["world_up"] = [float(v) / norm for v in configured_up]
            else:
                method["world_up"] = _up_from_axis(method.get("up_axis", "z"))
            methods.append(method)
            files[method["id"]] = legacy_files[method["id"]]
        legacy_assets = _legacy_assets(
            legacy_catalog, config_units, config_frame, frames, method_units)
        for asset in legacy_assets:
            asset["id"] = _unique(asset["id"], used_assets)
            assets.append(asset)

    scenes = {}
    loaded_exports = set()
    for entry in scene_entries:
        target = serve.resolve_file(config_base, str(entry.get("scene") or entry.get("manifest")))
        if target.is_dir():
            directory = target
        elif target.is_file() and target.name == "scene.json":
            directory = target.parent
        else:
            raise ValueError(f"scene/manifest 需要导出目录或 scene.json：{target}")
        cloud_override = None
        if entry.get("ply"):
            cloud_override = serve.resolve_file(config_base, str(entry["ply"]))
        provenance_path = None
        if entry.get("provenance") and entry["provenance"] != "-" and not no_provenance:
            provenance_path = serve.resolve_file(config_base, str(entry["provenance"]))
        trajectory_path = None
        if entry.get("trajectory"):
            trajectory_path = serve.resolve_file(config_base, str(entry["trajectory"]))
        method, asset, record, cloud_record = _load_export(
            directory, preview_points=preview_points, up_axis=up_axis,
            used_methods=used_methods, used_assets=used_assets,
            identity=str(entry["id"]), title=entry.get("title"),
            units=entry.get("units") or config_units,
            frame=entry.get("frame") or (config_doc.get("frame") if config_doc else None),
            provenance=provenance_path, cloud_override=cloud_override,
            trajectory=trajectory_path, window_id=int(entry.get("window_id", 1)),
            entry=entry, image_dirs=config_doc["image_dirs"])
        if method is not None:
            methods.append(method)
            files[method["id"]] = cloud_record
        scenes[asset["id"]] = record
        assets.append(asset)
        loaded_exports.add(directory)
    for directory in export_dirs:
        if directory in loaded_exports:
            continue
        method, asset, record, cloud_record = _load_export(
            directory, preview_points=preview_points, up_axis=up_axis,
            used_methods=used_methods, used_assets=used_assets)
        if method is not None:
            methods.append(method)
            files[method["id"]] = cloud_record
        scenes[asset["id"]] = record
        assets.append(asset)

    surfaces = {}
    for index, path, mesh in surface_inputs:
        name = path.stem if mesh else path.name
        asset_id = _unique_avoid(_slug(name, "surface"), used_assets, used_methods)
        surface, registered = surface_asset.load(path, asset_id, mesh)
        surfaces.update(registered)
        title = labels[index] if labels and mesh else None
        asset = {"id": asset_id, "title": str(_sanitize_public(title or name)),
                 "frame": asset_id, "units": "unknown" if mesh else "m",
                 "world_up": _up_from_axis("z"), "surface": surface}
        assets.insert(index if not config_doc else len(assets), asset)

    if not methods and not assets:
        raise ValueError("至少需要一个点云、导出场景、表面包或网格")
    method_ids = {method["id"] for method in methods}
    asset_ids = {asset["id"] for asset in assets}
    chosen = default
    if chosen is None and config_doc is not None:
        chosen = config_doc.get("default")
    if chosen is None and "surface" in assets[0]:
        chosen = assets[0]["id"]
    if chosen is None and legacy_catalog is not None:
        chosen = legacy_catalog.get("default")
    if chosen is None:
        chosen = methods[0]["id"] if methods else assets[0]["id"]
    if chosen not in method_ids and chosen not in asset_ids:
        raise ValueError(f"默认结果 id 不存在：{chosen}")

    title = "飞境空间查看"
    if config_doc is not None:
        title = str(config_doc.get("title", title))
    if len(export_dirs) == 1 and not legacy_catalog and config_doc is None and not surfaces:
        hidden = json.loads((export_dirs[0] / "scene.json").read_text(encoding="utf-8"))
        title = str(hidden.get("name") or hidden.get("id") or title)
    catalog = {"schema": MANIFEST_SCHEMA, "title": str(_sanitize_public(title)), "default": chosen,
               "cache_mib": cache_mib, "methods": methods, "assets": assets}
    resources = {"files": files, "scenes": scenes, "surfaces": surfaces,
                 "web_root": Path(web_root).resolve() if web_root else WEB_ROOT,
                 "viewer_root": Path(viewer_root).resolve() if viewer_root else VIEWER_ROOT,
                 "catalog": catalog}
    return catalog, resources


def _mime(path):
    return MIME_TYPES.get(Path(path).suffix.lower(), "application/octet-stream")


def make_studio_handler(catalog, resources):
    """创建绑定目录与资源的请求处理器类；旧 /cloud/* 路由交给 make_handler。"""
    files = resources.get("files", {})
    scenes = resources.get("scenes", {})
    surfaces = resources.get("surfaces", {})
    web_root = Path(resources.get("web_root", WEB_ROOT))
    viewer_root = Path(resources.get("viewer_root", VIEWER_ROOT))
    Base = serve.make_handler(catalog, files)

    class Handler(Base):
        def studio_route(self, head):
            split = urlsplit(self.path)
            route = split.path or "/"
            query = split.query
            if route in ("", "/"):
                name = "index.html" if ("method=" in query or "embed=" in query) else "studio.html"
                return self.send_web(name, head)
            if route == "/index.html" or route in ("/studio", "/studio/"):
                return self.send_web("studio.html", head)
            if route.startswith("/studio/"):
                name = route.rsplit("/", 1)[-1]
                if name in STUDIO_FILES:
                    return self.send_web(name, head)
                return self.missing()
            if route in ("/points.html", "/points"):
                name = "points.html" if (web_root / "points.html").is_file() else "index.html"
                return self.send_web(name, head)
            name = route.lstrip("/")
            if name in STUDIO_FILES:
                return self.send_web(name, head)
            if name in LEGACY_FILES:
                return self.send_web(name, head)
            if route in ("/viewer", "/viewer/"):
                return self.send_viewer("index.html", head)
            if route.startswith("/viewer/"):
                return self.send_viewer(unquote(route[len("/viewer/"):]), head)
            if route.startswith("/scene/"):
                return self.send_scene(route, head)
            if route.startswith("/surface/"):
                if route not in surfaces:
                    return self.missing()
                path, expected = surfaces[route]
                return self.send_path(path, head, expected)
            return False

        def missing(self):
            self.send_error(404)
            return True

        def send_web(self, name, head):
            try:
                data = (web_root / name).read_bytes()
            except OSError:
                return self.missing()
            self.headers_for(len(data), _mime(name))
            if not head:
                self.wfile.write(data)
            return True

        def send_viewer(self, rel, head):
            rel = _safe_relative(rel)
            if rel is None:
                return self.missing()
            if not (rel == "index.html" or rel.startswith(VIEWER_PREFIXES)):
                return self.missing()
            path = (viewer_root / rel).resolve()
            if not _inside(viewer_root, path) or not path.is_file():
                return self.missing()
            return self.send_path(path, head)

        def send_scene(self, route, head):
            match = re.fullmatch(r"/scene/([A-Za-z0-9_-]+)/(.+)", route)
            if not match:
                return self.missing()
            record = scenes.get(match.group(1))
            if not record:
                return self.missing()
            rel = unquote(match.group(2))
            if rel == "scene.json":
                if not record["manifest_path"].is_file() or fingerprint(record["manifest_path"]) != record["revision"]:
                    self.send_error(409, "Scene manifest changed; restart viewer")
                    return True
                data = json.dumps(record["document"], ensure_ascii=False, allow_nan=False).encode("utf-8")
                self.headers_for(len(data), "application/json; charset=utf-8",
                                 fingerprint(record["manifest_path"]))
                if not head:
                    self.wfile.write(data)
                return True
            rel = _safe_relative(rel)
            if rel is None or rel not in record["files"]:
                return self.missing()
            return self.send_path(record["files"][rel], head)

        def send_path(self, path, head, expected=None):
            try:
                if expected and (path.is_symlink() or not path.is_file()):
                    return self.missing()
                with path.open("rb") as src:
                    actual = os.fstat(src.fileno())
                    if expected and not surface_asset.unchanged(actual, expected):
                        self.send_error(409, "Surface changed; restart viewer")
                        return True
                    self.headers_for(actual.st_size, _mime(path))
                    if not head:
                        shutil.copyfileobj(src, self.wfile, length=1024 * 1024)
            except (OSError, BrokenPipeError, ConnectionResetError):
                return self.missing()
            return True

        def respond(self, head):
            try:
                routed = self.studio_route(head)
                if routed:
                    return
            except (BrokenPipeError, ConnectionResetError):
                return
            except (OSError, ValueError) as exc:
                print(f"工作台读取失败：{exc}", flush=True)
                self.send_error(500)
                return
            return super().respond(head)

    return Handler
