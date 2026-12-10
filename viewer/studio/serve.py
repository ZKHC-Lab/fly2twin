#!/usr/bin/env python3
"""在回环地址（127.0.0.1）上托管已配准的 RGB 点云查看服务。仅使用 Python 标准库，无第三方依赖。"""
import argparse                                        # 解析命令行参数
import json                                            # 读写 JSON 配置、序列化目录
import math                                            # 数学运算（向上取整计算抽样步长等）
import os                                              # 获取进程 ID（pid）
from pathlib import Path                               # 面向对象的路径处理
import re                                              # 正则表达式（校验 id、匹配路由）
import shutil                                          # 高效地把文件内容复制到响应流
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer  # 多线程 HTTP 服务器
from urllib.parse import urlsplit                      # 解析 URL，剥离查询参数
import webbrowser                                      # 启动后自动打开浏览器
try:  # 作为包导入时用相对导入；直接运行 serve.py 时退回同目录导入
    from .provenance_store import ProvenanceStore, fingerprint
except ImportError:
    from provenance_store import ProvenanceStore, fingerprint

# 本脚本所在目录，用于定位 web/ 静态页面与默认示例配置
ROOT = Path(__file__).resolve().parent
# 点云顶点的标准属性表：3 个 float 坐标 + 3 个 uchar 颜色（每点 15 字节）
PROPERTIES = ["property float x", "property float y", "property float z",
              "property uchar red", "property uchar green", "property uchar blue"]
# PLY 标量类型及其字节数。只支持二进制小端标量属性，不支持 list 属性。
PLY_TYPE_SIZES = {"char": 1, "uchar": 1, "short": 2, "ushort": 2,
                  "int": 4, "uint": 4, "float": 4, "double": 8}


def inspect_ply_header(path):
    """只解析 PLY 头部，返回点数、各属性偏移和文件长度校验结果。

    支持任意顺序的标量属性，因此旧导出/旧 point-worker 产生的附加列也能读。
    不读取点数据本体；要求 binary_little_endian 且只含一个 vertex 元素。
    """
    lines = []
    with path.open("rb") as src:
        # 只扫描文件前 64 KB；头部超过该长度视为异常
        while src.tell() < 65536:
            line = src.readline(65537)
            if not line:
                raise ValueError(f"PLY 头部不完整：{path}")
            lines.append(line.decode("ascii").strip())
            if lines[-1] == "end_header":
                break
        else:
            # while 循环未 break：头部超过 64 KB
            raise ValueError(f"PLY 头部过长：{path}")
        offset = src.tell()  # 记录点数据在文件中的起始字节偏移
    if not lines or lines[0] != "ply":
        raise ValueError(f"不是 PLY 文件：{path}")
    if "format binary_little_endian 1.0" not in lines:
        raise ValueError(f"需要 binary_little_endian PLY：{path}")
    count, element, names, types, offsets, stride = None, None, [], [], [], 0
    for line in lines[1:]:
        if not line or line.startswith("comment ") or line.startswith("obj_info "):
            continue
        words = line.split()
        if words[0] == "format" or words[0] == "end_header":
            continue
        if words[0] == "element":
            if len(words) != 3:
                raise ValueError(f"PLY element 头部无效：{path}")
            if element is not None:
                raise ValueError(f"只支持一个 vertex 元素：{path}")
            element = words[1]
            if element != "vertex":
                raise ValueError(f"只支持 vertex 元素，不支持 {element}：{path}")
            try:
                count = int(words[2])
            except ValueError:
                raise ValueError(f"PLY 顶点数无效：{path}") from None
        elif words[0] == "property":
            if element != "vertex":
                raise ValueError(f"PLY 属性出现在 vertex 之前：{path}")
            if len(words) != 3 or words[1] not in PLY_TYPE_SIZES:
                raise ValueError(f"只支持标量 PLY 属性（不支持 list）：{path}")
            name, kind = words[2], words[1]
            if name in names:
                raise ValueError(f"PLY 属性重复：{name}：{path}")
            names.append(name)
            types.append(kind)
            offsets.append(stride)
            stride += PLY_TYPE_SIZES[kind]
        else:
            raise ValueError(f"无法识别的 PLY 头部行：{line}")
    if count is None or count < 1:
        raise ValueError(f"PLY 顶点数或元素无效：{path}")
    if not names:
        raise ValueError(f"PLY 没有 vertex 属性：{path}")
    # 文件长度必须与头部声明的点数严格一致，防止读取越界或数据损坏
    if path.stat().st_size != offset + count * stride:
        raise ValueError(f"PLY 点数或文件长度不匹配：{path}")
    return {"count": count, "offset": offset, "stride": stride,
            "names": tuple(names), "types": tuple(types), "offsets": tuple(offsets),
            "columns": {name: offsets[i] for i, name in enumerate(names)}}


def inspect_ply(path):
    """校验一个"只含顶点、RGB 打包"的 PLY 文件，但不读取点数据本体。

    只解析文件头部并核对文件长度与声明点数是否一致，
    这样服务器请求时可以零拷贝地直接流式返回原始字节。
    返回 {"count": 点数, "offset": 点数据起始偏移, "stride": 每点字节数}。
    附加标量列和任意属性顺序都保留；完整传输时按列取 XYZ/RGB，不重写源文件。
    """
    info = inspect_ply_header(path)
    names, types = info["names"], info["types"]
    kinds = dict(zip(names, types))
    for name in ("x", "y", "z"):
        if kinds.get(name) != "float":
            raise ValueError(f"需要 float XYZ：{path}")
    for name in ("red", "green", "blue"):
        if kinds.get(name) != "uchar":
            raise ValueError(f"需要 uchar RGB：{path}")
    if "window_id" in kinds and kinds["window_id"] != "uchar":
        raise ValueError(f"window_id 需要 uchar：{path}")
    info["columns"] = {name: info["columns"][name]
                       for name in ("x", "y", "z", "red", "green", "blue", "window_id")
                       if name in info["columns"]}
    info["window_offset"] = info["columns"].get("window_id")
    info["native_window_ids"] = info["window_offset"] is not None
    # 标准布局可直接原样传输；这里的顺序与旧 worker 一致（window_id 在最后）
    info["canonical16"] = (info["names"] == ("x", "y", "z", "red", "green", "blue", "window_id")
                           and info["types"] == ("float", "float", "float", "uchar", "uchar", "uchar", "uchar"))
    info["canonical15"] = (info["names"] == ("x", "y", "z", "red", "green", "blue")
                           and info["types"] == ("float", "float", "float", "uchar", "uchar", "uchar"))
    return info


def ply_header(count):
    """生成抽样后点云的 PLY 头部：点数可变，但属性统一为 7 项（含 window_id），每点 16 字节。"""
    lines = ["ply", "format binary_little_endian 1.0", f"element vertex {count}"]
    lines += PROPERTIES + ["property uchar window_id", "end_header", ""]
    return "\n".join(lines).encode("ascii")


def sampled_records(src, info, step, window_id):
    """以有界内存做等间隔抽样。完整模式 step=1，保留每一个点。

    生成器：分块（每块最多 65536 个点）从源文件读取点数据，按步长挑选；
    输出统一为旧视口要求的 16 字节/点（XYZ float32 + RGB uchar + window_id uchar）。
    非标准列布局按属性偏移取 XYZ/RGB，不重写源文件，也不改变点的原始顺序。
    """
    stride = info["stride"]
    src.seek(info["offset"])  # 跳到点数据起始位置
    base = 0                  # 已处理（已读过）的点数，用于计算本块内的抽样起点
    columns = info["columns"]
    window_offset = info.get("window_offset")
    while base < info["count"]:
        n = min(65536, info["count"] - base)  # 本块读取的点数
        data = src.read(n * stride)
        if len(data) != n * stride:
            raise ValueError("源 PLY 在读取期间被截断")
        if info.get("canonical16") and step == 1:
            # 完整模式且格式已是标准 16 字节/点：直接原样输出整块，绕过 Python 逐点循环
            yield data
        else:
            # Transpose at most 16 byte lanes in C, instead of constructing every point in Python.
            # Each slice spans the same selected vertices, including the last partial block.
            first = (-base) % step
            count = len(range(first, n, step))
            if count:
                output = bytearray(16 * count)
                lanes = [columns[name] + j for name in ('x', 'y', 'z') for j in range(4)]
                lanes.extend(columns[name] for name in ('red', 'green', 'blue'))
                if window_offset is not None:
                    lanes.append(window_offset)
                for dst, origin in enumerate(lanes):
                    output[dst::16] = data[first * stride + origin::step * stride]
                if window_offset is None:
                    output[15::16] = bytes([window_id]) * count
                yield output
        base += n


def resolve_file(base, value):
    """把配置里给出的文件路径解析为绝对路径。

    相对路径以 base（配置文件所在目录或当前目录）为基准；~ 会展开为用户主目录。
    """
    path = Path(value).expanduser()
    return (base / path).resolve() if not path.is_absolute() else path.resolve()


def read_trajectory(path):
    """Trajectory coordinates must already share the configured PLY world frame."""
    doc = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(doc, dict) or doc.get("coordinate_system") != "ply" or not isinstance(doc.get("tracks"), list):
        raise ValueError("轨迹需要 coordinate_system=ply 和 tracks 数组")
    seen = set()
    for track in doc["tracks"]:
        if not isinstance(track, dict) or not isinstance(track.get("id"), str) or not track["id"] or track["id"] in seen:
            raise ValueError("轨迹 track.id 需要为唯一非空字符串")
        seen.add(track["id"])
        if not re.fullmatch(r"#[0-9A-Fa-f]{6}", track.get("color", "#00e5ff")):
            raise ValueError("轨迹 color 需要 #RRGGBB")
        points = track.get("points")
        if not isinstance(points, list) or not points:
            raise ValueError("每段轨迹至少需要一个点")
        for point in points:
            if not isinstance(point, list) or len(point) != 3 or any(type(v) not in (int, float) or not math.isfinite(v) or abs(v) > 3.4e38 for v in point):
                raise ValueError("轨迹坐标需要有限的 float32 XYZ")
        frames = track.get("frame_ids")
        if frames is not None and (not isinstance(frames, list) or len(frames) != len(points) or any(type(v) not in (int, str) for v in frames)):
            raise ValueError("轨迹 frame_ids 必须与 points 一一对应，为整数或字符串")
    return doc


def trajectory_counts(doc):
    return {"points": sum(len(t["points"]) for t in doc["tracks"]),
            "segments": sum(len(t["points"]) - 1 for t in doc["tracks"]),
            "tracks": len(doc["tracks"])}


def image_dirs(base, values):
    if not isinstance(values, list) or not all(isinstance(v, str) and v for v in values):
        raise ValueError("image_dirs 需要目录路径数组")
    roots = [(base / Path(v).expanduser()).resolve() for v in values]
    if not all(root.is_dir() for root in roots):
        raise ValueError("图片许可目录不存在")
    return roots


def load_catalog(args):
    """加载点云目录：解析配置或命令行参数、逐个校验 PLY、构造目录与内部索引。

    返回 (catalog, files)：
    - catalog：发送给前端展示的方法列表（含 URL、点数、向上轴等）；
    - files：按 id 索引的内部文件信息（真实路径、校验信息、抽样步长、window_id）。
    """
    if args.ply:
        # 命令行直接指定 PLY 文件：构造临时配置
        if args.label and len(args.label) != len(args.ply):
            raise ValueError("--label 的数量需要与 --ply 文件数量一致")
        base = Path.cwd()  # 相对路径以启动时的当前目录为基准
        config = {"title": "RGB 点云对照", "methods": [
            {"id": f"cloud_{i + 1}", "title": args.label[i] if args.label else Path(p).stem,
             "ply": p} for i, p in enumerate(args.ply)]}
    else:
        # 从 JSON 配置文件加载；没有 --config 也没有 --ply 时无法确定要显示什么
        if not args.config:
            raise ValueError("需要指定 --ply 或 --config。前者直接给 PLY 文件，后者给 JSON 配置")
        if isinstance(args.config, dict):
            # 工作台可以直接传已解析的配置对象，不落临时文件
            config, base = args.config, Path.cwd()
        else:
            path = Path(args.config).resolve()
            config = json.loads(path.read_text(encoding="utf-8"))
            base = path.parent  # 配置里的相对路径以配置文件所在目录为基准
    roots = image_dirs(base, config.get("image_dirs", []))
    roots += image_dirs(Path.cwd(), getattr(args, "image_dir", None) or [])
    methods, files = [], {}
    if args.provenance and (not args.ply or len(args.provenance) != len(args.ply)):
        raise ValueError("--provenance 需要与 --ply 文件一一对应。无标签的文件填 -")
    for i, entry in enumerate(config["methods"]):
        key = str(entry.get("id", f"cloud_{i + 1}"))
        # id 会出现在 URL 路径中，必须唯一且只含安全字符
        if not re.fullmatch(r"[A-Za-z0-9_-]+", key) or key in files:
            raise ValueError(f"id 需要唯一，且只含英文字母、数字、下划线、连字符：{key}")
        path = resolve_file(base, entry["ply"])
        info = inspect_ply(path)
        # 向上轴：命令行 > 单个方法 > 全局配置 > 默认 z
        axis = args.up_axis or entry.get("up_axis", config.get("up_axis", "z"))
        if axis not in ("y", "z"):
            raise ValueError("up_axis 只支持 y 或 z")
        window_id = int(entry.get("window_id", i + 1))  # 每个结果分配独立窗口 id，默认按序号
        if not 0 <= window_id <= 255:
            raise ValueError("window_id 范围为 0 到 255")
        budget = args.preview_points
        # 抽样步长：保证预览点数不超过预算（点数不足时 step=1，即不抽样）
        step = max(1, math.ceil(info["count"] / budget))
        count_preview = math.ceil(info["count"] / step)  # 抽样后的实际点数
        methods.append({"id": key, "title": str(entry.get("title", path.stem)),
                        "description": str(entry.get("description", "")),
                        "filter_note": str(entry.get("filter_note", "保留输入文件中的全部点")),
                        "ply": f"/cloud/{key}/full.ply", "full_points": info["count"],
                        "preview": f"/cloud/{key}/preview.ply", "preview_points": count_preview,
                        "preview_stride": step, "up_axis": axis,
                        "native_window_ids": bool(info.get("native_window_ids", info["stride"] == 16)),
                        "bounds_yup": entry.get("bounds_yup"), "source": path.name,
                        # 可选透传；网页自己校验。缺失时保持旧 up_axis 行为。
                        "world_up": entry.get("world_up", config.get("world_up")),
                        "captureCalibration": entry.get(
                            "captureCalibration", config.get("captureCalibration"))})
        files[key] = {"path": path, "info": info, "step": step, "window_id": window_id}
        if entry.get("trajectory"):
            trajectory_path = resolve_file(base, entry["trajectory"])
            document = read_trajectory(trajectory_path)
            files[key]["trajectory"] = {"path": trajectory_path, "revision": fingerprint(trajectory_path), "document": document}
            methods[-1]["trajectory"] = f"/cloud/{key}/trajectory.json"
            methods[-1]["trajectory_counts"] = trajectory_counts(document)
        source_file = entry.get("provenance")
        source_base = base
        if args.provenance:
            source_file = args.provenance[i]
        if source_file and source_file != "-" and not args.no_provenance:
            files[key]["provenance"] = ProvenanceStore(resolve_file(source_base, source_file), path, info, window_id, key, roots)
            methods[-1]["provenance"] = f"/cloud/{key}/sources.json"
    if not methods:
        raise ValueError("methods 至少需要一个点云")
    default = args.default or config.get("default", methods[0]["id"])
    if default not in files:
        raise ValueError(f"默认结果 id 不存在：{default}")
    return {"title": str(config.get("title", "RGB 点云对照")),
            "cache_mib": args.cache_mib,
            "default": default, "methods": methods}, files


def make_handler(catalog, files):
    """创建并返回绑定了目录与文件索引的 HTTP 请求处理器类（工厂函数）。

    路由规则：
    - /api/catalog                     → 目录 JSON（前端据此渲染）
    - /、/index.html 等                → web/ 下的静态页面与脚本
    - /cloud/<id>/full.ply             → 完整点云（原字节分块传输）
    - /cloud/<id>/preview.ply          → 抽样后的预览点云（16 字节/点）
    """
    class Handler(BaseHTTPRequestHandler):
        def parse_request(self):
            if not super().parse_request():
                return False
            port = self.server.server_port
            hosts = self.headers.get_all("Host", [])
            origins = self.headers.get_all("Origin", [])
            if (len(hosts) != 1 or hosts[0] not in (f"localhost:{port}", f"127.0.0.1:{port}")
                    or (origins and origins != ["http://" + hosts[0]])):
                self.send_error(403, "Forbidden origin or host")
                return False
            return True

        def end_headers(self):
            self.send_header("Cross-Origin-Resource-Policy", "same-origin")
            super().end_headers()

        def log_message(self, *args):
            pass  # 关闭默认访问日志，避免刷屏

        def do_HEAD(self):
            self.respond(head=True)  # HEAD 请求：只回响应头，不回正文

        def do_GET(self):
            self.respond(head=False)  # GET 请求：回响应头 + 响应体

        def headers_for(self, size, content_type, revision=None):
            """发送 200 响应头：指定类型、长度，并禁用缓存、禁止 MIME 嗅探。"""
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(size))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            if revision is not None:
                self.send_header("X-Pointcloud-Revision", revision)
            self.end_headers()

        def respond(self, head):
            """统一请求分发：按 URL 路径路由到目录、静态页面或点云数据。"""
            route = urlsplit(self.path).path  # 去掉查询参数，只取路径部分
            try:
                if route == "/api/catalog":
                    data = json.dumps(catalog, ensure_ascii=False).encode("utf-8")
                    self.headers_for(len(data), "application/json; charset=utf-8")
                    if not head:
                        self.wfile.write(data)
                    return
                # 静态资源路由表：路径 → (文件名, MIME 类型)
                static = {"/": ("index.html", "text/html; charset=utf-8"),
                          "/index.html": ("index.html", "text/html; charset=utf-8"),
                          "/points.html": ("points.html" if (ROOT / "web" / "points.html").is_file()
                                           else "index.html", "text/html; charset=utf-8"),
                          "/studio-tour.css": ("studio-tour.css", "text/css; charset=utf-8"),
                          "/compare.html": ("compare.html", "text/html; charset=utf-8"),
                          "/compare.js": ("compare.js", "text/javascript; charset=utf-8"),
                          "/ply-core.mjs": ("ply-core.mjs", "text/javascript; charset=utf-8"),
                          "/points-camera.mjs": ("points-camera.mjs", "text/javascript; charset=utf-8"),
                          "/points-coords.mjs": ("points-coords.mjs", "text/javascript; charset=utf-8"),
                          "/ply-worker.js": ("ply-worker.js", "text/javascript; charset=utf-8"),
                          "/scene-cache.mjs": ("scene-cache.mjs", "text/javascript; charset=utf-8"),
                          "/source-core.mjs": ("source-core.mjs", "text/javascript; charset=utf-8"),
                          "/pick.js": ("pick.js", "text/javascript; charset=utf-8"),
                          "/trajectory-core.mjs": ("trajectory-core.mjs", "text/javascript; charset=utf-8"),
                          "/viewer.js": ("viewer.js", "text/javascript; charset=utf-8")}
                if route in static:
                    name, mime = static[route]
                    data = (ROOT / "web" / name).read_bytes()
                    self.headers_for(len(data), mime)
                    if not head:
                        self.wfile.write(data)
                    return
                trajectory_match = re.fullmatch(r"/cloud/([A-Za-z0-9_-]+)/trajectory\.json", route)
                if trajectory_match:
                    record = files.get(trajectory_match[1], {}).get("trajectory")
                    if not record:
                        self.send_error(404)
                        return
                    if not record["path"].exists() or fingerprint(record["path"]) != record["revision"]:
                        self.send_error(409, "Trajectory changed; restart viewer")
                        return
                    data = json.dumps(record["document"], ensure_ascii=False, allow_nan=False).encode("utf-8")
                    self.headers_for(len(data), "application/json; charset=utf-8")
                    if not head:
                        self.wfile.write(data)
                    return
                source_match = re.fullmatch(r"/cloud/([A-Za-z0-9_-]+)/sources\.json", route)
                image_match = re.fullmatch(r"/image/([A-Za-z0-9_-]+)/(\d+)/(\d+)", route)
                if source_match or image_match:
                    match = source_match or image_match
                    store = files.get(match[1], {}).get("provenance")
                    if not store:
                        self.send_error(404)
                        return
                    try:
                        document, revision = store.read()
                    except (ValueError, OSError, KeyError, TypeError) as exc:
                        self.send_error(409, "Invalid provenance")
                        print(f"来源检查失败：{exc}", flush=True)
                        return
                    if source_match:
                        data = json.dumps(document, ensure_ascii=False).encode("utf-8")
                        self.headers_for(len(data), "application/json; charset=utf-8", revision)
                        if not head:
                            self.wfile.write(data)
                    else:
                        image = store.images.get((int(match[2]), int(match[3])))
                        if not image:
                            self.send_error(404)
                            return
                        try:
                            image = store.checked_image(image)
                        except (OSError, ValueError, RuntimeError):
                            self.send_error(403, "Image unavailable")
                            return
                        mime = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}[image.suffix.lower()]
                        with image.open("rb") as src:
                            self.headers_for(image.stat().st_size, mime)
                            if not head:
                                shutil.copyfileobj(src, self.wfile, length=1024 * 1024)
                    return
                # 点云数据路由：/cloud/<id>/full.ply 或 /cloud/<id>/preview.ply
                match = re.fullmatch(r"/cloud/([A-Za-z0-9_-]+)/(full|preview)\.ply", route)
                if not match or match[1] not in files:
                    self.send_error(404)
                    return
                record = files[match[1]]
                path, info = record["path"], record["info"]
                # 源文件若被修改，目录里的点数统计就会失真，需要重启查看器
                if inspect_ply(path) != info:
                    self.send_error(409, "Source changed; restart viewer")
                    return
                step = record["step"] if match[2] == "preview" else 1  # 预览用抽样步长，完整用 1
                stat = path.stat()
                revision = fingerprint(path)
                if record.get("provenance"):
                    try:
                        _, revision = record["provenance"].read()
                    except (ValueError, OSError, KeyError, TypeError) as exc:
                        self.send_error(409, "Invalid provenance")
                        print(f"来源检查失败：{exc}", flush=True)
                        return
                with path.open("rb") as src:
                    if step == 1 and info.get("canonical16"):
                        # 完整模式且格式无需转换：直接用文件长度作 Content-Length，
                        # 并按 1 MB 块把原始字节复制到响应流
                        self.headers_for(stat.st_size, "application/octet-stream", revision)
                        if not head:
                            shutil.copyfileobj(src, self.wfile, length=1024 * 1024)
                    else:
                        # 抽样或格式转换：先写新头部，再分块写入挑选后的点
                        count = math.ceil(info["count"] / step)
                        header = ply_header(count)
                        self.headers_for(len(header) + count * 16, "application/octet-stream", revision)
                        if not head:
                            self.wfile.write(header)
                            for block in sampled_records(src, info, step, record["window_id"]):
                                self.wfile.write(block)
            except (BrokenPipeError, ConnectionResetError):
                pass  # 前端切换结果会取消上一条流，属正常现象，静默处理
            except (OSError, ValueError) as exc:
                print(f"读取失败：{exc}", flush=True)
    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()  # --config 与 --ply 互斥，只能二选一
    group.add_argument("--config", help="JSON 配置路径。与 --ply 二选一")
    group.add_argument("--ply", nargs="+", help="一个或多个 PLY 文件。相对路径以当前目录为基准")
    parser.add_argument("--label", action="append", help="依次为每个 --ply 设置名称。可重复")
    parser.add_argument("--provenance", action="append", help="依次提供每个 --ply 的来源 JSON。无标签填 -")
    parser.add_argument("--image-dir", action="append", help="额外许可的来源图片目录，可重复")
    parser.add_argument("--no-provenance", action="store_true", help="只显示旧 PLY，忽略显式指定的来源标签")
    parser.add_argument("--default", help="默认显示结果的 id")
    parser.add_argument("--up-axis", choices=("z", "y"), help="覆盖所有输入的向上轴。默认 z")
    parser.add_argument("--preview-points", type=int, default=2_000_000, help="预览点数上限。默认200万")
    parser.add_argument("--port", type=int, default=0, help="本地端口。0 自动分配空闲端口")
    parser.add_argument("--no-browser", action="store_true", help="只输出网址，供主对话调用")
    parser.add_argument("--single", action="store_true", help="打开单视图。多结果默认并排对比")
    parser.add_argument("--cache-mib", type=int, default=640,
                        help="每侧退出结果的显存缓存上限。默认640MiB，0关闭。当前结果另计")
    parser.add_argument("--check", action="store_true", help="核查文件格式并输出目录，不启动服务")
    parser.add_argument("--ready-file", type=Path, help="写入含 url 和 pid 的 JSON，便于自动化读取")
    args = parser.parse_args()
    if args.preview_points < 1 or not 0 <= args.port <= 65535 or args.cache_mib < 0:
        parser.error("预览点数需要为正数，缓存上限不能为负数，端口范围为 0 到 65535")
    try:
        catalog, files = load_catalog(args)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    if args.check:
        # 只做格式核查：打印目录 JSON 后退出，不启动服务
        print(json.dumps(catalog, ensure_ascii=False, indent=2))
        return
    # 绑定 127.0.0.1 回环地址；端口 0 表示由操作系统自动分配空闲端口
    with ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(catalog, files)) as server:
        # 多个结果且未指定 --single 时打开并排对比页，否则打开单视图
        comparison = len(catalog["methods"]) > 1 and not args.single
        url = f"http://127.0.0.1:{server.server_port}/" + ("compare.html" if comparison else "")
        ready = {"url": url, "pid": os.getpid(), "methods": len(catalog["methods"]),
                 "default": catalog["default"], "density": "full",
                 "layout": "comparison" if comparison else "single"}
        if args.ready_file:
            # 供自动化脚本读取：写入一行 JSON，含访问地址与进程号
            args.ready_file.write_text(json.dumps(ready, ensure_ascii=False) + "\n", encoding="utf-8")
        print(json.dumps(ready, ensure_ascii=False), flush=True)  # 主对话从这里解析 url
        if not args.no_browser:
            webbrowser.open(url)  # 自动在默认浏览器中打开
        try:
            server.serve_forever()  # 阻塞服务，直到收到 Ctrl+C
        except KeyboardInterrupt:
            pass  # 正常退出，不打印堆栈


if __name__ == "__main__":
    main()
