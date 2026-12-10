"""Validate compact, point-order-bound frame labels without rewriting PLY data."""
import hashlib
import json
import mmap
from pathlib import Path
import re
import threading


def fingerprint(path):
    s = path.stat()
    return f"{s.st_ino}:{s.st_size}:{s.st_mtime_ns}:{s.st_ctime_ns}"


def integer(value, name, low=0):
    if type(value) is not int or value < low:
        raise ValueError(f"来源标签 {name} 需要为 >= {low} 的整数")
    return value


class ProvenanceStore:
    def __init__(self, sidecar, cloud, info, window_id, key, image_dirs=()):
        self.path, self.cloud = Path(sidecar), Path(cloud)
        self.info, self.window_id, self.key = info, window_id, key
        self.image_dirs = (self.path.resolve().parent, self.cloud.resolve().parent,
                           *(Path(d).resolve() for d in image_dirs))
        self.lock = threading.Lock()
        self.signature = None
        self.document = None
        self.images = {}
        self.read()

    def checked_image(self, path):
        real = path.resolve(strict=True)
        if not any(root in real.parents for root in self.image_dirs):
            raise ValueError("RGB 来源图片不在许可目录内")
        if real.suffix.lower() not in (".png", ".jpg", ".jpeg", ".webp") or not real.is_file():
            raise ValueError("RGB 来源图片不存在或格式不支持")
        return real

    def read(self):
        with self.lock:
            signature = (fingerprint(self.cloud), fingerprint(self.path))
            if signature == self.signature:
                return self.document, self.revision
            d = json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(d, dict):
                raise ValueError("来源标签需要 JSON 对象")
            if d.get("schema") != "pointcloud-provenance/v1":
                raise ValueError("来源标签 schema 需要为 pointcloud-provenance/v1")
            if integer(d.get("point_count"), "point_count", 1) != self.info["count"]:
                raise ValueError("来源标签长度与点云点数不匹配")
            if not isinstance(d.get("frame_index_meaning"), str) or not d["frame_index_meaning"]:
                raise ValueError("来源标签需要 frame_index_meaning")
            if not re.fullmatch(r"[a-fA-F0-9]{64}", str(d.get("pointcloud_sha256", ""))):
                raise ValueError("来源标签需要完整 PLY 的 SHA-256")
            windows = d.get("windows", {})
            if not isinstance(windows, dict) or not windows:
                raise ValueError("来源标签需要 windows 对象")
            for w, meta in windows.items():
                if not w.isdigit() or not 0 <= int(w) <= 255 or str(int(w)) != w:
                    raise ValueError("来源窗口编号需要在 0—255 内")
                if not isinstance(meta, dict):
                    raise ValueError("窗口元数据需要 JSON 对象")
                original = integer(meta.get("original_frames"), "original_frames", 1)
                model = integer(meta.get("model_frames"), "model_frames", 1)
                prefix = integer(meta.get("excluded_prefix", 0), "excluded_prefix")
                if prefix + original > model:
                    raise ValueError("来源帧数与模型输入帧数不匹配")
            frames, images, seen = [], {}, set()
            if not isinstance(d.get("frames"), list):
                raise ValueError("来源标签需要 frames 数组")
            for f in d.get("frames", []):
                if not isinstance(f, dict):
                    raise ValueError("帧目录条目需要 JSON 对象")
                w = integer(f.get("window_id"), "window_id")
                n = integer(f.get("frame_id"), "frame_id")
                wm = windows.get(str(w))
                if wm is None or n >= wm["original_frames"] or (w, n) in seen:
                    raise ValueError("帧目录包含重复或越界的来源编号")
                seen.add((w, n))
                if f.get("model_input_index", n + wm.get("excluded_prefix", 0)) != n + wm.get("excluded_prefix", 0):
                    raise ValueError("model_input_index 与共享前缀不匹配")
                public = {k: v for k, v in f.items() if k != "rgb_path"}
                public["model_input_index"] = n + wm.get("excluded_prefix", 0)
                stamp = f.get("timestamp_ns")
                if stamp is not None and (not isinstance(stamp, str) or not stamp.isdigit()):
                    raise ValueError("timestamp_ns 需要十进制字符串，保留纳秒精度")
                if f.get("rgb_path"):
                    path = self.path.parent / Path(f["rgb_path"]).expanduser()
                    image = self.checked_image(path)
                    images[(w, n)] = path
                    public["rgb_url"] = f"/image/{self.key}/{w}/{n}"
                    public["rgb_name"] = image.name
                frames.append(public)
            runs = d.get("runs")
            if not isinstance(runs, list) or not runs:
                raise ValueError("来源标签需要 runs")
            cursor = 0
            with self.cloud.open("rb") as src, mmap.mmap(src.fileno(), 0, access=mmap.ACCESS_READ) as data:
                if hashlib.sha256(data).hexdigest() != d["pointcloud_sha256"].lower():
                    raise ValueError("来源标签 SHA-256 与点云不匹配。请重新生成标签")
                for run in runs:
                    if not isinstance(run, list) or len(run) != 4:
                        raise ValueError("每条 run 需要 [start, count, window_id, frame_id]")
                    start, count, w, frame = [integer(v, "run") for v in run]
                    if start != cursor or count < 1 or start + count > self.info["count"]:
                        raise ValueError("来源标签需要连续覆盖全部点，禁止空缺和重叠")
                    if (w, frame) not in seen:
                        raise ValueError("run 引用了帧目录之外的来源")
                    stride = self.info["stride"]
                    if self.info["window_offset"] is not None:
                        offset = self.info["offset"] + self.info["window_offset"]
                        # Only one label byte per point is materialized, in bounded blocks.
                        for lo in range(start, start + count, 1048576):
                            hi = min(lo + 1048576, start + count)
                            labels = data[offset + lo * stride:offset + hi * stride:stride]
                            if labels.count(w) != hi - lo:
                                raise ValueError("来源标签 window_id 与 PLY 点序不一致")
                    elif w != self.window_id:
                        raise ValueError("来源窗口与补齐的 window_id 不一致")
                    cursor += count
            if cursor != self.info["count"]:
                raise ValueError("来源标签没有覆盖全部点")
            if signature != (fingerprint(self.cloud), fingerprint(self.path)):
                raise ValueError("来源文件在检查期间发生变化，请重试")
            self.document = {k: d[k] for k in ("schema", "point_count", "pointcloud_sha256", "frame_index_meaning", "runs", "windows")}
            self.document["frames"] = frames
            self.images = images
            self.signature = signature
            self.revision = ":".join(signature)
            return self.document, self.revision
