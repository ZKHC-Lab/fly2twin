"""工作台目录与只读服务的回归测试：真实混合输入、旧配置、静态路由和场景核验。"""
import hashlib
import json
from pathlib import Path
import struct
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import studio_server
from serve import ThreadingHTTPServer, ply_header


PLY_SIZES = {"float": 4, "uchar": 1}


def write_ply(path, properties, rows):
    """properties: [(type, name)]；rows 的值按列顺序给出。"""
    header = ["ply", "format binary_little_endian 1.0", f"element vertex {len(rows)}"]
    header += [f"property {kind} {name}" for kind, name in properties]
    header += ["end_header", ""]
    body = bytearray("\n".join(header).encode("ascii"))
    for row in rows:
        for (kind, _), value in zip(properties, row):
            body += struct.pack("<f" if kind == "float" else "<B", value)
    Path(path).write_bytes(bytes(body))


def point_rows(count):
    return [[float(i), float(i) + 0.5, float(i) + 0.25, i % 256, (i * 3) % 256, (i * 7) % 256]
            for i in range(count)]


def write_scene(directory, *, rest=45, degree=3, name="场景 A", frame=None, cloud=True,
                truncate=False, preview_only=False, units="meters"):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    names = ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2"]
    names += [f"f_rest_{i}" for i in range(rest)]
    names += ["opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    rows = [[float(i + j) for j in range(len(names))] for i in range(2)]
    write_ply(directory / "gaussians.ply", [("float", n) for n in names], rows)
    if truncate:
        raw = (directory / "gaussians.ply").read_bytes()
        (directory / "gaussians.ply").write_bytes(raw[:-16])
    if cloud:
        write_ply(directory / "cloud.ply",
                  [("float", "x"), ("float", "y"), ("float", "z"),
                   ("uchar", "red"), ("uchar", "green"), ("uchar", "blue")],
                  [[1, 2, 3, 4, 5, 6], [7, 8, 9, 10, 11, 12], [13, 14, 15, 16, 17, 18]])
    (directory / "preview.splat").write_bytes(b"splat-preview")
    (directory / "web.spz").write_bytes(b"spz-web-asset")
    (directory / "drone.glb").write_bytes(b"glb-model")
    (directory / "secret.txt").write_bytes(b"not registered")
    scene = {
        "schema_version": 2,
        "name": name,
        "subtitle": "测试导出",
        "world_up": [0, 0, 1],
        "bounds": {"min": [0, 0, 0], "max": [2, 2, 2]},
        "cloud": "cloud.ply" if cloud else "missing-cloud.ply",
        "gaussians": "gaussians.ply",
        "preferred_model": {"path": "gaussians.ply", "format": "INRIA Gaussian PLY",
                            "sh_degree": degree, "full_sh": True},
        "preview_model": {"path": "preview.splat", "sh_degree": 0, "full_sh": False},
        "preview": "preview.splat",
        "cameras": "cameras.npz",
        "checkpoint": "/home/private/train/final.pt",
        "source": "/home/private/export",
        "capture_cameras": [{"frame_id": 7, "resolution": [640, 480],
                             "image_path": "/home/private/frames/0007.png",
                             "path": "/home/private/frames/0007.png",
                             "rgb_path": "/home/private/frames/0007.png",
                             "K": [[500, 0, 320], [0, 500, 240], [0, 0, 1]]}],
        "capture_corridor": {"frame_ids": [7], "centers": [[0, 0, 0]],
                             "source": "/home/private/export/cloud.ply",
                             "rotations_c2w": [[[1, 0, 0], [0, 1, 0], [0, 0, 1]]],
                             "training_frame_ids": [7]},
        "web_assets": {"high": "web.spz"},
        "droneModel": {"url": "drone.glb", "scale": 1},
    }
    if units is not None:
        scene["units"] = units
    if frame is not None:
        scene["frame"] = frame
    (directory / "scene.json").write_text(json.dumps(scene), encoding="utf-8")
    if preview_only:
        (directory / "gaussians.ply").unlink()
    return directory


def fetch(base, path, method="GET"):
    request = urllib.request.Request(base + path, method=method)
    with urllib.request.urlopen(request) as response:
        return response.status, response.headers, response.read()


def decode_records(data):
    header_end = data.index(b"end_header\n") + len(b"end_header\n")
    records = []
    for offset in range(header_end, len(data), 16):
        x, y, z = struct.unpack_from("<fff", data, offset)
        red, green, blue, window = data[offset + 12:offset + 16]
        records.append((x, y, z, red, green, blue, window))
    return records


class StudioCatalogTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def serve(self, catalog, resources):
        handler = studio_server.make_studio_handler(catalog, resources)
        server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return f"http://127.0.0.1:{server.server_port}"

    def test_reordered_columns_preserve_points_and_order(self):
        cloud = self.root / "mixed.ply"
        properties = [("float", "x"), ("uchar", "red"), ("float", "z"), ("uchar", "window_id"),
                      ("float", "y"), ("uchar", "green"), ("uchar", "blue"), ("float", "extra")]
        rows = [[1.5, 10, 2.5, 7, 3.5, 20, 30, 99],
                [1.5, 10, 2.5, 7, 3.5, 20, 30, 99],  # 重复点也必须保留
                [-4.0, 40, 5.0, 8, 6.0, 50, 60, 98]]
        write_ply(cloud, properties, rows)
        before = hashlib.sha256(cloud.read_bytes()).hexdigest()
        catalog, resources = studio_server.build_catalog([cloud], preview_points=2)
        method = catalog["methods"][0]
        self.assertEqual(method["id"], "cloud_1")
        self.assertEqual(method["full_points"], 3)
        self.assertEqual(method["preview_stride"], 2)
        self.assertTrue(method["native_window_ids"])
        base = self.serve(catalog, resources)
        status, headers, full = fetch(base, "/cloud/cloud_1/full.ply")
        self.assertEqual(status, 200)
        self.assertEqual(headers["Cache-Control"], "no-store")
        self.assertEqual(decode_records(full), [
            (1.5, 3.5, 2.5, 10, 20, 30, 7),
            (1.5, 3.5, 2.5, 10, 20, 30, 7),
            (-4.0, 6.0, 5.0, 40, 50, 60, 8),
        ])
        _, _, preview = fetch(base, "/cloud/cloud_1/preview.ply")
        self.assertEqual(decode_records(preview), [
            (1.5, 3.5, 2.5, 10, 20, 30, 7),
            (-4.0, 6.0, 5.0, 40, 50, 60, 8),
        ])
        self.assertEqual(hashlib.sha256(cloud.read_bytes()).hexdigest(), before)

    def test_export_manifest_assets_and_read_only_routes(self):
        scene = write_scene(self.root / "export")
        catalog, resources = studio_server.build_catalog([scene])
        self.assertEqual(len(catalog["methods"]), 1)
        self.assertEqual(len(catalog["assets"]), 1)
        method, asset = catalog["methods"][0], catalog["assets"][0]
        self.assertEqual(asset["points"], method["id"])
        self.assertEqual(asset["manifest"], f"/scene/{asset['id']}/scene.json")
        self.assertEqual(asset["frame"], asset["id"])
        self.assertIn("captureCalibration", method)
        base = self.serve(catalog, resources)
        _, _, raw = fetch(base, asset["manifest"])
        manifest = json.loads(raw)
        self.assertNotIn("checkpoint", manifest)
        self.assertNotIn("/home/private", json.dumps(manifest))
        self.assertNotIn("image_path", manifest["capture_cameras"][0])
        self.assertNotIn("path", manifest["capture_cameras"][0])
        self.assertNotIn("source", manifest["capture_corridor"])
        public = json.dumps(catalog)
        self.assertNotIn(str(self.root), public)
        self.assertNotIn("/home/", public)
        self.assertEqual(method["source"], "cloud.ply")
        self.assertNotIn("/", method["source"])
        self.assertTrue(manifest["preferred_model"]["full_sh"])
        self.assertEqual(manifest["preferred_model"]["sh_degree"], 3)
        self.assertEqual(manifest["gaussian_count"], 2)
        self.assertEqual(manifest["web_assets"], {"high": "web.spz"})
        self.assertEqual(manifest["droneModel"]["url"], "drone.glb")
        _, headers, model = fetch(base, f"/scene/{asset['id']}/gaussians.ply")
        self.assertEqual(headers["Content-Type"], "application/octet-stream")
        self.assertEqual(model, (scene / "gaussians.ply").read_bytes())
        self.assertEqual(fetch(base, f"/scene/{asset['id']}/web.spz")[2], b"spz-web-asset")
        self.assertEqual(fetch(base, f"/scene/{asset['id']}/drone.glb")[2], b"glb-model")
        for path in (f"/scene/{asset['id']}/secret.txt", f"/scene/{asset['id']}/../export/cloud.ply"):
            with self.assertRaises(urllib.error.HTTPError) as error:
                fetch(base, path)
            self.assertEqual(error.exception.code, 404)
        status, headers, body = fetch(base, "/api/catalog")
        self.assertEqual(json.loads(body)["schema"], studio_server.MANIFEST_SCHEMA)
        self.assertEqual(headers["Cache-Control"], "no-store")
        _, head_headers, head_body = fetch(base, f"/scene/{asset['id']}/gaussians.ply", "HEAD")
        self.assertEqual(head_body, b"")
        self.assertEqual(int(head_headers["Content-Length"]), (scene / "gaussians.ply").stat().st_size)

    def test_explicit_frame_is_shared_independent_scenes_are_not(self):
        first = write_scene(self.root / "one", name="一号", frame="site-A")
        second = write_scene(self.root / "two", name="二号", frame="site-A")
        alone = write_scene(self.root / "three", name="三号")
        catalog, _ = studio_server.build_catalog([first, second, alone])
        frames = [asset["frame"] for asset in catalog["assets"]]
        self.assertEqual(frames[:2], ["site-A", "site-A"])
        self.assertNotEqual(frames[2], "site-A")
        ids = [asset["id"] for asset in catalog["assets"]]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(len({m["id"] for m in catalog["methods"]}), 3)

    def test_rejects_dc_preview_truncation_and_degree_mismatch(self):
        cases = [
            dict(rest=0, degree=0),       # 只有 DC
            dict(rest=45, degree=2),      # 声明阶数与实际列数不符
            dict(truncate=True),          # 头部点数与文件长度不符
            dict(preview_only=True),      # 只有 preview.splat
        ]
        for index, kwargs in enumerate(cases):
            with self.subTest(kwargs=kwargs):
                scene = write_scene(self.root / f"bad-{index}", **kwargs)
                with self.assertRaises(ValueError):
                    studio_server.build_catalog([scene])

    def test_legacy_config_ids_trajectory_and_15byte_transfer(self):
        cloud = self.root / "legacy.ply"
        header = ply_header(2).replace(b"property uchar window_id\n", b"")
        cloud.write_bytes(header + struct.pack("<fffBBB", 1, 2, 3, 4, 5, 6) * 2)
        trajectory = self.root / "trajectory.json"
        trajectory.write_text(json.dumps({
            "coordinate_system": "ply",
            "tracks": [{"id": "path", "points": [[0, 0, 0], [1, 2, 3]], "frame_ids": [0, 1]}],
        }), encoding="utf-8")
        config = self.root / "compare.json"
        config.write_text(json.dumps({
            "title": "旧配置",
            "default": "candidate",
            "methods": [
                {"id": "baseline", "title": "基线", "ply": "legacy.ply",
                 "bounds_yup": [[-1, -1, -1], [9, 9, 9]]},
                {"id": "candidate", "title": "候选", "ply": "legacy.ply",
                 "trajectory": "trajectory.json"},
            ],
        }), encoding="utf-8")
        before = hashlib.sha256(cloud.read_bytes()).hexdigest()
        catalog, resources = studio_server.build_catalog([], config=config)
        self.assertEqual([m["id"] for m in catalog["methods"]], ["baseline", "candidate"])
        self.assertEqual(catalog["default"], "candidate")
        self.assertEqual(catalog["methods"][0]["bounds_yup"], [[-1, -1, -1], [9, 9, 9]])
        self.assertEqual(catalog["assets"][0]["frame"], "ply")
        base = self.serve(catalog, resources)
        _, _, full = fetch(base, "/cloud/baseline/full.ply")
        self.assertEqual(decode_records(full), [(1, 2, 3, 4, 5, 6, 1), (1, 2, 3, 4, 5, 6, 1)])
        _, _, document = fetch(base, "/cloud/candidate/trajectory.json")
        self.assertEqual(json.loads(document)["tracks"][0]["id"], "path")
        self.assertEqual(hashlib.sha256(cloud.read_bytes()).hexdigest(), before)

    def test_static_routes_mime_head_and_traversal(self):
        web = self.root / "web"
        viewer = self.root / "viewer"
        (web / "studio.mjs").parent.mkdir(parents=True)
        (web / "studio.html").write_text("<html>studio</html>", encoding="utf-8")
        (web / "studio.mjs").write_text("export const x=1", encoding="utf-8")
        (web / "studio.css").write_text("body{}", encoding="utf-8")
        (web / "studio-ui.mjs").write_text("export const ui=1", encoding="utf-8")
        (web / "studio-tour.css").write_text(".tour{}", encoding="utf-8")
        (web / "tour-core.mjs").write_text("export const tour=1", encoding="utf-8")
        (web / "index.html").write_text("<html>points</html>", encoding="utf-8")
        (web / "viewer.js").write_text("// old", encoding="utf-8")
        (web / "points-camera.mjs").write_text("export const camera=1", encoding="utf-8")
        (viewer / "src").mkdir(parents=True)
        (viewer / "vendor").mkdir(parents=True)
        (viewer / "assets").mkdir(parents=True)
        (viewer / "index.html").write_text("<html>viewer</html>", encoding="utf-8")
        (viewer / "src" / "main.js").write_text("// main", encoding="utf-8")
        (viewer / "vendor" / "lib.js").write_text("// lib", encoding="utf-8")
        (viewer / "assets" / "drone.glb").write_bytes(b"glb")
        (viewer / "tools").mkdir()
        (viewer / "tools" / "demo.py").write_text("secret", encoding="utf-8")
        cloud = self.root / "a.ply"
        write_ply(cloud, [("float", n) for n in ("x", "y", "z")] +
                  [("uchar", n) for n in ("red", "green", "blue")], [[0, 0, 0, 1, 2, 3]])
        catalog, resources = studio_server.build_catalog(
            [cloud], web_root=web, viewer_root=viewer)
        base = self.serve(catalog, resources)
        checks = {
            "/": ("text/html; charset=utf-8", b"<html>studio</html>"),
            "/studio/": ("text/html; charset=utf-8", b"<html>studio</html>"),
            "/studio/studio.mjs": ("text/javascript; charset=utf-8", b"export const x=1"),
            "/studio.mjs": ("text/javascript; charset=utf-8", b"export const x=1"),
            "/studio.css": ("text/css; charset=utf-8", b"body{}"),
            "/studio-ui.mjs": ("text/javascript; charset=utf-8", b"export const ui=1"),
            "/studio-tour.css": ("text/css; charset=utf-8", b".tour{}"),
            "/tour-core.mjs": ("text/javascript; charset=utf-8", b"export const tour=1"),
            "/points.html?embed=1&method=cloud_1": ("text/html; charset=utf-8", b"<html>points</html>"),
            "/points-camera.mjs": ("text/javascript; charset=utf-8", b"export const camera=1"),
            "/viewer/index.html?manifest=/scene/x/scene.json": ("text/html; charset=utf-8", b"<html>viewer</html>"),
            "/viewer/src/main.js": ("text/javascript; charset=utf-8", b"// main"),
            "/viewer/assets/drone.glb": ("model/gltf-binary", b"glb"),
        }
        for path, (mime, expected) in checks.items():
            with self.subTest(path=path):
                status, headers, body = fetch(base, path)
                self.assertEqual(status, 200)
                self.assertEqual(headers["Content-Type"], mime)
                self.assertEqual(headers["Cache-Control"], "no-store")
                self.assertEqual(body, expected)
                status, headers, body = fetch(base, path, "HEAD")
                self.assertEqual(status, 200)
                self.assertEqual(body, b"")
                self.assertEqual(int(headers["Content-Length"]), len(expected))
        for path in ("/viewer/tools/demo.py", "/viewer/../secret.txt",
                     "/viewer/vendor/missing.js", "/scene/nope/scene.json"):
            with self.subTest(path=path):
                with self.assertRaises(urllib.error.HTTPError) as error:
                    fetch(base, path)
                self.assertEqual(error.exception.code, 404)

    def test_config_scene_entry_with_independent_cloud_provenance_and_trajectory(self):
        write_scene(self.root / "export", units=None)
        independent = self.root / "independent.ply"
        write_ply(independent, [("float", n) for n in ("x", "y", "z")] +
                  [("uchar", n) for n in ("red", "green", "blue")], [[9, 8, 7, 6, 5, 4]])
        digest = hashlib.sha256(independent.read_bytes()).hexdigest()
        (self.root / "sources.json").write_text(json.dumps({
            "schema": "pointcloud-provenance/v1", "point_count": 1,
            "pointcloud_sha256": digest, "frame_index_meaning": "zero based",
            "runs": [[0, 1, 5, 0]],
            "windows": {"5": {"original_frames": 1, "model_frames": 1, "excluded_prefix": 0}},
            "frames": [{"window_id": 5, "frame_id": 0}],
        }), encoding="utf-8")
        (self.root / "trajectory.json").write_text(json.dumps({
            "coordinate_system": "ply",
            "tracks": [{"id": "cam", "points": [[9, 8, 7], [9, 8, 8]], "frame_ids": [0, 1]}],
        }), encoding="utf-8")
        config = self.root / "studio.json"
        config.write_text(json.dumps({
            "title": "一站式配置", "default": "scene-method", "frame": "site-Z",
            "methods": [{
                "id": "scene-method", "title": "场景条目", "scene": "export",
                "ply": "independent.ply", "provenance": "sources.json",
                "trajectory": "trajectory.json", "window_id": 5,
                "world_up": [0, 1, 0],
                "captureCalibration": {"K": [[10, 0, 2], [0, 10, 1], [0, 0, 1]],
                                       "resolution": [8, 6]},
            }],
        }), encoding="utf-8")
        catalog, resources = studio_server.build_catalog([], config=config)
        self.assertEqual(catalog["title"], "一站式配置")
        self.assertEqual(catalog["default"], "scene-method")
        method, asset = catalog["methods"][0], catalog["assets"][0]
        self.assertEqual(method["id"], "scene-method")
        self.assertEqual(asset["points"], "scene-method")
        self.assertEqual(asset["units"], "unknown")
        self.assertEqual(asset["frame"], "site-Z")
        self.assertEqual(method["world_up"], [0.0, 1.0, 0.0])
        self.assertEqual(method["captureCalibration"]["resolution"][0], 8)
        self.assertEqual(method["trajectory_counts"], {"points": 2, "segments": 1, "tracks": 1})
        self.assertEqual(method["source"], "independent.ply")
        self.assertNotIn(str(self.root), json.dumps(catalog))
        base = self.serve(catalog, resources)
        _, _, cloud = fetch(base, "/cloud/scene-method/full.ply")
        self.assertEqual(decode_records(cloud), [(9, 8, 7, 6, 5, 4, 5)])
        self.assertEqual(json.loads(fetch(base, "/cloud/scene-method/sources.json")[2])["point_count"], 1)
        self.assertEqual(json.loads(fetch(base, "/cloud/scene-method/trajectory.json")[2])["tracks"][0]["id"], "cam")
        manifest = json.loads(fetch(base, asset["manifest"])[2])
        self.assertEqual(manifest["units"], "unknown")
        self.assertEqual(manifest["cloud"], "cloud.ply")

    def test_opening_override_stays_in_memory_and_must_be_a_training_camera(self):
        scene = write_scene(self.root / 'export') / 'scene.json'
        original = scene.read_bytes()
        config = self.root / 'studio.json'
        for frame in (None, False, 8, 7):
            config.write_text(json.dumps({'methods': [{'id': 'site', 'scene': 'export', 'opening_frame': frame}]}))
            if frame != 7:
                with self.assertRaisesRegex(ValueError, 'opening_frame'):
                    studio_server.build_catalog([], config=config)
                continue
            catalog, resources = studio_server.build_catalog([], config=config)
            base = self.serve(catalog, resources)
            manifest = json.loads(fetch(base, catalog['assets'][0]['manifest'])[2])
            self.assertEqual(manifest['studio_opening_frame'], frame)
            self.assertEqual(scene.read_bytes(), original)

    def test_mixed_point_cloud_and_export(self):
        cloud = self.root / "plain.ply"
        write_ply(cloud, [("float", n) for n in ("x", "y", "z")] +
                  [("uchar", n) for n in ("red", "green", "blue")], [[1, 2, 3, 4, 5, 6]])
        scene = write_scene(self.root / "mixed-export", name="混合场景")
        catalog, resources = studio_server.build_catalog([cloud, scene], preview_points=100)
        self.assertEqual([m["id"] for m in catalog["methods"]], ["cloud_1", "mixed-export"])
        self.assertEqual([a["points"] for a in catalog["assets"]], ["cloud_1", "mixed-export"])
        second = self.root / "other.ply"
        second.write_bytes(cloud.read_bytes())
        raw, _ = studio_server.build_catalog([cloud, second, cloud], preview_points=100)
        first_frame, other_frame, reopened_frame = [a['frame'] for a in raw['assets']]
        self.assertNotEqual(first_frame, other_frame)
        self.assertEqual(first_frame, reopened_frame)
        self.assertNotIn(str(self.root), first_frame)
        self.assertNotEqual(catalog["assets"][0]["frame"], catalog["assets"][1]["frame"])
        self.assertEqual(catalog["assets"][1]["frame"], "mixed-export")
        self.assertEqual(catalog["default"], "cloud_1")


if __name__ == "__main__":
    unittest.main()
