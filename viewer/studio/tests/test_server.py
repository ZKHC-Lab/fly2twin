import importlib.util
from pathlib import Path
import struct
import tempfile
import threading
import unittest
import urllib.request
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

spec = importlib.util.spec_from_file_location("pointcloud_server", Path(__file__).resolve().parents[1] / "serve.py")
server_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(server_module)


class RevisionTests(unittest.TestCase):
    def test_source_revision_and_transfer(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cloud.ply"
            payload = struct.pack("<fffBBBB", 1, 2, 3, 40, 50, 60, 12) * 4
            header = server_module.ply_header(4)
            path.write_bytes(header + payload)
            files = {"test": {"path": path, "info": server_module.inspect_ply(path), "step": 2, "window_id": 12}}
            with server_module.ThreadingHTTPServer(("127.0.0.1", 0), server_module.make_handler({}, files)) as http:
                thread = threading.Thread(target=http.serve_forever, daemon=True)
                thread.start()
                base = f"http://127.0.0.1:{http.server_port}/cloud/test/"
                try:
                    def fetch(name, method="GET"):
                        with urllib.request.urlopen(urllib.request.Request(base + name, method=method)) as r:
                            return r.headers["X-Pointcloud-Revision"], r.read()
                    revision, data = fetch("full.ply")
                    self.assertEqual(data, path.read_bytes())
                    self.assertEqual(fetch("full.ply", "HEAD"), (revision, b""))
                    preview_revision, preview = fetch("preview.ply")
                    self.assertEqual(preview_revision, revision)
                    self.assertEqual(preview, server_module.ply_header(2) + payload[:32])
                    # Rewrite a point with exactly the same file length and header.
                    with path.open("r+b") as f:
                        f.seek(len(header)); f.write(struct.pack("<f", 9))
                    changed, data = fetch("full.ply")
                    self.assertNotEqual(changed, revision)
                    self.assertEqual(struct.unpack_from("<f", data, len(header))[0], 9)
                finally:
                    http.shutdown(); thread.join()


if __name__ == "__main__":
    unittest.main()
