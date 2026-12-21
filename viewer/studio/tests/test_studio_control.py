import contextlib
import io
import json
import os
import stat
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import quote, urlsplit

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from viewer.studio import studio_cli, studio_control  # noqa: E402

BROWSER_A = "browser-page-aaa-0001"
BROWSER_B = "browser-page-bbb-0002"


class FakeStudio(BaseHTTPRequestHandler):
    """模拟 studio_server 的静态路由，用于验证包装层不吞掉原有请求。"""

    def log_message(self, *_args):
        pass

    def do_GET(self):
        route = urlsplit(self.path).path
        if route == "/api/catalog":
            self._send(200, b'{"title":"fake","methods":[],"assets":[]}', "application/json")
        elif route in ("/", "/studio/"):
            self._send(200, b"<!doctype html><title>fake</title>", "text/html; charset=utf-8")
        else:
            self.send_error(404)

    def _send(self, status, body, content_type):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def start_server(channel):
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), studio_control.make_control_handler(FakeStudio, channel))
    httpd.daemon_threads = True
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    return httpd, f"http://127.0.0.1:{httpd.server_port}", thread


def request(origin, path, token, *, method="GET", body=None, client=None, headers=None, timeout=5.0,
            query_extra=""):
    url = f"{origin}{path}?token={quote(token, safe='')}{query_extra}"
    data = json.dumps(body).encode("utf-8") if body is not None else None
    merged = {"Content-Type": "application/json"} if data is not None else {}
    if client:
        merged["X-Viewer-Client"] = client
    merged.update(headers or {})
    req = urllib.request.Request(url, data=data, headers=merged, method=method)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    return opener.open(req, timeout=timeout)


def fetch_json(origin, path, token, **kwargs):
    with request(origin, path, token, **kwargs) as response:
        return json.loads(response.read() or b"{}")


def write_session_files(root, origin, token, *, pid=None):
    session = {
        "version": 1,
        "url": f"{origin}/?layout=single#token={quote(token, safe='')}",
        "origin": origin,
        "token": token,
        "pid": pid or os.getpid(),
        "layout": "single",
    }
    ready = Path(root) / "ready.json"
    session_path = Path(root) / "ready.session.json"
    studio_control.write_json_atomic(session_path, session, mode=0o600)
    studio_control.write_json_atomic(
        ready,
        {"url": session["url"].partition("#")[0], "pid": session["pid"], "session": str(session_path), "layout": "single"},
        mode=0o600,
    )
    return ready


class ControlTests(unittest.TestCase):
    def setUp(self):
        self.channel = studio_control.ControlChannel(
            poll_wait=0.2,
            command_ttl=0.4,
            result_ttl=3.0,
            owner_idle=0.15,
            meta={"pid": 1234, "layout": "single"},
        )
        self.httpd, self.origin, self.thread = start_server(self.channel)
        self.token = self.channel.token
        self.client = studio_control.ControlClient(self.origin, self.token)

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=3)

    # ---- 基础路由与安全 ----
    def test_static_routes_still_served(self):
        with request(self.origin, "/api/catalog", self.token) as response:
            self.assertEqual(response.status, 200)
            self.assertEqual(json.loads(response.read())["title"], "fake")
        with request(self.origin, "/", self.token) as response:
            self.assertIn(b"<title>fake", response.read())
        with self.assertRaises(urllib.error.HTTPError) as caught:
            request(self.origin, "/api/control/nope", self.token)
        self.assertEqual(caught.exception.code, 404)

    def test_token_host_origin_and_client_checks(self):
        with self.assertRaises(urllib.error.HTTPError) as caught:
            urllib.request.urlopen(f"{self.origin}/api/control/health", timeout=3)
        self.assertEqual(caught.exception.code, 403)
        with self.assertRaises(urllib.error.HTTPError) as caught:
            fetch_json(self.origin, "/api/control/health", "x" * 32)
        self.assertEqual(caught.exception.code, 403)
        with self.assertRaises(urllib.error.HTTPError) as caught:
            fetch_json(self.origin, "/api/control/health", self.token, headers={"Host": "evil.example"})
        self.assertEqual(caught.exception.code, 403)
        with self.assertRaises(urllib.error.HTTPError) as caught:
            fetch_json(self.origin, "/api/control/health", self.token, headers={"Origin": "http://evil.example"})
        self.assertEqual(caught.exception.code, 403)
        with self.assertRaises(urllib.error.HTTPError) as caught:
            fetch_json(self.origin, "/api/control/health", self.token, headers={"Sec-Fetch-Site": "cross-site"})
        self.assertEqual(caught.exception.code, 403)
        # 浏览器端点必须带页面 id；CLI 端点不需要。
        with self.assertRaises(urllib.error.HTTPError) as caught:
            request(self.origin, "/api/control/next", self.token)
        self.assertEqual(caught.exception.code, 400)

    def test_health_has_no_token(self):
        health = fetch_json(self.origin, "/api/control/health", self.token)
        self.assertTrue(health["ok"])
        self.assertEqual(health["queue"], 0)
        self.assertNotIn(self.token, json.dumps(health))
        self.assertNotIn("token", health)

    # ---- 命令与回执 ----
    def test_roundtrip_and_owner(self):
        ident = self.client.command("layout", {"layout": "compare"})
        command = fetch_json(self.origin, "/api/control/next", self.token, client=BROWSER_A)
        self.assertEqual(command["id"], ident)
        self.assertEqual(command["action"], "layout")
        self.assertEqual(command["args"], {"layout": "compare"})
        reply = fetch_json(
            self.origin,
            "/api/control/result",
            self.token,
            method="POST",
            client=BROWSER_A,
            body={"id": ident, "ok": True, "result": {"layout": "compare"}},
        )
        self.assertTrue(reply["ok"])
        envelope = self.client.await_result(ident, 2.0)
        self.assertEqual(envelope, {"ok": True, "result": {"layout": "compare"}})

    def test_next_timeout_is_204(self):
        with request(self.origin, "/api/control/next", self.token, client=BROWSER_A) as response:
            self.assertEqual(response.status, 204)
            self.assertEqual(response.read(), b"")

    def test_next_wait_zero_claims_immediately(self):
        started = time.monotonic()
        with request(
            self.origin, "/api/control/next", self.token, client=BROWSER_A, query_extra="&wait=0"
        ) as response:
            self.assertEqual(response.status, 204)
        self.assertLess(time.monotonic() - started, 1.0)
        # 第一条即时轮询已认领 owner；另一个页面不能同时抢。
        with self.assertRaises(urllib.error.HTTPError) as caught:
            request(
                self.origin, "/api/control/next", self.token, client=BROWSER_B, query_extra="&wait=0"
            )
        self.assertEqual(caught.exception.code, 409)
        # 已排队命令时，wait=0 立即取走。
        ident = self.client.command("state", {})
        with request(
            self.origin, "/api/control/next", self.token, client=BROWSER_A, query_extra="&wait=0"
        ) as response:
            self.assertEqual(response.status, 200)
            self.assertEqual(json.loads(response.read())["id"], ident)

    def test_second_client_cannot_steal(self):
        self.assertEqual(fetch_json(self.origin, "/api/control/health", self.token)["clients"], 0)
        # A 持续轮询，B 立即抢会话被拒。
        results = {}

        def poll():
            try:
                with request(self.origin, "/api/control/next", self.token, client=BROWSER_A, timeout=3) as response:
                    results["status"] = response.status
            except urllib.error.HTTPError as exc:
                results["status"] = exc.code

        thread = threading.Thread(target=poll)
        thread.start()
        time.sleep(0.05)
        with self.assertRaises(urllib.error.HTTPError) as caught:
            request(self.origin, "/api/control/next", self.token, client=BROWSER_B)
        self.assertEqual(caught.exception.code, 409)
        thread.join(timeout=3)
        self.assertEqual(results.get("status"), 204)

    def test_release_lets_new_document_take_over(self):
        fetch_json(self.origin, "/api/control/next", self.token, client=BROWSER_A)  # 204，A 成为 owner
        with self.assertRaises(urllib.error.HTTPError) as caught:
            request(self.origin, "/api/control/next", self.token, client=BROWSER_B)
        self.assertEqual(caught.exception.code, 409)
        released = fetch_json(
            self.origin, "/api/control/release", self.token, method="POST", client=BROWSER_A, body={}
        )
        self.assertTrue(released["released"])
        with request(self.origin, "/api/control/next", self.token, client=BROWSER_B) as response:
            self.assertEqual(response.status, 204)

    def test_result_must_come_from_same_client(self):
        ident = self.client.command("state", {})
        fetch_json(self.origin, "/api/control/next", self.token, client=BROWSER_A)
        with self.assertRaises(urllib.error.HTTPError) as caught:
            fetch_json(
                self.origin,
                "/api/control/result",
                self.token,
                method="POST",
                client=BROWSER_B,
                body={"id": ident, "ok": True, "result": {}},
            )
        self.assertEqual(caught.exception.code, 409)
        reply = fetch_json(
            self.origin,
            "/api/control/result",
            self.token,
            method="POST",
            client=BROWSER_A,
            body={"id": ident, "ok": True, "result": {"ok": True}},
        )
        self.assertTrue(reply["ok"])
        self.assertEqual(self.client.await_result(ident, 1.0)["result"], {"ok": True})

    def test_duplicate_result_is_idempotent(self):
        ident = self.client.command("state", {})
        fetch_json(self.origin, "/api/control/next", self.token, client=BROWSER_A)
        body = {"id": ident, "ok": True, "result": {"value": 1}}
        fetch_json(self.origin, "/api/control/result", self.token, method="POST", client=BROWSER_A, body=body)
        fetch_json(self.origin, "/api/control/result", self.token, method="POST", client=BROWSER_A, body=body)
        self.assertEqual(self.client.await_result(ident, 1.0)["result"], {"value": 1})

    # ---- 白名单与上限 ----
    def test_action_whitelist_and_arg_validation(self):
        with self.assertRaises(studio_control.ControlError) as caught:
            self.client.command("eval", {"code": "1"})
        self.assertEqual(caught.exception.status, 400)
        with self.assertRaises(urllib.error.HTTPError) as caught:
            fetch_json(
                self.origin,
                "/api/control/command",
                self.token,
                method="POST",
                body={"action": "eval", "args": {}},
            )
        self.assertEqual(caught.exception.code, 400)
        for action, args in (
            ("layout", {"layout": "grid"}),
            ("sync", {}),
            ("sync", {"camera": "yes"}),
            ("select", {"side": "middle"}),
            ("select", {"asset": ""}),
            ("select", {"representation": "volume"}),
            ("events", {"since": -1}),
            ("snapshot", {"width": 8}),
            ("state", []),
        ):
            with self.assertRaises(studio_control.ControlError):
                studio_control.validate_args(action, args)
        with self.assertRaises(studio_control.ControlError):
            self.client.command("state", {"blob": "x" * (studio_control.MAX_ARGS_BYTES + 10)})

    def test_frontend_action_args(self):
        # 与 web/studio.mjs 的 perform() 一致：select 用 side/asset/representation，
        # sync 分别开关相机和筛选，events 缺省 since=0，layout 兼容 mode。
        self.assertEqual(
            studio_control.validate_args(
                "select", {"side": "right", "asset": "scene-office", "representation": "gaussian"}
            ),
            {"side": "right", "asset": "scene-office", "representation": "gaussian"},
        )
        self.assertEqual(studio_control.validate_args("select", {"representation": "points"}), {"representation": "points"})
        self.assertEqual(studio_control.validate_args("select", {}), {})
        self.assertEqual(studio_control.validate_args("sync", {"camera": True}), {"camera": True})
        self.assertEqual(studio_control.validate_args("sync", {"filters": False}), {"filters": False})
        self.assertEqual(studio_control.validate_args("events", {}), {"since": 0})
        self.assertEqual(studio_control.validate_args("layout", {"mode": "compare"}), {"layout": "compare"})
        self.assertEqual(studio_control.args_limit("tour-set"), 8 * 1024 * 1024)
        tour = {"tour": {"keyframes": [{"eye": [0, 0, 0]}], "padding": "x" * (3 * 1024 * 1024)}}
        studio_control.validate_args("tour-set", tour)
        with self.assertRaises(studio_control.ControlError):
            studio_control.validate_args("tour-set", {"tour": {"padding": "x" * (8 * 1024 * 1024)}})

    def test_pending_action_blocks_takeover(self):
        ident = self.client.command("tour-set", {"tour": {"keyframes": [{"eye": [0, 0, 0]}]}})
        fetch_json(self.origin, "/api/control/next", self.token, client=BROWSER_A)
        time.sleep(0.25)  # 超过 owner_idle；但页面正在执行动作，不能抢
        with self.assertRaises(urllib.error.HTTPError) as caught:
            request(self.origin, "/api/control/next", self.token, client=BROWSER_B)
        self.assertEqual(caught.exception.code, 409)
        fetch_json(
            self.origin,
            "/api/control/result",
            self.token,
            method="POST",
            client=BROWSER_A,
            body={"id": ident, "ok": True, "result": {"ok": True}},
        )
        time.sleep(0.2)
        with request(self.origin, "/api/control/next", self.token, client=BROWSER_B) as response:
            self.assertEqual(response.status, 204)

    def test_executing_command_blocks_takeover_until_expiry(self):
        channel = studio_control.ControlChannel(
            poll_wait=0.1, command_ttl=30, execution_ttl=0.35, owner_idle=0.05
        )
        httpd, origin, thread = start_server(channel)
        try:
            local = studio_control.ControlClient(origin, channel.token)
            ident = local.command("tour-set", {"tour": {"keyframes": [{"eye": [0, 0, 0]}]}})
            fetch_json(origin, "/api/control/next", channel.token, client=BROWSER_A)  # A 取走，开始执行
            time.sleep(0.15)  # 远超 5 秒策略里的 owner_idle=0.05
            with self.assertRaises(urllib.error.HTTPError) as caught:
                request(origin, "/api/control/next", channel.token, client=BROWSER_B)
            self.assertEqual(caught.exception.code, 409)
            time.sleep(0.35)  # 执行记录过期，才允许接管
            with request(origin, "/api/control/next", channel.token, client=BROWSER_B) as response:
                self.assertEqual(response.status, 204)
            self.assertEqual(channel.command_phase(ident), "unknown")
        finally:
            httpd.shutdown()
            httpd.server_close()
            thread.join(timeout=3)

    def test_tour_get_result_limit(self):
        channel = studio_control.ControlChannel(max_tour_result=2048, command_ttl=30)
        httpd, origin, thread = start_server(channel)
        try:
            local = studio_control.ControlClient(origin, channel.token)
            ident = local.command("tour-get", {})
            fetch_json(origin, "/api/control/next", channel.token, client=BROWSER_A)
            with self.assertRaises(urllib.error.HTTPError) as caught:
                fetch_json(
                    origin,
                    "/api/control/result",
                    channel.token,
                    method="POST",
                    client=BROWSER_A,
                    body={"id": ident, "ok": True, "result": {"tour": {"padding": "x" * 4096}}},
                )
            self.assertEqual(caught.exception.code, 413)
        finally:
            httpd.shutdown()
            httpd.server_close()
            thread.join(timeout=3)

    def test_queue_is_bounded(self):
        channel = studio_control.ControlChannel(max_queue=2, command_ttl=30)
        httpd, origin, thread = start_server(channel)
        try:
            local = studio_control.ControlClient(origin, channel.token)
            local.command("state", {})
            local.command("state", {})
            with self.assertRaises(studio_control.ControlError) as caught:
                local.command("state", {})
            self.assertEqual(caught.exception.status, 429)
        finally:
            httpd.shutdown()
            httpd.server_close()
            thread.join(timeout=3)

    def test_command_expires_without_page(self):
        ident = self.client.command("state", {})
        time.sleep(0.6)
        with self.assertRaises(studio_control.ControlError) as caught:
            self.client.await_result(ident, 1.0)
        self.assertEqual(caught.exception.status, 410)
        with request(self.origin, "/api/control/next", self.token, client=BROWSER_A) as response:
            self.assertEqual(response.status, 204)

    def test_result_size_limit(self):
        channel = studio_control.ControlChannel(max_result=2048, max_snapshot=4096, command_ttl=30)
        httpd, origin, thread = start_server(channel)
        try:
            local = studio_control.ControlClient(origin, channel.token)
            ident = local.command("state", {})
            fetch_json(origin, "/api/control/next", channel.token, client=BROWSER_A)
            with self.assertRaises(urllib.error.HTTPError) as caught:
                fetch_json(
                    origin,
                    "/api/control/result",
                    channel.token,
                    method="POST",
                    client=BROWSER_A,
                    body={"id": ident, "ok": True, "result": {"blob": "x" * 4096}},
                )
            self.assertEqual(caught.exception.code, 413)
        finally:
            httpd.shutdown()
            httpd.server_close()
            thread.join(timeout=3)

    def test_failed_result_is_reported(self):
        ident = self.client.command("snapshot", {})
        fetch_json(self.origin, "/api/control/next", self.token, client=BROWSER_A)
        fetch_json(
            self.origin,
            "/api/control/result",
            self.token,
            method="POST",
            client=BROWSER_A,
            body={"id": ident, "ok": False, "error": "当前页面不可见，已取消"},
        )
        envelope = self.client.await_result(ident, 1.0)
        self.assertEqual(envelope, {"ok": False, "error": "当前页面不可见，已取消"})


class SessionAndCliTests(unittest.TestCase):
    def test_session_files_are_private_and_loadable(self):
        with tempfile.TemporaryDirectory() as tmp:
            channel = studio_control.ControlChannel()
            httpd, origin, thread = start_server(channel)
            try:
                ready = write_session_files(tmp, origin, channel.token)
                self.assertEqual(stat.S_IMODE(ready.stat().st_mode), 0o600)
                self.assertEqual(stat.S_IMODE((Path(tmp) / "ready.session.json").stat().st_mode), 0o600)
                session = studio_control.load_session(ready)
                self.assertEqual(session["origin"], origin)
                self.assertTrue(session["url"].endswith("#token=" + channel.token))
                direct = studio_control.load_session(Path(tmp) / "ready.session.json")
                self.assertEqual(direct["token"], channel.token)
            finally:
                httpd.shutdown()
                httpd.server_close()
                thread.join(timeout=3)

    def test_session_loader_rejects_non_loopback(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.json"
            studio_control.write_json_atomic(
                path, {"url": "http://evil.example:8080/", "token": "a" * 32, "pid": 1}
            )
            with self.assertRaises(studio_control.ControlError):
                studio_control.load_session(path)
            studio_control.write_json_atomic(path, {"url": "http://127.0.0.1:8080/", "token": "short"})
            with self.assertRaises(studio_control.ControlError):
                studio_control.load_session(path)

    def test_ready_file_points_to_session(self):
        with tempfile.TemporaryDirectory() as tmp:
            ready = Path(tmp) / "ready.json"
            session = Path(tmp) / "ready.session.json"
            document = studio_control.session_document(
                f"http://127.0.0.1:9/?layout=compare#token={'a' * 32}",
                "a" * 32,
                pid=123,
                layout="compare",
                title="demo",
            )
            summary = {"url": document["url"].partition("#")[0], "session": str(session)}
            from unittest.mock import patch
            write = studio_control.write_json_atomic
            def observe(path, value, **kwargs):
                if path == ready:
                    self.assertEqual(json.loads(session.read_text()), document)
                return write(path, value, **kwargs)
            with patch.object(studio_control, 'write_json_atomic', side_effect=observe):
                studio_cli._write_ready(ready, session, document, summary)
            self.assertNotIn(document['token'], ready.read_text())
            written = json.loads(ready.read_text())
            self.assertEqual(written["session"], str(session))
            self.assertNotIn("token", written)
            loaded = studio_control.load_session(ready)
            self.assertEqual(loaded["token"], "a" * 32)
            self.assertEqual(loaded["origin"], "http://127.0.0.1:9")
            self.assertEqual(stat.S_IMODE(ready.stat().st_mode), 0o600)
            self.assertEqual(stat.S_IMODE(session.stat().st_mode), 0o600)

    def test_layout_and_url(self):
        ready, session = studio_cli._session_paths("relative-ready.json", 7, "a" * 32)
        self.assertTrue(ready.is_absolute())
        self.assertTrue(session.is_absolute())
        self.assertTrue(str(session).endswith(".session.json"))
        self.assertEqual(
            studio_cli.choose_layout({"methods": [{}, {}], "assets": []}, ["a"]), "compare"
        )
        self.assertEqual(studio_cli.choose_layout({"methods": [{}], "assets": [{}]}, ["a"]), "single")
        self.assertEqual(studio_cli.choose_layout({"methods": [], "assets": [{}, {}]}, ["a"]), "compare")
        self.assertEqual(studio_cli.choose_layout({"methods": [{}]}, ["a", "b"]), "compare")
        self.assertEqual(studio_cli.choose_layout({"methods": [{}]}, ["a"]), "single")
        self.assertEqual(studio_cli.choose_layout({"methods": [{}, {}]}, ["a"], single=True), "single")
        self.assertEqual(studio_cli.choose_layout({"methods": [{}]}, ["a"], compare=True), "compare")
        url = studio_cli.viewer_url(8123, "compare", "tok")
        self.assertEqual(url, "http://127.0.0.1:8123/?layout=compare#token=tok")

    def test_snapshot_writer_and_cli_alias(self):
        png = b"\x89PNG\r\n\x1a\n" + b"fake-png-body"
        data_url = "data:image/png;base64," + __import__("base64").b64encode(png).decode("ascii")
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "shot.png"
            path, sidecar, size = studio_cli.write_snapshot(
                {"png": data_url, "state": {"camera": {"x": 1}}, "width": 640}, out, "ready.json"
            )
            self.assertEqual(path.read_bytes(), png)
            self.assertEqual(size, len(png))
            document = json.loads(sidecar.read_text())
            self.assertEqual(document["state"], {"camera": {"x": 1}})
            self.assertEqual(document["extra"], {"width": 640})
            with self.assertRaises(studio_control.ControlError):
                studio_cli.write_snapshot({"png": "data:image/png;base64,bm90LXBuZw=="}, Path(tmp) / "bad.png", "r")
            with self.assertRaises(studio_control.ControlError):
                studio_cli.write_snapshot({"png": ""}, Path(tmp) / "empty.png", "r")

    def test_ctl_and_watch_through_cli(self):
        channel = studio_control.ControlChannel(poll_wait=0.3, command_ttl=3, result_ttl=5)
        httpd, origin, thread = start_server(channel)
        stop = threading.Event()

        def page():
            while not stop.is_set():
                try:
                    with request(origin, "/api/control/next", channel.token, client=BROWSER_A, timeout=3) as response:
                        if response.status != 200:
                            continue
                        command = json.loads(response.read())
                except (urllib.error.HTTPError, OSError, ValueError):
                    continue
                if command["action"] == "events":
                    since = command["args"]["since"]
                    events = {
                        0: [{"actor": "human", "action": "layout"}, {"actor": "human", "action": "select"}],
                        2: [{"actor": "ai", "action": "camera", "camera": {"x": 1}}],
                    }.get(since, [])
                    result = {"events": events, "since": since + len(events)}
                else:
                    result = {"state": "ok", "action": command["action"]}
                try:
                    fetch_json(
                        origin,
                        "/api/control/result",
                        channel.token,
                        method="POST",
                        client=BROWSER_A,
                        body={"id": command["id"], "ok": True, "result": result},
                    )
                except (urllib.error.HTTPError, OSError):
                    continue

        worker = threading.Thread(target=page, daemon=True)
        worker.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                ready = write_session_files(tmp, origin, channel.token)
                stdout = io.StringIO()
                with contextlib.redirect_stdout(stdout):
                    code = studio_cli.main(["ctl", "--session", str(ready), "state", "--timeout", "5"])
                self.assertEqual(code, 0)
                self.assertEqual(json.loads(stdout.getvalue().strip()), {"state": "ok", "action": "state"})

                stdout = io.StringIO()
                with contextlib.redirect_stdout(stdout):
                    code = studio_cli.main(
                        ["watch", "--session", str(ready), "--count", "3", "--timeout", "8", "--interval", "0.05"]
                    )
                self.assertEqual(code, 0)
                lines = [json.loads(line) for line in stdout.getvalue().splitlines() if line.strip()]
                self.assertEqual([item["action"] for item in lines], ["layout", "select", "camera"])
        finally:
            stop.set()
            httpd.shutdown()
            httpd.server_close()
            thread.join(timeout=3)
            worker.join(timeout=3)

    def test_windows_browser_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "Microsoft" / "Edge" / "Application" / "msedge.exe"
            exe.parent.mkdir(parents=True)
            exe.write_bytes(b"")
            old = os.environ.get("PROGRAMFILES")
            os.environ["PROGRAMFILES"] = tmp
            try:
                self.assertEqual(studio_cli._windows_browser(), str(exe))
            finally:
                if old is None:
                    os.environ.pop("PROGRAMFILES", None)
                else:
                    os.environ["PROGRAMFILES"] = old
        with self.assertRaises(studio_control.ControlError):
            studio_cli.find_browser("definitely-not-a-browser-xyz")

    def test_real_cli_subprocess_against_temp_server(self):
        import subprocess

        channel = studio_control.ControlChannel(poll_wait=0.3, command_ttl=3, result_ttl=5)
        httpd, origin, thread = start_server(channel)
        stop = threading.Event()

        def page():
            while not stop.is_set():
                try:
                    with request(origin, "/api/control/next", channel.token, client=BROWSER_A, timeout=3) as response:
                        if response.status != 200:
                            continue
                        command = json.loads(response.read())
                except (urllib.error.HTTPError, OSError, ValueError):
                    continue
                try:
                    fetch_json(
                        origin,
                        "/api/control/result",
                        channel.token,
                        method="POST",
                        client=BROWSER_A,
                        body={"id": command["id"], "ok": True, "result": {"state": "ok"}},
                    )
                except (urllib.error.HTTPError, OSError):
                    continue

        worker = threading.Thread(target=page, daemon=True)
        worker.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                ready = write_session_files(tmp, origin, channel.token)
                result = subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "viewer",
                        "ctl",
                        "--session",
                        str(ready),
                        "state",
                        "--timeout",
                        "5",
                    ],
                    cwd=ROOT,
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(json.loads(result.stdout.strip()), {"state": "ok"})
        finally:
            stop.set()
            httpd.shutdown()
            httpd.server_close()
            thread.join(timeout=3)
            worker.join(timeout=3)

    def test_timeout_phases_are_reported_differently(self):
        channel = studio_control.ControlChannel(poll_wait=0.1, command_ttl=30, result_ttl=5)
        httpd, origin, thread = start_server(channel)
        stop = threading.Event()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                ready = write_session_files(tmp, origin, channel.token)
                # 没有页面取走：超时应说“已取消”。
                stderr = io.StringIO()
                with contextlib.redirect_stderr(stderr):
                    code = studio_cli.main(
                        ["ctl", "--session", str(ready), "state", "--timeout", "0.4"]
                    )
                self.assertEqual(code, 3)
                message = stderr.getvalue()
                self.assertIn("没有取走命令，已取消", message)
                self.assertIn("id=", message)
                self.assertEqual(channel.health()["queue"], 0)

                # 页面取走后长时间执行：超时不能说“已取消”，且执行记录要保留。
                def page():
                    with request(origin, "/api/control/next", channel.token, client=BROWSER_A, timeout=5) as response:
                        command = json.loads(response.read())
                    self.assertIsInstance(command["id"], str)
                    stop.wait(5)

                worker = threading.Thread(target=page, daemon=True)
                worker.start()
                stderr = io.StringIO()
                with contextlib.redirect_stderr(stderr):
                    code = studio_cli.main(
                        ["ctl", "--session", str(ready), "state", "--timeout", "0.4"]
                    )
                self.assertEqual(code, 3)
                message = stderr.getvalue()
                self.assertIn("已开始执行，结果不确定", message)
                self.assertIn("state", message)
                self.assertEqual(channel.health()["delivered"], 1)
                stop.set()
                worker.join(timeout=3)
        finally:
            stop.set()
            httpd.shutdown()
            httpd.server_close()
            thread.join(timeout=3)

    def test_tour_args_file_through_real_cli(self):
        channel = studio_control.ControlChannel(poll_wait=0.3, command_ttl=15, result_ttl=10)
        httpd, origin, thread = start_server(channel)
        seen = {}

        def page():
            with request(origin, "/api/control/next", channel.token, client=BROWSER_A, timeout=10) as response:
                command = json.loads(response.read())
            seen["action"] = command["action"]
            seen["bytes"] = len(json.dumps(command["args"]))
            fetch_json(
                origin,
                "/api/control/result",
                channel.token,
                method="POST",
                client=BROWSER_A,
                body={"id": command["id"], "ok": True, "result": {"ok": True, "keyframes": 1}},
            )

        worker = threading.Thread(target=page, daemon=True)
        worker.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                ready = write_session_files(tmp, origin, channel.token)
                tour_file = Path(tmp) / "tour.json"
                tour_file.write_text(
                    json.dumps({"tour": {"keyframes": [{"eye": [0, 0, 0], "padding": "x" * (3 * 1024 * 1024)}]}})
                )
                stdout = io.StringIO()
                with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(io.StringIO()):
                    code = studio_cli.main(
                        [
                            "ctl",
                            "--session",
                            str(ready),
                            "tour-set",
                            "--args-file",
                            str(tour_file),
                            "--timeout",
                            "10",
                        ]
                    )
                self.assertEqual(code, 0)
                self.assertEqual(json.loads(stdout.getvalue().strip()), {"ok": True, "keyframes": 1})
                self.assertEqual(seen["action"], "tour-set")
                self.assertGreater(seen["bytes"], 3 * 1024 * 1024)
        finally:
            httpd.shutdown()
            httpd.server_close()
            thread.join(timeout=3)
            worker.join(timeout=3)

    def test_config_only_inspect_and_label_count(self):
        import struct

        from viewer.studio import serve

        with tempfile.TemporaryDirectory() as tmp:
            ply = Path(tmp) / "cloud.ply"
            ply.write_bytes(serve.ply_header(4) + struct.pack("<fffBBBB", 0, 0, 0, 1, 2, 3, 1) * 4)
            config = Path(tmp) / "legacy.json"
            config.write_text(
                json.dumps(
                    {
                        "title": "config only",
                        "methods": [{"id": "tiny", "title": "tiny", "ply": str(ply)}],
                    }
                )
            )
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(io.StringIO()):
                code = studio_cli.main(["inspect", "--config", str(config), "--json", "--default", "tiny"])
            self.assertEqual(code, 0)
            catalog = json.loads(stdout.getvalue())
            self.assertEqual(catalog["title"], "config only")
            self.assertEqual(catalog["default"], "tiny")
            self.assertEqual(len(catalog["methods"]), 1)

            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                code = studio_cli.main(["inspect", str(ply), "--label", "a", "--label", "b"])
            self.assertEqual(code, 1)
            self.assertIn("数量需要与输入数量一致", stderr.getvalue())

            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                code = studio_cli.main(["inspect"])
            self.assertEqual(code, 1)
            self.assertIn("--config", stderr.getvalue())

    def test_watch_handles_page_refresh_and_truncation(self):
        channel = studio_control.ControlChannel(poll_wait=0.3, command_ttl=5, result_ttl=5)
        httpd, origin, thread = start_server(channel)
        stop = threading.Event()
        page_state = {"id": "page-A", "refreshed": False}

        def page():
            while not stop.is_set():
                try:
                    with request(origin, "/api/control/next", channel.token, client=BROWSER_A, timeout=3) as response:
                        if response.status != 200:
                            continue
                        command = json.loads(response.read())
                except (urllib.error.HTTPError, OSError, ValueError):
                    continue
                if command["action"] != "events":
                    continue
                since = command["args"]["since"]
                truncated = False
                if page_state["id"] == "page-A" and since >= 2 and not page_state["refreshed"]:
                    page_state["refreshed"] = True
                    page_state["id"] = "page-B"
                    result = {"pageId": "page-B", "events": [], "since": 0, "truncated": True}
                elif page_state["id"] == "page-A":
                    result = {
                        "pageId": "page-A",
                        "events": [{"seq": 1, "action": "layout"}, {"seq": 2, "action": "select"}],
                        "since": 2,
                        "truncated": truncated,
                    }
                else:
                    result = {
                        "pageId": "page-B",
                        "events": [{"seq": 1, "action": "camera"}] if since == 0 else [],
                        "since": 1 if since == 0 else 1,
                        "truncated": truncated,
                    }
                try:
                    fetch_json(
                        origin,
                        "/api/control/result",
                        channel.token,
                        method="POST",
                        client=BROWSER_A,
                        body={"id": command["id"], "ok": True, "result": result},
                    )
                except (urllib.error.HTTPError, OSError):
                    continue

        worker = threading.Thread(target=page, daemon=True)
        worker.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                ready = write_session_files(tmp, origin, channel.token)
                stdout = io.StringIO()
                stderr = io.StringIO()
                with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                    code = studio_cli.main(
                        ["watch", "--session", str(ready), "--count", "3", "--timeout", "8", "--interval", "0.01"]
                    )
                self.assertEqual(code, 0)
                actions = [json.loads(line)["action"] for line in stdout.getvalue().splitlines() if line.strip()]
                self.assertEqual(actions, ["layout", "select", "camera"])
                self.assertIn("页面已刷新", stderr.getvalue())
                self.assertIn("truncated", stderr.getvalue())
        finally:
            stop.set()
            httpd.shutdown()
            httpd.server_close()
            thread.join(timeout=3)
            worker.join(timeout=3)

    def test_snapshot_cli_writes_png_and_state(self):
        png = b"\x89PNG\r\n\x1a\n" + b"cli-png"
        data_url = "data:image/png;base64," + __import__("base64").b64encode(png).decode("ascii")
        channel = studio_control.ControlChannel(poll_wait=0.3, command_ttl=3, result_ttl=5)
        httpd, origin, thread = start_server(channel)

        def page():
            with request(origin, "/api/control/next", channel.token, client=BROWSER_A, timeout=5) as response:
                command = json.loads(response.read())
            fetch_json(
                origin,
                "/api/control/result",
                channel.token,
                method="POST",
                client=BROWSER_A,
                body={
                    "id": command["id"],
                    "ok": True,
                    "result": {"png": data_url, "state": {"visible": True, "page": "doc-uuid"}},
                },
            )

        worker = threading.Thread(target=page, daemon=True)
        worker.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                ready = write_session_files(tmp, origin, channel.token)
                out = Path(tmp) / "shot.png"
                with contextlib.redirect_stdout(io.StringIO()) as stdout:
                    code = studio_cli.main(
                        ["snapshot", "--session", str(ready), "--out", str(out), "--timeout", "5"]
                    )
                self.assertEqual(code, 0)
                self.assertEqual(out.read_bytes(), png)
                sidecar = json.loads((Path(tmp) / "shot.png.json").read_text())
                self.assertEqual(sidecar["state"], {"visible": True, "page": "doc-uuid"})
                printed = json.loads(stdout.getvalue().strip())
                self.assertEqual(printed["bytes"], len(png))
        finally:
            httpd.shutdown()
            httpd.server_close()
            thread.join(timeout=3)
            worker.join(timeout=3)

    def test_open_rejects_bad_arguments_before_server(self):
        code = studio_cli.main(["open", "missing.ply", "--preview-points", "0"])
        self.assertEqual(code, 1)

    def test_ctl_requires_snapshot_out(self):
        with tempfile.TemporaryDirectory() as tmp:
            channel = studio_control.ControlChannel()
            httpd, origin, thread = start_server(channel)
            try:
                ready = write_session_files(tmp, origin, channel.token)
                err = io.StringIO()
                with contextlib.redirect_stderr(err):
                    code = studio_cli.main(["ctl", "--session", str(ready), "snapshot"])
                self.assertEqual(code, 1)
                self.assertIn("--out", err.getvalue())
            finally:
                httpd.shutdown()
                httpd.server_close()
                thread.join(timeout=3)


class RealServerIntegrationTests(unittest.TestCase):
    """用真实 studio_server 验证包装层、catalog 键和 / 页面路径，而不是只测假 handler。"""

    def test_real_catalog_and_control(self):
        import argparse
        import struct

        from viewer.studio import serve, studio_server

        with tempfile.TemporaryDirectory() as tmp:
            ply = Path(tmp) / "cloud.ply"
            ply.write_bytes(serve.ply_header(4) + struct.pack("<fffBBBB", 0, 0, 0, 1, 2, 3, 1) * 4)
            catalog, resources = studio_server.build_catalog(
                [str(ply)], labels=["tiny"], preview_points=10, cache_mib=0
            )
            self.assertLessEqual({"title", "default", "cache_mib", "methods", "assets"}, set(catalog))
            self.assertEqual(len(catalog["methods"]), 1)
            self.assertIn("preview", catalog["methods"][0])
            self.assertIn("full", catalog["methods"][0])

            channel = studio_control.ControlChannel(meta={"pid": 1, "layout": "single"})
            handler = studio_control.make_control_handler(
                studio_server.make_studio_handler(catalog, resources), channel
            )
            httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler)
            httpd.daemon_threads = True
            thread = threading.Thread(target=httpd.serve_forever, daemon=True)
            thread.start()
            origin = f"http://127.0.0.1:{httpd.server_port}"
            try:
                with request(origin, "/", channel.token) as response:
                    self.assertEqual(response.status, 200)
                    self.assertIn(b"<", response.read())
                with request(origin, "/api/catalog", channel.token) as response:
                    self.assertEqual(len(json.loads(response.read())["methods"]), 1)
                client = studio_control.ControlClient(origin, channel.token)
                ident = client.command("layout", {"layout": "compare"})
                command = fetch_json(origin, "/api/control/next", channel.token, client=BROWSER_A)
                self.assertEqual(command["id"], ident)
                fetch_json(
                    origin,
                    "/api/control/result",
                    channel.token,
                    method="POST",
                    client=BROWSER_A,
                    body={"id": ident, "ok": True, "result": {"ok": True}},
                )
                self.assertEqual(client.await_result(ident, 2.0)["result"], {"ok": True})

                inspected = io.StringIO()
                args = argparse.Namespace(
                    inputs=[str(ply)], config=None, label=["tiny"], preview_points=10,
                    cache_mib=0, up_axis=None, default=None, json=True,
                )
                with contextlib.redirect_stdout(inspected):
                    self.assertEqual(studio_cli.inspect_viewer(args), 0)
                self.assertEqual(len(json.loads(inspected.getvalue())["methods"]), 1)
            finally:
                httpd.shutdown()
                httpd.server_close()
                thread.join(timeout=3)


class EntryPointTests(unittest.TestCase):
    def test_module_help(self):
        import subprocess

        result = subprocess.run(
            [sys.executable, "-m", "viewer", "--help"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("ctl", result.stdout)
        self.assertIn("inspect", result.stdout)

    def test_direct_script_help(self):
        import subprocess

        script = ROOT / "viewer" / "studio" / "studio_cli.py"
        result = subprocess.run(
            [sys.executable, str(script), "--help"], cwd=ROOT, capture_output=True, text=True, timeout=30
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_entry_needs_only_the_viewer_folder(self):
        """公开仓库没有 tools/：只有 viewer/ 里的 Python 文件时，入口也能列出全部子命令。"""
        import shutil
        import subprocess

        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "viewer" / "studio"
            target.mkdir(parents=True)
            shutil.copy(ROOT / "viewer" / "__main__.py", target.parent / "__main__.py")
            for source in (ROOT / "viewer" / "studio").glob("*.py"):
                shutil.copy(source, target / source.name)
            env = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
            env["PYTHONDONTWRITEBYTECODE"] = "1"
            result = subprocess.run(
                [sys.executable, "-m", "viewer", "--help"], cwd=tmp, env=env, capture_output=True, text=True, timeout=30
            )
        self.assertEqual(result.returncode, 0, result.stderr)
        for command in ("open", "inspect", "ctl", "snapshot", "watch"):
            self.assertIn(command, result.stdout)


if __name__ == "__main__":
    unittest.main()
