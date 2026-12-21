#!/usr/bin/env python3
"""可见查看会话的控制通道：token、同源校验、动作白名单、有界队列和长轮询回执。

浏览器页面通过 `location.hash` 取得 token，然后：

    GET  /api/control/next?token=...     长轮询取一条命令（204 表示暂无命令）
    POST /api/control/result?token=...   回执 {id, ok, result} 或 {id, ok:false, error}

命令行工具通过同一通道的本地端点登记命令并等待回执：

    POST /api/control/command?token=...  登记 {action, args}，返回 {id}
    POST /api/control/await?token=...    等待 {id, timeout} 的结果
    POST /api/control/cancel?token=...    取消尚未取走的命令
    GET  /api/control/health?token=...   查看当前活动页面与队列状态

安全边界：仅监听 127.0.0.1；所有控制端点要求随机 token；Host 必须是回环地址，
出现 Origin / Sec-Fetch-Site 时必须是同源；动作只允许白名单；请求体、命令队列、
命令存活时间和结果体积都有上限。本模块只依赖 Python 标准库。
"""

from __future__ import annotations

import hmac
import json
import os
import tempfile
import re
import secrets
import sys
import threading
import time
from collections import OrderedDict
from pathlib import Path
from urllib.parse import parse_qs, quote, urlsplit, urlunsplit

# 允许的动作。新增动作必须同时在前端实现，否则命令会因无人回执而过期。
ACTIONS = frozenset({
    "state", "layout", "select", "sync", "gesture", "camera", "filters", "display",
    "events", "tour-generate", "tour-set", "tour-get", "tour-play", "tour-pause",
    "tour-seek", "snapshot",
})

MAX_ARGS_BYTES = 256 * 1024              # 普通动作参数
MAX_TOUR_BYTES = 8 * 1024 * 1024         # 真实采集路径（上千帧）导入/导出
MAX_RESULT_BYTES = 2 * 1024 * 1024       # 普通动作回执
MAX_TOUR_RESULT_BYTES = 8 * 1024 * 1024  # tour-get 的路径文档
MAX_SNAPSHOT_BYTES = 32 * 1024 * 1024    # snapshot 的 PNG base64
MAX_COMMAND_BODY = MAX_TOUR_BYTES + 1024 * 1024
MAX_RESULT_BODY = 36 * 1024 * 1024       # result 请求体（含 JSON 包装）
MAX_ERROR_CHARS = 4096
MAX_QUEUE = 8                            # 最多积压的命令数
CLIENT_RE = re.compile(r"[A-Za-z0-9_-]{8,64}")
SESSION_VERSION = 1
MAX_AWAIT_SECONDS = 300.0  # 单标签慢加载上限 180 s，留出余量


class ControlError(Exception):
    """带 HTTP 状态码的控制通道错误。消息会原样返回给调用者，不放内部细节。"""

    def __init__(self, message, *, status=400, detail=None):
        super().__init__(message)
        self.status = status
        self.detail = detail or {}


class AwaitTimeout(Exception):
    """等待回执超时。phase 区分页面是否已经取走命令。"""

    def __init__(self, ident, phase):
        super().__init__(f"等待命令 {ident} 的回执超时")
        self.ident = ident
        self.phase = phase  # queued: 未取走；executing: 已开始执行；unknown: 已过期


def args_limit(action, default=MAX_ARGS_BYTES):
    """tour 路径文档可以很大；其他动作保持小参数。"""
    return MAX_TOUR_BYTES if action.startswith("tour-") else default


def validate_args(action, args, default_limit=MAX_ARGS_BYTES):
    """校验动作参数。字段与 web/studio.mjs 的实际处理保持一致。"""
    if action not in ACTIONS:
        raise ControlError(f"不支持的动作：{action}。可用动作：{', '.join(sorted(ACTIONS))}")
    if not isinstance(args, dict):
        raise ControlError("args 必须是 JSON 对象")
    try:
        payload = json.dumps(args, ensure_ascii=False, allow_nan=False).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ControlError(f"args 必须是可序列化的 JSON 对象：{exc}") from None
    limit = args_limit(action, default_limit)
    if len(payload) > limit:
        shown = f"{limit / (1024 * 1024):g} MiB" if limit >= 1024 * 1024 else f"{limit // 1024} KiB"
        raise ControlError(f"args 超过 {shown} 上限")
    if action == "layout":
        value = args.get("layout", args.get("mode"))
        if value not in ("single", "compare"):
            raise ControlError("layout 需要 single 或 compare")
        args["layout"] = value
        args.pop("mode", None)
    elif action == "sync":
        keys = [key for key in ("camera", "filters") if key in args]
        if not keys:
            raise ControlError("sync 需要 camera 和/或 filters 布尔值")
        for key in keys:
            if not isinstance(args[key], bool):
                raise ControlError(f"sync 的 {key} 需要布尔值")
    elif action == "select":
        side, asset, representation = args.get("side"), args.get("asset"), args.get("representation")
        if side is not None and side not in ("left", "right"):
            raise ControlError("select 的 side 只能是 left 或 right")
        if asset is not None and not (isinstance(asset, str) and 0 < len(asset) <= 128):
            raise ControlError("select 的 asset 需要非空字符串 id")
        if representation is not None and representation not in ("points", "gaussian", "plane", "mesh"):
            raise ControlError("select 的 representation 只能是 points、gaussian、plane 或 mesh")
    elif action == "events":
        since = args.get("since", 0)
        if not isinstance(since, int) or isinstance(since, bool) or since < 0:
            raise ControlError("events 的 since 需要非负整数；缺省为 0")
        args["since"] = since
    elif action == "snapshot":
        # 截图是当前实际画面；宽高由设备像素比决定，不接受外部指定。
        if any(key in args for key in ("width", "height")):
            raise ControlError("snapshot 按当前实际画面截图，不支持 width/height")
    return args


def validate_token(token):
    if not isinstance(token, str) or not 16 <= len(token) <= 256:
        raise ControlError("会话 token 缺失或长度不合法", status=403)
    return token


def loopback_origin(url):
    """把 http://127.0.0.1:<port> / localhost:<port> 归一化为 origin，拒绝其他地址。"""
    try:
        parts = urlsplit(url)
        host = (parts.hostname or "").lower()
        port = parts.port
    except ValueError:
        raise ControlError("会话地址不合法") from None
    if parts.scheme != "http" or host not in ("127.0.0.1", "localhost") or not port or not 1 <= port <= 65535:
        raise ControlError("会话地址必须指向本机回环地址的 HTTP 服务")
    if parts.username or parts.password or parts.path not in ("", "/") or parts.query or parts.fragment:
        raise ControlError("会话地址只能是服务根地址")
    return f"http://{host}:{port}"


def url_origin(url):
    """从完整页面 URL 提取本机 origin；页面 URL 可以带 query 和 fragment。"""
    parts = urlsplit(url)
    return loopback_origin(urlunsplit((parts.scheme, parts.netloc, "", "", "")))


def write_json_atomic(path, document, *, mode=0o600):
    """原子写 JSON；会话文件含 token，默认仅本人可读。"""
    path = Path(path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(document, ensure_ascii=False, indent=2) + "\n"
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            temporary.chmod(mode)
            stream.write(payload)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return path


def load_session(path):
    """读取 ready 文件或会话文件。ready 文件里的 `session` 可以是路径或内联对象。"""
    path = Path(path).expanduser()
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise ControlError(f"会话文件不存在：{path}") from None
    except (OSError, ValueError) as exc:
        raise ControlError(f"会话文件无法读取：{exc}") from None
    if not isinstance(document, dict):
        raise ControlError("会话文件内容不是 JSON 对象")
    if "session" in document:
        reference = document["session"]
        if isinstance(reference, dict):
            session = reference
        elif isinstance(reference, str):
            target = Path(reference)
            if not target.is_absolute():
                target = path.parent / target
            try:
                session = json.loads(target.read_text(encoding="utf-8"))
            except FileNotFoundError:
                raise ControlError(f"控制会话已结束（找不到 {target.name}）") from None
            except (OSError, ValueError) as exc:
                raise ControlError(f"控制会话文件无法读取：{exc}") from None
        else:
            raise ControlError("ready 文件里的 session 字段格式不正确")
    else:
        session = document
    if not isinstance(session, dict):
        raise ControlError("会话内容不是 JSON 对象")
    url, token = session.get("url"), session.get("token")
    if not isinstance(url, str):
        raise ControlError("会话缺少 url")
    validate_token(token)
    origin = url_origin(url)
    session = dict(session)
    session["origin"] = origin
    session["_path"] = str(path)
    return session


def session_document(url, token, *, pid, layout, title="", extra=None):
    document = {
        "version": SESSION_VERSION,
        "tool": "drone3d-studio",
        "url": url,
        "origin": url_origin(url),
        "token": validate_token(token),
        "pid": int(pid),
        "layout": layout,
        "title": str(title),
        "started": time.time(),
    }
    if extra:
        document.update(extra)
    return document


class _Command:
    __slots__ = ("id", "action", "args", "created", "deadline", "client")

    def __init__(self, ident, action, args, created, deadline):
        self.id = ident
        self.action = action
        self.args = args
        self.created = created
        self.deadline = deadline
        self.client = None


class ControlChannel:
    """线程安全的有界命令队列。所有时间判断使用同一 clock，便于测试。"""

    def __init__(self, *, token=None, poll_wait=15.0, command_ttl=30.0, result_ttl=120.0,
                 execution_ttl=300.0, max_queue=MAX_QUEUE, owner_idle=5.0, max_args=MAX_ARGS_BYTES,
                 max_result=MAX_RESULT_BYTES, max_tour_result=MAX_TOUR_RESULT_BYTES,
                 max_snapshot=MAX_SNAPSHOT_BYTES,
                 meta=None, clock=time.monotonic):
        self.token = validate_token(token or secrets.token_urlsafe(32))
        self.poll_wait = float(poll_wait)
        self.command_ttl = float(command_ttl)
        self.result_ttl = float(result_ttl)
        self.execution_ttl = float(execution_ttl)
        self.max_queue = int(max_queue)
        self.owner_idle = float(owner_idle)
        self.max_args = int(max_args)
        self.max_result = int(max_result)
        self.max_tour_result = int(max_tour_result)
        self.max_snapshot = int(max_snapshot)
        self.meta = dict(meta or {})
        self.clock = clock
        self._condition = threading.Condition()
        self._queued = OrderedDict()
        self._delivered = OrderedDict()
        self._results = OrderedDict()
        self._owner = None
        self._owner_seen = 0.0
        self._active_polls = 0

    # ---- 内部工具 ----
    def _prune_locked(self, now):
        for ident, command in list(self._queued.items()):
            if command.deadline <= now:
                del self._queued[ident]
        for ident, record in list(self._delivered.items()):
            if record["deadline"] <= now:
                del self._delivered[ident]
        for ident, record in list(self._results.items()):
            if record["deadline"] <= now:
                del self._results[ident]

    def _claim_locked(self, client_id, now):
        if self._owner is None or self._owner == client_id:
            self._owner = client_id
            self._owner_seen = now
            return
        # 单活动页面：另一个 document 只有在原页面没有挂起轮询且已安静一小段时间后，
        # 或原页面主动 release 之后，才能接管。正常刷新由页面在 pagehide 时 release，
        # 因此不会等满这个窗口。
        if self._active_polls == 0 and not self._delivered and now - self._owner_seen >= self.owner_idle:
            self._owner = client_id
            self._owner_seen = now
            self._condition.notify_all()
            return
        if self._delivered:
            raise ControlError(
                "另一个页面正在执行动作，结果还没有回执；在它完成或 5 分钟执行记录过期前不能接管。",
                status=409,
            )
        raise ControlError(
            "已有另一个页面在控制这个会话。请回到那个页面；"
            "如果它已经关闭，请稍后重试，或重启查看器。",
            status=409,
        )

    def release(self, client_id):
        """页面离开/刷新时主动让出 owner；新 document 可以立即接管。"""
        with self._condition:
            released = self._owner == client_id
            if released:
                self._owner = None
                self._owner_seen = 0.0
            self._condition.notify_all()
            return released

    # ---- 命令行侧 ----
    def enqueue(self, action, args):
        validate_args(action, args, default_limit=self.max_args)
        now = self.clock()
        ident = secrets.token_hex(8)
        with self._condition:
            self._prune_locked(now)
            if len(self._queued) >= self.max_queue:
                raise ControlError(f"命令队列已满（{self.max_queue} 条待取），请等待浏览器处理", status=429)
            self._queued[ident] = _Command(ident, action, args, now, now + self.command_ttl)
            self._condition.notify_all()
        return ident

    def await_result(self, ident, timeout):
        deadline = self.clock() + max(0.0, float(timeout))
        with self._condition:
            while True:
                now = self.clock()
                self._prune_locked(now)
                if ident in self._results:
                    record = self._results.pop(ident)
                    self._condition.notify_all()
                    return record["value"]
                if ident not in self._delivered and ident not in self._queued:
                    raise ControlError("命令已过期、被取消或从未登记", status=410)
                if now >= deadline:
                    if ident in self._queued:
                        phase = "queued"
                    elif ident in self._delivered:
                        phase = "executing"
                    else:
                        phase = "unknown"
                    raise AwaitTimeout(ident, phase)
                self._condition.wait(min(0.15, max(0.005, deadline - now)))

    def command_phase(self, ident):
        with self._condition:
            self._prune_locked(self.clock())
            if ident in self._results:
                return "result"
            if ident in self._delivered:
                return "executing"
            if ident in self._queued:
                return "queued"
            return "unknown"

    def cancel(self, ident):
        with self._condition:
            self._prune_locked(self.clock())
            removed = self._queued.pop(ident, None) is not None
            if not removed and ident in self._delivered:
                # 已取走的命令无法撤回；清掉占位，允许页面恢复到可接管状态。
                del self._delivered[ident]
                removed = True
            self._results.pop(ident, None)
            self._condition.notify_all()
            return removed

    def health(self):
        with self._condition:
            now = self.clock()
            self._prune_locked(now)
            return {
                "ok": True,
                "pid": self.meta.get("pid"),
                "layout": self.meta.get("layout"),
                "queue": len(self._queued),
                "delivered": len(self._delivered),
                "results": len(self._results),
                "owner_active": self._active_polls > 0,
                "owner_seen_s": round(now - self._owner_seen, 1) if self._owner else None,
                "clients": 1 if self._owner else 0,
            }

    # ---- 浏览器侧 ----
    def next_command(self, client_id, wait=None):
        wait = self.poll_wait if wait is None else float(wait)
        now = self.clock()
        with self._condition:
            self._prune_locked(now)
            self._claim_locked(client_id, now)
            if self._active_polls:
                raise ControlError("这个页面已经有一个挂起的轮询", status=409)
            self._active_polls += 1
            deadline = now + max(0.0, wait)
            try:
                while True:
                    now = self.clock()
                    self._prune_locked(now)
                    if self._owner != client_id:
                        return None  # 已被 release 或接管，旧轮询安静退出
                    if self._queued:
                        ident, command = next(iter(self._queued.items()))
                        del self._queued[ident]
                        command.client = client_id
                        self._delivered[ident] = {
                            "action": command.action,
                            "client": client_id,
                            "deadline": now + self.execution_ttl,
                        }
                        self._owner_seen = now
                        self._condition.notify_all()
                        return {"id": ident, "action": command.action, "args": command.args}
                    if now >= deadline:
                        return None
                    self._condition.wait(min(0.25, max(0.005, deadline - now)))
            finally:
                self._active_polls -= 1
                if self._owner == client_id:
                    self._owner_seen = self.clock()
                self._condition.notify_all()

    def post_result(self, client_id, ident, ok, result=None, error=None):
        if not isinstance(ok, bool):
            raise ControlError("ok 必须是布尔值")
        now = self.clock()
        with self._condition:
            self._prune_locked(now)
            self._claim_locked(client_id, now)
            if ident in self._results:
                return  # 重复回执视为成功，不覆盖已有结果
            record = self._delivered.get(ident)
            if record is None:
                raise ControlError("命令未知或已经过期", status=404)
            if record["client"] != client_id:
                raise ControlError("回执来自取走命令的页面之外，已拒绝", status=409)
            if ok:
                if not isinstance(result, dict):
                    raise ControlError("result 必须是 JSON 对象")
                try:
                    payload = json.dumps(result, ensure_ascii=False, allow_nan=False)
                except (TypeError, ValueError) as exc:
                    raise ControlError(f"result 不是合法 JSON：{exc}") from None
                if record["action"] == "snapshot":
                    limit = self.max_snapshot
                elif record["action"] == "tour-get":
                    limit = self.max_tour_result
                else:
                    limit = self.max_result
                if len(payload.encode("utf-8")) > limit:
                    raise ControlError(f"result 超过 {limit // (1024 * 1024)} MiB 上限，已拒绝", status=413)
                value = {"ok": True, "result": result}
            else:
                message = error if isinstance(error, str) and error.strip() else "页面返回失败，未给出原因"
                if len(message) > MAX_ERROR_CHARS:
                    raise ControlError("error 文本过长")
                value = {"ok": False, "error": message}
            self._results[ident] = {"value": value, "deadline": now + self.result_ttl}
            del self._delivered[ident]
            self._owner_seen = now
            self._condition.notify_all()


def _json_bytes(document):
    return json.dumps(document, ensure_ascii=False, allow_nan=False).encode("utf-8")


def make_control_handler(base_handler, channel):
    """在 studio_server 的 handler 外包装 /api/control/*；其余路由原样交给它。"""
    if not isinstance(channel, ControlChannel):
        raise TypeError("channel 必须是 ControlChannel")

    class ControlHandler(base_handler):
        timeout = 30  # 读写请求的 socket 超时；长轮询在条件变量里等待，不占 socket 读

        def log_message(self, *_args):
            pass

        def do_GET(self):
            if self._dispatch_control("GET"):
                return
            super().do_GET()

        def do_HEAD(self):
            if self._dispatch_control("HEAD"):
                return
            super().do_HEAD()

        def do_POST(self):
            if self._dispatch_control("POST"):
                return
            method = getattr(super(), "do_POST", None)
            if method is None:
                self._send_json(405, {"error": "该服务没有 POST 接口"})
            else:
                method()

        # ---- 响应 ----
        def _send_json(self, status, document):
            data = _json_bytes(document) if status != 204 else b""
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.end_headers()
            if data and self.command != "HEAD":
                self.wfile.write(data)

        # ---- 校验 ----
        def _authorize(self):
            port = self.server.server_address[1]
            allowed_hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
            if self.headers.get("Host", "") not in allowed_hosts:
                raise ControlError("Host 不是本机回环地址", status=403)
            query = parse_qs(urlsplit(self.path).query, keep_blank_values=True)
            token = (query.get("token") or [""])[0]
            if not hmac.compare_digest(token, channel.token):
                raise ControlError("token 不正确", status=403)
            origin = self.headers.get("Origin")
            if origin is not None and origin not in {f"http://{host}" for host in allowed_hosts}:
                raise ControlError("请求来源不是本服务", status=403)
            site = self.headers.get("Sec-Fetch-Site")
            if site is not None and site not in ("same-origin", "none"):
                raise ControlError("只接受同源页面的控制请求", status=403)

        def _client_id(self):
            value = self.headers.get("X-Viewer-Client", "")
            if not CLIENT_RE.fullmatch(value):
                raise ControlError("缺少或非法的 X-Viewer-Client", status=400)
            return value

        def _read_body(self, limit):
            if not self.headers.get("Content-Type", "").lower().startswith("application/json"):
                raise ControlError("需要 Content-Type: application/json")
            raw_length = self.headers.get("Content-Length")
            if raw_length is None:
                raise ControlError("需要 Content-Length", status=411)
            try:
                length = int(raw_length)
            except ValueError:
                raise ControlError("Content-Length 不合法") from None
            if length < 0 or length > limit:
                raise ControlError(f"请求体超过 {limit // 1024} KiB 上限", status=413)
            data = self.rfile.read(length)
            if len(data) != length:
                raise ControlError("请求体不完整")
            try:
                document = json.loads(data)
            except ValueError:
                raise ControlError("请求体不是合法 JSON") from None
            if not isinstance(document, dict):
                raise ControlError("请求体必须是 JSON 对象")
            return document

        def _read_optional_body(self, limit):
            raw_length = self.headers.get("Content-Length")
            if raw_length is None or raw_length == "0":
                return {}
            return self._read_body(limit)

        # ---- 路由 ----
        def _dispatch_control(self, method):
            route = urlsplit(self.path).path
            if not route.startswith("/api/control"):
                return False
            try:
                self._authorize()
                self._route(method, route)
            except ControlError as exc:
                self._send_json(exc.status, {"error": str(exc)})
            except (BrokenPipeError, ConnectionResetError):
                self.close_connection = True
            except Exception as exc:  # 不把堆栈发给调用者
                print(f"控制通道内部错误：{type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
                try:
                    self._send_json(500, {"error": "控制通道内部错误"})
                except OSError:
                    pass
            return True

        def _require_method(self, method, allowed):
            if method not in allowed:
                raise ControlError("请求方法不允许", status=405)

        def _route(self, method, route):
            if route == "/api/control/next":
                self._require_method(method, ("GET",))
                client = self._client_id()
                query = parse_qs(urlsplit(self.path).query, keep_blank_values=True)
                wait = channel.poll_wait
                if "wait" in query:
                    try:
                        wait = float(query["wait"][0])
                    except ValueError:
                        raise ControlError("wait 需要非负数字") from None
                    if not 0.0 <= wait <= 60.0:
                        raise ControlError("wait 需要在 0 到 60 秒之间")
                command = channel.next_command(client, wait)
                if command is None:
                    self._send_json(204, {})
                else:
                    self._send_json(200, command)
                return
            if route == "/api/control/result":
                self._require_method(method, ("POST",))
                client = self._client_id()
                body = self._read_body(MAX_RESULT_BODY)
                ident = body.get("id")
                if not isinstance(ident, str) or not ident:
                    raise ControlError("缺少命令 id")
                channel.post_result(client, ident, body.get("ok"), body.get("result"), body.get("error"))
                self._send_json(200, {"ok": True})
                return
            if route == "/api/control/release":
                self._require_method(method, ("POST",))
                client = self._client_id()
                self._read_optional_body(MAX_COMMAND_BODY)
                self._send_json(200, {"ok": True, "released": channel.release(client)})
                return
            if route == "/api/control/command":
                self._require_method(method, ("POST",))
                body = self._read_body(MAX_COMMAND_BODY)
                ident = channel.enqueue(body.get("action"), body.get("args", {}))
                self._send_json(200, {"id": ident, "expires_in": channel.command_ttl})
                return
            if route == "/api/control/await":
                self._require_method(method, ("POST",))
                body = self._read_body(MAX_COMMAND_BODY)
                ident = body.get("id")
                if not isinstance(ident, str) or not ident:
                    raise ControlError("缺少命令 id")
                try:
                    timeout = float(body.get("timeout", 240.0))
                except (TypeError, ValueError):
                    raise ControlError("timeout 必须是数字") from None
                if not 0.0 <= timeout <= MAX_AWAIT_SECONDS:
                    raise ControlError(f"timeout 需要在 0 到 {MAX_AWAIT_SECONDS:g} 秒之间")
                try:
                    value = channel.await_result(ident, timeout)
                except AwaitTimeout as exc:
                    self._send_json(
                        408,
                        {"error": "等待浏览器回执超时", "id": exc.ident, "phase": exc.phase},
                    )
                    return
                self._send_json(200, value)
                return
            if route == "/api/control/cancel":
                self._require_method(method, ("POST",))
                body = self._read_body(MAX_COMMAND_BODY)
                ident = body.get("id")
                if not isinstance(ident, str) or not ident:
                    raise ControlError("缺少命令 id")
                self._send_json(200, {"ok": True, "cancelled": channel.cancel(ident)})
                return
            if route == "/api/control/health":
                self._require_method(method, ("GET",))
                self._send_json(200, channel.health())
                return
            raise ControlError("未知控制接口", status=404)

    return ControlHandler


class ControlClient:
    """命令行侧客户端。只用回环 HTTP，拒绝重定向和代理。"""

    def __init__(self, origin, token, *, timeout=15.0, max_response=MAX_RESULT_BODY + 1024):
        self.origin = loopback_origin(origin)
        self.token = validate_token(token)
        self.timeout = float(timeout)
        self.max_response = int(max_response)

    def _post(self, path, payload, *, timeout=None):
        import urllib.error
        import urllib.request

        url = f"{self.origin}{path}?token={quote(self.token, safe='')}"
        data = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
        request = urllib.request.Request(
            url, data=data, headers={"Content-Type": "application/json"}, method="POST"
        )
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        try:
            with opener.open(request, timeout=timeout or self.timeout) as response:
                raw = response.read(self.max_response + 1)
        except urllib.error.HTTPError as exc:
            detail = {}
            try:
                parsed = json.loads(exc.read(65536).decode("utf-8", "replace"))
                detail = parsed if isinstance(parsed, dict) else {}
                message = detail.get("error") if isinstance(detail, dict) else None
            except (OSError, ValueError):
                message = None
            raise ControlError(
                message or f"控制请求失败（HTTP {exc.code}）", status=exc.code, detail=detail
            ) from None
        except urllib.error.URLError as exc:
            raise ControlError(f"无法连接查看器（会话可能已结束）：{getattr(exc, 'reason', exc)}") from None
        except OSError as exc:
            raise ControlError(f"无法连接查看器（会话可能已结束）：{exc}") from None
        if len(raw) > self.max_response:
            raise ControlError("控制响应超过上限")
        if not raw:
            return {}
        try:
            document = json.loads(raw)
        except ValueError:
            raise ControlError("控制响应不是合法 JSON") from None
        if not isinstance(document, dict):
            raise ControlError("控制响应不是 JSON 对象")
        return document

    def health(self):
        import urllib.error
        import urllib.request

        url = f"{self.origin}/api/control/health?token={quote(self.token, safe='')}"
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        try:
            with opener.open(url, timeout=self.timeout) as response:
                document = json.loads(response.read(self.max_response))
        except urllib.error.HTTPError as exc:
            raise ControlError(f"查看器健康检查失败（HTTP {exc.code}）", status=exc.code) from None
        except (urllib.error.URLError, OSError) as exc:
            raise ControlError(f"无法连接查看器（会话可能已结束）：{getattr(exc, 'reason', exc)}") from None
        except ValueError:
            raise ControlError("查看器健康检查返回了非 JSON 内容") from None
        return document

    def command(self, action, args):
        document = self._post("/api/control/command", {"action": action, "args": args})
        ident = document.get("id")
        if not isinstance(ident, str) or not ident:
            raise ControlError("查看器没有返回命令 id")
        return ident

    def await_result(self, ident, timeout):
        try:
            document = self._post(
                "/api/control/await",
                {"id": ident, "timeout": timeout},
                timeout=max(1.0, float(timeout) + 10.0),
            )
        except ControlError as exc:
            if exc.status == 408:
                phase = str(exc.detail.get("phase", "unknown"))
                raise AwaitTimeout(ident, phase) from None
            raise
        return document

    def cancel(self, ident):
        try:
            self._post("/api/control/cancel", {"id": ident})
        except ControlError:
            pass

    def run(self, action, args, *, timeout=240.0):
        validate_args(action, args)
        ident = self.command(action, args)
        try:
            return self.await_result(ident, timeout)
        except AwaitTimeout as exc:
            if exc.phase == "queued":
                self.cancel(ident)  # 页面还没取走，撤回是安全的
            raise
