#!/usr/bin/env python3
"""`python3 -m viewer` 的可见会话命令行：打开、检查、控制和观察同一个本机页面。

    python3 -m viewer open INPUT... [选项]      启动服务并默认打开可见浏览器
    python3 -m viewer inspect INPUT... [--json]  只检查输入，不启动服务/浏览器
    python3 -m viewer ctl --session ready.json ACTION [--args ...] [--out FILE]
    python3 -m viewer snapshot --session ready.json --out shot.png
    python3 -m viewer watch --session ready.json [--since N] [--count N]

`open` 在 stdout 首行输出 JSON（含无令牌网址和会话文件位置），随后前台持续服务，直到
Ctrl+C。会话文件按 0600 创建，保存随机令牌和完整网址；ready 与 stdout 不含令牌。浏览器页面
从 `location.hash` 读取后用 `X-Viewer-Client` 参与控制通道。
"""

from __future__ import annotations

import argparse
import base64
import binascii
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import webbrowser
from http.server import ThreadingHTTPServer
from pathlib import Path

try:  # 作为包的一部分导入（python3 -m viewer / viewer.studio...）
    from . import studio_control as control
except ImportError:  # 直接运行本脚本
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import studio_control as control

ROOT = Path(__file__).resolve().parents[2]
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
DEFAULT_POLL_SECONDS = 60.0
GPU_ENV_FALLBACK = {
    "__NV_PRIME_RENDER_OFFLOAD": "1",
    "__GLX_VENDOR_LIBRARY_NAME": "nvidia",
    "__EGL_VENDOR_LIBRARY_FILENAMES": "/usr/share/glvnd/egl_vendor.d/10_nvidia.json",
}


def cache_root():
    base = os.environ.get("XDG_CACHE_HOME") or (Path.home() / ".cache")
    root = Path(base) / "drone3d-studio"
    root.mkdir(parents=True, exist_ok=True)
    return root


def _load_studio_server():
    """延迟导入服务端模块。"""
    module = Path(__file__).with_name("studio_server.py")
    if not module.is_file():
        raise control.ControlError(
            "缺少 studio_server.py，无法启动或检查工作台。"
            "独立点云页可用 "
            "python3 viewer/studio/serve.py"
        )
    try:
        from . import studio_server
        return studio_server
    except ImportError:
        pass
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    try:
        import studio_server  # noqa: PLC0415
    except ImportError as exc:
        raise control.ControlError(f"studio_server.py 无法导入：{exc}") from None
    return studio_server


def _demo_browser():
    """复用 viewer.tools.demo 的浏览器查找与 PRIME/EGL 环境；导入失败时退回本地默认。"""
    try:
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        from viewer.tools import demo
        return demo
    except Exception:
        return None


def _browser_env():
    demo = _demo_browser()
    return dict(getattr(demo, "GPU_ENV", GPU_ENV_FALLBACK))


WINDOWS_BROWSERS = (
    "Microsoft/Edge/Application/msedge.exe",
    "Microsoft/Edge Beta/Application/msedge.exe",
    "Google/Chrome/Application/chrome.exe",
    "Chromium/Application/chrome.exe",
)


def _windows_browser():
    """Windows 上 Edge/Chrome 通常不在 PATH；按常见安装位置兜底。"""
    for variable in ("PROGRAMFILES", "PROGRAMFILES(X86)", "LOCALAPPDATA"):
        root = os.environ.get(variable)
        if not root:
            continue
        for relative in WINDOWS_BROWSERS:
            candidate = Path(root) / relative
            if candidate.is_file():
                return str(candidate)
    return None


def find_browser(explicit=None):
    if explicit:
        candidate = Path(explicit).expanduser()
        if candidate.is_file():
            return str(candidate)
        found = shutil.which(explicit)
        if not found:
            raise control.ControlError(f"找不到可执行的浏览器：{explicit}")
        return found
    demo = _demo_browser()
    if demo is not None:
        try:
            found = demo.find_browser(None)
            if found:
                return found
        except Exception:
            pass
    if os.name == "nt":
        found = _windows_browser()
        if found:
            return found
    for name in ("microsoft-edge", "microsoft-edge-stable", "chromium", "chromium-browser", "google-chrome"):
        found = shutil.which(name)
        if found:
            return found
    return None


def _alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except OSError:  # 别的用户的进程
        return True
    return True


def _browser_alive(profile):
    """还有浏览器在用这份配置吗：Chromium 的占用标记 SingletonLock 指向“主机名-进程号”。"""
    try:
        pid = os.readlink(profile / "SingletonLock").rpartition("-")[2]
    except OSError:
        return False
    return not pid.isdigit() or _alive(int(pid))


def sweep_profiles(profiles):
    """删掉以前没来得及清的浏览器配置和日志：开它的工作台、用它的浏览器都退出了才删。"""
    if os.name == "nt":  # 那里不能这样查进程，只靠正常关闭时清理
        return
    for path in profiles.glob("*-*"):
        stamp = path.name.removesuffix(".log")
        pid = stamp.partition("-")[0]
        if not pid.isdigit() or _alive(int(pid)) or _browser_alive(profiles / stamp):
            continue
        if path.is_dir():
            shutil.rmtree(path, ignore_errors=True)
        else:
            _cleanup([path])


def launch_browser(browser, url):
    """独立配置启动一个可见浏览器，避免转发到用户已开的集显进程。"""
    stamp = f"{os.getpid()}-{time.time_ns()}"
    profiles = cache_root() / "profiles"
    profile = profiles / stamp
    profile.mkdir(parents=True, exist_ok=False)
    sweep_profiles(profiles)
    log_path = profiles / f"{stamp}.log"
    log = log_path.open("ab")
    command = [
        browser,
        f"--user-data-dir={profile}",
        "--no-first-run",
        "--no-default-browser-check",
    ]
    if os.name != "nt":
        command.append("--use-angle=gl-egl")  # Linux 上走 NVIDIA EGL；Windows 用默认 D3D
    command.append(url)
    try:
        process = subprocess.Popen(
            command,
            env={**os.environ, **(_browser_env() if os.name != "nt" else {})},
            stdout=log,
            stderr=log,
            stdin=subprocess.DEVNULL,
            start_new_session=os.name != "nt",
        )
    except OSError:
        shutil.rmtree(profile, ignore_errors=True)
        raise
    finally:
        log.close()
    return process, profile, log_path


def close_browser(process, profile):
    """关掉 launch_browser 开的浏览器，删掉它的配置（一份几十到一百多 MB）；日志留到下次打开时清。"""
    if process.poll() is None:
        try:
            process.terminate()
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)
        except ProcessLookupError:
            pass
    if not _browser_alive(profile):
        shutil.rmtree(profile, ignore_errors=True)


def choose_layout(catalog, inputs, single=False, compare=False):
    if single:
        return "single"
    if compare:
        return "compare"
    methods = catalog.get("methods") if isinstance(catalog, dict) else None
    assets = catalog.get("assets") if isinstance(catalog, dict) else None
    views = max(len(methods or []), len(assets or []))
    return "compare" if views > 1 or len(inputs) > 1 else "single"


def viewer_url(port, layout, token):
    return f"http://127.0.0.1:{port}/?layout={layout}#token={token}"


def _session_paths(ready_file, pid, token):
    if ready_file:
        ready = Path(ready_file).expanduser().resolve()
        return ready, ready.with_suffix(".session" + ready.suffix if ready.suffix else ".session.json")
    session = cache_root() / "sessions" / f"session-{pid}.json"
    return None, session


def _write_ready(ready_path, session_path, session_document, ready_document):
    """ready 文件给自动化读，只含定位信息；token 在单独的会话文件里。"""
    control.write_json_atomic(session_path, session_document, mode=0o600)
    if ready_path is not None:
        control.write_json_atomic(ready_path, ready_document, mode=0o600)


def _cleanup(paths):
    for path in paths:
        if path is None:
            continue
        try:
            Path(path).unlink()
        except OSError:
            pass


def open_viewer(args):
    if args.preview_points < 1:
        raise control.ControlError("--preview-points 需要正整数")
    if args.cache_mib < 0:
        raise control.ControlError("--cache-mib 不能为负数")
    if not 0 <= args.port <= 65535:
        raise control.ControlError("--port 需要在 0 到 65535 之间")
    if args.single and args.compare:
        raise control.ControlError("--single 与 --compare 只能选一个")
    if args.no_browser and args.browser:
        raise control.ControlError("--no-browser 与 --browser 不能同时使用")
    inputs = [str(Path(item).expanduser()) for item in args.inputs]
    if not inputs and not args.config:
        raise control.ControlError("需要至少一个输入，或用 --config 指定旧版方法配置")
    labels = list(args.label or []) or None
    if labels is not None and len(labels) != len(inputs):
        raise control.ControlError("--label 的数量需要与输入数量一致")

    browser = None
    if not args.no_browser:
        browser = find_browser(args.browser)  # 显式给错时在起服务前失败

    server_module = _load_studio_server()
    catalog, resources = server_module.build_catalog(
        inputs,
        config=args.config,
        labels=labels,
        preview_points=args.preview_points,
        cache_mib=args.cache_mib,
        up_axis=args.up_axis,
        default=args.default,
    )
    if not isinstance(catalog, dict):
        raise control.ControlError("build_catalog 没有返回目录对象")
    layout = choose_layout(catalog, inputs, args.single, args.compare)

    channel = control.ControlChannel(meta={"pid": os.getpid(), "layout": layout})
    base_handler = server_module.make_studio_handler(catalog, resources)
    handler = control.make_control_handler(base_handler, channel)

    try:
        httpd = ThreadingHTTPServer(("127.0.0.1", args.port), handler)
    except OSError as exc:
        raise control.ControlError(f"无法监听 127.0.0.1:{args.port}：{exc}") from None
    httpd.daemon_threads = True
    port = httpd.server_port
    url = viewer_url(port, layout, channel.token)

    ready_path, session_path = _session_paths(args.ready_file, os.getpid(), channel.token)
    document = control.session_document(
        url,
        channel.token,
        pid=os.getpid(),
        layout=layout,
        title=str(catalog.get("title", "")),
        extra={
            "methods": len(catalog.get("methods") or []),
            "assets": len(catalog.get("assets") or []),
            "ready_file": str(ready_path) if ready_path else None,
        },
    )
    ready = {
        "url": url.partition("#")[0],  # 不带令牌；完整网址只在会话文件里
        "pid": os.getpid(),
        "layout": layout,
        "session": str(session_path),
        "methods": document["methods"],
        "assets": document["assets"],
        "title": document["title"],
    }
    _write_ready(ready_path, session_path, document, ready)
    print(json.dumps(ready, ensure_ascii=False), flush=True)
    if args.no_browser:
        print(f"手动打开（含控制令牌，请勿分享）：{url}", file=sys.stderr, flush=True)
    print(
        "查看器已启动。控制命令：python3 -m viewer ctl --session "
        f"{ready_path or session_path} <动作>；Ctrl+C 结束。",
        file=sys.stderr,
        flush=True,
    )

    def _terminate(_signum, _frame):
        raise KeyboardInterrupt

    previous_term = None
    try:
        previous_term = signal.signal(signal.SIGTERM, _terminate)
    except (ValueError, OSError):
        previous_term = None

    process = None
    try:
        if browser:
            try:
                process, profile, log_path = launch_browser(browser, url)
                print(f"浏览器 pid={process.pid}，配置 {profile}，日志 {log_path}", file=sys.stderr, flush=True)
            except OSError as exc:
                print(f"浏览器启动失败：{exc}；服务仍在运行，可从会话文件取完整网址手动打开。", file=sys.stderr, flush=True)
        elif not args.no_browser:
            try:
                opened = webbrowser.open(url)
            except Exception:
                opened = False
            if opened:
                print("没有找到 Edge/Chromium，已用系统默认浏览器打开；独显参数未应用。", file=sys.stderr, flush=True)
            else:
                print(
                    "没有找到可用的浏览器。服务仍在运行；用 --browser PATH 指定，或从会话文件取完整网址手动打开。",
                    file=sys.stderr,
                    flush=True,
                )
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        try:
            httpd.shutdown()
        except Exception:
            pass
        httpd.server_close()
        # Only close the dedicated browser created above. A system browser opened by
        # webbrowser.open() can contain unrelated user tabs and is never touched.
        if process is not None:
            close_browser(process, profile)
        _cleanup([session_path, ready_path])
        if previous_term is not None:
            try:
                signal.signal(signal.SIGTERM, previous_term)
            except (ValueError, OSError):
                pass
    return 0


def inspect_viewer(args):
    if args.preview_points < 1 or args.cache_mib < 0:
        raise control.ControlError("预览点数需要正整数，缓存上限不能为负数")
    inputs = [str(Path(item).expanduser()) for item in args.inputs]
    if not inputs and not args.config:
        raise control.ControlError("需要至少一个输入，或用 --config 指定旧版方法配置")
    labels = list(args.label or []) or None
    if labels is not None and len(labels) != len(inputs):
        raise control.ControlError("--label 的数量需要与输入数量一致")
    server_module = _load_studio_server()
    catalog, _resources = server_module.build_catalog(
        inputs,
        config=args.config,
        labels=labels,
        preview_points=args.preview_points,
        cache_mib=args.cache_mib,
        up_axis=args.up_axis,
        default=args.default,
    )
    if args.json:
        print(json.dumps(catalog, ensure_ascii=False, indent=2))
        return 0
    layout = choose_layout(catalog, inputs)
    print(f"标题：{catalog.get('title', '')}")
    print(f"布局：{layout}（{len(catalog.get('methods') or [])} 个点云方法，{len(catalog.get('assets') or [])} 个资产）")
    print(f"默认：{catalog.get('default', '')}")
    for method in catalog.get("methods") or []:
        points = method.get("full_points")
        preview = method.get("preview_points")
        detail = f"完整 {points:,} 点" if isinstance(points, int) else "点数未知"
        if isinstance(preview, int):
            detail += f"，预览 {preview:,} 点"
        print(f"- [{method.get('id')}] {method.get('title', '')}：{detail}")
    for asset in catalog.get("assets") or []:
        kind = "高斯场景" if asset.get("splat") or asset.get("manifest") else "点云"
        surface = asset.get("surface")
        if surface:
            kind = f"三角网格（{surface['vertices']:,} 顶点，{surface['faces']:,} 面）"
            if surface["patches"]:
                kind += (f"，{surface['patchCount']:,} 个有界平面片，{len(surface['queries']):,} 个查询机位"
                         f"（其中路线 {surface['routeCount']:,} 个）")
        print(f"- 资产 [{asset.get('id')}] {asset.get('title', '')}：{kind}")
    return 0


def _read_action_args(args):
    if args.args_file:
        path = Path(args.args_file).expanduser()
        try:
            raw = path.read_bytes()
        except OSError as exc:
            raise control.ControlError(f"读取参数文件失败：{exc}") from None
        if len(raw) > control.MAX_TOUR_BYTES:
            raise control.ControlError("参数文件超过 8 MiB 上限")
        try:
            document = json.loads(raw)
        except ValueError as exc:
            raise control.ControlError(f"参数文件不是合法 JSON：{exc}") from None
    else:
        try:
            document = json.loads(args.args)
        except ValueError as exc:
            raise control.ControlError(f"--args 不是合法 JSON：{exc}") from None
    if not isinstance(document, dict):
        raise control.ControlError("动作参数必须是 JSON 对象")
    return document


def _unwrap(envelope):
    if not isinstance(envelope, dict) or not isinstance(envelope.get("ok"), bool):
        raise control.ControlError("页面回执格式不正确")
    if not envelope["ok"]:
        raise control.ControlError(str(envelope.get("error") or "页面返回失败"))
    result = envelope.get("result")
    if not isinstance(result, dict):
        raise control.ControlError("页面回执缺少 result 对象")
    return result


def _print_health(client):
    try:
        health = client.health()
    except control.ControlError as exc:
        print(f"提示：{exc}", file=sys.stderr)
        return
    if health.get("owner_active"):
        state = "页面正在轮询"
    elif health.get("clients"):
        state = "页面已登记但当前无轮询"
    else:
        state = "还没有页面接管会话"
    print(
        f"当前活动页面：{state}；队列 {health.get('queue', 0)} 条，执行中 {health.get('delivered', 0)} 条。",
        file=sys.stderr,
    )


def write_snapshot(result, out_path, session_path):
    """把回执里的 data URL/纯 base64 解码成 PNG，并另存状态 JSON。"""
    png = result.get("png")
    if not isinstance(png, str) or not png:
        raise control.ControlError("snapshot 回执缺少 png")
    if png.startswith("data:"):
        header, separator, payload = png.partition(",")
        if not separator or not header.lower().endswith(";base64"):
            raise control.ControlError("snapshot 的 png 不是 base64 data URL")
    else:
        payload = png
    try:
        data = base64.b64decode(payload, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise control.ControlError(f"snapshot 的 png 不是合法 base64：{exc}") from None
    if not data.startswith(PNG_MAGIC):
        raise control.ControlError("snapshot 返回的数据不是 PNG")
    out = Path(out_path).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    temporary = out.with_name(f".{out.name}.tmp-{os.getpid()}")
    temporary.write_bytes(data)
    temporary.replace(out)
    extra = {key: value for key, value in result.items() if key not in ("png", "state")}
    sidecar = out.with_name(out.name + ".json")
    control.write_json_atomic(
        sidecar,
        {
            "png": str(out),
            "bytes": len(data),
            "session": str(session_path),
            "state": result.get("state"),
            "extra": extra,
        },
        mode=0o644,
    )
    return out, sidecar, len(data)


def _run_action(session_path, action, args, out, timeout):
    session = control.load_session(session_path)
    client = control.ControlClient(session["origin"], session["token"])
    _print_health(client)
    control.validate_args(action, args)
    if action == "snapshot" and not out:
        raise control.ControlError("snapshot 必须用 --out 指定 PNG 写入位置")
    result = _unwrap(client.run(action, args, timeout=timeout))
    if action == "snapshot":
        png, sidecar, size = write_snapshot(result, out, session_path)
        print(json.dumps({"ok": True, "png": str(png), "state": str(sidecar), "bytes": size}, ensure_ascii=False))
        return 0
    if out:
        control.write_json_atomic(Path(out).expanduser(), result, mode=0o644)
    print(json.dumps(result, ensure_ascii=False))
    return 0


def ctl_viewer(args):
    timeout = float(args.timeout)
    if not 0 < timeout <= control.MAX_AWAIT_SECONDS:
        raise control.ControlError(f"--timeout 需要在 0 到 {control.MAX_AWAIT_SECONDS:g} 秒之间")
    return _run_action(args.session, args.action, _read_action_args(args), args.out, timeout)


def snapshot_viewer(args):
    timeout = float(args.timeout)
    if not 0 < timeout <= control.MAX_AWAIT_SECONDS:
        raise control.ControlError(f"--timeout 需要在 0 到 {control.MAX_AWAIT_SECONDS:g} 秒之间")
    return _run_action(args.session, "snapshot", _read_action_args(args), args.out, timeout)


def _normalize_events(result, since):
    events = result.get("events")
    if not isinstance(events, list) or any(not isinstance(item, dict) for item in events):
        raise control.ControlError("events 回执需要 {events:[对象...], since:序号}")
    cursor = result.get("since")
    if not isinstance(cursor, int) or isinstance(cursor, bool) or cursor < since:
        cursor = since + len(events)
    return events, cursor, bool(result.get("truncated"))


def watch_viewer(args):
    if args.since < 0:
        raise control.ControlError("--since 不能为负数")
    if args.count is not None and args.count < 1:
        raise control.ControlError("--count 需要正整数")
    if args.timeout <= 0:
        raise control.ControlError("--timeout 需要正数")
    if args.interval < 0:
        raise control.ControlError("--interval 不能为负数")
    session = control.load_session(args.session)
    client = control.ControlClient(session["origin"], session["token"])
    deadline = time.monotonic() + float(args.timeout)
    since = int(args.since)
    printed = 0
    page_id = None
    warned_pages = set()
    while True:
        if args.count is not None and printed >= args.count:
            break
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            print(f"watch：已到 {args.timeout:g} 秒时间上限，共输出 {printed} 条事件。", file=sys.stderr)
            break
        wait = min(DEFAULT_POLL_SECONDS, max(1.0, remaining))
        try:
            result = _unwrap(client.run("events", {"since": since}, timeout=wait))
        except control.AwaitTimeout as exc:
            if exc.phase == "executing":
                print("watch：页面已开始执行 events，但没有在超时内回执，停止。", file=sys.stderr)
            else:
                print("watch：页面没有取走 events 命令，停止。", file=sys.stderr)
            return 3
        reported_page = result.get("pageId")
        if isinstance(reported_page, str):
            if page_id is not None and reported_page != page_id:
                # 页面刷新后 document 换了，序号从头开始；旧 since 会让新页一直返回空。
                print(
                    "watch：页面已刷新（pageId 变化），事件序号重新开始，从 0 重新读取。",
                    file=sys.stderr,
                )
                page_id = reported_page
                since = 0
                if result.get("truncated") and page_id not in warned_pages:
                    print("watch：事件记录有缺口（truncated），可能有事件未显示。", file=sys.stderr)
                    warned_pages.add(page_id)
                continue
            page_id = reported_page
        events, since, truncated = _normalize_events(result, since)
        if truncated and (page_id or "<unknown>") not in warned_pages:
            print("watch：事件记录有缺口（truncated），可能有事件未显示。", file=sys.stderr)
            warned_pages.add(page_id or "<unknown>")
        for event in events:
            print(json.dumps(event, ensure_ascii=False), flush=True)
            printed += 1
            if args.count is not None and printed >= args.count:
                break
        if not events:
            time.sleep(min(args.interval, max(0.0, deadline - time.monotonic())))
    if args.count is not None and printed >= args.count:
        print(f"watch：已输出 {printed} 条事件，达到 --count。", file=sys.stderr)
    return 0


def build_parser():
    parser = argparse.ArgumentParser(
        prog="python3 -m viewer",
        description="启动、检查并控制本机可见的无人机重建查看器。",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    def add_inputs(sub):
        sub.add_argument(
            "inputs", nargs="*", help="场景目录、scene.json、表面包目录或点云/三角网格 PLY；只给 --config 时可省略"
        )
        sub.add_argument("--config", help="旧版点云 JSON 配置，作为目录中的方法列表")
        sub.add_argument("--label", action="append", default=[], help="按位置给裸 PLY 命名；使用时数量须与全部输入一致，场景不取此名")
        sub.add_argument("--default", help="默认显示的结果 id；覆盖配置里的 default")
        sub.add_argument("--preview-points", type=int, default=2_000_000, help="每个点云的预览点数上限，默认 200 万")
        sub.add_argument("--cache-mib", type=int, default=640, help="每侧退出结果的显存缓存上限，默认 640 MiB")
        sub.add_argument("--up-axis", choices=("y", "z"), help="点云向上轴；场景还使用 world_up 和配置条目")

    open_parser = subparsers.add_parser("open", help="启动服务并默认打开可见浏览器")
    add_inputs(open_parser)
    layout = open_parser.add_mutually_exclusive_group()
    layout.add_argument("--single", action="store_true", help="单视图")
    layout.add_argument("--compare", action="store_true", help="并排对比")
    open_parser.add_argument("--port", type=int, default=0, help="本地端口，0 自动分配")
    open_parser.add_argument("--ready-file", help="把无令牌网址、pid 和会话位置写入该 JSON（0600）")
    open_parser.add_argument("--browser", help="指定 Edge/Chromium 可执行文件")
    open_parser.add_argument("--no-browser", action="store_true", help="只启动服务，不开浏览器（仅显式指定时）")

    inspect_parser = subparsers.add_parser("inspect", help="只检查输入并打印目录，不启动服务或浏览器")
    add_inputs(inspect_parser)
    inspect_parser.add_argument("--json", action="store_true", help="输出完整目录 JSON")

    ctl_parser = subparsers.add_parser("ctl", help="向已打开的可见页面发送控制动作并等待回执")
    ctl_parser.add_argument("--session", required=True, help="open 写出的 ready 文件或会话文件")
    ctl_parser.add_argument("action", choices=sorted(control.ACTIONS), help="控制动作")
    _add_action_args(ctl_parser)
    ctl_parser.add_argument("--out", help="把回执 JSON 写入文件；snapshot 时必须是 PNG 路径")
    ctl_parser.add_argument("--timeout", type=float, default=240.0, help="等待回执秒数，默认 240（覆盖慢加载）")

    snapshot_parser = subparsers.add_parser("snapshot", help="ctl snapshot 的别名")
    snapshot_parser.add_argument("--session", required=True, help="open 写出的 ready 文件或会话文件")
    _add_action_args(snapshot_parser)
    snapshot_parser.add_argument("--out", required=True, help="PNG 写入路径；状态另存为 <out>.json")
    snapshot_parser.add_argument("--timeout", type=float, default=240.0, help="等待回执秒数，默认 240（覆盖慢加载）")

    watch_parser = subparsers.add_parser("watch", help="周期读取页面事件日志，只输出新事件")
    watch_parser.add_argument("--session", required=True, help="open 写出的 ready 文件或会话文件")
    watch_parser.add_argument("--since", type=int, default=0, help="起始事件序号，默认 0")
    watch_parser.add_argument("--count", type=int, help="输出多少条事件后退出")
    watch_parser.add_argument("--timeout", type=float, default=300.0, help="总时长上限秒数，默认 300")
    watch_parser.add_argument("--interval", type=float, default=1.0, help="没有新事件时的轮询间隔，默认 1 秒")
    return parser


def _add_action_args(parser):
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--args", default="{}", help="动作参数的 JSON 对象，默认 {}")
    group.add_argument("--args-file", help="从 JSON 文件读取动作参数（文件 ≤8 MiB，普通动作参数 ≤256 KiB）")


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "open":
            return open_viewer(args)
        if args.command == "inspect":
            return inspect_viewer(args)
        if args.command == "ctl":
            return ctl_viewer(args)
        if args.command == "snapshot":
            return snapshot_viewer(args)
        if args.command == "watch":
            return watch_viewer(args)
    except control.AwaitTimeout as exc:
        if exc.phase == "queued":
            print(f"viewer: 页面没有取走命令，已取消（id={exc.ident}）。", file=sys.stderr)
        elif exc.phase == "executing":
            print(
                f"viewer: 页面已开始执行，结果不确定（id={exc.ident}）；"
                "请用 viewer ctl ... state 或 events 核对，不要重复执行。",
                file=sys.stderr,
            )
        else:
            print(f"viewer: 等待回执超时，命令已过期（id={exc.ident}）。", file=sys.stderr)
        return 3
    except TimeoutError as exc:
        print(f"viewer: {exc}", file=sys.stderr)
        return 3
    except control.ControlError as exc:
        print(f"viewer: {exc}", file=sys.stderr)
        return 1
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"viewer: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    parser.error(f"未知命令：{args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
