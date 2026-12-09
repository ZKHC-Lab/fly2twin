#!/usr/bin/env python3
"""`python3 -m viewer`：仓库内启动可控制的可见查看器。

本文件随开源导出发布；studio 命令行的实现在源码仓库的 tools/ 下，导出包不包含它。
因此这里只在找到内部命令行时转发，否则明确指向旧的静态演示入口，不读取或打印任何
内部数据。
"""

from __future__ import annotations

import sys
from pathlib import Path


def _root():
    return Path(__file__).resolve().parent.parent


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    root = _root()
    cli = root / "tools" / "studio" / "studio_cli.py"
    if not cli.is_file():
        print("当前构建不包含 studio 命令行（源码仓库才提供）。", file=sys.stderr)
        print("请使用静态演示入口：python3 -m viewer.tools.demo <导出目录...>", file=sys.stderr)
        print("或按 viewer/README.md 用 python3 -m http.server 打开查看器页面。", file=sys.stderr)
        return 2
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from tools.studio import studio_cli

    return studio_cli.main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
