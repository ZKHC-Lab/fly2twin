#!/usr/bin/env python3
"""从仓库根目录运行 `python3 -m viewer`，打开、检查或控制三维工作台。"""

from viewer.studio import studio_cli


def main(argv=None):
    return studio_cli.main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
