# SPDX-License-Identifier: Apache-2.0
import argparse
from pathlib import Path

from .archive import MODES, build_page


def main(argv=None):
    parser = argparse.ArgumentParser(description='离线复核固定机位的观测支持，输出本地网页。')
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--run', type=Path, help='含训练成品和深度缓存的运行目录，需要 CUDA')
    source.add_argument('--archive', type=Path, nargs='+', help='一个或多个已扫描的目录，不用 GPU')
    parser.add_argument('--out', required=True, type=Path, help='新的输出目录')
    parser.add_argument('--viewer-scenes', type=Path, nargs='+', help='按复核顺序指定导出目录，另写带建议开场的 studio.json')
    parser.add_argument('--video', type=Path, help='原视频，仅适用于单路线且时间戳为视频秒数的输入')
    parser.add_argument('--modes', choices=MODES, nargs='+', help='扫描方向，默认全部')
    parser.add_argument('--start', type=int, help='首个测试机位序号，从 0 开始')
    parser.add_argument('--stride', type=int, help='测试机位采样间隔，默认 1')
    parser.add_argument('--limit', type=int, help='最多扫描的机位数，默认不限')
    args = parser.parse_args(argv)
    if args.archive and any(x is not None for x in (args.modes, args.start, args.stride, args.limit)):
        parser.error('扫描参数仅适用于 --run')
    if args.video and (not args.run or not args.video.is_file()):
        parser.error('--video 需要 --run 和存在的本地视频')
    if (args.start or 0) < 0 or any(x is not None and x < 1 for x in (args.stride, args.limit)):
        parser.error('start 必须非负，stride 和 limit 必须为正数')
    if args.out.exists():
        parser.error('输出目录已存在，请指定新目录')
    if args.viewer_scenes and len(args.viewer_scenes) != len(args.archive or [args.run]):
        parser.error('每个复核目录都要提供一个 --viewer-scenes 对应目录')
    args.out.mkdir(parents=True)
    archives = args.archive
    if args.run:
        from .scan import cached_inputs, cameras, scan

        data = cameras(args.run)
        scan(
            args.run,
            args.out,
            data,
            cached_inputs(args.run, data),
            list(dict.fromkeys(args.modes or MODES)),
            args.start or 0,
            args.stride or 1,
            args.limit,
        )
        archives = [args.out]
    originals = {args.run.name: {'video': args.video}} if args.video else None
    build_page(archives, args.out, originals)
    print((args.out / 'index.html').resolve())
    if args.viewer_scenes:
        from .opening import write_studio_config

        print(write_studio_config(archives, args.viewer_scenes, args.out).resolve())


if __name__ == '__main__':
    main()
