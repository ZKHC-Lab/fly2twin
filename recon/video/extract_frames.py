"""Phone video -> sharpness-picked JPEG frames, spaced evenly in time.

Pass 1 decodes every frame at low resolution as luma only (no tone mapping) and
records the Laplacian variance per frame.  Frames are then binned into
`target_frames` equal spans of frame numbers (equal in time when the phone
recorded at a constant rate) and the sharpest frame of each span is kept,
which gives uniform coverage without motion blur.
With `motion_step` pass 1 also follows a grid of points from frame to frame, and
the number of spans grows with the image motion of the whole video until two
kept frames are on average `motion_step` apart; the spans stay equal in frame numbers.
Pass 2 decodes the video once more with a conversion to SDR BT.709 (a tone map
when the source is HLG/PQ, the Apple Log decoding plus the same tone map when it
is Apple Log) and writes just the selected frames.  The time of each frame comes
from the container's timestamps, so a recording that dropped frames keeps the
times the frames were taken.

Output: <out>/frames/<source_frame>.jpg plus <out>/extract.json; prepare_video turns them into the
frame manifest of the prepare stage.
"""

import json
import re
import subprocess
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
from recon.io.common import load_json

HDR_TRANSFERS = {'arib-std-b67', 'smpte2084'}  # HLG (iPhone/Android default), PQ (HDR10)
UNTAGGED = {None, '', 'unknown', 'unspecified', 'reserved'}
HDR_MODES = ('auto', 'on', 'off', 'apple_log')

# Apple Log (iPhone 15 Pro and later, "ProRes Log"; Apple Log Profile White Paper, Apple, 2023): code value P in
# [0, 1] -> scene reflection R, 0.18 for an 18 % grey card. The file records BT.2020 primaries and matrix but no
# transfer function (ffprobe: "unknown"). Values are read as video range (64-940), the ProRes convention, unless
# the file says full range; iPhone files record no range. Not checked against a chart.
APPLE_LOG = dict(R0=-0.05641088, Rt=0.01, c=47.28711236, beta=0.00964052, gamma=0.08550479, delta=0.69336945)
# 100 % reflectance -> 203 cd/m2, the HLG reference white of ITU-R BT.2408, in the units of the HLG chain (npl=100,
# 1.0 = 100 cd/m2): Apple Log footage then meets the same tone map, with the same peak of 10 (1000 cd/m2), as an
# HLG recording of the same scene. A display choice, not a measured match of the two curves (camera exposure and the
# HLG scene-to-display mapping differ). For grey, reflection above 10 / 2.03 = 4.9 (4.8 stops over grey) reaches the
# top of the SDR range.
APPLE_LOG_WHITE = 2.03
APPLE_LOG_LUT_SIZE = 4096


def apple_log_to_linear(code):
    """Apple Log code value (0-1) -> scene reflection, the white paper's decoding; below black (R < 0) -> 0."""
    k = APPLE_LOG
    code = np.asarray(code, np.float64)
    threshold = k['c'] * (k['Rt'] - k['R0']) ** 2
    log = 2.0 ** ((code - k['delta']) / k['gamma']) - k['beta']
    toe = np.sqrt(np.clip(code, 0.0, None) / k['c']) + k['R0']
    return np.clip(np.where(code >= threshold, log, toe), 0.0, None)


def write_apple_log_lut(path, size=APPLE_LOG_LUT_SIZE):
    """1D .cube for ffmpeg's lut1d: Apple Log code value -> scene reflection x APPLE_LOG_WHITE, same on R, G, B."""
    values = apple_log_to_linear(np.linspace(0.0, 1.0, size)) * APPLE_LOG_WHITE
    lines = [f'LUT_1D_SIZE {size}', 'DOMAIN_MIN 0 0 0', 'DOMAIN_MAX 1 1 1']
    lines += [f'{v:.9g} {v:.9g} {v:.9g}' for v in values]
    Path(path).write_text('\n'.join(lines) + '\n')
    return path


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')


def run(cmd, **kwargs):
    return subprocess.run(cmd, check=True, **kwargs)


def passthrough():
    """ffmpeg arguments that write every decoded frame once: no duplicates or drops to fill timestamp gaps.

    `-fps_mode` exists from ffmpeg 5.1 on; before that the same switch is `-vsync` (Ubuntu 22.04 ships 4.4).
    """
    line = run(['ffmpeg', '-version'], capture_output=True, text=True).stdout.split('\n')[0]
    match = re.match(r'ffmpeg version n?(\d+)\.(\d+)', line)
    old = bool(match) and (int(match.group(1)), int(match.group(2))) < (5, 1)
    return ['-vsync', 'passthrough'] if old else ['-fps_mode', 'passthrough']


# Streams NVDEC is used for (codec, pixel format): the phone codecs, 4:2:0. Others (ProRes, 4:2:2 / 4:4:4 chroma, MPEG-2,
# unreported pixel formats) are decoded on the CPU on purpose and reported: ffmpeg would otherwise fall back to its
# software decoder for an unsupported stream without saying so.
NVDEC = {
    'h264': ('yuv420p', 'yuvj420p'),
    'hevc': ('yuv420p', 'yuvj420p', 'yuv420p10le'),
    'av1': ('yuv420p', 'yuv420p10le'),
    'vp9': ('yuv420p', 'yuv420p10le'),
}


def decoder(meta, gpu):
    """(ffmpeg input options, the filter that must come first, a description of the decoder) for NVDEC or the CPU.

    NVDEC's frames are those of the software decoder (H.264 and HEVC decoding is exact; measured 2026-12-03 on two
    phone videos: identical YUV), but they arrive in another pixel layout (nv12 / p010), from which ffmpeg converts
    and scales along another path: the stream's own pixel format first makes every later filter see the frames the
    software decoder gives, so the output is the same bytes. Without a CUDA device ffmpeg stops with an error.
    """
    if not gpu:
        return [], '', 'cpu (extract.gpu: false)'
    codec, pix_fmt = meta.get('codec'), meta.get('pix_fmt')
    if pix_fmt not in NVDEC.get(codec, ()):
        return [], '', f'cpu ({codec} {pix_fmt}: outside the streams NVDEC is used for, h264/hevc/av1/vp9 4:2:0)'
    return ['-hwaccel', 'cuda'], f'format={pix_fmt},', 'nvdec'


def choose_decoder(video, meta, gpu):
    """`decoder`, with NVDEC checked on the first frame: frames kept in GPU memory must come out of it (`hwdownload`
    fails on frames the software decoder made), so a stream ffmpeg would quietly decode on the CPU stops here."""
    options, first, what = decoder(meta, gpu)
    if what == 'nvdec':
        layout = 'p010le' if '10' in meta['pix_fmt'] else 'nv12'
        # -noautorotate: ffmpeg 4.4 would insert its software transpose for rotated (portrait) phone videos, which
        # does not take GPU frames; the probe only asks whether NVDEC decodes the stream.
        probe_cmd = ['ffmpeg', '-v', 'error', '-nostdin', '-noautorotate', '-hwaccel', 'cuda', '-hwaccel_output_format', 'cuda', '-i', str(video),
                     '-map', '0:v:0', '-frames:v', '1', '-vf', f'hwdownload,format={layout}', '-f', 'null', '-']
        result = subprocess.run(probe_cmd, capture_output=True, text=True)
        if result.returncode:
            raise RuntimeError(
                f'extract.gpu: NVDEC did not decode {video} ({meta.get("codec")} {meta["pix_fmt"]}): '
                f'{result.stderr.strip()[-500:]}; set extract.gpu: false to decode on the CPU'
            )
    return options, first, what



def probe(video):
    result = run(
        [
            'ffprobe',
            '-v',
            'error',
            '-select_streams',
            'v:0',
            # Everything about the stream and the container: selecting single entries needs section names
            # (stream_side_data) that ffprobe 4.x does not know.
            '-show_streams',
            '-show_format',
            '-of',
            'json',
            str(video),
        ],
        capture_output=True,
        text=True,
    )
    info = json.loads(result.stdout)
    if not info.get('streams'):
        raise RuntimeError(f'No video stream in {video}')
    stream, fmt = info['streams'][0], info.get('format', {})
    rotation = 0
    for item in stream.get('side_data_list', []):
        if 'rotation' in item:
            rotation = int(float(item['rotation']))
    if not rotation and 'rotate' in (stream.get('tags') or {}):
        rotation = int(float(stream['tags']['rotate']))
    width, height = int(stream['width']), int(stream['height'])
    # ffmpeg autorotates before filters, so pass 1/2 see the displayed orientation.
    if abs(rotation) % 180 == 90:
        width, height = height, width
    fps = stream.get('avg_frame_rate') or stream.get('r_frame_rate') or '30/1'
    try:
        num, den = (int(x) for x in fps.split('/'))
        fps = num / den if den else 30.0
    except (ValueError, ZeroDivisionError):
        fps = 30.0
    fmt_size = int(fmt.get('size') or 0)
    return dict(
        path=str(video),
        width=width,
        height=height,
        coded_width=int(stream['width']),
        coded_height=int(stream['height']),
        rotation=rotation,
        fps=fps,
        duration=float(fmt.get('duration') or 0),
        pix_fmt=stream.get('pix_fmt'),
        color_transfer=stream.get('color_transfer'),
        color_primaries=stream.get('color_primaries'),
        color_space=stream.get('color_space'),
        color_range=stream.get('color_range'),
        codec=stream.get('codec_name'),
        make=(fmt.get('tags') or {}).get('com.apple.quicktime.make'),
        bytes=fmt_size,
    )


def colour_conversion(meta, mode):
    """How pass 2 turns the decoded frames into SDR BT.709: 'none', 'hdr' (HLG/PQ tone map) or 'apple_log'.

    `auto` decides from the stream's colour tags: HLG or PQ -> 'hdr'; the signature of iPhone ProRes Log as
    measured (2026-12-14, iPhone 15 Pro camera app: made by Apple, ProRes, 10-bit 4:2:2, BT.2020 primaries and
    matrix, no transfer function) -> 'apple_log'; any other 10/12-bit stream without a transfer function stops
    here, since its curve cannot be told from the tags (an Apple HLG HEVC with its transfer tag removed would look
    the same apart from codec and chroma) and guessing gives wrong colours: Log from other apps or codecs is set by
    hand with `apple_log`. Everything else -> 'none'. `apple_log` by hand refuses a stream whose matrix is recorded
    and is not BT.2020.
    """
    if mode not in HDR_MODES:
        raise ValueError(f'extract.hdr must be one of {", ".join(HDR_MODES)}, not {mode!r}')
    transfer = (meta.get('color_transfer') or '').lower() or None
    deep = bool(meta.get('pix_fmt') and re.search(r'(10|12)(le|be)$', meta['pix_fmt']))
    if mode == 'off':
        return 'none'
    if mode == 'apple_log':
        if meta.get('color_space') not in (None, '', 'unknown', 'bt2020nc'):
            raise ValueError(
                f'extract.hdr: apple_log expects the BT.2020 matrix of Apple Log, and {meta["path"]} records '
                f'{meta["color_space"]}'
            )
        return 'apple_log'
    if mode == 'on':
        if transfer in UNTAGGED:
            raise ValueError(
                f'extract.hdr: on tone-maps from the transfer function the file records, and {meta["path"]} records '
                'none; set extract.hdr: apple_log for Apple Log, off to keep the coded values'
            )
        return 'hdr'
    if transfer in HDR_TRANSFERS:
        return 'hdr'
    if transfer in UNTAGGED and deep:
        signature = (
            (meta.get('make') or '').lower() == 'apple'
            and meta.get('codec') == 'prores'
            and meta.get('pix_fmt') == 'yuv422p10le'
            and meta.get('color_primaries') == 'bt2020'
            and meta.get('color_space') == 'bt2020nc'
        )
        if signature:
            return 'apple_log'
        raise ValueError(
            f'{meta["path"]}: a {meta["pix_fmt"]} stream that records no transfer function '
            f'(primaries {meta.get("color_primaries")}); its curve cannot be told: set extract.hdr to '
            'apple_log, on (with a tagged HLG/PQ file) or off'
        )
    return 'none'


def display_chain(meta, conversion, long_edge, lut=None):
    """Conversion to SDR BT.709 (`colour_conversion`), after a downscale to `long_edge` on the long side.

    `lut`: the Apple Log .cube (`write_apple_log_lut`), needed for 'apple_log'; its path must not need escaping
    inside a filter graph.
    """
    width, height = meta['width'], meta['height']
    if width >= height:
        scale = f'scale={long_edge}:-2:flags=lanczos'
    else:
        scale = f'scale=-2:{long_edge}:flags=lanczos'
    if conversion == 'none':
        return f'{scale},setsar=1,format=yuv420p'
    if conversion == 'hdr':
        # Standard HLG/PQ -> BT.709 SDR chain; npl=100 maps diffuse white.
        tonemap = (
            'zscale=t=linear:npl=100,format=gbrpf32le,zscale=p=bt709,'
            'tonemap=tonemap=hable:desat=0,zscale=t=bt709:m=bt709:r=tv,format=yuv420p'
        )
        return f'{scale},{tonemap},setsar=1'
    if conversion != 'apple_log':
        raise ValueError(f'Unknown colour conversion {conversion!r}')
    lut = str(lut or '<apple_log.cube>')
    if not re.fullmatch(r'[\w./<>-]+', lut):
        raise ValueError(f'The Apple Log LUT path {lut!r} would need escaping in an ffmpeg filter graph')
    coded = apple_log_range(meta)
    # The downscale keeps the coded range: swscale would otherwise turn a full-range stream into video range when it
    # really scales and leave it when it does not, and the decoding below would see different values.
    scale = f'{scale}:in_range={coded}:out_range={coded}'
    # YUV -> RGB without touching the curve (zscale is told the data is linear on both sides), the white paper's
    # decoding through the LUT, BT.2020 -> BT.709 primaries in linear light, then the HLG chain's tone map with its
    # peak written out (ffmpeg would take it from HDR metadata, which log files do not carry).
    chain = (
        f'zscale=tin=linear:t=linear:pin=bt2020:p=bt2020:min=bt2020nc:m=bt2020nc:rin={coded}:r=pc,format=gbrpf32le,'
        f'lut1d=file={lut}:interp=linear,'
        'zscale=tin=linear:t=linear:pin=bt2020:p=bt709:npl=100,format=gbrpf32le,'
        'tonemap=tonemap=hable:desat=0:peak=10,'
        'zscale=tin=linear:t=bt709:pin=bt709:p=bt709:m=bt709:r=tv,format=yuv420p'
    )
    return f'{scale},{chain},setsar=1'


def apple_log_range(meta):
    """'pc' when the stream records full range, else 'tv': video range (64-940), the ProRes convention; iPhone ProRes Log
    records no range."""
    return 'pc' if meta.get('color_range') in ('pc', 'full', 'jpeg') else 'tv'


TONEMAP = dict(
    none='none',
    hdr='zscale linear npl=100 -> bt709 primaries -> hable -> bt709 transfer/matrix',
    apple_log=(
        f'BT.2020 RGB -> Apple Log decoding (white paper) x {APPLE_LOG_WHITE} -> bt709 primaries '
        '-> hable, peak 10 -> bt709 transfer/matrix'
    ),
)


def frame_times(video, decoded, fps):
    """Presentation time of each decoded frame from the start, seconds, and a record of how it was obtained.

    The times are the container's packet timestamps (demuxing only, no decoding), sorted into presentation order
    and without the packets an edit list discards: frame n of the passthrough passes is the n-th of them. A phone
    that cannot write its stream fast enough drops frames (one 4K ProRes walk: 7216 frames over 483 s, 790 gaps of
    0.1-0.7 s), and frame number / average rate is then off by up to 11 s. If the timestamps are incomplete or
    their count differs from the decoded frames, the times fall back to frame number / average rate, as recorded.
    """
    result = run(
        ['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries', 'packet=pts_time,flags', '-of', 'csv=p=0', str(video)],
        capture_output=True,
        text=True,
    )
    times, unusable = [], 0
    for line in result.stdout.splitlines():
        fields = line.strip().split(',')
        if not fields[0]:
            continue
        if len(fields) > 1 and 'D' in fields[1]:
            continue
        try:
            times.append(float(fields[0]))
        except ValueError:
            unusable += 1
    times = np.sort(np.asarray(times, np.float64))
    fallback = np.arange(decoded, dtype=np.float64) / fps
    why = None
    if unusable or len(times) != decoded:
        why = f'{len(times)} packet timestamps ({unusable} unusable) for {decoded} decoded frames'
    elif not np.isfinite(times).all() or (decoded > 1 and not (np.diff(times) > 0).all()):
        why = 'packet timestamps that are not finite or repeat'
    if why:
        return fallback, dict(source='frame number / average frame rate', reason=why)
    times = times - times[0]
    record = dict(source='packet timestamps')
    if decoded > 2:
        step = np.diff(times)
        nominal = float(np.median(step))
        gaps = step > 1.5 * nominal
        record.update(
            nominal_interval_s=nominal,
            gaps_over_1p5_intervals=int(gaps.sum()),
            longest_gap_s=float(step.max()),
            duration_in_gaps=float(step[gaps].sum() / max(times[-1], 1e-9)),
            largest_difference_from_number_over_rate_s=float(np.abs(times - fallback).max()),
        )
    return times, record


def flow_grid(width, height, columns=24, rows=14):
    """Regular grid of points to follow between frames, 5% away from the border."""
    x, y = np.meshgrid(np.linspace(0.05 * width, 0.95 * width, columns), np.linspace(0.05 * height, 0.95 * height, rows))
    return np.stack([x, y], -1).reshape(-1, 1, 2).astype(np.float32)


def image_motion(previous, frame, grid):
    """Median displacement of the grid points from `previous` to `frame`, as a fraction of the frame width.

    Pyramidal Lucas-Kanade on low-resolution luma: translation, rotation and forward motion all show up as
    image motion, which is what decides how much two frames overlap. The width is that of the displayed frame,
    the short side of a portrait video. NaN when under a fifth of the points could be followed (a black or
    textureless frame).

    What it does not see (measured on synthetic frames, 2026-11-29): a shift between two frames of more than 5-10%
    of the width (5% on fine texture only, 10% with coarse structure) comes back as about that limit, and a cut
    as some 4-9%, not as NaN, so very fast passages count less than they are; and being a median, it is zero
    when more than half of the frame is filled by something that moves with the camera. Both make the count
    smaller, never below the count without a step.
    """
    moved, status, _ = cv2.calcOpticalFlowPyrLK(previous, frame, grid, None, winSize=(21, 21), maxLevel=3)
    ok = status.ravel() == 1
    if ok.sum() < 0.2 * len(grid):
        return float('nan')
    return float(np.median(np.linalg.norm((moved - grid)[ok, 0], axis=1)) / frame.shape[1])


def sharpness_scan(meta, video, width, motion=False, decode=([], '', 'cpu')):
    """Decode every frame as low-res luma; return the Laplacian variance per frame, the scan height and, with
    `motion`, the image motion from the previous frame (0 for the first frame). `decode`: from `choose_decoder`."""
    height = max(2, int(round(width * meta['height'] / meta['width'] / 2)) * 2)
    options, first, _ = decode
    chain = f'{first}scale={width}:{height}:flags=area,format=gray'
    cmd = [
        'ffmpeg',
        '-v',
        'error',
        '-nostdin',
        *options,
        '-i',
        str(video),
        '-map',
        '0:v:0',
        '-vf',
        chain,
        # Frame i of the scan must be decoder frame n=i of the extraction pass. Without passthrough the
        # rawvideo output is constant-rate and duplicates frames across timestamp gaps (iPhone clips: one
        # extra frame), which shifts every later index and can select a frame that does not exist.
        *passthrough(),
        '-f',
        'rawvideo',
        '-pix_fmt',
        'gray',
        '-',
    ]
    size = width * height
    values, moved = [], []
    grid, previous = flow_grid(width, height), None
    started = time.perf_counter()
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=size * 8) as proc:
        read = proc.stdout.read
        while True:
            buffer = read(size)
            if not buffer or len(buffer) < size:
                break
            frame = np.frombuffer(buffer, dtype=np.uint8).reshape(height, width)
            values.append(float(cv2.Laplacian(frame, cv2.CV_64F).var()))
            if motion:
                moved.append(0.0 if previous is None else image_motion(previous, frame, grid))
                previous = frame.copy()
            if len(values) % 500 == 0:
                print(
                    json.dumps(dict(event='scan', frames=len(values), seconds=round(time.perf_counter() - started, 1))),
                    flush=True,
                )
        stderr = proc.stderr.read().decode('utf-8', 'replace')
        if proc.wait() != 0:
            raise RuntimeError(f'Sharpness scan failed: {stderr[-2000:]}')
    return np.asarray(values, dtype=np.float64), height, (np.asarray(moved, dtype=np.float64) if motion else None)


def select(sharpness, target, minimum):
    """Sharpest frame inside each of `target` equal bins of frame numbers (equal in time at a constant frame rate)."""
    total = len(sharpness)
    count = int(min(target, total))
    if count <= 0:
        raise RuntimeError('No frames decoded; check the video and ffmpeg output')
    if count >= total:
        return list(range(total))
    edges = np.linspace(0, total, count + 1).astype(np.int64)
    picked = []
    for start, stop in zip(edges[:-1], edges[1:]):
        if stop <= start:
            continue
        picked.append(int(start + int(np.argmax(sharpness[start:stop]))))
    if len(picked) < minimum:
        raise RuntimeError(f'Only {len(picked)} bins for a requested minimum of {minimum} frames')
    return picked


def filled_motion(motion):
    """`motion` with the frames that could not be followed (NaN) set to the median of the moving frames."""
    valid = motion[np.isfinite(motion)]
    typical = float(np.median(valid[valid > 0])) if (valid > 0).any() else 0.0
    return np.where(np.isfinite(motion), motion, typical)


def frames_for_motion(motion, step, minimum, cap):
    """How many frames a video needs for kept frames `step` apart on average; returns (count, report).

    `motion[i]` is the image motion from frame i-1 to i as a fraction of the frame width (NaN where it could
    not be followed: such a frame counts as one of median motion). The count is the motion of the whole video
    divided by `step`, at most `cap`, and never fewer than `minimum` (the count without a step).

    Only the number comes from the motion. Where the frames go stays with `select` (equal bins of frame numbers, the
    sharpest frame of each): bins of equal motion were measured as well (2026-11-27/29) and gave 0.3-0.6 dB
    lower held-out PSNR at the same number of frames on two videos (-0.55, -0.31) and 0.2-0.5 dB lower with
    more frames (-0.49, -0.17), because they move frames from slow passages to fast ones, where the frames are
    motion-blurred.
    """
    total = float(filled_motion(motion).sum())
    wanted = int(np.ceil(total / step - 1e-9))
    count = int(max(minimum, min(wanted, cap)))
    return count, dict(
        motion_step=step,
        total_motion_frame_widths=total,
        frames_for_this_step=wanted,
        frames=count,
        capped=bool(count < wanted),  # the step asked for more than max_frames allows
        untracked_frames=int((~np.isfinite(motion)).sum()),
    )


def extract(video, out, dense, keep, meta, conversion, long_edge, quality, decode=([], '', 'cpu'), lut=None):
    """Single pass with an explicit frame-number select expression.

    `frames_sfm/` receives every dense frame; `frames/` links the kept frames.
    `prepare_video` exposes only the kept frames to subsequent pipeline stages.
    """
    folder = out / 'frames_sfm'
    for stale in (folder, out / 'frames'):
        if stale.exists() or stale.is_symlink():
            raise FileExistsError(f'Use a fresh extraction directory: {stale.resolve()}')
    folder.mkdir(parents=True)
    expression = '+'.join(f'eq(n\\,{index})' for index in dense)
    options, first, _ = decode
    chain = f"{first}select='{expression}',{display_chain(meta, conversion, long_edge, lut)}"
    cmd = [
        'ffmpeg',
        '-v',
        'error',
        '-nostdin',
        *options,
        '-i',
        str(video),
        '-map',
        '0:v:0',
        '-an',
        '-vf',
        chain,
        *passthrough(),
        '-q:v',
        str(quality),
        '-start_number',
        '1',
        '-f',
        'image2',
        str(folder / '%05d.jpg'),
    ]
    started = time.perf_counter()
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f'Frame extraction failed: {result.stderr[-4000:]}')
    written = sorted(folder.glob('*.jpg'), key=lambda p: int(p.stem))
    if len(written) != len(dense):
        raise RuntimeError(f'ffmpeg wrote {len(written)} frames, expected {len(dense)}')
    # Two-phase rename: the sequential ffmpeg names and the source frame numbers
    # share one namespace, so a direct rename would overwrite a pending frame.
    staged = [path.rename(folder / f'stage{position:05d}.jpg') for position, path in enumerate(written)]
    for path, frame in zip(staged, dense):
        path.rename(folder / f'{frame:05d}.jpg')
    final = sorted(folder.glob('*.jpg'), key=lambda p: int(p.stem))
    if [int(p.stem) for p in final] != sorted(dense):
        raise RuntimeError(f'Dense frame rename mismatch: {len(final)} files for {len(dense)} frames')
    subset = out / 'frames'
    if keep is dense:
        # Keep every extracted frame through one directory symlink.
        subset.symlink_to('frames_sfm', target_is_directory=True)
    else:
        subset.mkdir()
        for frame in keep:
            (subset / f'{frame:05d}.jpg').symlink_to(f'../frames_sfm/{frame:05d}.jpg')
    if not all((subset / f'{frame:05d}.jpg').is_file() for frame in keep):
        raise RuntimeError('Kept frame symlinks do not resolve')
    return dict(dense_frames=len(final), kept_frames=len(keep), seconds=time.perf_counter() - started)


def extract_frames(
    video,
    out,
    target_frames=300,
    min_frames=200,
    long_edge=1600,
    scan_width=640,
    quality=2,
    hdr='auto',
    train_subset='all',
    sfm_multiple=3,
    motion_step=None,
    max_frames=6000,
    gpu=True,
):
    """Select and write the frames; `extract` settings of the config map onto these keywords.

    target_frames: bin count before multiplication by max(1, sfm_multiple);
    long_edge: output long side, px; quality: JPEG -q:v. train_subset='all' keeps
    every selected frame; 'subset' keeps every max(1, sfm_multiple)-th selected frame.
    motion_step: None keeps target_frames x multiple frames whatever the video. A fraction of the frame width
    keeps as many more as the image motion of the whole video asks for at that step between kept frames, up to
    max_frames (`frames_for_motion`); the frames are still the sharpest of equal bins of frame numbers.
    `prepare_video` passes the kept frames to both pose estimation and the later stages.
    gpu: decode on the GPU (NVDEC, `decoder`); the frames are the same bytes as with the software decoder.
    """
    if not isinstance(gpu, bool):
        raise ValueError(f'extract.gpu must be true or false, not {gpu!r}')
    if hdr not in HDR_MODES:
        raise ValueError(f'extract.hdr must be one of {", ".join(HDR_MODES)}, not {hdr!r}')
    if train_subset not in ('all', 'subset'):
        raise ValueError(f'extract.train_subset must be all or subset, not {train_subset!r}')
    number = isinstance(motion_step, (int, float)) and not isinstance(motion_step, bool)
    if motion_step is not None and not (number and 0 < motion_step < 1):
        raise ValueError(f'extract.motion_step is a fraction of the frame width in (0, 1), not {motion_step!r}')
    if not isinstance(max_frames, int) or isinstance(max_frames, bool) or max_frames < 1:
        raise ValueError(f'extract.max_frames must be a positive integer, not {max_frames!r}')
    video, out = Path(video), Path(out)
    cv2.setNumThreads(1)
    if not video.is_file():
        raise FileNotFoundError(f'Video not found: {video}')
    meta = probe(video)
    conversion = colour_conversion(meta, hdr)
    print(json.dumps(dict(event='probe', **meta, conversion=conversion)), flush=True)

    started = time.perf_counter()
    decode = choose_decoder(video, meta, gpu)
    sharpness, scan_height, motion = sharpness_scan(meta, video, scan_width, motion=motion_step is not None, decode=decode)
    times, timing = frame_times(video, len(sharpness), meta['fps'])
    print(json.dumps(dict(event='frame_times', **timing)), flush=True)
    multiple = max(1, sfm_multiple)
    count, by_motion = target_frames * multiple, None
    if motion_step is not None:
        count, by_motion = frames_for_motion(motion, motion_step, count, max_frames)
    dense = select(sharpness, count, min_frames * multiple)
    frames = dense if train_subset == 'all' else (dense[::multiple] if multiple > 1 else dense)
    if by_motion is not None:
        travelled = np.cumsum(filled_motion(motion))
        between = np.diff(travelled[np.asarray(frames)]) if len(frames) > 1 else np.zeros(1)
        by_motion.update(
            frames=len(dense),  # fewer than asked for when the video has fewer frames than that
            motion_between_kept_frames_p50_p90_max=[float(x) for x in (*np.percentile(between, [50, 90]), between.max())],
        )
    picked = np.array([sharpness[i] for i in frames])
    median = float(np.median(picked))
    blurry = [int(frames[i]) for i in np.flatnonzero(picked < 0.3 * median)]
    with tempfile.TemporaryDirectory(prefix='apple_log_') as scratch:
        lut = write_apple_log_lut(Path(scratch) / 'apple_log.cube') if conversion == 'apple_log' else None
        extraction = extract(video, out, dense, frames, meta, conversion, long_edge, quality, decode=decode, lut=lut)

    rows = [
        dict(index=int(i), frame=int(f), sharpness=float(sharpness[f]), time_s=round(float(times[f]), 3))
        for i, f in enumerate(frames)
    ]
    dump(
        out / 'extract.json',
        dict(
            video=meta,
            hdr=conversion != 'none',
            hdr_mode=hdr,
            conversion=conversion,
            tonemap=TONEMAP[conversion],
            apple_log=(
                dict(
                    constants=APPLE_LOG,
                    white=APPLE_LOG_WHITE,
                    lut_size=APPLE_LOG_LUT_SIZE,
                    coded_range=apple_log_range(meta),
                    range_recorded_in_file=meta.get('color_range'),
                )
                if conversion == 'apple_log' else None
            ),
            filter_chain=display_chain(meta, conversion, long_edge),
            frame_times=timing,
            decoder=decode[2],
            long_edge=long_edge,
            decoded_frames=len(sharpness),
            scan_size=[scan_width, scan_height],
            target_frames=target_frames,
            selected_frames=len(frames),
            sfm_frames=len(dense),
            sfm_multiple=multiple,
            selection='equal bins of frame numbers'
            + ('' if by_motion is None else ', their number from the image motion of the whole video')
            + '; sharpest frame per bin (Laplacian variance on low-res luma); '
            'with train_subset: subset, later stages keep every sfm_multiple-th bin',
            motion=by_motion,
            sharpness_all_median=float(np.median(sharpness)),
            sharpness_all_p10=float(np.percentile(sharpness, 10)),
            sharpness_selected_median=median,
            sharpness_selected_p10=float(np.percentile(picked, 10)),
            blurry_below_0p3_median=blurry,
            extraction=extraction,
            seconds=time.perf_counter() - started,
            frames=rows,
        ),
    )
    print(
        json.dumps(
            dict(
                event='complete',
                selected=len(frames),
                decoded=len(sharpness),
                conversion=conversion,
                sharpness_median=median,
                blurry=len(blurry),
                seconds=round(time.perf_counter() - started, 1),
            )
        ),
        flush=True,
    )


def prepare_video(cfg, out):
    extract_frames(cfg['video'], out, **cfg.get('extract', {}))
    extracted = load_json(out / 'extract.json')
    rows = [
        dict(
            frame_id=row['frame'],
            timestamp_ns=round(row['time_s'] * 1e9),
            path=str((out / 'frames' / f'{row["frame"]:05d}.jpg').resolve()),
        )
        for row in extracted['frames']
    ]
    sample = cv2.imread(rows[0]['path'])
    return dict(resolution=[sample.shape[1], sample.shape[0]], frames=rows)
