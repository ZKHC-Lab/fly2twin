"""Colour conversion and frame times of the phone extractor, on small synthetic clips made with ffmpeg (CPU)."""

import json
import subprocess

import numpy as np
import pytest

import recon.video.extract_frames as extract
from recon.video.extract_frames import (
    APPLE_LOG_WHITE,
    apple_log_to_linear,
    colour_conversion,
    display_chain,
    frame_times,
    write_apple_log_lut,
)


def test_apple_log_decoding_matches_the_white_paper():
    # The white paper's table: 0 % -> 0.150477, 18 % grey -> 0.488272, 90 % -> 0.681686, 1200 % -> 1.0.
    code = np.array([0.150477, 0.488272, 0.681686, 1.0])
    assert apple_log_to_linear(code) == pytest.approx([0.0, 0.18, 0.90, 12.0], abs=2e-5, rel=2e-4)
    # The two pieces meet at the threshold, the curve rises, and code values below black give 0, not negatives.
    k = extract.APPLE_LOG
    threshold = k['c'] * (k['Rt'] - k['R0']) ** 2
    assert apple_log_to_linear(threshold - 1e-9) == pytest.approx(apple_log_to_linear(threshold + 1e-9), abs=1e-6)
    curve = apple_log_to_linear(np.linspace(0, 1, 4096))
    assert (np.diff(curve) >= 0).all() and curve.min() == 0.0


LOG = dict(
    pix_fmt='yuv422p10le', codec='prores', color_transfer='unknown', color_primaries='bt2020', color_space='bt2020nc', make='Apple'
)


def meta(**tags):
    base = dict(path='clip.MOV', pix_fmt='yuv420p', color_transfer='bt709', color_primaries='bt709', make=None)
    return {**base, **tags}


@pytest.mark.parametrize(
    'tags,mode,expected',
    [
        (dict(), 'auto', 'none'),
        (dict(pix_fmt='yuv420p10le'), 'auto', 'none'),  # a 10-bit SDR file is not tone-mapped
        (dict(pix_fmt='yuv420p10le', color_transfer='arib-std-b67', color_primaries='bt2020'), 'auto', 'hdr'),
        (dict(pix_fmt='yuv420p10le', color_transfer='smpte2084', color_primaries='bt2020'), 'auto', 'hdr'),
        # iPhone ProRes Log as measured: Apple, ProRes, 10-bit 4:2:2, BT.2020 primaries and matrix, no transfer function.
        (dict(LOG, color_transfer=None), 'auto', 'apple_log'),
        (LOG, 'auto', 'apple_log'),
        (dict(LOG, make=None, codec='hevc', pix_fmt='yuv420p10le'), 'apple_log', 'apple_log'),
        (dict(LOG, color_space=None), 'apple_log', 'apple_log'),
        (dict(pix_fmt='yuv420p10le', color_transfer='arib-std-b67'), 'off', 'none'),
        (dict(pix_fmt='yuv420p10le', color_transfer='arib-std-b67'), 'on', 'hdr'),
    ],
)
def test_colour_conversion_follows_the_colour_tags(tags, mode, expected):
    assert colour_conversion(meta(**tags), mode) == expected


@pytest.mark.parametrize(
    'tags,mode',
    [
        # A 10-bit stream without a transfer function from another maker: the curve cannot be told.
        (dict(LOG, make='samsung'), 'auto'),
        (dict(LOG, color_primaries='bt709'), 'auto'),
        # An Apple HLG HEVC whose transfer tag got lost looks like Log apart from codec and chroma: not guessed.
        (dict(LOG, codec='hevc', pix_fmt='yuv420p10le'), 'auto'),
        (dict(LOG, color_space='bt709'), 'auto'),
        # Apple Log by hand on a stream that records another matrix.
        (dict(LOG, color_space='bt709'), 'apple_log'),
        # `on` tone-maps from the recorded transfer function; without one zscale has nothing to start from.
        (LOG, 'on'),
        (dict(), 'log'),
    ],
)
def test_colour_conversion_refuses_to_guess(tags, mode):
    with pytest.raises(ValueError):
        colour_conversion(meta(**tags), mode)


def hable(x):
    a, b, c, d, e, f = 0.15, 0.50, 0.10, 0.20, 0.02, 0.30
    return (x * (a * x + c * b) + d * e) / (x * (a * x + b) + d * f) - e / f


def bt1886_inverse(x):
    # zscale's t=bt709 from linear light is display-referred (zimg's default): the inverse of the BT.1886 EOTF
    # with black at 0, a 2.4 power, not the BT.709 OETF. The HLG chain ends the same way.
    return np.asarray(x) ** (1 / 2.4)


@pytest.mark.parametrize('reflection', [0.05, 0.18, 0.90, 3.0])
def test_apple_log_chain_gives_the_expected_grey(tmp_path, reflection):
    """A uniform grey frame through the ffmpeg chain lands on the luma the formulas give (video range in and out)."""
    k = extract.APPLE_LOG
    code = k['gamma'] * np.log2(reflection + k['beta']) + k['delta']
    luma = int(round(64 + code * 876))
    width, height = 64, 48
    frame = np.concatenate(
        [np.full(width * height, luma, '<u2'), np.full(width * height, 512, '<u2')]  # Y, then Cb and Cr (4:2:2)
    ).tobytes()
    lut = write_apple_log_lut(tmp_path / 'apple_log.cube')
    chain = display_chain(dict(width=width, height=height), 'apple_log', width, lut)
    cmd = [
        'ffmpeg', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'yuv422p10le', '-s', f'{width}x{height}',
        '-color_primaries', 'bt2020', '-colorspace', 'bt2020nc', '-color_range', 'tv', '-i', '-',
        '-vf', chain, '-f', 'rawvideo', '-pix_fmt', 'yuv420p', '-',
    ]
    out = subprocess.run(cmd, input=frame, capture_output=True, check=True).stdout
    got = np.frombuffer(out, np.uint8)[: width * height].astype(float)
    display = min(hable(reflection * APPLE_LOG_WHITE) / hable(10.0), 1.0)
    expected = 16 + 219 * float(bt1886_inverse(display))
    assert np.abs(got - expected).max() <= 1.5


def vfr_clip(path, drop):
    """A 30 fps test pattern with frames `drop` removed and their timestamps kept (a recording that dropped them)."""
    keep = '+'.join(f'eq(n\\,{n})' for n in range(60) if n not in drop)
    cmd = [
        'ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'testsrc=size=96x64:rate=30:duration=2',
        '-vf', f"select='{keep}'", *extract.passthrough(), '-c:v', 'mjpeg', '-q:v', '3', str(path),
    ]
    subprocess.run(cmd, check=True)


def test_frame_times_keep_the_gaps_of_a_recording_that_dropped_frames(tmp_path):
    video = tmp_path / 'gaps.mov'
    drop = set(range(10, 25))
    vfr_clip(video, drop)
    kept = [n for n in range(60) if n not in drop]
    times, record = frame_times(video, len(kept), extract.probe(video)['fps'])
    assert record['source'] == 'packet timestamps'
    assert times == pytest.approx(np.array(kept) / 30.0, abs=1e-6)
    assert record['gaps_over_1p5_intervals'] == 1 and record['longest_gap_s'] == pytest.approx(16 / 30, abs=1e-6)
    # Frame number / average rate would put the last frame 0.5 s early.
    assert record['largest_difference_from_number_over_rate_s'] > 0.3
    # A count that does not match the decoded frames falls back to number / rate and says so.
    times, record = frame_times(video, len(kept) + 1, 30.0)
    assert record['source'] == 'frame number / average frame rate' and 'decoded frames' in record['reason']
    assert times == pytest.approx(np.arange(len(kept) + 1) / 30.0)


def test_extraction_writes_the_container_times(tmp_path):
    video = tmp_path / 'gaps.mov'
    vfr_clip(video, set(range(30, 45)))
    out = tmp_path / 'extract'
    extract.extract_frames(video, out, target_frames=45, min_frames=1, sfm_multiple=1, long_edge=96, gpu=False)
    record = json.loads((out / 'extract.json').read_text())
    assert record['conversion'] == 'none' and record['frame_times']['source'] == 'packet timestamps'
    rows = {row['frame']: row['time_s'] for row in record['frames']}
    # Decoder frame 30 is the 46th frame of the pattern, shown at 1.5 s.
    assert rows[30] == pytest.approx(1.5, abs=1e-3) and rows[29] == pytest.approx(29 / 30, abs=1e-3)


@pytest.mark.parametrize('tagged', ['tv', 'pc', None])
def test_apple_log_range_does_not_depend_on_the_downscale(tmp_path, tagged):
    """Whether the frame is really scaled or not, the decoding sees the same values: swscale must not change the range."""
    width, height, luma = 96, 64, 600
    frame = np.concatenate([np.full(width * height, luma, '<u2'), np.full(width * height, 512, '<u2')]).tobytes()
    lut = write_apple_log_lut(tmp_path / 'apple_log.cube')
    source = dict(width=width, height=height, color_range=tagged)
    tags = ['-color_range', tagged] if tagged else []
    results = []
    for edge in (width, width // 2):
        chain = display_chain(source, 'apple_log', edge, lut)
        cmd = [
            'ffmpeg', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'yuv422p10le', '-s', f'{width}x{height}',
            '-color_primaries', 'bt2020', '-colorspace', 'bt2020nc', *tags, '-i', '-',
            '-vf', chain, '-f', 'rawvideo', '-pix_fmt', 'yuv420p', '-',
        ]
        out = subprocess.run(cmd, input=frame, capture_output=True, check=True).stdout
        results.append(float(np.median(np.frombuffer(out, np.uint8)[: edge * edge * height // width])))
    assert abs(results[0] - results[1]) <= 1
    # Full range read as full range: code 600 of 1023 is P = 0.587, against (600 - 64) / 876 = 0.612 in video range.
    display = min(hable(apple_log_to_linear(600 / 1023 if tagged == 'pc' else (600 - 64) / 876) * APPLE_LOG_WHITE) / hable(10.0), 1)
    assert results[0] == pytest.approx(16 + 219 * float(bt1886_inverse(display)), abs=1.5)


def test_frame_times_follow_presentation_order_in_a_clip_with_b_frames(tmp_path):
    """H.264 with B-frames stores packets out of presentation order; sorted, they are the decoded frames in turn."""
    video = tmp_path / 'bframes.mov'
    cmd = [
        'ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'testsrc=size=96x64:rate=30:duration=2',
        '-vf', "select='not(between(n\\,20\\,29))'", *extract.passthrough(),
        '-c:v', 'libx264', '-bf', '3', '-g', '24', '-pix_fmt', 'yuv420p', str(video),
    ]
    subprocess.run(cmd, check=True)
    order = subprocess.run(
        ['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries', 'packet=pts_time', '-of', 'csv=p=0', str(video)],
        capture_output=True, text=True, check=True,
    ).stdout.split()
    assert [float(t) for t in order] != sorted(float(t) for t in order)  # really out of order in the file
    decoded = subprocess.run(
        ['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries', 'frame=best_effort_timestamp_time',
         '-of', 'csv=p=0', str(video)],
        capture_output=True, text=True, check=True,
    ).stdout.split()
    decoded = [line.split(',')[0] for line in decoded]  # ffprobe may append an empty side-data field
    times, record = frame_times(video, len(decoded), 30.0)
    assert record['source'] == 'packet timestamps'
    assert times == pytest.approx(np.array([float(t) for t in decoded]) - float(decoded[0]), abs=1e-6)
    assert record['gaps_over_1p5_intervals'] == 1


def test_frame_times_fall_back_on_repeated_timestamps(monkeypatch, tmp_path):
    import types

    listing = '0.000000,K__\n0.033333,___\n0.033333,___\n0.100000,___\n'
    monkeypatch.setattr(extract, 'run', lambda cmd, **kwargs: types.SimpleNamespace(stdout=listing))
    times, record = frame_times(tmp_path / 'x.mov', 4, 30.0)
    assert record['source'] == 'frame number / average frame rate' and 'repeat' in record['reason']
    # A packet the edit list discards is not a frame.
    listing = '-0.033333,KD_\n0.000000,K__\n0.033333,___\n0.100000,___\n'
    monkeypatch.setattr(extract, 'run', lambda cmd, **kwargs: types.SimpleNamespace(stdout=listing))
    times, record = frame_times(tmp_path / 'x.mov', 3, 30.0)
    assert record['source'] == 'packet timestamps' and times == pytest.approx([0.0, 1 / 30, 0.1], abs=1e-6)
