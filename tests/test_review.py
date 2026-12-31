# SPDX-License-Identifier: Apache-2.0
"""Fixed-view review: observation logic, replay and the standard run boundary."""

import numpy as np
import pytest

from recon.io.common import dump
from recon.review.__main__ import main
from recon.review.archive import intervals, masks, records, table
from recon.review.scan import cached_inputs, cameras


def test_disjoint_levels_and_hard_opacity_cut():
    bits = np.ones((5, 4, 8), bool)
    bits[3, :, 3:] = False  # low confidence only: still visible
    bits[2, :, 5:] = False  # two depth + colour matches still suffice for graded display
    bits[1, :, 6:] = False  # not enough views within the angle/distance bounds
    bits[0, 1, 1] = False  # a hard veto even inside a supported region
    graded, strict = masks(bits)
    assert not (strict & ~graded).any()
    assert strict[0, 0] and not graded[1, 1]
    assert graded[2, 5] and not strict[2, 5]
    assert not graded[:, 6:].any()
    bits[:, :2, :2] = True
    bits[3, 0, :2] = False  # two of four at a corner: a tie is not a majority
    assert not masks(bits)[1][0, 0]


def test_intervals_respect_threshold_gaps_and_isolated_samples():
    rows = [dict(n=n, step=5, graded=g) for n, g in [(2, 0.1), (7, 0.7), (12, 0.8), (17, 0.4), (27, 0.6)]]
    assert intervals(rows) == [dict(start=0, end=1), dict(start=3, end=3), dict(start=4, end=4)]


def test_archive_verifies_packed_evidence_and_does_not_invent_missing_views(tmp_path):
    import cv2

    src = tmp_path / 'old #1'
    src.mkdir()
    rows = [
        dict(route='</script>', n=n, frame=n + 10, seconds=n * 2, mode='forward', graded=1.0, strict=0.0)
        for n in range(2)
    ]
    rows[1]['graded'] = 0.25
    table(src / 'graded.csv', rows)
    bits = np.ones((5, 4, 8), bool)
    bits[3] = False
    np.savez(src / '000_forward_e.npz', evidence=np.packbits(bits, axis=2))
    assert cv2.imwrite(str(src / '000_forward.jpg'), np.zeros((16, 32, 3), np.uint8))
    assert cv2.imwrite(str(src / '000_reference.jpg'), np.zeros((8, 16, 3), np.uint8))
    png = np.zeros((4, 8, 3), np.uint8)
    png[..., 2] = 255
    assert cv2.imwrite(str(src / '000_forward_m.png'), png)
    out = tmp_path / 'page'
    main(['--archive', str(src), '--out', str(out)])
    html = (out / 'index.html').read_text()
    assert 'old%20%231/000_reference.jpg' in html and html.count('</script>') == 1
    assert '001_forward.jpg' not in html and '001_reference.jpg' not in html
    (summary,) = records(out / 'summary.csv')
    assert summary['images'] == '1' and float(summary['unknown']) == 0.375
    (alert,) = records(out / 'retake.csv')
    assert alert['first_frame'] == '11' and alert['images'] == '0'
    png[..., 0] = 255
    assert cv2.imwrite(str(src / '000_forward_m.png'), png)
    with pytest.raises(ValueError, match='archived mask'):
        main(['--archive', str(src), '--out', str(tmp_path / 'bad')])


def test_viewer_opening_uses_supported_render_and_same_camera_limits(tmp_path):
    import cv2
    import json

    from recon.review.opening import opening_frame

    folder = tmp_path / 'scan'
    folder.mkdir()
    (tmp_path / 'scene').mkdir()
    r = np.eye(3)
    c = dict(frame_ids=[11, 12, 13], training_frame_ids=[11, 13], centers=[[0, 0, 0], [.01, 0, 0], [.1, 0, 0]],
             rotations_c2w=[np.diag([-1, 1, -1]).tolist(), r.tolist(), r.tolist()],
             recommended_max_distance=.15, recommended_max_angle_deg=15)
    scene = dict(capture_corridor=c)
    dump(tmp_path / 'scene/scene.json', scene)
    pose = np.eye(4)
    pose[0, 3] = .01
    np.savez(folder / '000_forward_e.npz', evidence=np.full((5, 4, 1), 255, np.uint8), pose=pose)
    table(folder / 'graded.csv', [dict(route='a', n=0, frame=12, seconds=0, mode='forward', graded=1, strict=1)])
    assert cv2.imwrite(str(folder / '000_forward.jpg'), np.random.default_rng(1).integers(0, 256, (16, 32, 3), np.uint8))
    out = tmp_path / 'result'
    main(['--archive', str(folder), '--viewer-scenes', str(tmp_path / 'scene'), '--out', str(out)])
    method, = json.loads((out / 'studio.json').read_text())['methods']
    assert method['opening_frame'] == 13 and (out / method['scene']).resolve() == tmp_path / 'scene'
    c['recommended_max_distance'] = .02
    assert opening_frame(folder, scene) is None
    c['centers'][1][1] = 1
    with pytest.raises(ValueError, match='不一致'):
        opening_frame(folder, scene)


@pytest.fixture
def run(tmp_path):
    import cv2

    root = tmp_path / 'run'
    cache = root / 'fuse/cache'
    for folder in (root / 'pose', root / 'train', cache):
        folder.mkdir(parents=True)
    ids = np.arange(10, 15)
    frames = []
    for i in ids:
        path = root / f'{i}.png'
        frames.append(dict(frame_id=int(i), path=str(path)))
        assert cv2.imwrite(str(path), np.full((32, 32, 3), 128, np.uint8))
    dump(root / 'prepare/manifest.json', dict(resolution=[32, 32], frames=frames))
    dump(root / 'prepare/selection.json', dict(train_indices=[0, 1, 2, 3], test_indices=[4]))
    dump(root / 'pose/report.json', {})
    K = np.array([[28.0, 0, 15.5], [0, 28.0, 15.5], [0, 0, 1.0]])
    np.savez(
        root / 'pose/cameras.npz',
        frame_ids=ids,
        timestamp_ns=ids * 1000,
        c2w=np.tile(np.eye(4), (5, 1, 1)),
        K=np.tile(K, (5, 1, 1)),
    )
    np.savez(root / 'train/train_visits.npz', frame_ids=ids[:4], visits=[1, 1, 1, 0])
    np.savez(cache / 'frames.npz', frame_ids=ids)
    np.save(cache / 'depth_m.npy', np.full((5, 32, 32), 2.0, np.float32))
    np.save(cache / 'good.npy', np.ones((5, 32, 32), bool))
    return root


def test_visits_and_cache_order_must_match_the_camera_split(run):
    data = cameras(run)
    assert data['train_indices'].tolist() == [0, 1, 2]
    np.savez(run / 'fuse/cache/frames.npz', frame_ids=data['frame_ids'][::-1])
    with pytest.raises(ValueError, match='order'):
        cached_inputs(run, data)
    np.savez(run / 'train/train_visits.npz', frame_ids=[10, 11, 14], visits=[1, 1, 1])
    with pytest.raises(ValueError, match='split'):
        cameras(run)
    dump(run / 'prepare/selection.json', dict(train_indices=[0, 1, 2, 4], test_indices=[-1]))
    with pytest.raises(ValueError, match='split'):
        cameras(run)


@pytest.mark.gpu
def test_new_scene_scan_uses_no_test_image_or_depth_as_support(run, tmp_path):
    import torch

    # One large Gaussian on a fronto-parallel plane; it is behind the reverse camera.
    splats = dict(
        means=torch.tensor([[0.0, 0.0, 2.0]]),
        scales=torch.zeros(1, 3),
        quats=torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
        opacities=torch.tensor([9.0]),
        sh0=torch.zeros(1, 1, 3),
        shN=torch.zeros(1, 15, 3),
    )
    config = dict(
        pose_opt=False, normalization_center=[0.0, 0.0, 0.0], meters_per_unit=1.0, torch_version=torch.__version__
    )
    torch.save(dict(config=config, splats=splats), run / 'train/final.pt')
    out = tmp_path / 'review'
    main(['--run', str(run), '--out', str(out)])
    rows = records(out / 'graded.csv')
    assert [row['mode'] for row in rows] == ['forward', 'side', 'turn', 'back']
    assert float(rows[0]['strict']) > 0 and float(rows[-1]['graded']) == 0
    # Change test RGB and Z completely. Neither may affect the masks.
    (run / '14.png').write_bytes(b'not an image')
    depth = np.load(run / 'fuse/cache/depth_m.npy', mmap_mode='r+')
    depth[-1] = np.nan
    depth.flush()
    again = tmp_path / 'repeat'
    main(['--run', str(run), '--modes', 'forward', '--out', str(again)])
    with np.load(out / '000_forward_e.npz') as a, np.load(again / '000_forward_e.npz') as b:
        np.testing.assert_array_equal(a['evidence'], b['evidence'])
    main(['--archive', str(out), '--out', str(tmp_path / 'replay')])
    assert (out / 'summary.csv').read_bytes() == (tmp_path / 'replay/summary.csv').read_bytes()
