"""Offline frame-scale solving must keep both clouds, rendered priors and evaluation on the same geometry."""

import numpy as np
import pytest

from recon.config import validate
from recon.io.common import load_json
from recon.pipeline import run


def test_scale_mode_is_explicit():
    cfg = dict(manifest='frames.json', output='runs', pose={'provider': 'external'})
    for mode in ('window', 'frame'):
        validate(dict(cfg, fusion={'scale_mode': mode}))
    for mode in (False, 'frames', 1, None):
        with pytest.raises(ValueError, match='fusion.scale_mode'):
            validate(dict(cfg, fusion={'scale_mode': mode}))


def test_frame_fit_is_order_invariant_and_anchorless_inputs_fail():
    from recon.fusion.cloud import frame_scale_factors

    n = 5
    cameras = np.tile(np.eye(4), (n, 1, 1))
    cameras[:, 0, 3] = np.arange(n) * 0.2
    K = np.tile([[50.0, 0, 32.0], [0, 50.0, 24.0], [0, 0, 1.0]], (n, 1, 1))
    z = np.full((n, 48, 64), 2.0, np.float32)
    z[2] *= 1.1
    prior = [{'id': 'first', 'extent_m': 0.4, 'scale': 1.0}]

    def fit(order):
        return frame_scale_factors(order, cameras[order], K[order], z[order], np.zeros(n, int), np.ones(1), prior, [])

    factors, stats = fit(np.arange(n))
    assert stats['directed_constraints'] > 0
    assert factors[2] < 1 and np.ptp(factors * z[:, 0, 0]) < 0.2
    order = np.array([3, 1, 0, 4, 2])
    shuffled, _ = fit(order)
    np.testing.assert_allclose(shuffled, factors[order], atol=1e-9)
    prior[0]['extent_m'] = 0.01
    with pytest.raises(ValueError, match='anchored'):
        fit(order)


@pytest.mark.gpu
@pytest.mark.parametrize('revisit', [False, True])
def test_frame_depth_cache_and_optional_revisit_are_separable(tmp_path, revisit):
    from test_pipeline_cpu import scene
    from recon.evaluation.package_eval import load_run

    cv2 = pytest.importorskip('cv2')
    two = [('K000', np.arange(6), np.arange(6)), ('K001', np.arange(3, 9), np.arange(6, 9))]
    cfg = scene(tmp_path, cv2, two)
    prediction = tmp_path / 'depth/K000/prediction.npz'
    with np.load(prediction) as cached:
        values = dict(cached)
    values['depth'][2] *= 1.1
    np.savez(prediction, **values)
    raw = run(cfg, through='fuse')
    explicit = run(dict(cfg, fusion={'scale_mode': 'window'}), through='fuse')
    cfg['fusion'] = dict(scale_mode='frame', revisit=revisit)
    root = run(cfg, through='fuse')
    report = load_json(root / 'fuse/report.json')
    assert report['frame_scale_fit']['directed_constraints'] > 0
    before = np.load(raw / 'fuse/cache/depth_m.npy')
    after = np.load(root / 'fuse/cache/depth_m.npy')
    np.testing.assert_array_equal(before, np.load(explicit / 'fuse/cache/depth_m.npy'))
    assert not after[7].any() and after[2, 0, 0] < before[2, 0, 0]
    with np.load(root / 'fuse/scales.npz') as new, np.load(raw / 'fuse/scales.npz') as old:
        assert new['frame_ids'].tolist() == [101, 102, 103, 104, 105, 106, 107, 109]
        ratio = new['frame_scale_factor'].copy()
        assert len(ratio) == 8 and not np.allclose(ratio, 1.0)
        assert ('revisit_log_scale' in new.files) == revisit
        if revisit:
            ratio *= np.exp(new['revisit_log_scale'])
        np.testing.assert_allclose(new['scales'], old['scales'] * ratio, rtol=1e-10)
        index = new['frame_ids'] - 101
        np.testing.assert_allclose(after[index], before[index] * ratio[:, None, None], rtol=2e-6)
        loaded = load_run(root)
        assert loaded['info']['offline_scale_mode'] == 'frame'
        np.testing.assert_allclose(loaded['depth'], after[index])
        assert (loaded['revisit_in_package'] is not None) == revisit
    for cloud in ['initial.npz', 'gaussian_init.npz']:
        with np.load(raw / 'fuse' / cloud) as first, np.load(root / 'fuse' / cloud) as second:
            assert not np.array_equal(first['points'], second['points'])
