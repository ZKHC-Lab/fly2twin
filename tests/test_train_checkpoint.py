"""A train stage that stops part way continues from its checkpoint (needs CUDA and gsplat)."""

import json

import numpy as np
import pytest

torch = pytest.importorskip('torch')
pytest.importorskip('gsplat')
pytest.importorskip('cv2')
pytest.importorskip('pycolmap')
if not torch.cuda.is_available():
    pytest.skip('CUDA required for Gaussian training', allow_module_level=True)
pytestmark = pytest.mark.gpu  # training runs on the GPU: the gate's GPU line, where a skip fails


def test_train_stage_resumes_from_its_checkpoint(tmp_path, monkeypatch):
    import phone_scene
    import recon.depth.backends as backends
    import recon.gaussian.train as training
    from recon.pipeline import run

    video = phone_scene.write_video(tmp_path)
    cache = phone_scene.write_depth_cache(tmp_path / 'depth')
    monkeypatch.setattr(backends, 'infer_windows', lambda manifest, settings, folder, *, require_overlap: phone_scene.write_depth_cache(folder))

    def config(name):
        cfg = phone_scene.config(tmp_path, video, cache)
        cfg['output'] = str(tmp_path / name)
        cfg['train'].update(steps=600, checkpoint_every=200, loader_workers=2)
        if name == 'resumed':
            cfg['train']['debug_save_every'] = 150
        return cfg

    whole = run(config('whole'), through='train')
    assert not (whole / 'train/debug').exists()
    render, calls = training.render, [0]

    def failing(*args, **kwargs):
        calls[0] += 1
        if calls[0] == 501:
            raise RuntimeError('simulated crash at step 500')
        return render(*args, **kwargs)

    monkeypatch.setattr(training, 'render', failing)
    with pytest.raises(RuntimeError, match='simulated crash'):
        run(config('resumed'), through='train')
    stopped = next((tmp_path / 'resumed').glob('*/train'))
    saved = torch.load(stopped / 'checkpoint.pt', map_location='cpu', weights_only=False)
    assert saved['step'] == 400 and not (stopped / 'complete.json').exists()
    assert (stopped / 'debug/step_000450.pt').exists()
    monkeypatch.setattr(training, 'render', render)
    resumed = run(config('resumed'), through='train')
    stats = json.loads((resumed / 'train/train_stats.json').read_text())
    assert stats['resumed_from_step'] == 400 and stats['completed_steps'] == 600
    assert not (resumed / 'train/checkpoint.pt').exists()
    assert 'checkpoint.pt' not in json.loads((resumed / 'train/complete.json').read_text())['outputs']
    assert sorted(p.name for p in (resumed / 'train/debug').iterdir()) == [f'step_{i:06d}.pt' for i in (150, 300, 450)]
    snapshot = torch.load(resumed / 'train/debug/step_000450.pt', map_location='cpu', weights_only=False)
    assert snapshot['stats']['completed_steps'] == 450 and snapshot['stats']['resumed_from_step'] == 400
    assert set(snapshot) == {'splats', 'pose', 'affine', 'config', 'stats'}
    assert len(snapshot['splats']['means']) == snapshot['stats']['final_gaussians']
    # The same frames in the same order; the splats differ only by GPU summation order.
    with np.load(whole / 'train/train_visits.npz') as a, np.load(resumed / 'train/train_visits.npz') as b:
        np.testing.assert_array_equal(a['visits'], b['visits'])
    one = torch.load(whole / 'train/final.pt', map_location='cpu', weights_only=False)['splats']
    two = torch.load(resumed / 'train/final.pt', map_location='cpu', weights_only=False)['splats']
    assert abs(len(one['means']) - len(two['means'])) <= 0.02 * len(one['means'])
    last = json.loads((whole / 'train/progress.json').read_text())  # the last row written, step 500
    again = json.loads((resumed / 'train/progress.json').read_text())
    assert last['step'] == again['step'] == 500
    # One step's loss of two GPU runs that differ only in summation order: measured 2026-12-03 over 6 pairs of runs,
    # 0.2-10.4% apart (the whole run's own loss at step 500 ranged 0.027-0.032 between runs). 10% failed once in 6.
    assert abs(last['rgb_loss'] - again['rgb_loss']) < 0.25 * last['rgb_loss']


def test_frames_cached_on_the_gpu_are_the_loaders(tmp_path, monkeypatch):
    """train.gpu_cache_gb: from the second epoch the frames and depth priors come from the GPU, unchanged."""
    import phone_scene
    import recon.depth.backends as backends
    import recon.gaussian.train as training
    from recon.pipeline import run

    video = phone_scene.write_video(tmp_path)
    cache = phone_scene.write_depth_cache(tmp_path / 'depth')
    monkeypatch.setattr(backends, 'infer_windows', lambda manifest, settings, folder, *, require_overlap: phone_scene.write_depth_cache(folder))
    seen = []
    l1 = training.F.l1_loss
    monkeypatch.setattr(training.F, 'l1_loss', lambda rgb, target: seen.append(('rgb', float(target.double().sum()))) or l1(rgb, target))
    losses = {k: (lambda f: lambda r, d, m: seen.append(('depth', float(d[m].double().sum()))) or f(r, d, m))(f) for k, f in training.DEPTH_LOSSES.items()}
    monkeypatch.setattr(training, 'DEPTH_LOSSES', losses)
    runs = {}
    for name, gb in (('off', 0), ('on', 1)):
        cfg = phone_scene.config(tmp_path, video, cache)
        cfg['output'] = str(tmp_path / name)
        cfg['train'].update(steps=120, checkpoint_every=0, loader_workers=2, gpu_cache_gb=gb, debug_save_every=60)
        seen.clear()
        root = run(cfg, through='train')
        assert (root / 'train/debug/step_000060.pt').exists() and not (root / 'train/debug/step_000120.pt').exists()
        runs[name] = list(seen)
        stats = json.loads((root / 'train/train_stats.json').read_text())
        assert stats['gpu_cache_gb'] == gb and (stats['gpu_cached_frames'] > 0) == (gb > 0)
        assert 'gpu_cache_gb' not in json.dumps(json.loads((root / 'train/config.json').read_text()))  # not part of resume
    assert len(runs['on']) >= 120 and runs['on'] == runs['off']
