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


def test_train_stage_resumes_from_its_checkpoint(tmp_path, monkeypatch):
    import phone_scene
    import recon.depth.backends as backends
    import recon.gaussian.train as training
    from recon.pipeline import run

    video = phone_scene.write_video(tmp_path)
    cache = phone_scene.write_depth_cache(tmp_path / 'depth')
    monkeypatch.setattr(backends, 'infer_windows', lambda manifest, settings, folder: phone_scene.write_depth_cache(folder))

    def config(name):
        cfg = phone_scene.config(tmp_path, video, cache)
        cfg['output'] = str(tmp_path / name)
        cfg['train'].update(steps=600, checkpoint_every=200, loader_workers=2)
        return cfg

    whole = run(config('whole'), through='train')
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
    monkeypatch.setattr(training, 'render', render)
    resumed = run(config('resumed'), through='train')
    stats = json.loads((resumed / 'train/train_stats.json').read_text())
    assert stats['resumed_from_step'] == 400 and stats['completed_steps'] == 600
    assert not (resumed / 'train/checkpoint.pt').exists()
    assert 'checkpoint.pt' not in json.loads((resumed / 'train/complete.json').read_text())['outputs']
    # The same frames in the same order; the splats differ only by GPU summation order.
    with np.load(whole / 'train/train_visits.npz') as a, np.load(resumed / 'train/train_visits.npz') as b:
        np.testing.assert_array_equal(a['visits'], b['visits'])
    one = torch.load(whole / 'train/final.pt', map_location='cpu', weights_only=False)['splats']
    two = torch.load(resumed / 'train/final.pt', map_location='cpu', weights_only=False)['splats']
    assert abs(len(one['means']) - len(two['means'])) <= 0.02 * len(one['means'])
    last = json.loads((whole / 'train/progress.json').read_text())  # the last row written, step 500
    again = json.loads((resumed / 'train/progress.json').read_text())
    assert last['step'] == again['step'] == 500
    assert abs(last['rgb_loss'] - again['rgb_loss']) < 0.1 * last['rgb_loss']
