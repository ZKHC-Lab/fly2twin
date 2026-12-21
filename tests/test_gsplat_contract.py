"""Guard reset-at-zero and never-reset regressions in public gsplat releases."""

import pytest


def test_training_budget_validation():
    from recon.config import validate

    for n in (0, -1, 3, True, 100.5, '20000'):
        with pytest.raises(ValueError, match='train.max_gaussians'):
            validate(dict(manifest='example', output='run', train=dict(max_gaussians=n)))
    validate(dict(manifest='example', output='run', train=dict(max_gaussians=1000000)))


def test_budget_cannot_silently_delete_initial_points(tmp_path):
    from recon.gaussian.train import train

    data = dict(train_indices=[0], points=[None] * 10)
    with pytest.raises(ValueError, match='initial'):
        train(data, tmp_path, None, None, dict(max_gaussians=9))


@pytest.mark.gpu
def test_budget_preserves_top_gradient_split_and_duplicate_with_optimizer_state():
    import numpy as np
    import torch
    from recon.gaussian.render import initialize
    from recon.gaussian.strategy import BaselineStrategy

    means = np.eye(8, 3, dtype=np.float32)
    means[:, 0] = np.arange(8)
    params, optimizers = initialize(means, np.zeros_like(means), 1.)
    for optimizer in optimizers.values():
        param = optimizer.param_groups[0]['params'][0]
        param.grad = torch.zeros_like(param)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
    with torch.no_grad():
        params['scales'].fill_(-9.)
        params['scales'][4].fill_(-2.)  # large, splits instead of duplicating
    strategy = BaselineStrategy(max_gaussians=10)
    state = strategy.initialize_state(scene_scale=1.)
    state['grad2d'] = torch.tensor([20., 1., 4., 1., 3., 1., 1., 1.], device='cuda')
    state['count'] = torch.tensor([20., 1., 1., 1., 1., 1., 1., 1.], device='cuda')
    # Highest average gradients are points 2 and 4; the highest unnormalised one is point 0.
    assert strategy._grow_gs(params, optimizers, state, 600) == (1, 1)
    assert (params['means'][:, 0] == 2.).sum().item() == 2
    assert (params['means'][:, 0] == 0.).sum().item() == 1
    for name, param in params.items():
        assert len(param) == 10
        assert optimizers[name].state[param]['exp_avg'].shape == param.shape
    assert strategy._grow_gs(params, optimizers, state, 700) == (0, 0)


def test_no_step_zero_opacity_reset(monkeypatch):
    pytest.importorskip('gsplat')
    import recon.gaussian.strategy as module

    strategy = module.BaselineStrategy()
    calls = []
    monkeypatch.setattr(strategy, '_update_state', lambda *a, **kw: None)
    monkeypatch.setattr(module, 'reset_opa', lambda **kw: calls.append(kw))
    strategy.step_post_backward({}, {}, {}, 0, {})
    assert not calls, 'Baseline must not reset opacity at step zero, regardless of dependency version'


def test_positive_reset_intervals_and_callback_order(monkeypatch):
    torch = pytest.importorskip('torch')
    import recon.gaussian.strategy as module

    strategy = module.BaselineStrategy()
    events = []
    monkeypatch.setattr(strategy, '_update_state', lambda *a, **kw: events.append('update'))
    monkeypatch.setattr(strategy, '_grow_gs', lambda *a, **kw: events.append('grow') or (0, 0))
    monkeypatch.setattr(strategy, '_prune_gs', lambda *a, **kw: events.append('prune') or 0)
    monkeypatch.setattr(module, 'reset_opa', lambda **kw: events.append(('reset', kw['value'])))
    monkeypatch.setattr(torch.cuda, 'empty_cache', lambda: None)
    state = {'grad2d': torch.ones(1), 'count': torch.ones(1)}
    strategy.step_post_backward({}, {}, state, 3000, {})
    assert events == ['update', 'grow', 'prune', ('reset', 0.01)]
    assert not state['count'].any() and not state['grad2d'].any()
    events.clear()
    strategy.step_post_backward({}, {}, state, 6000, {})
    assert events == ['update', 'grow', 'prune', ('reset', 0.01)]
    events.clear()
    strategy.step_post_backward({}, {}, state, 15000, {})
    assert events == []


def test_reset_replaces_actual_opacity_and_optimizer_parameter(monkeypatch):
    torch = pytest.importorskip('torch')
    from recon.gaussian.strategy import BaselineStrategy

    strategy = BaselineStrategy()
    monkeypatch.setattr(strategy, '_update_state', lambda *a, **kw: None)
    monkeypatch.setattr(strategy, '_grow_gs', lambda *a, **kw: (0, 0))
    monkeypatch.setattr(strategy, '_prune_gs', lambda *a, **kw: 0)
    monkeypatch.setattr(torch.cuda, 'empty_cache', lambda: None)
    params = {'opacities': torch.nn.Parameter(torch.logit(torch.tensor([0.5, 0.02, 0.005])))}
    optimizers = {'opacities': torch.optim.Adam([params['opacities']], lr=0.05)}
    state = {'grad2d': torch.zeros(3), 'count': torch.zeros(3)}
    strategy.step_post_backward(params, optimizers, state, 3000, {})
    torch.testing.assert_close(params['opacities'].sigmoid(), torch.tensor([0.01, 0.01, 0.005]))
    assert optimizers['opacities'].param_groups[0]['params'][0] is params['opacities']
