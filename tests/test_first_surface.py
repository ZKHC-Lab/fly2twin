# SPDX-License-Identifier: Apache-2.0
"""First-hit CDF errors preserve the reference domain, including misses."""
import pytest

from recon.evaluation.first_surface import first_surface_score

pytestmark = pytest.mark.gpu


def _tensor(values):
    import torch

    return torch.tensor(values, device='cuda', dtype=torch.float64)


def _score(z, t, mask, mass=None):
    return first_surface_score(z, t, mask, horizon=4., miss_cost=.25, mass=mass)


def test_known_miss_is_not_unknown_or_hit_at_horizon():
    import torch

    inf = float('inf')
    z = _tensor([[2.7, inf, 4.], [float('nan'), 1., 9.]])
    t = _tensor([[3., 4., inf], [-1., inf, inf]])
    observed = t >= 0
    expected = _tensor([.3, .25, .25, 3.25, 0])
    torch.testing.assert_close(_score(z, t, observed), expected)
    torch.testing.assert_close(_score(z[..., None], t, observed, torch.ones_like(z[..., None])), expected)
    assert _score(z, t, torch.zeros_like(observed)).shape == (0,)
    assert _score(z[..., None], t, torch.zeros_like(observed), z[..., None]).shape == (0,)


def test_no_surface_at_the_mean_and_no_renormalization():
    import torch

    z = _tensor([[3., 1.], [2., 2.], [2., 2.], [2., 2.], [5., 6.]])
    w = _tensor([[.5, .5], [.2, .8], [.25, .25], [0., 0.], [.4, .6]])
    t = _tensor([2., 2., 2., 2., 2.])
    y = _score(z, t, t > 0, w)
    # Half the mass at 1 and half at 3 has mean 2 but the CDF is wrong on two intervals.
    torch.testing.assert_close(y, _tensor([.5, 0., .5625, 2.25, 2.25]))
    torch.testing.assert_close(y, _score(z.flip(1), t, t > 0, w.flip(1)))


def test_fractional_scores_and_gradients_against_direct_integration():
    import torch

    z = _tensor([[3.2, .9, 1.6], [.2, 5., 1.]]).requires_grad_()
    w = _tensor([[.2, .1, .3], [.2, .2, .1]]).requires_grad_()
    t = _tensor([1.8, float('inf')])
    fn = lambda d, p: _score(d, t, t > 0, p)
    # Midpoints of 40 strips integrate these piecewise constant CDFs exactly.
    s = (torch.arange(40, device='cuda', dtype=z.dtype) + .5) / 10
    cdf = (w[..., None] * (z[..., None] <= s)).sum(1)
    area = ((cdf - (t[:, None] <= s).double()) ** 2).sum(1) / 10
    bit = ((w * (z <= 4)).sum(1) - (t <= 4).double()).square() * .25
    torch.testing.assert_close(fn(z, w), area + bit)
    assert torch.autograd.gradcheck(fn, (z, w), eps=1e-6, atol=1e-6)


@pytest.mark.parametrize('bad', [-1., float('nan'), float('-inf')])
def test_invalid_data_never_decides_its_own_mask(bad):
    import torch

    t = _tensor([1., 2.]); z = _tensor([bad, 2.]); ok = t > 0
    with pytest.raises(ValueError, match='distance'):
        _score(z, t, ok)
    with pytest.raises(ValueError, match='distance'):
        _score(t, z, ok)
    with pytest.raises(ValueError, match='masses'):
        _score(t[:, None], t, ok, z[:, None])
    with pytest.raises(ValueError, match='masses'):
        _score(t[:, None], t, ok, t[:, None])
    with pytest.raises(ValueError, match='mask'):
        _score(t, t, ok.float())
    with pytest.raises(ValueError, match='axis'):
        _score(t[:, None], t, ok, torch.ones_like(t))
    with pytest.raises(ValueError, match='horizon'):
        first_surface_score(t, t, ok, horizon=bad, miss_cost=.25)
    with pytest.raises(ValueError, match='miss_cost'):
        first_surface_score(t, t, ok, horizon=4., miss_cost=0.)
