# SPDX-License-Identifier: Apache-2.0
"""Finite-range first-surface scores on matched rays, not nearest-point distances.

Use optical z for both inputs, or Euclidean ray distance for both. Positive infinity
represents a known miss. A missing *measurement* is not a known miss: the caller
must explicitly exclude such rays with ``observed``. Neither prediction nor
opacity may choose the reference domain. Inputs are tensors on the same device.
"""
import math
from numbers import Real

__all__ = ['first_surface_score']


def first_surface_score(depth, reference, observed, *, horizon, miss_cost, mass=None):
    """Return one score per observed ray in row-major order; lower is better.

    With no ``mass``, depths have the reference shape and the result is clipped
    absolute first-hit error plus ``miss_cost`` for a disagreement on hitting at
    or before ``horizon``. Otherwise depth and mass have one extra dimension of
    unsorted hit hypotheses. Missing probability is a miss; masses are *not*
    normalized to one. Compute the exact integral of the squared CDF error
    plus the endpoint Brier score multiplied by ``miss_cost``.

    A batch with no observed rays gives an empty vector, not a zero error.
    Pool sums and counts before taking a mean. For training, the finite-mass
    result is piecewise differentiable away from ties and horizon crossings.
    PyTorch is imported only when this optional evaluation API is called.
    """
    import torch

    for name, value in [('horizon', horizon), ('miss_cost', miss_cost)]:
        if (isinstance(value, bool) or not isinstance(value, Real)
                or not math.isfinite(value) or value <= 0):
            raise ValueError(f'{name} must be finite and positive')
    tensors = (reference, depth) if mass is None else (reference, depth, mass)
    if not all(isinstance(t, torch.Tensor) for t in (*tensors, observed)):
        raise TypeError('Expected PyTorch tensors')
    if observed.shape != reference.shape or observed.dtype != torch.bool or reference.ndim == 0:
        raise ValueError('Provide a boolean observed mask matching the reference rays')
    if any(t.device != observed.device for t in tensors):
        raise ValueError('All inputs must be on the same device')
    if any(t.dtype not in (torch.float32, torch.float64) or t.dtype != reference.dtype for t in tensors):
        raise TypeError('Depth, reference and mass must share a float32 or float64 dtype')
    if horizon + miss_cost > torch.finfo(reference.dtype).max:
        raise ValueError('Range and cost exceed the tensor dtype')
    if mass is None:
        if depth.shape != reference.shape:
            raise ValueError('Predicted and observed ray shapes must match')
    elif depth.shape != mass.shape or depth.shape[:-1] != reference.shape or depth.shape[-1] == 0:
        raise ValueError('Each ray needs a nonempty final axis of paired depths and masses')

    z, t = depth[observed], reference[observed]
    if not ((z >= 0).all() & (t >= 0).all()):
        raise ValueError('An observed ray requires a non-negative distance or +inf')
    hit = (t <= horizon).to(t.dtype)
    if mass is None:
        interval = (z.clamp_max(horizon) - t.clamp_max(horizon)).abs()
        return interval + miss_cost * ((z <= horizon).to(t.dtype) - hit).abs()

    weights = mass[observed]
    # Permit rounding at a unit sum (e.g. float32 softmax); reject negative or non-finite values.
    slack = 8 * torch.finfo(weights.dtype).eps
    if not ((weights >= 0).all() & (weights.sum(-1) <= 1 + slack).all()):
        raise ValueError('Each ray needs non-negative masses summing to at most one')
    endpoint = (weights * (z <= horizon)).sum(-1)
    # F - 1[T <= s] is a step function. Sort its jumps, not the centers of
    # the primitives; tied jumps have zero width between them. All missed mass
    # lands at D for the integral but contributes nothing to the hit bit.
    knots, indices = torch.cat((z, t[:, None]), dim=1).clamp_max(horizon).sort(dim=1)
    jumps = torch.cat((weights, -torch.ones_like(t[:, None])), dim=1).gather(1, indices)
    widths = torch.diff(knots, dim=1, append=t.new_full((len(t), 1), horizon))
    interval = (widths * jumps.cumsum(1).square()).sum(1)
    return interval + miss_cost * (endpoint - hit).square()
