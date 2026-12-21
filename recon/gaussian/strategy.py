# SPDX-License-Identifier: Apache-2.0
# Callback ordering adapted from gsplat DefaultStrategy (Apache-2.0).
# Copyright 2023-2026 the Regents of the University of California,
# Nerfstudio Team and contributors. See licenses/gsplat-APACHE-2.0.txt.
"""Explicit reference scheduling around gsplat's numerical primitives.

Public 1.5.2 resets at zero; public 1.5.3 has a chained bitwise comparison that
never resets. The reference uses positive multiples of reset_every, before
refine_stop_iter. Keep the entire callback order explicit rather than delegate
to either version's conditional.
"""

from dataclasses import dataclass
from typing import Optional
import torch
from gsplat.strategy import DefaultStrategy
from gsplat.strategy.ops import reset_opa


@dataclass
class BaselineStrategy(DefaultStrategy):
    reset_at_zero: bool = False
    max_gaussians: Optional[int] = None

    @torch.no_grad()
    def _grow_gs(self, params, optimizers, state, step):
        """Limit additions, not the initial cloud or the number of already trained points."""
        if self.max_gaussians is not None:
            if self.refine_scale2d_stop_iter > 0 or self.grow_grad2d < 0:
                raise ValueError('A Gaussian budget requires gradient-only growth with a non-negative threshold')
            n = len(params['means'])
            free = self.max_gaussians - n
            if free <= 0:
                return 0, 0
            if free < n:
                # A duplicate and a binary split each add one net point. The two masks are disjoint.
                # The parent still applies its threshold and updates all parameters and Adam moments.
                grad = state['grad2d']
                score = grad / state['count'].clamp_min(1)
                if (score > self.grow_grad2d).sum().item() > free:
                    eligible = score.masked_fill(~(score > self.grow_grad2d), -torch.inf)
                    selected = torch.topk(eligible, free, sorted=False).indices
                    keep = torch.zeros_like(score, dtype=torch.bool)
                    keep[selected] = True
                    grad.masked_fill_(~keep, 0.)  # reset by step_post_backward immediately after refinement
        return super()._grow_gs(params, optimizers, state, step)

    def step_post_backward(self, params, optimizers, state, step, info, packed=False):
        if step >= self.refine_stop_iter:
            return
        self._update_state(params, state, info, packed=packed)
        refine = (
            step > self.refine_start_iter
            and step % self.refine_every == 0
            and step % self.reset_every >= self.pause_refine_after_reset
        )
        if refine:
            duplicated, split = self._grow_gs(params, optimizers, state, step)
            pruned = self._prune_gs(params, optimizers, state, step)
            for key in ('grad2d', 'count'):
                state[key].zero_()
            if self.refine_scale2d_stop_iter > 0:
                state['radii'].zero_()
            torch.cuda.empty_cache()
            if self.verbose:
                print(f'Step {step}: duplicate={duplicated}, split={split}, prune={pruned}', flush=True)
        if (step > 0 or self.reset_at_zero) and step % self.reset_every == 0:
            reset_opa(params=params, optimizers=optimizers, state=state, value=2 * self.prune_opa)
