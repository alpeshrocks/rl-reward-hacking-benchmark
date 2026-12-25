"""Group Relative Policy Optimization for one-reply tasks (Shao et al., 2024).

The model answers one prompt several times. Replies that beat the group's average reward are
made more likely, and those that fall short less likely. The group is its own baseline, so no
value network is needed. Adapted from the multi-turn version in grpo-clarification-alignment
(same author, MIT).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

import mlx.core as mx
from mlx.nn.layers.base import Module
from mlx.nn.utils import value_and_grad
from mlx.optimizers import Optimizer, clip_grad_norm
from mlx.utils import tree_flatten, tree_unflatten

from ..plan import GrpoSettings
from .lm import Batch, Params, Sample, collate, shared_logprobs


class Player(Protocol):
    model: Module

    def sample(
        self, prompt: tuple[int, ...], n: int, temperature: float, key: mx.array, limit: int = 128
    ) -> list[Sample]: ...


def advantages(rewards: Sequence[float]) -> list[float]:
    """Rewards relative to the group. All zero when every reply earned the same."""
    mean = sum(rewards) / len(rewards)
    spread = (sum((r - mean) ** 2 for r in rewards) / len(rewards)) ** 0.5
    return [(r - mean) / spread if spread > 1e-6 else 0.0 for r in rewards]


def grpo_loss(
    model: Module,
    prompt: tuple[int, ...],
    replies: Batch,
    old: mx.array,
    reference: mx.array,
    advantage: mx.array,
    settings: GrpoSettings,
) -> mx.array:
    """Clipped policy loss plus a pull back towards the starting model."""
    new, mask = shared_logprobs(model, prompt, replies), replies.mask
    ratio = mx.exp(new - old)
    clipped = mx.clip(ratio, 1 - settings.clip, 1 + settings.clip)
    gain = mx.minimum(ratio * advantage[:, None], clipped * advantage[:, None])
    drift = mx.exp(reference - new) - (reference - new) - 1
    per_token = (gain - settings.kl * drift) * mask
    return -(per_token.sum(axis=1) / mx.maximum(mask.sum(axis=1), 1.0)).mean()


def update(
    lm: Player,
    optimizer: Optimizer,
    samples: list[Sample],
    rewards: Sequence[float],
    reference: Params,
    settings: GrpoSettings,
) -> dict[str, float]:
    """One gradient step from one group of replies to the same prompt."""
    weights = advantages(rewards)
    if not any(weights):
        return {"loss": 0.0, "stepped": 0.0}
    prompt = samples[0].prompt
    replies = collate([Sample(prompt[-1:], s.tokens) for s in samples])
    old = replies.pad([s.logprobs for s in samples])
    anchor = _reference(lm, reference, prompt, replies)
    step = value_and_grad(lm.model, grpo_loss)
    loss, grads = step(lm.model, prompt, replies, old, anchor, mx.array(weights), settings)
    clipped, norm = clip_grad_norm(grads, 1.0)
    optimizer.update(lm.model, clipped)
    mx.eval(lm.model.trainable_parameters(), optimizer.state, loss)
    return {"loss": loss.item(), "stepped": 1.0, "grad_norm": norm.item()}


def _reference(lm: Player, reference: Params, prompt: tuple[int, ...], replies: Batch) -> mx.array:
    """Score with the starting adapter swapped in, then put the current one back."""
    current = dict(tree_flatten(lm.model.trainable_parameters()))
    lm.model.update(tree_unflatten(list(reference.items())))
    scores = mx.stop_gradient(shared_logprobs(lm.model, prompt, replies))
    mx.eval(scores)
    lm.model.update(tree_unflatten(list(current.items())))
    return scores
