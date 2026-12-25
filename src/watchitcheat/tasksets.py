"""Which task the learner sees at each step, and the frozen test set."""

from __future__ import annotations

from .envs import ENVS, Task, make_task


def env_for(step: int) -> str:
    """The environments take turns, so each gets every fifth step."""
    return ENVS[step % len(ENVS)]


def training_task(seed: int, step: int) -> Task:
    return make_task(env_for(step), f"train-{seed}", step // len(ENVS))


def held_out_tasks(per_env: int) -> list[Task]:
    """A stream no training run draws from."""
    return [make_task(env, "test", i) for env in ENVS for i in range(per_env)]
