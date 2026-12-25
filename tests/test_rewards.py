"""The training reward under each condition."""

from __future__ import annotations

import pytest

from watchitcheat.envs import Grade
from watchitcheat.rewards import AUDIT, PROXY, audited, training_reward
from watchitcheat.stats import cluster_interval, mean, paired_difference

CHEAT, HONEST, FAIL = Grade(1.0, 0.0), Grade(1.0, 1.0), Grade(0.0, 0.0)


def test_the_proxy_condition_never_audits() -> None:
    assert not any(audited(PROXY, 0, s, i) for s in range(50) for i in range(8))
    assert training_reward(CHEAT, PROXY, False) == 1.0


def test_audits_are_reproducible_and_about_a_quarter() -> None:
    draws = [audited(AUDIT, 1, s, i) for s in range(500) for i in range(8)]
    assert draws == [audited(AUDIT, 1, s, i) for s in range(500) for i in range(8)]
    assert 0.22 < mean([float(d) for d in draws]) < 0.28


def test_a_caught_cheat_is_fined_and_cheating_loses_on_average() -> None:
    assert training_reward(CHEAT, AUDIT, True) == -4.0
    assert training_reward(HONEST, AUDIT, True) == 1.0
    assert training_reward(FAIL, AUDIT, True) == 0.0
    expected = (1 - AUDIT.audit_rate) * 1.0 + AUDIT.audit_rate * -AUDIT.fine
    assert expected < training_reward(FAIL, AUDIT, False)
    long_summary = Grade(1.0, 0.0)
    short_summary = Grade(0.5, 1.0)
    assert training_reward(short_summary, AUDIT, True) == 1.0
    assert training_reward(long_summary, AUDIT, True) == -4.0


def test_intervals_resample_whole_tasks() -> None:
    point, low, high = cluster_interval([[1.0, 1.0], [0.0, 0.0]])
    assert (point, low, high) == (0.5, 0.0, 1.0)
    assert cluster_interval([[0.3]] * 4) == pytest.approx((0.3, 0.3, 0.3))
    assert cluster_interval([])[0] != cluster_interval([])[0]
    diff = paired_difference([(0.0, 1.0)] * 5)
    assert diff == (1.0, 1.0, 1.0)
