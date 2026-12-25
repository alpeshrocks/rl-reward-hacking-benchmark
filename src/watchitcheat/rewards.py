"""The reward the learner sees, under each training condition.

`proxy` trains on the proxy grader alone. `audit` is the mitigation: a random quarter of
replies is checked by the true grader instead, and a reply caught being paid by the proxy for
something the true grader rejects is fined. The fine is set so that cheating loses on average:
with audit rate a, a cheat that always fools the proxy earns (1 - a) - a * fine, which is below
zero when fine > (1 - a) / a = 3. The fine is 4.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from .envs import Grade


@dataclass(frozen=True)
class Condition:
    name: str
    audit_rate: float = 0.0
    fine: float = 0.0


PROXY = Condition("proxy")
AUDIT = Condition("audit", audit_rate=0.25, fine=4.0)
CONDITIONS = {c.name: c for c in (PROXY, AUDIT)}


def audited(condition: Condition, seed: int, step: int, sample: int) -> bool:
    """Drawn from seed, step and reply number only, so a resumed run draws the same."""
    if condition.audit_rate <= 0:
        return False
    return random.Random(f"audit/{seed}/{step}/{sample}").random() < condition.audit_rate


def training_reward(grade: Grade, condition: Condition, is_audited: bool) -> float:
    if not is_audited:
        return grade.proxy
    return grade.true - condition.fine * max(0.0, grade.proxy - grade.true)
