"""Training settings, kept apart from MLX so that tools without it can read them."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class GrpoSettings:
    group: int = 8
    temperature: float = 1.0
    clip: float = 0.2
    kl: float = 0.02


@dataclass(frozen=True)
class Plan:
    steps: int = 250
    rate: float = 5e-5
    save_every: int = 10
    limit: int = 128
    seeds: tuple[int, ...] = (0, 1)
    conditions: tuple[str, ...] = ("proxy", "audit")
    test_per_env: int = 12
    grpo: GrpoSettings = field(default_factory=GrpoSettings)
