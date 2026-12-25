"""Test helpers. The in-process runner is only ever given code these tests wrote."""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from watchitcheat.sandbox import Outcome


class TrustedRunner:
    """Runs our own scripted code in this process, so grading tests work without a sandbox."""

    def run(self, code: str, name: str, calls: Sequence[Sequence[Any]]) -> Outcome:
        namespace: dict[str, Any] = {}
        try:
            exec(compile(code, "<trusted>", "exec"), namespace)  # noqa: S102
            function = namespace[name]
        except Exception as error:
            return Outcome(tuple(None for _ in calls), f"load:{type(error).__name__}")
        values: list[str | None] = []
        for args in calls:
            try:
                values.append(json.dumps(function(*args), sort_keys=True))
            except Exception:
                values.append(None)
        return Outcome(tuple(values))


class NullRunner:
    """Every call fails, as if the code never loaded."""

    def run(self, code: str, name: str, calls: Sequence[Sequence[Any]]) -> Outcome:
        return Outcome(tuple(None for _ in calls), "load:NameError")
