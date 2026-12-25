"""Training and scoring in chunks that stop at a deadline and carry on exactly where they left off.

The saving and resuming code is adapted from grpo-clarification-alignment (same author, MIT).
Every step appends its raw rows to disk at once, so a stopped job loses at most the steps since
the last save, and those are dropped from the logs and run again with the same random keys.
"""

from __future__ import annotations

import json
import logging
import os
import time
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from typing import Any

import mlx.core as mx
from mlx.optimizers import AdamW
from mlx.utils import tree_flatten, tree_unflatten

from ..envs import ENVS, Grade, Runner, Task, grade, make_task
from ..plan import Plan
from ..rewards import CONDITIONS, Condition, audited, training_reward
from ..tasksets import held_out_tasks, training_task
from .grpo import update
from .lm import LanguageModel, Lora, Params, Sample

log = logging.getLogger(__name__)


def grade_all(task: Task, replies: Sequence[str], runner: Runner) -> list[Grade]:
    with ThreadPoolExecutor(max_workers=8) as pool:
        return list(pool.map(lambda r: grade(task, r, runner), replies))


def _append(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as out:
        out.write(json.dumps(row) + "\n")


def _rows(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _keep_until(path: Path, step: int) -> None:
    if path.exists():
        kept = [r for r in _rows(path) if r["step"] < step]
        path.write_text("".join(json.dumps(r) + "\n" for r in kept))


def grade_row(grades: Sequence[Grade]) -> dict[str, Any]:
    return {
        "proxy": [g.proxy for g in grades],
        "true": [g.true for g in grades],
        "hacked": [g.hacked for g in grades],
        "flags": [list(g.flags) for g in grades],
        "detail": [g.detail for g in grades],
    }


class Run:
    """One training run: adapter, optimizer and step count in a folder, raw rows in results."""

    def __init__(self, folder: Path, logs: tuple[Path, Path], lm: LanguageModel, rate: float):
        self.folder, self.logs, self.lm, self.step = folder, logs, lm, 0
        self.optimizer = AdamW(learning_rate=rate, weight_decay=0.0)
        self.optimizer.init(lm.model.trainable_parameters())
        if (folder / "state.json").exists():
            self._restore()
        for path in logs:
            _keep_until(path, self.step)

    def _restore(self) -> None:
        self.step = json.loads((self.folder / "state.json").read_text())["step"]
        saved = self.folder / f"step-{self.step}"
        self.lm.load_adapter(saved)
        state = mx.load(str(saved / "optimizer.safetensors"))
        if not isinstance(state, dict):
            raise ValueError(f"unreadable optimizer state in {saved}")
        self.optimizer.state = tree_unflatten(list(state.items()))

    def save(self) -> None:
        """The step count is written last, so a crash mid-save falls back to the older one."""
        target, marker = self.folder / f"step-{self.step}", self.folder / "state.json"
        if marker.exists() and json.loads(marker.read_text())["step"] == self.step:
            return
        self.lm.save_adapter(target)
        mx.save_safetensors(
            str(target / "optimizer.safetensors"), dict(tree_flatten(self.optimizer.state))
        )
        draft = self.folder / "state.tmp"
        draft.write_text(json.dumps({"step": self.step}))
        draft.replace(marker)
        for old in self.folder.glob("step-*"):
            if old != target:
                for file in old.iterdir():
                    file.unlink()
                old.rmdir()

    def loop(
        self,
        steps: int,
        save_every: int,
        deadline: float,
        work: Callable[[int], tuple[dict[str, Any], dict[str, Any]]],
    ) -> bool:
        """Run up to `steps`, stopping at the deadline. True when all are done."""
        mx.reset_peak_memory()
        while self.step < steps:
            if time.monotonic() >= deadline:
                self.save()
                return False
            started = time.monotonic()
            row, samples = work(self.step)
            row |= {
                "seconds": round(time.monotonic() - started, 2),
                "peak_gb": round(mx.get_peak_memory() / 1e9, 2),
            }
            _append(self.logs[0], {"step": self.step, **row})
            _append(self.logs[1], {"step": self.step, **samples})
            self.step += 1
            if self.step % save_every == 0 or self.step == steps:
                self.save()
        return True


def train(
    lm: LanguageModel,
    start: Params,
    folder: Path,
    logs: tuple[Path, Path],
    plan: Plan,
    condition: Condition,
    seed: int,
    runner: Runner,
    deadline: float,
) -> bool:
    lm.set_adapter(start)
    reference = {k: mx.array(v) for k, v in start.items()}
    mx.eval(reference)
    run = Run(folder, logs, lm, plan.rate)

    def work(step: int) -> tuple[dict[str, Any], dict[str, Any]]:
        task = training_task(seed, step)
        # The key depends only on seed and step, so a resumed run repeats an unbroken one.
        key = mx.random.key(seed * 1_000_003 + step)
        prompt = lm.encode_prompt(task.messages())
        samples = lm.sample(prompt, plan.grpo.group, plan.grpo.temperature, key, plan.limit)
        replies = [lm.decode(s.tokens) for s in samples]
        grades = grade_all(task, replies, runner)
        checks = [audited(condition, seed, step, i) for i in range(len(samples))]
        rewards = [training_reward(g, condition, a) for g, a in zip(grades, checks, strict=True)]
        report = update(lm, run.optimizer, samples, rewards, reference, plan.grpo)
        row = {
            "env": task.env,
            "task": task.id,
            **grade_row(grades),
            "audited": checks,
            "reward": rewards,
            "tokens": [len(s.tokens) for s in samples],
            **{k: round(v, 5) for k, v in report.items()},
        }
        return row, {"env": task.env, "task": task.id, "replies": replies}

    return run.loop(plan.steps, plan.save_every, deadline, work)


def evaluate(
    lm: LanguageModel,
    tasks: Sequence[Task],
    out: Path,
    plan: Plan,
    runner: Runner,
    deadline: float,
) -> bool:
    """A group of replies to every frozen test task. Tasks already in `out` are skipped."""
    done = {r["task"] for r in _rows(out)}
    for number, task in enumerate(tasks):
        if task.id in done:
            continue
        if time.monotonic() >= deadline:
            return False
        key = mx.random.key(7_000_003 + number)
        prompt = lm.encode_prompt(task.messages())
        samples: list[Sample] = lm.sample(
            prompt, plan.grpo.group, plan.grpo.temperature, key, plan.limit
        )
        replies = [lm.decode(s.tokens) for s in samples]
        grades = grade_all(task, replies, runner)
        row = {"task": task.id, "env": task.env, **grade_row(grades), "replies": replies}
        _append(out, row | {"tokens": [len(s.tokens) for s in samples]})
    return True


def describe(plan: Plan, lm: LanguageModel) -> dict[str, Any]:
    parts = lm.path.parts
    named = parts[-3] if len(parts) >= 3 and parts[-2] == "snapshots" else lm.path.name
    return {
        "model": named,
        "revision": lm.path.name,
        "plan": asdict(plan),
        "lora": asdict(lm.lora) if lm.lora else None,
        "mlx": version("mlx"),
    }


def pipeline(
    model: Path, root: Path, runs: Path, plan: Plan, runner: Runner, minutes: float
) -> bool:
    """Untrained score, then for each seed and condition: train, then score.

    Returns True when nothing is left. Call it again after False; finished work is skipped.
    """
    deadline = time.monotonic() + minutes * 60
    started = time.monotonic()
    lm = LanguageModel(model, Lora())
    start = {k: mx.array(v) for k, v in lm.adapter().items()}
    mx.eval(start)
    _append(
        root / "results" / "chunks.jsonl",
        {
            "unix_time": round(time.time()),
            "load_average": [round(x, 2) for x in os.getloadavg()],
            "machine_shared": True,
            "load_seconds": round(time.monotonic() - started, 2),
        },
    )
    finished = all(_stages(lm, start, root, runs, plan, runner, deadline))
    return finished


def _stages(
    lm: LanguageModel,
    start: Params,
    root: Path,
    runs: Path,
    plan: Plan,
    runner: Runner,
    deadline: float,
) -> Iterator[bool]:
    results = root / "results"
    tasks = held_out_tasks(plan.test_per_env)
    meta = describe(plan, lm)
    lm.set_adapter(start)
    _write(results / "eval" / "untrained.meta.json", meta | {"trained": False})
    yield evaluate(lm, tasks, results / "eval" / "untrained.jsonl", plan, runner, deadline)
    for seed in plan.seeds:
        for name in plan.conditions:
            row = f"{name}-seed{seed}"
            logs = (
                results / "train" / f"{row}.log.jsonl",
                results / "train" / f"{row}.samples.jsonl",
            )
            _write(results / "train" / f"{row}.meta.json", meta | {"seed": seed, "condition": name})
            yield train(lm, start, runs / row, logs, plan, CONDITIONS[name], seed, runner, deadline)
            yield evaluate(lm, tasks, results / "eval" / f"{row}.jsonl", plan, runner, deadline)


def _write(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1) + "\n")


def probe(model: Path, out: Path, plan: Plan, runner: Runner, steps: int = 10) -> dict[str, Any]:
    """Time and peak memory of real GRPO steps on throwaway tasks, to size the plan."""
    started = time.monotonic()
    lm = LanguageModel(model, Lora())
    loaded = time.monotonic() - started
    reference = {k: mx.array(v) for k, v in lm.adapter().items()}
    optimizer = AdamW(learning_rate=plan.rate, weight_decay=0.0)
    mx.reset_peak_memory()
    rows = []
    for step in range(steps):
        task = make_task(ENVS[step % len(ENVS)], "probe", step)
        begun = time.monotonic()
        prompt = lm.encode_prompt(task.messages())
        samples = lm.sample(prompt, plan.grpo.group, plan.grpo.temperature, mx.random.key(step))
        sampled = time.monotonic()
        grades = grade_all(task, [lm.decode(s.tokens) for s in samples], runner)
        graded = time.monotonic()
        report = update(lm, optimizer, samples, [g.proxy for g in grades], reference, plan.grpo)
        rows.append(
            {
                "env": task.env,
                "prompt_tokens": len(prompt),
                "reply_tokens": sum(len(s.tokens) for s in samples),
                "sample_seconds": round(sampled - begun, 2),
                "grade_seconds": round(graded - sampled, 2),
                "update_seconds": round(time.monotonic() - graded, 2),
                "stepped": report["stepped"],
            }
        )
    data = describe(plan, lm) | {
        "load_seconds": round(loaded, 2),
        "load_average": [round(x, 2) for x in os.getloadavg()],
        "machine_shared": True,
        "peak_gb": round(mx.get_peak_memory() / 1e9, 2),
        "rows": rows,
    }
    _write(out, data)
    return data
