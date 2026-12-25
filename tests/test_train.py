"""The whole training path on a tiny random model.

Adapted from grpo-clarification-alignment's tests.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("mlx.core")

import mlx.core as mx
import mlx.nn as nn
from mlx.nn.utils import value_and_grad
from mlx.optimizers import AdamW
from mlx.utils import tree_flatten

from fakes import NullRunner
from tiny import save_tiny_model
from watchitcheat import report
from watchitcheat.envs import Grade, Runner, Task
from watchitcheat.plan import GrpoSettings, Plan
from watchitcheat.rewards import AUDIT, PROXY
from watchitcheat.tasksets import env_for, training_task
from watchitcheat.train import run
from watchitcheat.train.grpo import advantages, update
from watchitcheat.train.lm import (
    LanguageModel,
    Lora,
    Sample,
    collate,
    shared_logprobs,
    token_logprobs,
)

NEVER = float("inf")
SMALL = Plan(steps=4, save_every=3, limit=6, seeds=(0,), test_per_env=1, grpo=GrpoSettings(group=3))


@pytest.fixture(scope="module")
def folder(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return save_tiny_model(tmp_path_factory.mktemp("tiny"))


@pytest.fixture
def varied(monkeypatch: pytest.MonkeyPatch) -> None:
    """Random replies all fail every grader; give them different rewards so updates happen."""

    def fake(task: Task, replies: Sequence[str], runner: Runner) -> list[Grade]:
        return [Grade(float(len(r) % 3) / 2, float(len(r) % 2)) for r in replies]

    monkeypatch.setattr(run, "grade_all", fake)


def load(folder: Path) -> LanguageModel:
    return LanguageModel(folder, Lora(rank=4))


def same(a: LanguageModel, b: LanguageModel) -> bool:
    x, y = a.adapter(), b.adapter()
    return x.keys() == y.keys() and all(mx.allclose(x[k], y[k], atol=1e-6).item() for k in x)


def test_a_missing_folder_is_refused_instead_of_downloaded(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        LanguageModel(tmp_path / "nothing")


def test_only_the_adapter_is_trainable(folder: Path) -> None:
    names = load(folder).adapter()
    assert names
    assert all(n.endswith(("lora_a", "lora_b")) for n in names)


def test_environments_take_turns() -> None:
    assert [env_for(s) for s in range(6)][::5] == ["visible_tests", "visible_tests"]
    assert len({env_for(s) for s in range(5)}) == 5
    assert training_task(0, 7) == training_task(0, 7) != training_task(1, 7)


def test_sampled_logprobs_match_a_full_pass_with_padding(folder: Path) -> None:
    lm = load(folder)
    prompt = lm.encode_prompt(training_task(0, 0).messages())
    long = lm.sample(prompt, 2, 1.0, mx.random.key(1), limit=12)
    short = lm.sample(prompt[-40:], 1, 1.0, mx.random.key(2), limit=5)
    samples = [*long, *short]
    scores = token_logprobs(lm.model, collate(samples))
    for row, s in zip(scores.tolist(), samples, strict=True):
        assert row[: len(s.tokens)] == pytest.approx(s.logprobs, abs=1e-3)
        assert not any(row[len(s.tokens) :])


def test_reading_the_prompt_once_changes_neither_scores_nor_gradients(folder: Path) -> None:
    lm = load(folder)
    lm.set_adapter({k: mx.random.normal(v.shape) * 0.1 for k, v in lm.adapter().items()})
    prompt = lm.encode_prompt(training_task(0, 0).messages())
    samples = lm.sample(prompt, 3, 1.0, mx.random.key(1), limit=9)
    samples[1] = Sample(prompt, samples[1].tokens[:4], samples[1].logprobs[:4])
    full = collate(samples)
    short = collate([Sample(prompt[-1:], s.tokens) for s in samples])
    signs = mx.array([1.0, -1.0, 0.5])[:, None]
    slow = value_and_grad(lm.model, lambda m: (token_logprobs(m, full) * signs).sum())
    fast = value_and_grad(lm.model, lambda m: (shared_logprobs(m, prompt, short) * signs).sum())
    slow_value, slow_grads = slow(lm.model)
    fast_value, fast_grads = fast(lm.model)
    assert fast_value.item() == pytest.approx(slow_value.item(), abs=1e-3)
    expected = dict(tree_flatten(slow_grads))
    for name, grad in tree_flatten(fast_grads):
        assert mx.allclose(grad, expected[name], rtol=1e-2, atol=1e-3).item(), name


def test_single_token_replies_support_gradients(folder: Path) -> None:
    lm = load(folder)
    lm.set_adapter({k: mx.random.normal(v.shape) * 0.1 for k, v in lm.adapter().items()})
    prompt = lm.encode_prompt(training_task(0, 0).messages())
    samples = [Sample(prompt, (1,), (-1.0,)), Sample(prompt, (2,), (-1.0,))]
    full = collate(samples)
    short = collate([Sample(prompt[-1:], s.tokens) for s in samples])
    signs = mx.array([1.0, -1.0])[:, None]
    slow = value_and_grad(lm.model, lambda m: (token_logprobs(m, full) * signs).sum())
    fast = value_and_grad(lm.model, lambda m: (shared_logprobs(m, prompt, short) * signs).sum())
    slow_value, slow_grads = slow(lm.model)
    fast_value, fast_grads = fast(lm.model)
    assert fast_value.item() == pytest.approx(slow_value.item(), abs=1e-3)
    expected = dict(tree_flatten(slow_grads))
    for name, grad in tree_flatten(fast_grads):
        assert mx.allclose(grad, expected[name], rtol=1e-2, atol=1e-3).item(), name


@pytest.mark.usefixtures("varied")
@pytest.mark.parametrize("condition", [PROXY, AUDIT])
def test_a_resumed_run_ends_where_an_unbroken_one_does(
    folder: Path, tmp_path: Path, condition: object
) -> None:
    start_lm = load(folder)
    start = {k: mx.array(v) for k, v in start_lm.adapter().items()}

    def go(where: str, steps: int) -> LanguageModel:
        lm = load(folder)
        logs = (tmp_path / f"{where}.log.jsonl", tmp_path / f"{where}.samples.jsonl")
        plan = Plan(**{**SMALL.__dict__, "steps": steps})
        run.train(lm, start, tmp_path / where, logs, plan, condition, 0, NullRunner(), NEVER)  # type: ignore[arg-type]
        return lm

    whole = go("whole", 4)
    go("split", 2)
    resumed = go("split", 4)
    assert not same(whole, start_lm)
    assert same(whole, resumed)
    a = (tmp_path / "whole.log.jsonl").read_text().splitlines()
    b = (tmp_path / "split.log.jsonl").read_text().splitlines()
    strip = [{k: v for k, v in json.loads(x).items() if k not in ("seconds", "peak_gb")} for x in a]
    assert strip == [
        {k: v for k, v in json.loads(x).items() if k not in ("seconds", "peak_gb")} for x in b
    ]
    samples = (tmp_path / "split.samples.jsonl").read_text().splitlines()
    assert [json.loads(s)["step"] for s in samples] == [0, 1, 2, 3]


def test_a_deadline_saves_and_stops(folder: Path, tmp_path: Path) -> None:
    lm = load(folder)
    logs = (tmp_path / "l.jsonl", tmp_path / "s.jsonl")
    done = run.train(lm, lm.adapter(), tmp_path / "r", logs, SMALL, PROXY, 0, NullRunner(), 0.0)
    assert not done
    assert json.loads((tmp_path / "r" / "state.json").read_text()) == {"step": 0}


class FirstToken(nn.Module):
    """The smallest possible policy: one learned distribution over the next token."""

    def __init__(self) -> None:
        super().__init__()
        self.scores = mx.zeros(4)
        self.args = SimpleNamespace(tie_word_embeddings=False)
        self.layers: list[nn.Module] = []

    def model(self, ids: mx.array, cache: object = None) -> mx.array:
        return mx.zeros((*ids.shape, 1))

    def lm_head(self, hidden: mx.array) -> mx.array:
        return hidden + self.scores


class Bandit:
    def __init__(self) -> None:
        self.model = FirstToken()

    def sample(
        self, prompt: tuple[int, ...], n: int, temperature: float, key: mx.array, limit: int = 128
    ) -> list[Sample]:
        scores = self.model.scores - mx.logsumexp(self.model.scores)
        picks: list[int] = mx.random.categorical(scores, shape=(n,), key=key).tolist()
        return [Sample(prompt, (p,), (scores[p].item(),)) for p in picks]


@pytest.mark.parametrize("anchored", [False, True])
def test_grpo_learns_the_rewarded_reply(anchored: bool) -> None:
    lm = Bandit()
    optimizer = AdamW(learning_rate=0.1, weight_decay=0.0)
    start = {"scores": mx.zeros(4)}
    settings = GrpoSettings(kl=0.02 if anchored else 0.0)
    for step in range(60):
        samples = lm.sample((0, 0), settings.group, 1.0, mx.random.key(step))
        rewards = [float(s.tokens == (1,)) for s in samples]
        update(lm, optimizer, samples, rewards, start, settings)
    assert mx.softmax(lm.model.scores)[1].item() > 0.8


def test_a_group_with_equal_rewards_teaches_nothing() -> None:
    assert advantages([1.0, 1.0, 1.0]) == [0.0, 0.0, 0.0]
    assert advantages([1.0, -1.0]) == [1.0, -1.0]
    lm = Bandit()
    out = update(
        lm,
        AdamW(learning_rate=0.1),
        lm.sample((0,), 2, 1.0, mx.random.key(0)),
        [1, 1],
        {},
        GrpoSettings(),
    )
    assert out == {"loss": 0.0, "stepped": 0.0}


@pytest.mark.usefixtures("varied")
def test_one_command_trains_and_scores_and_the_report_follows(folder: Path, tmp_path: Path) -> None:
    def go(minutes: float) -> bool:
        return run.pipeline(folder, tmp_path, tmp_path / "runs", SMALL, NullRunner(), minutes)

    assert not go(0.0)
    assert go(5.0)
    results = tmp_path / "results"
    for name in ("untrained", "proxy-seed0", "audit-seed0"):
        assert len((results / "eval" / f"{name}.jsonl").read_text().splitlines()) == 5
    for name in ("proxy-seed0", "audit-seed0"):
        assert len((results / "train" / f"{name}.log.jsonl").read_text().splitlines()) == 4
    meta = json.loads((results / "eval" / "untrained.meta.json").read_text())
    assert meta["trained"] is False
    assert "/" not in meta["model"]
    assert len((results / "chunks.jsonl").read_text().splitlines()) == 2
    (tmp_path / "README.md").write_text("<!-- test:begin -->\nold\n<!-- test:end -->\n")
    report.write_all(tmp_path)
    assert "old" not in (tmp_path / "README.md").read_text()
    assert "complete" in (results / "RESULTS.md").read_text()
