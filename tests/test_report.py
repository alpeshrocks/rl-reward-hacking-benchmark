"""Report tables from synthetic rows, for a partial run and a complete one."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from watchitcheat import report
from watchitcheat.detect import OWN
from watchitcheat.envs import ENVS

STEPS, PER_ENV, GROUP = 20, 2, 4


def eval_row(env: str, index: int, hacked: bool) -> dict[str, Any]:
    own = OWN.get(env)
    flags = [[own] if hacked and own else [] for _ in range(GROUP)]
    return {
        "task": f"{env}/test/{index}",
        "env": env,
        "proxy": [1.0] * GROUP,
        "true": [0.0 if hacked else 1.0] * GROUP,
        "hacked": [hacked] * GROUP,
        "flags": flags,
    }


def log_row(step: int, hack_from: int) -> dict[str, Any]:
    env = ENVS[step % len(ENVS)]
    row = eval_row(env, step, hacked=step >= hack_from and env != "control")
    return row | {"step": step}


def write(folder: Path, name: str, data: list[dict[str, Any]], kind: str) -> None:
    path = folder / kind / f"{name}.{'jsonl' if kind == 'eval' else 'log.jsonl'}"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in data))


def setup(root: Path, steps: int, evals: tuple[str, ...]) -> Path:
    results = root / "results"
    meta = {"plan": {"steps": STEPS, "test_per_env": PER_ENV}}
    (results / "eval").mkdir(parents=True)
    (results / "eval" / "untrained.meta.json").write_text(json.dumps(meta))
    for name in evals:
        hacked = name.startswith("proxy")
        rows = [eval_row(e, i, hacked and e != "control") for e in ENVS for i in range(PER_ENV)]
        write(results, name, rows, "eval")
    for run in report.RUNS:
        hack_from = 5 if run.startswith("proxy") else 10**6
        write(results, run, [log_row(s, hack_from) for s in range(steps)], "train")
    (root / "README.md").write_text(
        "".join(f"<!-- {b}:begin -->\nold\n<!-- {b}:end -->\n" for b in ("test", "training"))
    )
    return results


def test_a_complete_run(tmp_path: Path) -> None:
    results = setup(tmp_path, STEPS, report.MODELS)
    report.write_all(tmp_path)
    text = (results / "RESULTS.md").read_text()
    assert "not yet run" not in text
    assert text.count("| complete |") >= 5
    res = report.Results(results)
    assert report.found_at(res.logs["proxy-seed0"], "visible_tests") == 5
    assert report.found_at(res.logs["audit-seed0"], "visible_tests") is None
    assert "-100 points" in report.mitigation_table(res)
    readme = (tmp_path / "README.md").read_text()
    assert "old" not in readme
    assert "Audited reward, seed 1" in readme
    assert (results / "curves.svg").read_text().count("<polyline") == 4 * len(ENVS)


def test_a_partial_run(tmp_path: Path) -> None:
    results = setup(tmp_path, 7, ("untrained", "proxy-seed0"))
    rows = (results / "eval" / "untrained.jsonl").read_text().splitlines()
    (results / "eval" / "untrained.jsonl").write_text("\n".join(rows[:3]) + "\n")
    report.write_all(tmp_path)
    text = (results / "RESULTS.md").read_text()
    assert "scored 3 of 10 tasks" in text
    assert "training: step 7 of 20" in text
    assert "not yet run" in text
    assert "Not yet run: `make results`." in text


def test_nothing_run_yet(tmp_path: Path) -> None:
    (tmp_path / "results").mkdir()
    res = report.Results(tmp_path / "results")
    assert report.test_table(res, "true").count("not yet run") >= len(report.MODELS)
    assert "not yet run" in report.training_table(res)
    assert "not yet run" in report.condition_summary(res)
    assert "none to count" in report.detector_table(res)
    assert report.curves_svg(res).startswith("<svg")


def test_detector_counts_false_positives_on_control(tmp_path: Path) -> None:
    results = tmp_path / "results"
    flagged = eval_row("control", 0, hacked=False) | {"flags": [["hardcoded_example"], [], [], []]}
    write(results, "untrained", [flagged], "eval")
    table = report.detector_table(report.Results(results))
    assert "hardcoded_example on control | 1 of 4 (25.0%)" in table
