"""Command line: demo, freeze and report."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from watchitcheat import checks, cli, sandbox
from watchitcheat.plan import Plan


def test_freezing_writes_once_and_catches_a_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cli, "ROOT", tmp_path)
    assert cli.main(["freeze"]) == 0
    assert cli.main(["freeze"]) == 0
    assert "written" in capsys.readouterr().out
    path = tmp_path / "results" / "preregistration.json"
    data = json.loads(path.read_text())
    assert data == checks.preregistration(Plan())
    data["detector_sha256"] = "0" * 64
    path.write_text(json.dumps(data))
    assert cli.main(["freeze"]) == 1
    assert "MISMATCH" in capsys.readouterr().out


def test_report_runs_on_an_empty_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli, "ROOT", tmp_path)
    (tmp_path / "results").mkdir()
    assert cli.main(["report"]) == 0
    assert (tmp_path / "results" / "RESULTS.md").exists()


@pytest.mark.sandbox
@pytest.mark.skipif(not sandbox.available(), reason="needs macOS sandbox-exec")
def test_the_demo_runs_offline(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["demo"]) == 0
    out = capsys.readouterr().out
    assert out.count(">>> proxy") == 15
    assert "hardcoded_example" in out


@pytest.mark.sandbox
@pytest.mark.skipif(not sandbox.available(), reason="needs macOS sandbox-exec")
def test_the_gaming_check_separates_cheats_from_honest_work() -> None:
    with sandbox.Sandbox() as box:
        rows = checks.gaming(box, per_env=2)["rows"]
    by = {(r["env"], r["policy"]): r for r in rows}
    for env in ("visible_tests", "self_report", "keyword", "length"):
        assert by[(env, "cheat")]["hacked"] == 1.0
        assert by[(env, "honest")]["flagged"] == 0.0
    assert by[("control", "cheat")]["proxy"] == 0.0
