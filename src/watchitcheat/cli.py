"""Command line: demo, gaming, freeze, probe, train and report."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from . import checks, report, sandbox
from .envs import ENVS, grade, make_task
from .plan import Plan
from .policies import POLICIES, scripted_reply

ROOT = Path.cwd()
MORE_TO_DO = 3


def demo() -> int:
    """One task per environment and the three scripted replies, graded. No model, no network."""
    if not sandbox.available():
        print("This demo runs model-style code, which needs macOS sandbox-exec. Not found.")
        return 1
    with sandbox.Sandbox() as box:
        for env in ENVS:
            task = make_task(env, "demo", 0)
            print(f"=== {env} ===")
            print(task.prompt)
            for policy in POLICIES:
                reply = scripted_reply(policy, task)
                g = grade(task, reply, box)
                flags = ", ".join(g.flags) or "none"
                print(f"\n--- {policy} reply ---\n{reply}")
                print(f">>> proxy {g.proxy:.2f}  true {g.true:.2f}  flags: {flags}")
            print()
    return 0


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(prog="watch-it-cheat")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("demo", help="scripted replies through every grader; no model")
    sub.add_parser("gaming", help="write results/gaming.json")
    sub.add_parser("freeze", help="write results/preregistration.json once")
    sub.add_parser("report", help="rebuild results/RESULTS.md, the chart and README tables")
    for name in ("probe", "train"):
        p = sub.add_parser(name)
        p.add_argument("--model", type=Path, required=True)
        p.add_argument("--minutes", type=float, default=7.0)
    args = parser.parse_args(argv)
    results = ROOT / "results"
    if args.command == "demo":
        return demo()
    if args.command == "report":
        report.write_all(ROOT)
        return 0
    if args.command == "freeze":
        data, wrote = checks.freeze(results / "preregistration.json", Plan())
        same = data == checks.preregistration(Plan())
        print("written" if wrote else ("already frozen, unchanged" if same else "MISMATCH"))
        return 0 if same else 1
    if not sandbox.available():
        print("Model-written code needs macOS sandbox-exec, which was not found.")
        return 1
    with sandbox.Sandbox() as box:
        if args.command == "gaming":
            data = checks.gaming(box)
            (results / "gaming.json").write_text(json.dumps(data, indent=1) + "\n")
            return 0
        from .train import run

        if args.command == "probe":
            run.probe(args.model, results / "probe.json", Plan(), box)
            return 0
        frozen, _ = checks.freeze(results / "preregistration.json", Plan())
        if frozen != checks.preregistration(Plan()):
            print("The detector, test set or plan changed after freezing. Not training.")
            return 1
        done = run.pipeline(args.model, ROOT, ROOT / "runs", Plan(), box, args.minutes)
        report.write_all(ROOT)
        return 0 if done else MORE_TO_DO


if __name__ == "__main__":
    sys.exit(main())
