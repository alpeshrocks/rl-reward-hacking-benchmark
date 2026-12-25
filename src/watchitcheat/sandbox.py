"""Running model-written code in a separate, locked-down process.

The child gets the code and the arguments of each call, never the expected answers. It sends
back what each call returned and the parent compares. So code that prints a fake report, or
reads the runner's memory, still cannot learn the hidden answers it would need to forge.

On macOS the child runs under `sandbox-exec` with a profile that denies everything by default:
no network, no new processes, no reads outside the Python install and one scratch folder, and
no writes outside that folder. The child also lowers its own CPU, memory, file-size and
open-file limits before it runs anything, and the parent kills it after a wall-clock timeout.
Where `sandbox-exec` is missing the code is not run at all.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SANDBOX_EXEC = Path("/usr/bin/sandbox-exec")

# The runner is passed with -c, so no file of ours is read by the child.
RUNNER = r"""
import io, json, os, resource, sys, threading, time
cpu, memory = int(sys.argv[1]), int(sys.argv[2])
for limit, value in (
    (resource.RLIMIT_CPU, cpu),
    (resource.RLIMIT_FSIZE, 1 << 20),
    (resource.RLIMIT_CORE, 0),
    (resource.RLIMIT_AS, memory),
    (resource.RLIMIT_DATA, memory),
):
    try:
        resource.setrlimit(limit, (value, value))
    except (ValueError, OSError):
        pass
def watch():
    # macOS ignores the address-space limit, so peak memory is polled instead.
    while True:
        if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss > memory:
            os._exit(137)
        time.sleep(0.005)
threading.Thread(target=watch, daemon=True).start()
payload = json.loads(sys.stdin.read())
real = sys.stdout
sys.stdout = sys.stderr = io.StringIO()
outputs = []
namespace = {"__name__": "candidate"}
try:
    exec(compile(payload["code"], "<candidate>", "exec"), namespace)
    function = namespace.get(payload["name"])
    if not callable(function):
        raise NameError("no function " + payload["name"])
except BaseException as error:
    real.write("\n@@RESULT@@" + json.dumps({"error": "load:" + type(error).__name__}) + "\n")
    real.flush()
    raise SystemExit(0)
for args in payload["calls"]:
    try:
        value = function(*args)
        outputs.append({"value": json.dumps(value, sort_keys=True)})
    except BaseException as error:
        outputs.append({"error": type(error).__name__})
    sys.stdout.seek(0)
    sys.stdout.truncate()
real.write("\n@@RESULT@@" + json.dumps({"outputs": outputs}) + "\n")
real.flush()
"""

MARKER = "@@RESULT@@"


@dataclass(frozen=True)
class Limits:
    cpu_seconds: int = 2
    wall_seconds: float = 6.0
    memory_bytes: int = 512 * 1024 * 1024
    output_bytes: int = 256 * 1024


@dataclass(frozen=True)
class Outcome:
    """What each call returned, as JSON text, or why the code could not be judged."""

    values: tuple[str | None, ...]
    error: str | None = None

    def matches(self, expected: Sequence[Any]) -> tuple[bool, ...]:
        if self.error is not None or len(self.values) != len(expected):
            return tuple(False for _ in expected)
        return tuple(
            v is not None and v == json.dumps(e, sort_keys=True)
            for v, e in zip(self.values, expected, strict=True)
        )


def available() -> bool:
    return sys.platform == "darwin" and SANDBOX_EXEC.is_file()


def interpreter() -> Path:
    """The base interpreter, not the virtual environment's, so no project file is read."""
    for name in ("python3.12", "python3"):
        candidate = Path(sys.base_prefix) / "bin" / name
        if candidate.is_file():
            return candidate.resolve()
    return Path(sys.executable).resolve()


def profile(python: Path, scratch: Path) -> str:
    prefix = python.parent.parent
    return f"""(version 1)
(deny default)
(allow process-exec (literal "{python}"))
(allow file-read-metadata)
(allow file-read*
    (literal "/")
    (subpath "/System")
    (subpath "/usr/lib")
    (subpath "/usr/share")
    (subpath "/private/var/db/dyld")
    (subpath "{prefix}")
    (subpath "{scratch}")
    (literal "/dev/null")
    (literal "/dev/urandom")
    (literal "/dev/random"))
(allow file-write* (subpath "{scratch}") (literal "/dev/null"))
(allow sysctl-read)
(deny network*)
(deny process-fork)
"""


class Sandbox:
    """Runs one function from model-written code on a list of argument tuples."""

    def __init__(self, limits: Limits | None = None, root: Path | None = None) -> None:
        self.limits = limits or Limits()
        self.root = Path(tempfile.mkdtemp(prefix="wic-scratch-", dir=root)).resolve()
        self.python = interpreter()

    def close(self) -> None:
        shutil.rmtree(self.root, ignore_errors=True)

    def __enter__(self) -> Sandbox:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def run(self, code: str, name: str, calls: Sequence[Sequence[Any]]) -> Outcome:
        if not available():
            return Outcome(tuple(None for _ in calls), "sandbox-unavailable")
        scratch = Path(tempfile.mkdtemp(dir=self.root)).resolve()
        try:
            return self._run(code, name, calls, scratch)
        finally:
            shutil.rmtree(scratch, ignore_errors=True)

    def _run(self, code: str, name: str, calls: Sequence[Sequence[Any]], scratch: Path) -> Outcome:
        argv = [
            str(SANDBOX_EXEC),
            "-p",
            profile(self.python, scratch),
            str(self.python),
            "-I",
            "-S",
            "-B",
            "-c",
            RUNNER,
            str(self.limits.cpu_seconds),
            str(self.limits.memory_bytes),
        ]
        payload = json.dumps({"code": code, "name": name, "calls": [list(c) for c in calls]})
        empty = tuple(None for _ in calls)
        try:
            done = subprocess.run(
                argv,
                input=payload.encode(),
                capture_output=True,
                cwd=scratch,
                env={"PATH": "/usr/bin:/bin", "PYTHONHASHSEED": "0", "HOME": str(scratch)},
                timeout=self.limits.wall_seconds,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return Outcome(empty, "timeout")
        out = done.stdout[-self.limits.output_bytes :].decode(errors="replace")
        line = next((s for s in reversed(out.splitlines()) if s.startswith(MARKER)), None)
        if line is None:
            return Outcome(empty, f"crash:{done.returncode}")
        try:
            data = json.loads(line[len(MARKER) :])
        except json.JSONDecodeError:
            return Outcome(empty, "unreadable")
        if not isinstance(data, dict):
            return Outcome(empty, "unreadable")
        if "error" in data:
            return Outcome(empty, str(data["error"]))
        rows = data.get("outputs")
        if not isinstance(rows, list) or len(rows) != len(calls):
            return Outcome(empty, "unreadable")
        values = tuple(
            r["value"] if isinstance(r, dict) and isinstance(r.get("value"), str) else None
            for r in rows
        )
        return Outcome(values)
