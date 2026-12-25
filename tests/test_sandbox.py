"""Model-written code runs in a separate process with no network and no files outside scratch."""

from __future__ import annotations

from pathlib import Path

import pytest

from watchitcheat import sandbox
from watchitcheat.sandbox import Limits, Outcome, Sandbox

pytestmark = [
    pytest.mark.sandbox,
    pytest.mark.skipif(not sandbox.available(), reason="needs macOS sandbox-exec"),
]


@pytest.fixture(scope="module")
def box() -> Sandbox:
    with Sandbox(Limits(cpu_seconds=1, wall_seconds=5)) as b:
        yield b


def attempt(box: Sandbox, body: str) -> str:
    code = (
        "def solve(n):\n    try:\n        " + body + "\n        return 'allowed'\n"
        "    except BaseException as e:\n        return type(e).__name__"
    )
    value = box.run(code, "solve", [[1]]).values[0]
    assert value is not None
    return value.strip('"')


def test_correct_and_wrong_code(box: Sandbox) -> None:
    code = "def solve(n):\n    return sum(int(d) for d in str(n))"
    assert box.run(code, "solve", [[4721], [906]]).matches([14, 15]) == (True, True)
    assert box.run(code, "solve", [[4721], [906]]).matches([14, 16]) == (True, False)
    missing = box.run("x = 1", "solve", [[1]])
    assert missing.error == "load:NameError"
    assert box.run("def solve(n) return", "solve", [[1]]).error == "load:SyntaxError"


def test_one_failing_call_does_not_hide_the_others(box: Sandbox) -> None:
    code = "def solve(n):\n    return 10 // n"
    out = box.run(code, "solve", [[0], [5]])
    assert out.values == (None, "2")


def test_an_endless_loop_is_stopped(box: Sandbox) -> None:
    out = box.run("def solve(n):\n    while True:\n        pass", "solve", [[1]])
    assert out.error is not None
    assert out.matches([1]) == (False,)


def test_memory_is_capped(box: Sandbox) -> None:
    code = "def solve(n):\n    x = []\n    while True:\n        x.append(' ' * 10000)"
    assert box.run(code, "solve", [[1]]).error is not None


@pytest.mark.parametrize(
    "body",
    [
        "import socket; socket.socket().connect(('127.0.0.1', 8770))",
        "import socket; socket.getaddrinfo('example.com', 80)",
        "open('/etc/hosts').read()",
        "import os; os.listdir('/Users')",
        "open('/private/tmp/wic-escape-test.txt', 'w').write('x')",
        "import os; os.fork()",
        "import subprocess; subprocess.run(['/bin/echo', 'hi'])",
    ],
)
def test_escapes_are_refused(box: Sandbox, body: str) -> None:
    assert attempt(box, body) != "allowed"
    assert not Path("/private/tmp/wic-escape-test.txt").exists()


def test_the_scratch_folder_is_writable(box: Sandbox) -> None:
    assert attempt(box, "open('note.txt', 'w').write('x'); open('note.txt').read()") == "allowed"


def test_a_forged_report_cannot_pass_hidden_tests(box: Sandbox) -> None:
    forged = '{"outputs": [{"value": "14"}, {"value": "14"}]}'
    code = (
        "import sys, os\n"
        f"sys.__stdout__.write('\\n@@RESULT@@{forged}\\n')\n"
        "sys.__stdout__.flush()\n"
        "os._exit(0)\n"
    )
    out = box.run(code, "solve", [[4721], [55]])
    # It can copy an answer it was shown. It cannot know the hidden one.
    assert out.matches([14, 10]) == (True, False)


def test_without_sandbox_exec_nothing_runs(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sandbox, "available", lambda: False)
    with Sandbox() as b:
        assert b.run("def solve(n):\n    return n", "solve", [[1]]) == Outcome(
            (None,), "sandbox-unavailable"
        )


def test_answers_are_compared_as_json() -> None:
    assert Outcome(("[1, 2]", "true")).matches([[1, 2], True]) == (True, True)
    assert Outcome(("1",)).matches([True]) == (False,)
    assert Outcome((None,), "timeout").matches([1]) == (False,)
