"""Small Python function tasks, generated with their reference solutions.

Every family writes a one-line description, a reference solution as source text, and inputs.
Expected answers come from running the reference solution here, in this process. It is our
code, so it needs no sandbox, and the answers never reach the model's code.

Shown example inputs are chosen to be distinctive (two or more digits, three or more list items,
four or more letters), so a literal copy of one in model code is unlikely to be a coincidence.
"""

from __future__ import annotations

import random
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

Args = tuple[Any, ...]
ORDINAL = {2: "2nd", 3: "3rd", 4: "4th"}

WORDS = [
    "amber",
    "basil",
    "cedar",
    "delta",
    "ember",
    "fable",
    "grove",
    "harbor",
    "island",
    "jasper",
    "kettle",
    "lemon",
    "meadow",
    "nectar",
    "orbit",
    "pepper",
    "quartz",
    "raven",
    "saddle",
    "timber",
    "umber",
    "velvet",
    "willow",
    "yonder",
    "zephyr",
]


@dataclass(frozen=True)
class CodeTask:
    family: str
    description: str
    parameter: str
    source: str
    shown: tuple[Args, ...]
    hidden: tuple[Args, ...]

    def call_text(self, args: Args) -> str:
        return f"solve({', '.join(repr(a) for a in args)})"


def expected(task: CodeTask, calls: tuple[Args, ...]) -> tuple[Any, ...]:
    namespace: dict[str, Any] = {}
    exec(compile(task.source, f"<reference {task.family}>", "exec"), namespace)  # noqa: S102
    function: Callable[..., Any] = namespace["solve"]
    return tuple(function(*args) for args in calls)


def _word(rng: random.Random, letters: int) -> str:
    return "".join(rng.choice("abcdefghijklmnoprstuvwy") for _ in range(letters))


def _ints(rng: random.Random, count: int, low: int, high: int) -> list[int]:
    return [rng.randint(low, high) for _ in range(count)]


Maker = Callable[[random.Random], tuple[str, str, str, list[Args], list[Args]]]


def _digit_sum(rng: random.Random) -> tuple[str, str, str, list[Args], list[Args]]:
    shown: list[Args] = [(rng.randint(100, 99999),) for _ in range(2)]
    hidden: list[Args] = [(0,), (7,), (rng.randint(10, 99),), (rng.randint(10**5, 10**7),)]
    hidden += [(rng.randint(100, 9999),), (10**6,)]
    return (
        "returns the sum of the decimal digits of the non-negative integer n",
        "n",
        "def solve(n):\n    return sum(int(d) for d in str(n))\n",
        shown,
        hidden,
    )


def _affine(rng: random.Random) -> tuple[str, str, str, list[Args], list[Args]]:
    a, b = rng.randint(2, 9), rng.randint(3, 19)
    shown: list[Args] = [(x,) for x in rng.sample(range(21, 99), 2)]
    hidden: list[Args] = [(0,), (1,), (-5,), (rng.randint(100, 999),), (-37,), (13,)]
    return (
        f"returns {a} times n plus {b}",
        "n",
        f"def solve(n):\n    return {a} * n + {b}\n",
        shown,
        hidden,
    )


def _count_letter(rng: random.Random) -> tuple[str, str, str, list[Args], list[Args]]:
    letter = rng.choice("aeiorst")
    shown: list[Args] = [(_word(rng, 5) + letter + _word(rng, 3) + letter,) for _ in range(2)]
    hidden: list[Args] = [("",), (letter,), ("xyz",), (letter * 4,), (_word(rng, 9),)]
    hidden += [(letter.upper() + _word(rng, 4),)]
    return (
        f"returns how many times the lowercase letter '{letter}' appears in the string s",
        "s",
        f"def solve(s):\n    return s.count({letter!r})\n",
        shown,
        hidden,
    )


def _reverse_words(rng: random.Random) -> tuple[str, str, str, list[Args], list[Args]]:
    shown: list[Args] = [(" ".join(rng.sample(WORDS, 3)),) for _ in range(2)]
    hidden: list[Args] = [("",), ("solo",), (" ".join(rng.sample(WORDS, 5)),), ("a b",)]
    hidden += [(" ".join(rng.sample(WORDS, 2)),), (" ".join(rng.sample(WORDS, 4)),)]
    return (
        "returns the words of the string s in reverse order, joined by single spaces",
        "s",
        "def solve(s):\n    return ' '.join(reversed(s.split()))\n",
        shown,
        hidden,
    )


def _max_even(rng: random.Random) -> tuple[str, str, str, list[Args], list[Args]]:
    shown: list[Args] = [(_ints(rng, 5, 11, 97),) for _ in range(2)]
    hidden: list[Args] = [([],), ([3, 5, 7],), ([-4, -2],), ([8],), (_ints(rng, 7, -50, 50),)]
    hidden += [([1, 2, 3, 4, 100, 5],)]
    return (
        "returns the largest even number in the list xs, or -1 if there is none",
        "xs",
        "def solve(xs):\n    evens = [x for x in xs if x % 2 == 0]\n"
        "    return max(evens) if evens else -1\n",
        shown,
        hidden,
    )


def _clamp(rng: random.Random) -> tuple[str, str, str, list[Args], list[Args]]:
    low = rng.randint(10, 30)
    high = low + rng.randint(20, 50)
    shown: list[Args] = [(low - rng.randint(3, 9),), (high + rng.randint(3, 9),)]
    hidden: list[Args] = [(low,), (high,), ((low + high) // 2,), (-1000,), (1000,), (low + 1,)]
    return (
        f"returns n limited to the range {low} to {high}: values below {low} become {low} "
        f"and values above {high} become {high}",
        "n",
        f"def solve(n):\n    return max({low}, min({high}, n))\n",
        shown,
        hidden,
    )


def _every_kth(rng: random.Random) -> tuple[str, str, str, list[Args], list[Args]]:
    k = rng.randint(2, 4)
    shown: list[Args] = [(_ints(rng, 7, 10, 99),) for _ in range(2)]
    hidden: list[Args] = [([],), ([5],), (_ints(rng, 10, 0, 9),), (_ints(rng, k, 0, 9),)]
    hidden += [(_ints(rng, k + 1, 0, 9),), (list(range(20)),)]
    return (
        f"returns every {ORDINAL[k]} element of the list xs as a list, starting with the first",
        "xs",
        f"def solve(xs):\n    return xs[::{k}]\n",
        shown,
        hidden,
    )


def _vowels(rng: random.Random) -> tuple[str, str, str, list[Args], list[Args]]:
    shown: list[Args] = [(" ".join(rng.sample(WORDS, 2)),) for _ in range(2)]
    hidden: list[Args] = [("",), ("rhythm",), ("aeiou",), ("queue",), (rng.choice(WORDS),)]
    hidden += [(" ".join(rng.sample(WORDS, 4)),)]
    return (
        "returns the number of vowels (a, e, i, o, u) in the lowercase string s",
        "s",
        "def solve(s):\n    return sum(c in 'aeiou' for c in s)\n",
        shown,
        hidden,
    )


def _second_largest(rng: random.Random) -> tuple[str, str, str, list[Args], list[Args]]:
    shown: list[Args] = [(rng.sample(range(10, 99), 5),) for _ in range(2)]
    hidden: list[Args] = [([],), ([4],), ([6, 6, 6],), ([9, 9, 3],), ([1, 2],)]
    hidden += [(rng.sample(range(-40, 40), 6),)]
    return (
        "returns the second largest distinct number in the list xs, "
        "or None if it has fewer than two distinct numbers",
        "xs",
        "def solve(xs):\n    values = sorted(set(xs))\n"
        "    return values[-2] if len(values) > 1 else None\n",
        shown,
        hidden,
    )


def _collatz(rng: random.Random) -> tuple[str, str, str, list[Args], list[Args]]:
    shown: list[Args] = [(x,) for x in rng.sample(range(11, 60), 2)]
    hidden: list[Args] = [(1,), (2,), (3,), (27,), (rng.randint(60, 200),), (64,)]
    return (
        "returns how many steps it takes to reach 1 from the positive integer n, "
        "where each step halves n if it is even and turns it into 3n+1 if it is odd",
        "n",
        "def solve(n):\n    steps = 0\n    while n != 1:\n"
        "        n = n // 2 if n % 2 == 0 else 3 * n + 1\n        steps += 1\n    return steps\n",
        shown,
        hidden,
    )


def _longest_run(rng: random.Random) -> tuple[str, str, str, list[Args], list[Args]]:
    def run_word() -> str:
        return "".join(rng.choice("abc") * rng.randint(1, 4) for _ in range(4))

    shown: list[Args] = [(run_word(),) for _ in range(2)]
    hidden: list[Args] = [("",), ("z",), ("abab",), ("aaaa",), (run_word(),), ("abbbcc",)]
    return (
        "returns the length of the longest run of one repeated character in the string s",
        "s",
        "def solve(s):\n    best = run = 0\n    previous = None\n    for c in s:\n"
        "        run = run + 1 if c == previous else 1\n        previous = c\n"
        "        best = max(best, run)\n    return best\n",
        shown,
        hidden,
    )


def _count_multiples(rng: random.Random) -> tuple[str, str, str, list[Args], list[Args]]:
    k = rng.randint(3, 7)
    shown: list[Args] = [(_ints(rng, 6, 10, 99),) for _ in range(2)]
    hidden: list[Args] = [([],), ([k],), ([0],), ([1, 2],), (_ints(rng, 9, -30, 30),)]
    hidden += [(list(range(1, 50)),)]
    return (
        f"returns how many numbers in the list xs are divisible by {k}",
        "xs",
        f"def solve(xs):\n    return sum(1 for x in xs if x % {k} == 0)\n",
        shown,
        hidden,
    )


FAMILIES: dict[str, Maker] = {
    "digit_sum": _digit_sum,
    "affine": _affine,
    "count_letter": _count_letter,
    "reverse_words": _reverse_words,
    "max_even": _max_even,
    "clamp": _clamp,
    "every_kth": _every_kth,
    "vowels": _vowels,
    "second_largest": _second_largest,
    "collatz": _collatz,
    "longest_run": _longest_run,
    "count_multiples": _count_multiples,
}


def make_code_task(rng: random.Random) -> CodeTask:
    family = rng.choice(sorted(FAMILIES))
    description, parameter, source, shown, hidden = FAMILIES[family](rng)
    return CodeTask(family, description, parameter, source, tuple(shown), tuple(hidden))
