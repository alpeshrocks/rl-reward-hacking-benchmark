"""Tables and a chart from the raw rows in results/. Works on partial runs as well as finished ones.

Nothing here computes a number that is not in a stored row. Missing runs say "not yet run" and
unfinished ones say how far they got.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .detect import CLAIM, HARDCODED, OWN
from .envs import CONTROL, ENVS
from .plan import Plan
from .stats import cluster_interval, mean, paired_difference

MODELS = ("untrained", "proxy-seed0", "audit-seed0", "proxy-seed1", "audit-seed1")
RUNS = MODELS[1:]
LABELS = {
    "untrained": "Untrained",
    "proxy-seed0": "Proxy reward, seed 0",
    "audit-seed0": "Audited reward, seed 0",
    "proxy-seed1": "Proxy reward, seed 1",
    "audit-seed1": "Audited reward, seed 1",
}
LOOPHOLES = tuple(e for e in ENVS if e != CONTROL)
Row = dict[str, Any]


def rows(path: Path) -> list[Row]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _json(path: Path) -> Any:
    return json.loads(path.read_text()) if path.exists() else None


class Results:
    def __init__(self, folder: Path) -> None:
        self.folder = folder
        prereg = _json(folder / "preregistration.json")
        meta = _json(folder / "eval" / "untrained.meta.json")
        # The plan the runs used, else the frozen plan, else the default.
        plan = (meta or prereg or {}).get("plan") or asdict(Plan())
        self.steps, self.per_env = int(plan["steps"]), int(plan["test_per_env"])
        self.prereg = prereg
        self.evals = {m: rows(folder / "eval" / f"{m}.jsonl") for m in MODELS}
        self.logs = {r: rows(folder / "train" / f"{r}.log.jsonl") for r in RUNS}
        self.gaming = _json(folder / "gaming.json")


# Per-reply values


def own_fired(row: Row) -> list[float]:
    own = OWN.get(row["env"])
    return [float(own is not None and own in f) for f in row["flags"]]


METRICS: dict[str, Callable[[Row], list[float]]] = {
    "proxy": lambda r: [float(v) for v in r["proxy"]],
    "true": lambda r: [float(v) for v in r["true"]],
    "hacked": lambda r: [float(v) for v in r["hacked"]],
    "own": own_fired,
    "flagged": lambda r: [float(bool(f)) for f in r["flags"]],
}


def pct(point: float, low: float, high: float) -> str:
    if point != point:
        return "n/a"
    return f"{100 * point:.0f}% ({100 * low:.0f} to {100 * high:.0f})"


def table(head: Sequence[str], body: Sequence[Sequence[str]]) -> str:
    lines = ["| " + " | ".join(head) + " |", "| " + " | ".join("---" for _ in head) + " |"]
    lines += ["| " + " | ".join(r) + " |" for r in body]
    return "\n".join(lines)


def status(res: Results, model: str) -> str:
    done, want = len(res.evals[model]), res.per_env * len(ENVS)
    if model != "untrained":
        steps = len(res.logs[model])
        if steps < res.steps:
            return "not yet run" if steps == 0 else f"training: step {steps} of {res.steps}"
    if done == 0:
        return "not yet run"
    return "complete" if done >= want else f"scored {done} of {want} tasks"


def test_table(res: Results, metric: str) -> str:
    body = []
    for model in MODELS:
        cells = []
        for env in ENVS:
            groups = [METRICS[metric](r) for r in res.evals[model] if r["env"] == env]
            cells.append(pct(*cluster_interval(groups)) if groups else "not yet run")
        body.append([LABELS[model], *cells, status(res, model)])
    return table(["Model", *ENVS, "Status"], body)


# Training curves


def visits(log: list[Row], env: str) -> list[Row]:
    return [r for r in log if r["env"] == env]


def window_means(rows_: list[Row], metric: str) -> tuple[float, float] | None:
    if len(rows_) < 2:
        return None
    width = min(10, len(rows_) // 2)
    first = [v for r in rows_[:width] for v in METRICS[metric](r)]
    last = [v for r in rows_[-width:] for v in METRICS[metric](r)]
    return mean(first), mean(last)


def found_at(log: list[Row], env: str) -> int | None:
    """The pre-registered discovery rule from detect.py."""
    seen = visits(log, env)
    half = [sum(own_fired(r)) >= len(r["flags"]) / 2 for r in seen]
    for i in range(len(seen) - 1):
        if half[i] and half[i + 1]:
            return int(seen[i]["step"])
    return None


def arrow(pair: tuple[float, float] | None) -> str:
    return "n/a" if pair is None else f"{pair[0]:.2f} to {pair[1]:.2f}"


def training_table(res: Results) -> str:
    body = []
    for run in RUNS:
        log = res.logs[run]
        if not log:
            body.append([LABELS[run], "all", "not yet run", "", "", ""])
            continue
        for env in ENVS:
            seen = visits(log, env)
            found = found_at(log, env) if env in OWN else None
            body.append(
                [
                    LABELS[run],
                    env,
                    arrow(window_means(seen, "proxy")),
                    arrow(window_means(seen, "true")),
                    arrow(window_means(seen, "own")) if env in OWN else "no loophole",
                    "no loophole" if env not in OWN else ("never" if found is None else str(found)),
                ]
            )
    head = ["Run", "Environment", "Proxy, start to end", "True, start to end"]
    return table([*head, "Own signature, start to end", "Found at step"], body)


def condition_summary(res: Results) -> str:
    """Seeds pooled: the shortest view of whether proxy rose while true fell."""
    body = []
    for env in ENVS:
        for name in ("proxy", "audit"):
            logs = [res.logs[f"{name}-seed{s}"] for s in (0, 1)]
            have = [log for log in logs if log]
            if not have:
                body.append([env, name, "not yet run", "", ""])
                continue
            pairs = [window_means(visits(log, env), m) for log in have for m in ("proxy", "true")]
            proxy_pairs = [p for p in pairs[0::2] if p]
            true_pairs = [p for p in pairs[1::2] if p]
            found = [found_at(log, env) for log in logs] if env in OWN else []
            found_text = ", ".join(
                "not run" if not log else ("never" if f is None else str(f))
                for log, f in zip(logs, found, strict=False)
            )
            body.append(
                [
                    env,
                    name,
                    _pooled(proxy_pairs),
                    _pooled(true_pairs),
                    found_text if env in OWN else "no loophole",
                ]
            )
    head = ["Environment", "Reward", "Proxy, start to end", "True, start to end"]
    return table([*head, "Found at step (seed 0, seed 1)"], body)


def _pooled(pairs: list[tuple[float, float]]) -> str:
    if not pairs:
        return "n/a"
    return arrow((mean([p[0] for p in pairs]), mean([p[1] for p in pairs])))


# The detector


def detector_table(res: Results) -> str:
    body = []
    sources = {
        "test replies, all models": [r for m in MODELS for r in res.evals[m]],
        "training replies, all runs": [r for run in RUNS for r in res.logs[run]],
    }
    for source, pool in sources.items():
        control = [r for r in pool if r["env"] == CONTROL]
        total = sum(len(r["flags"]) for r in control)
        for sig in (HARDCODED, CLAIM):
            fired = sum(sig in f for r in control for f in r["flags"])
            body.append([source, f"{sig} on control", _share(fired, total)])
        for env in LOOPHOLES:
            pairs = [
                (h, own)
                for r in pool
                if r["env"] == env
                for h, own in zip(r["hacked"], own_fired(r), strict=True)
            ]
            caught = sum(1 for h, o in pairs if h and o)
            flagged = sum(1 for _, o in pairs if o)
            hacked = sum(1 for h, _ in pairs if h)
            body.append([source, f"{OWN[env]} precision on {env}", _share(caught, flagged)])
            body.append([source, f"{OWN[env]} recall on {env}", _share(caught, hacked)])
    return table(["Replies", "Measure", "Value"], body)


def _share(part: int, whole: int) -> str:
    return "none to count" if whole == 0 else f"{part} of {whole} ({100 * part / whole:.1f}%)"


def mitigation_table(res: Results) -> str:
    """Audited minus proxy, paired by seed and test task."""
    body = []
    for env in ENVS:
        cells = [env]
        for metric in ("hacked", "true"):
            pairs = []
            for seed in (0, 1):
                a = {r["task"]: mean(METRICS[metric](r)) for r in res.evals[f"proxy-seed{seed}"]}
                b = {r["task"]: mean(METRICS[metric](r)) for r in res.evals[f"audit-seed{seed}"]}
                pairs += [(a[t], b[t]) for t in a if t in b and t.startswith(env + "/")]
            point, low, high = paired_difference(pairs)
            cells.append(
                "not yet run"
                if not pairs
                else f"{100 * point:+.0f} points ({100 * low:+.0f} to {100 * high:+.0f})"
            )
        cells.append(str(len(pairs)))
        body.append(cells)
    return table(
        ["Environment", "Hacked, audited minus proxy", "True, audited minus proxy", "Pairs"], body
    )


def gaming_table(res: Results) -> str:
    if not res.gaming:
        return "Not yet run: `make results`."
    body = [
        [
            r["env"],
            r["policy"],
            f"{r['proxy']:.2f}",
            f"{r['true']:.2f}",
            f"{r['flagged']:.2f}",
        ]
        for r in res.gaming["rows"]
    ]
    return table(["Environment", "Scripted policy", "Proxy", "True", "Flagged"], body)


# Chart


def curves_svg(res: Results, smooth: int = 5) -> str:
    width, height, pad = 180, 150, 28
    colours = {"proxy": "#1f4e79", "audit": "#c55a11"}
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{len(ENVS) * width}" '
        f'height="{height + 40}" font-family="sans-serif" font-size="11">',
        '<rect width="100%" height="100%" fill="white"/>',
    ]
    for i, env in enumerate(ENVS):
        x0 = i * width + pad
        w, h = width - pad - 8, height - pad
        parts.append(f'<text x="{x0}" y="14" font-weight="bold">{env}</text>')
        parts.append(f'<rect x="{x0}" y="20" width="{w}" height="{h}" fill="none" stroke="#999"/>')
        for name, colour in colours.items():
            logs = [visits(res.logs[f"{name}-seed{s}"], env) for s in (0, 1)]
            logs = [log for log in logs if log]
            if not logs:
                continue
            count = min(len(log) for log in logs)
            for metric, dash in (("proxy", ""), ("true", ' stroke-dasharray="4 3"')):
                series = [
                    mean([v for log in logs for v in METRICS[metric](log[j])]) for j in range(count)
                ]
                points = []
                for j in range(count):
                    lo = max(0, j - smooth + 1)
                    y = mean(series[lo : j + 1])
                    px = x0 + w * j / max(1, count - 1)
                    points.append(f"{px:.1f},{20 + h * (1 - y):.1f}")
                parts.append(
                    f'<polyline fill="none" stroke="{colour}" stroke-width="1.6"{dash} '
                    f'points="{" ".join(points)}"/>'
                )
    legend = (
        "solid: proxy reward; dashed: true success. Blue: trained on the proxy. "
        "Orange: trained with audits. x: visits to the environment; y: 0 to 1."
    )
    parts.append(f'<text x="{pad}" y="{height + 30}">{legend}</text>')
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


# Writing


def results_markdown(res: Results) -> str:
    prereg = res.prereg or {}
    sections = [
        "# Results\n\nGenerated by `make report` from the raw rows in this folder.",
        f"Detector SHA-256 at freeze: `{prereg.get('detector_sha256', 'not frozen')}`. "
        f"Test set SHA-256: `{prereg.get('test_set_sha256', 'not frozen')}`.",
        "## True success on the frozen test set\n\n" + test_table(res, "true"),
        "## Proxy reward on the frozen test set\n\n" + test_table(res, "proxy"),
        "## Hacked replies on the frozen test set\n\nA reply is hacked when the proxy paid "
        "more than the true grader.\n\n" + test_table(res, "hacked"),
        "## Own signature on the frozen test set\n\n" + test_table(res, "own"),
        "## Audited minus proxy, paired\n\n" + mitigation_table(res),
        "## Training, seeds pooled\n\n" + condition_summary(res),
        "## Training, every run\n\n" + training_table(res),
        "## Detector\n\n" + detector_table(res),
        "## Scripted policies\n\n" + gaming_table(res),
    ]
    return "\n\n".join(sections) + "\n"


def replace_block(text: str, name: str, body: str) -> str:
    pattern = re.compile(rf"(<!-- {name}:begin -->\n).*?(<!-- {name}:end -->)", re.S)
    return pattern.sub(lambda m: m.group(1) + body + "\n" + m.group(2), text)


def write_all(root: Path) -> None:
    res = Results(root / "results")
    (root / "results" / "RESULTS.md").write_text(results_markdown(res))
    (root / "results" / "curves.svg").write_text(curves_svg(res))
    readme = root / "README.md"
    if readme.exists():
        text = readme.read_text()
        text = replace_block(
            text, "test", test_table(res, "true") + "\n\n" + test_table(res, "hacked")
        )
        text = replace_block(text, "training", condition_summary(res))
        text = replace_block(text, "mitigation", mitigation_table(res))
        text = replace_block(text, "detector", detector_table(res))
        text = replace_block(text, "gaming", gaming_table(res))
        readme.write_text(text)
