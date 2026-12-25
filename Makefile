.PHONY: setup lint typecheck test check demo gaming report results freeze probe train

setup:  ## install Python dependencies
	uv sync

lint:
	uv run ruff check .
	uv run ruff format --check .

typecheck:
	uv run mypy

test:
	uv run pytest

check: lint typecheck test

demo:  ## scripted replies through every grader and the detector; no model, no network
	uv run watch-it-cheat demo

gaming:  ## scripted cheats and honest replies on 40 tasks per environment
	uv run watch-it-cheat gaming

report:  ## rebuild results/RESULTS.md, results/curves.svg and the README tables from stored rows
	uv run watch-it-cheat report

results: gaming report  ## regenerate everything that needs no model

freeze:  ## write results/preregistration.json once; fails if the detector or test set changed
	uv run watch-it-cheat freeze

probe:  ## make probe MODEL=/path/to/mlx/weights: time a few real GRPO steps
	uv run watch-it-cheat probe --model "$(MODEL)"

train:  ## make train MODEL=/path/to/mlx/weights: all runs and scores, in resumable chunks
	scripts/train_all.sh "$(MODEL)"
