#!/bin/sh
# Train and score from start to finish, in chunks that stop after about seven minutes.
# usage: scripts/train_all.sh MODEL_FOLDER
# Each chunk carries on from the last save. If the shared job queue of the machine that built
# this repository is next to it, chunks go through that queue.
set -u
model=$1
queue=../build-queue/heavy.py
while :; do
    set -- uv run --no-sync watch-it-cheat train --model "$model" --minutes 7
    if [ -f "$queue" ]; then
        python3 "$queue" --name watch-it-cheat --max-minutes 8 -- "$@"
    else
        "$@"
    fi
    code=$?
    [ "$code" -eq 3 ] || exit "$code"
done
