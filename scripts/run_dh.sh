#!/bin/bash
# The whole type-and-relation study, detached. CPU part and GPU part run side by side; the open-model reading follows the training.
cd "$(dirname "$0")/.."; export PYTHONPATH=scripts PYTHONWARNINGS=ignore OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
PY=.venv-dh/bin/python; say() { echo "$(date '+%F %T') $*" >> data/dh/status.log; }
again() { for k in $(seq ${TRIES:-8}); do "$@" && { say "done $*"; return 0; }; say "FAILED $* (try $k)"; sleep $((k * 60)); done; return 1; }
( again $PY scripts/dh_learn.py && again $PY scripts/dh_map.py ) > data/dh/cpu.log 2>&1 &
CPU=$!
again $PY scripts/dh_neural.py > data/dh/neural.log 2>&1
again python3 scripts/genre_models.py all >> data/genres/run.log 2>&1
again python3 scripts/dh_people.py all > data/dh/people.log 2>&1
wait $CPU; say "all finished"
