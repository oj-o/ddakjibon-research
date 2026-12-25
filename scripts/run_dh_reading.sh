#!/bin/bash
# The whole type-and-relation study, detached. CPU part and GPU part run side by side; the open-model reading follows the training.
cd "$(dirname "$0")/.."; export PYTHONPATH=scripts PYTHONWARNINGS=ignore OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
PY=.venv-dh/bin/python; say() { echo "$(date '+%F %T') $*" >> data/dh/status.log; }
again() { for k in $(seq ${TRIES:-8}); do "$@" && { say "done $*"; return 0; }; say "FAILED $* (try $k)"; sleep $((k * 60)); done; return 1; }
:


again python3 scripts/genre_models.py all >> data/genres/run.log 2>&1
again python3 scripts/dh_people.py all > data/dh/people.log 2>&1
say "all finished"
