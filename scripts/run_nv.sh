#!/bin/bash
# Narrative and language-model study, detached: separate models, retold passages, the open models' reading, the comparison of language models.
cd "$(dirname "$0")/.."; export PYTHONPATH=scripts PYTHONWARNINGS=ignore PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1
PY=.venv-dh/bin/python; say() { echo "$(date '+%F %T') $*" >> data/nv/status.log; }
again() { for k in 1 2 3 4; do "$@" && { say "done $*"; return 0; }; say "FAILED $* (try $k)"; sleep $((k * 120)); done; return 1; }
again $PY scripts/nv_models.py all > data/nv/models.log 2>&1
again $PY scripts/br_semantic.py > data/br/semantic.log 2>&1
python3 scripts/nv_read.py pilot qwen 18447 18749 > data/nv/read_pilot.log 2>&1
again python3 scripts/nv_read.py all > data/nv/read.log 2>&1
again $PY scripts/ml_compare.py all > data/nv/compare.log 2>&1
say "all finished"
