#!/usr/bin/env bash
# Waits for the API stage, then trains the three seeds in turn. Safe to start again: finished parts are skipped.
cd "$(dirname "$0")/.." || exit 1
export PYTHONPATH=scripts
while [ "$(python3 -c 'import json,pathlib;print(json.loads((pathlib.Path.home()/".local/state/job-monitor/add-2-api.json").read_text())["state"])')" != done ]; do sleep 15; done
for seed in 1 2 3; do
  .venv/bin/python -u scripts/followup_gpu.py --seed $seed || { python3 scripts/job_progress.py add-3-gpu-$seed --state failed; exit 1; }
  .venv/bin/python scripts/analyze_followup_gpu.py
done
