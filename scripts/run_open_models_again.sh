#!/usr/bin/env bash
# After the first pass (PID $1) ends, runs whatever is still missing, twice at most.
cd "$(dirname "$0")/.." || exit 1
export PYTHONPATH=scripts
while kill -0 "$1" 2>/dev/null; do sleep 20; done
for pass in 2 3; do echo "PASS $pass"; .venv/bin/python -u scripts/open_models.py all; done
echo "FINISHED"
