#!/usr/bin/env bash
# Section E of EXPERIMENT_FOLLOWUP.md: spends the last of the credit. Stops by itself when the account is empty.
cd "$(dirname "$0")/.." || exit 1
export PYTHONPATH=scripts
for only in '^align' '^annotate_masked'; do
  .venv/bin/python -u scripts/openai_followup.py run --rest --budget 510.2 --workers 12 --only "$only" || break
done
python3 scripts/job_progress.py add-5-api --state done
