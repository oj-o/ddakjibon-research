#!/usr/bin/env bash
# Source comparison first, then rescoring and lost calls, then Sol page reads with whatever is left.
cd "$(dirname "$0")/.." || exit 1
export PYTHONPATH=scripts
for only in '^align' '^annotate' '^read/'; do
  .venv/bin/python -u scripts/openai_followup.py run --budget 499.5 --workers 24 --only "$only" || exit 1
done
python3 scripts/job_progress.py add-2-api --state done
