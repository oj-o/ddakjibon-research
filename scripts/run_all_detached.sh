#!/usr/bin/env bash
# Runs the whole study unattended. Start it detached so it survives logout:
#   setsid nohup scripts/run_all_detached.sh > /dev/null 2>&1 < /dev/null &
# Finished work is skipped, so it is also safe to rerun after a crash or reboot.
set -uo pipefail
cd "$(dirname "$0")/.."
run=runs/transfer
mkdir -p "$run"
exec 9> "$run/pipeline.lock"
flock -n 9 || { echo "already running"; exit 1; }
echo $$ > "$run/pipeline.pid"
source .venv/bin/activate
export PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore
note() { echo "$(date '+%F %T') $*" >> "$run/status.log"; }

repair() {  # drop a half-written last line left by a killed process
  python - "$run" <<'PY'
import json, pathlib, sys
for path in pathlib.Path(sys.argv[1]).glob("*.jsonl"):
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    if lines:
        try:
            json.loads(lines[-1])
        except json.JSONDecodeError:
            path.write_text("".join(l + "\n" for l in lines[:-1]), encoding="utf-8")
PY
}

stage() {  # stage <name> <log> <command...>: up to three attempts
  local name=$1 log=$2; shift 2
  for attempt in 1 2 3; do
    repair
    note "START $name (attempt $attempt)"
    if "$@" >> "$run/$log" 2>&1 9>&-; then note "DONE $name"; return 0; fi
    note "FAILED $name (attempt $attempt)"
    sleep 60
  done
  return 1
}

note "PIPELINE START pid=$$"
[ -f data/transfer/manifest.json ] || stage corpus run.log python scripts/prepare_transfer_corpus.py
[ "$(wc -l < "$run/ngram.jsonl" 2>/dev/null || echo 0)" -ge 27 ] || stage ngram run.log python scripts/genre_transfer.py ngram
for seed in 1 2 3; do
  for step in pretrain adapt scratch; do
    stage "$step-seed$seed" run.log python scripts/genre_transfer.py "$step" --seed "$seed"
  done
done
stage analysis analysis.log python scripts/analyze_genre_transfer.py
stage sensitivity sensitivity.log python scripts/transfer_sensitivity.py
[ -f "$run/benchmark.json" ] || stage benchmark benchmark.log python scripts/benchmark_transfer.py
stage tests tests.log python -m unittest discover -s tests -v
stage report report.log python scripts/report_transfer.py
note "PIPELINE END"
