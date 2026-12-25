#!/bin/bash
# Runs the lines of a queue file (default data/queue.txt) in order, one at a time, detached from any session. A line that ends well goes
# into <queue>.done as "ok <line>"; a line that fails is tried again (4 times, waiting longer each time), then marked "failed <line>".
# New lines can be added at any time. When nothing is left it waits for more.
# Control (scripts/queue_ctl.py, the control web page; 12-25):
#   <queue>.pause    exists -> no new line starts (the running one goes on)
#   <queue>.stop     exists when the running line ends -> it is marked "stopped <line>", not retried
#   "skipped <line>" in <queue>.done -> the line is passed over
#   <queue>.current  pid (= process group), start time and line of the running job
cd "$(dirname "$0")/.."; export PYTHONPATH=scripts PYTHONWARNINGS=ignore PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 PYTHONHASHSEED=0  # hash seed fixed 12-24 (study ⑨: set-order changed 27 masked books)
Q=${1:-data/queue.txt}; B=${Q%.txt}; D=$B.done; L=$B.log; P=$B.pause; C=$B.current; S=$B.stop; touch "$Q" "$D"
say() { echo "$(date '+%F %T') $*" >> "$L"; }
finished() { grep -qxF -e "ok $1" -e "failed $1" -e "skipped $1" -e "stopped $1" "$D"; }
echo $$ > "$B.runner.pid"; rm -f "$S"
say "queue started (pid $$)"
while true; do
  if [ -f "$P" ]; then sleep 20; continue; fi
  line=$(grep -v '^\s*#' "$Q" | grep -v '^\s*$' | while IFS= read -r c; do finished "$c" || { echo "$c"; break; }; done)
  if [ -z "$line" ]; then sleep 60; continue; fi
  for k in 1 2 3 4; do
    say "start (try $k): $line"
    setsid bash -c "$line" & pid=$!
    printf '%s\t%s\t%s\n' "$pid" "$(date +%s)" "$line" > "$C"
    wait "$pid"; rc=$?; rm -f "$C"
    if [ -f "$S" ]; then rm -f "$S"; echo "stopped $line" >> "$D"; say "STOPPED by control: $line"; break; fi
    if [ "$rc" = 0 ]; then echo "ok $line" >> "$D"; say "done: $line"; break; fi
    say "FAILED (try $k, exit $rc): $line"
    if [ "$k" = 4 ]; then echo "failed $line" >> "$D"; break; fi
    for _ in $(seq $((k * 9))); do sleep 20; finished "$line" && break; done     # k*3 minutes; a skip from the control page ends the wait
    if finished "$line"; then say "passed over by control: $line"; break; fi
  done
done
