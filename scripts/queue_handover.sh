#!/bin/bash
# Swaps a running queue manager for the current scripts/run_queue_named.sh without losing a line. Queued as one line
# ("bash scripts/queue_handover.sh <queue file> <tag>"), it marks itself done, ends the old manager (the nearest ancestor running run_queue*;
# bash -c may or may not sit between them)
# and starts the new one detached, which goes on with the next line.
cd "$(dirname "$0")/.."; Q=$1; LINE="bash scripts/queue_handover.sh $*"; B=${Q%.txt}
old=""; p=$PPID
while [ -n "$p" ] && [ "$p" -gt 1 ]; do
  if tr '\0' ' ' < "/proc/$p/cmdline" 2>/dev/null | grep -q "run_queue"; then old=$p; break; fi
  p=$(ps -o ppid= -p "$p" | tr -d ' ')
done
if [ -z "$old" ]; then echo "$(date '+%F %T') handover: no manager found, nothing done" >> "$B.log"; exit 1; fi
echo "$(date '+%F %T') handover: ending old manager $old, starting the new one" >> "$B.log"
echo "ok $LINE" >> "$B.done"
kill "$old"
sleep 2
setsid nohup bash scripts/run_queue_named.sh "$Q" > /dev/null 2>&1 < /dev/null &
exit 0
