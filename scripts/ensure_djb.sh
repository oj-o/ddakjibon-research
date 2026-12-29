#!/bin/bash
# Keeps this study's own background programs running after a server reboot or crash (user, 12-29: "gpu 서버가 끊겨도 재시도, 계속 진행").
# Run from cron every 5 minutes and @reboot. Each program is started only if it is not already running; nothing else is touched.
#   GPU queue runner (data/queue.txt), CPU queue runner (data/queue_cpu.txt), timeline watcher, monitor page on 127.0.0.1:8765 and its tunnel.
# A queue line cut off by the crash is not in <queue>.done, so the runner starts it again from the top (the runner's own retry rule applies).
# Every start is noted in data/ensure.log (no keys or URLs).
cd "$(dirname "$0")/.." || exit 1
L=data/ensure.log; now() { date '+%F %T'; }
up() { pgrep -u "$(id -un)" -f -- "$1" > /dev/null; }
start() { echo "$(now) start: $2" >> $L; setsid nohup bash -c "$2" > /dev/null 2>&1 < /dev/null & }

# wait for the GPU driver after a boot (at most 5 minutes)
for _ in $(seq 30); do nvidia-smi > /dev/null 2>&1 && break; sleep 10; done

up "run_queue_named.sh data/queue.txt"     || start gpu "bash scripts/run_queue_named.sh data/queue.txt"
up "run_queue_named.sh data/queue_cpu.txt" || start cpu "bash scripts/run_queue_named.sh data/queue_cpu.txt"
up "scripts/timeline.py watch"             || start timeline ".venv-dh/bin/python scripts/timeline.py watch >> data/timeline/watch.log 2>&1"
up "scripts/monitor_web.py --port 8765"    || start monitor "PYTHONPATH=scripts python3 scripts/monitor_web.py --port 8765 --host 127.0.0.1 >> runs/transfer/monitor_web.out 2>&1"
up "tunnel --no-autoupdate --url http://127.0.0.1:8765" || start tunnel "/home/doit/.local/bin/cloudflared tunnel --no-autoupdate --url http://127.0.0.1:8765 > runs/transfer/tunnel.out 2>&1"
exit 0
