#!/bin/bash
# The GPU queue: scripts/run_queue_named.sh on data/queue.txt (one manager script for both queues since 12-25).
exec bash "$(dirname "$0")/run_queue_named.sh" data/queue.txt
