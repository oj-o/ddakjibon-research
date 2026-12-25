#!/usr/bin/env python3
"""Show any job on the monitoring page: one button per --session, one bar per stage.
Session names and titles are visible to everyone with the link.

  python3 job_progress.py ocr-1 --session "문서 OCR" --title "1단계 추출" --done 30 --total 100
  python3 job_progress.py ocr-2 --session "문서 OCR" --title "2단계 교정" --total 50 --state pending
  python3 job_progress.py ocr-1 --state done        (or: failed)
"""
import argparse
import json
import os
import re
import time
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("name", help="unique stage id")
parser.add_argument("--session")
parser.add_argument("--title")
parser.add_argument("--done", type=float)
parser.add_argument("--total", type=float)
parser.add_argument("--unit")
parser.add_argument("--state", choices=("pending", "running", "done", "failed"), default="running")
args = parser.parse_args()
if not re.fullmatch(r"[\w-]+", args.name):
    parser.error("name may contain only letters, digits, _ and -")
folder = Path.home() / ".local/state/job-monitor"
folder.mkdir(parents=True, exist_ok=True)
path = folder / f"{args.name}.json"
now = time.time()
old = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
if args.state == "pending" or (args.state == "running" and old.get("state", "running") != "running"):
    old = {k: old[k] for k in ("session", "title", "total", "unit") if k in old}  # a fresh start
data = {"title": args.name, "unit": "", "done": 0, "total": 1, "started": now, **old}
data.update({k: v for k, v in vars(args).items() if k != "name" and v is not None}, updated=now)
if args.state == "done":
    data["done"] = data["total"]
data.setdefault("first_done", data["done"])
gained = data["done"] - data["first_done"]
data["seconds_left"] = (now - data["started"]) / gained * (data["total"] - data["done"]) if gained > 0 else None
# The rate of the last 60 minutes, not since the start: a slow start-up (loading a model) or work that grows
# heavier as it goes made the average-rate estimate wrong by half (RESULTS_EVAL_MONITOR.md, M1).
history = [p for p in data.get("history", []) if now - p[0] <= 3600] + [[now, data["done"]]]
data["history"] = history
span, step = history[-1][0] - history[0][0], history[-1][1] - history[0][1]
if span >= 300 and step > 0 and args.state == "running":
    data["seconds_left"] = span / step * (data["total"] - data["done"])
temporary = path.with_suffix(".tmp")
temporary.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
os.replace(temporary, path)
