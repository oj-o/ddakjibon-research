"""M4: GPU use every minute -> data/em/gpu.csv (time, util %, memory used/total MiB, other processes' memory MiB, ours MiB). No process names are kept."""
import os, subprocess, time
from pathlib import Path
OUT = Path("data/em/gpu.csv"); MINE = "/home/doit/1215-worktree"
if not OUT.exists(): OUT.write_text("time,util,used,total,ours,others,processes\n")
while True:
    try:
        u, used, total = [x.strip() for x in subprocess.check_output(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total", "--format=csv,noheader,nounits"], text=True).split(",")]
        ours = others = n = 0
        for l in subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"], text=True).splitlines():
            pid, mem = [x.strip() for x in l.split(",")]; n += 1
            try: mine = os.readlink(f"/proc/{pid}/cwd").startswith(MINE)
            except OSError: mine = False
            if mine: ours += int(mem)
            else: others += int(mem)
        with OUT.open("a") as f: f.write(f"{time.strftime('%F %T')},{u},{used},{total},{ours},{others},{n}\n")
    except Exception as e:
        with OUT.open("a") as f: f.write(f"{time.strftime('%F %T')},,,,,,error\n")
    time.sleep(60)
