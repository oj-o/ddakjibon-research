#!/usr/bin/env python3
"""Live progress of the genre-transfer pipeline. Read-only; Ctrl-C only closes this view."""
import argparse
import json
import re
import subprocess
import time
import unicodedata
from datetime import datetime, timedelta
from pathlib import Path

RUN = Path(__file__).resolve().parents[1] / "runs/transfer"
# Estimated minutes per stage: seed-1 timings for the main run, rough guesses for the rest.
MINUTES = {"pretrain": 9, "adapt": 6, "scratch": 7, "sensitivity": 42, "benchmark": 15, "tests": 0.5}


def text(name):
    path = RUN / name
    return path.read_text(encoding="utf-8", errors="replace") if path.exists() else ""


def rows(name):
    out = []
    for line in text(name).splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            pass  # a line still being written
    return out


def pad(label, width):
    return label + " " * (width - sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in label))


def stages():
    neural = rows("neural.jsonl")
    count = lambda seed, *names: sum(r["seed"] == seed and r["condition"] in names for r in neural)
    tail = re.split(r"best valid_bpc=.*", text("run.log"))[-1]
    steps = [int(s) for s in re.findall(r"^step=(\d+) ", tail, re.M)]
    found = []
    current = True  # the first unfinished pretraining owns the steps in the log tail
    for seed in (1, 2, 3):
        if (RUN / f"pretrain_seed{seed}.pt").exists():
            step = 30000
        else:
            step = steps[-1] if current and steps else 0
            current = False
        found += [(f"seed {seed} 사전학습", step, 30000, MINUTES["pretrain"]),
                  (f"seed {seed} 적응", count(seed, "adapt_mystery", "adapt_control"), 18, MINUTES["adapt"]),
                  (f"seed {seed} scratch", count(seed, "scratch"), 9, MINUTES["scratch"])]
    bench = 30 if (RUN / "benchmark.json").exists() else len(re.findall(r"^benchmark seed", text("benchmark.log"), re.M))
    found += [("민감도 실험", len(rows("sensitivity.jsonl")), 162, MINUTES["sensitivity"]),
              ("벤치마크", bench, 30, MINUTES["benchmark"]),
              ("최종 테스트", int(bool(re.search(r"^OK", text("tests.log"), re.M))), 1, MINUTES["tests"]),
              ("결과 리포트", int("DONE report" in text("status.log")), 1, 0.1)]
    return found


def clock(minutes):
    hours, rest = divmod(round(minutes), 60)
    return f"{hours}시간 {rest:02d}분" if hours else f"{rest}분"


def alive():
    pid = text("pipeline.pid").strip()
    try:
        return "run_all_detached" in Path(f"/proc/{int(pid)}/cmdline").read_text()
    except (ValueError, OSError):
        return False


def bar(fraction, width=30):
    full = int(fraction * width)
    return "█" * full + "░" * (width - full)


def render():
    found = stages()
    total = sum(m for *_, m in found)
    finished = sum(min(1, d / n) * m for _, d, n, m in found)
    lines = [f"딱지본 장르 적응 실험   {datetime.now():%H:%M:%S}", "",
             f"{pad('전체(시간 추정)', 18)} {bar(finished / total)} {100 * finished / total:5.1f}%", ""]
    active = next((name for name, d, n, _ in found if d < n), None)
    for name, d, n, minutes in found:
        mark = "  ◀ 현재" if name == active else ""
        todo = minutes * (1 - min(1, d / n))
        state = f"남은 {clock(todo)}" if d < n else "완료"
        lines.append(f"{pad(name, 18)} {bar(min(1, d / n))} {100 * min(1, d / n):5.1f}%  {pad(f'{d:,}/{n:,}', 13)} {state}{mark}")
    left = total - finished
    lines += ["", "모두 완료" if active is None else
              f"전체 남은 시간 {clock(left)} (예상 완료 {datetime.now() + timedelta(minutes=left):%m-%d %H:%M}, 추정치)",
              "실행 상태: " + ("실행 중 (서버에서 독립 실행)" if alive() else
              "!! 멈춤. 재시작: setsid nohup scripts/run_all_detached.sh > /dev/null 2>&1 < /dev/null &")]
    logs = [p for p in RUN.glob("*.log")]
    if logs:
        newest = max(logs, key=lambda p: p.stat().st_mtime)
        last = [l for l in newest.read_text(errors="replace").splitlines() if l.strip()][-1:]
        age = time.time() - newest.stat().st_mtime
        lines.append(f"최근 로그 ({age:.0f}초 전, {newest.name}): {(last or ['-'])[0][:90]}")
    failed = [l for l in text("status.log").splitlines() if " FAILED " in l]
    if failed:
        lines.append(f"!! 실패 기록 {len(failed)}건 (자동 재시도, 최대 3회): {failed[-1]}")
    try:
        gpu = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,temperature.gpu",
                              "--format=csv,noheader"], capture_output=True, text=True, timeout=5).stdout.strip()
        lines.append(f"GPU 사용률, 메모리, 온도(°C): {gpu}")
    except (OSError, subprocess.TimeoutExpired):
        pass
    return "\n".join(lines), active is None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--once", action="store_true", help="print once and exit")
    parser.add_argument("--every", type=float, default=5, help="refresh interval in seconds")
    args = parser.parse_args()
    try:
        while True:
            view, finished = render()
            print(view if args.once else f"\033[2J\033[H{view}\n\nCtrl-C로 닫아도 학습은 계속됩니다.", flush=True)
            if args.once or finished:
                return
            time.sleep(args.every)
    except KeyboardInterrupt:
        print()


if __name__ == "__main__":
    main()
