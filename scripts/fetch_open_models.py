"""Download the open-weight raters, pinned by revision, in parallel ranges; every file is checked against its published hash."""
import concurrent.futures
import hashlib
import json
import subprocess
import time
import urllib.request
from pathlib import Path

MODELS = {  # order = order of use
    "ministral": ("mistralai/Ministral-3-14B-Instruct-2512", "d5c22c88d8d86ab6a1eb7a0a804720a111810dee"),
    "gemma": ("google/gemma-4-31B-it-qat-w4a16-ct", "52f3f65bc7a02d555763bc923bd1d9094898219d"),
    "exaone": ("LGAI-EXAONE/EXAONE-4.5-33B-AWQ", "31e6a965d0661bbe4a8b895e22a77f8271772ba0"),
    "qwen": ("cyankiwi/Qwen3.8-27B-AWQ-INT4", "e3a700906e6a73ba4290b1873dc2ba8198527ab5"),
}
CHUNK, ROOT = 64 << 20, Path("data/models")
done_bytes = 0


def part(url, path, start, end):
    global done_bytes
    for attempt in range(20):
        try:
            request = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
            with urllib.request.urlopen(request, timeout=60) as r:
                body = r.read()
            if len(body) != end - start + 1:
                raise OSError("short read")
            with path.open("r+b") as out:
                out.seek(start)
                out.write(body)
            done_bytes += len(body)
            return
        except OSError:
            time.sleep(min(60, 2 ** attempt))
    raise RuntimeError(f"gave up on {path.name} at {start}")


def main():
    global done_bytes
    plan = []
    for name, (repo, revision) in MODELS.items():
        with urllib.request.urlopen(f"https://huggingface.co/api/models/{repo}/revision/{revision}?blobs=true", timeout=60) as r:
            for f in json.load(r)["siblings"]:
                if not f["rfilename"].endswith((".py", ".md", ".png", ".gitattributes")) and not f["rfilename"].startswith("consolidated"):
                    plan.append((name, f"https://huggingface.co/{repo}/resolve/{revision}/{f['rfilename']}", f["rfilename"], f["size"], (f.get("lfs") or {}).get("sha256")))
    total = sum(p[3] for p in plan)

    def publish(state="running"):
        subprocess.run(["python3", "scripts/job_progress.py", "open-0-fetch", "--session", "공개 모델 비교", "--title", "0. 모델 4종 내려받기",
                        "--unit", "GB", "--done", f"{done_bytes / 1e9:.1f}", "--total", f"{total / 1e9:.1f}", "--state", state], check=False)

    publish()
    with concurrent.futures.ThreadPoolExecutor(10) as pool:
        for name in MODELS:
            for _, url, file, size, sha in (p for p in plan if p[0] == name):
                target, partial = ROOT / name / file, ROOT / name / (file + ".part")
                target.parent.mkdir(parents=True, exist_ok=True)
                if target.exists():
                    done_bytes += size
                    continue
                with partial.open("wb") as out:
                    out.truncate(size)
                jobs = [pool.submit(part, url, partial, a, min(a + CHUNK, size) - 1) for a in range(0, size, CHUNK)]
                for job in concurrent.futures.as_completed(jobs):
                    job.result()
                    publish()
                if sha:
                    digest = hashlib.sha256()
                    with partial.open("rb") as data:
                        while block := data.read(1 << 24):
                            digest.update(block)
                    if digest.hexdigest() != sha:
                        raise RuntimeError(f"hash mismatch: {name}/{file}")
                partial.rename(target)
            (ROOT / name / "READY").touch()
            print(time.strftime("%H:%M:%S"), name, "ready", flush=True)
    publish("done")


if __name__ == "__main__":
    main()
