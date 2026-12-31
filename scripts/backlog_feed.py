"""When the GPU queue has nothing left to run, move the next pre-designed block of data/queue_backlog.txt into data/queue.txt.
The user, 12-31: "실험은 계속 진행, 비어있으면 다음 연구 계속 자동으로 진행". Called by ensure_djb.sh every 5 minutes; does nothing while
any line of the queue is still to run. Blocks start with a line '## <name>' and hold queue lines (comments allowed); each block is fed
once (data/queue_backlog.fed lists the fed names). Every feed is noted in data/ensure.log. No new research is invented here: only
blocks written (with their readings fixed in EXPERIMENT_SLM.md) beforehand."""
import time
from pathlib import Path

Q, D, B, F, L = (Path(p) for p in ("data/queue.txt", "data/queue.done", "data/queue_backlog.txt", "data/queue_backlog.fed", "data/ensure.log"))


def pending():
    done = set()
    for l in D.read_text(encoding="utf-8").splitlines() if D.exists() else []:
        for p in ("ok ", "failed ", "skipped ", "stopped "):
            if l.startswith(p): done.add(l[len(p):])
    return [l for l in Q.read_text(encoding="utf-8").splitlines() if l.strip() and not l.lstrip().startswith("#") and l not in done]


def blocks():
    out, name = [], None
    for l in B.read_text(encoding="utf-8").splitlines() if B.exists() else []:
        if l.startswith("## "): name = l[3:].strip(); out.append((name, []))
        elif name: out[-1][1].append(l)
    return out


def main():
    if pending(): return
    fed = set(F.read_text(encoding="utf-8").split("\n")) if F.exists() else set()
    for name, lines in blocks():
        if name in fed: continue
        with open(Q, "a", encoding="utf-8") as f: f.write(f"\n# backlog block: {name} (fed {time.strftime('%F %T')})\n" + "\n".join(lines) + "\n")
        with open(F, "a", encoding="utf-8") as f: f.write(name + "\n")
        with open(L, "a", encoding="utf-8") as f: f.write(f"{time.strftime('%F %T')} backlog: fed block '{name}' ({sum(1 for x in lines if x.strip() and not x.startswith('#'))} lines)\n")
        return
    with open(L, "a", encoding="utf-8") as f: f.write(f"{time.strftime('%F %T')} backlog: queue empty and no block left\n") if not (F.with_suffix(".empty")).exists() else None
    F.with_suffix(".empty").touch()


if __name__ == "__main__": main()
