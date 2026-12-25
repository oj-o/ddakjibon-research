#!/usr/bin/env python3
"""Instructions typed on the monitoring page, for the Claude session that looks after this research.

  inbox.py wait               block until an unanswered instruction exists, print it, exit (keeps a heartbeat for the page)
  inbox.py reply ID TEXT      answer it (state: done; --working for an interim note)
  inbox.py list               everything so far
  inbox.py passwd             choose a new passphrase (typed twice, not shown); works at once, no restart needed
Instructions are accepted only with the passphrase in ~/.config/ddakji-monitor/passphrase.
"""
import getpass
import json
import os
import secrets
import sys
import threading
import time
from pathlib import Path

FOLDER = Path.home() / ".local/state/ddakji-inbox"
FILE, BEAT, SECRET = FOLDER / "messages.jsonl", FOLDER / "heartbeat", Path.home() / ".config/ddakji-monitor/passphrase"
_lock = threading.Lock()


def passphrase():
    if not SECRET.exists():
        SECRET.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        with os.fdopen(os.open(SECRET, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "w") as out:
            out.write(secrets.token_urlsafe(15) + "\n")
    return SECRET.read_text(encoding="utf-8").strip()


def choose():
    first = getpass.getpass("새 암호 (12자 이상): ").strip()
    if len(first) < 12:
        sys.exit("너무 짧습니다. 이 주소는 인터넷에 열려 있으므로 12자 이상으로 정해 주세요.")
    if getpass.getpass("한 번 더: ").strip() != first:
        sys.exit("두 암호가 다릅니다. 바꾸지 않았습니다.")
    SECRET.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    fresh = SECRET.with_suffix(".new")
    with os.fdopen(os.open(fresh, os.O_CREAT | os.O_TRUNC | os.O_WRONLY, 0o600), "w", encoding="utf-8") as out:
        out.write(first + "\n")
    fresh.replace(SECRET)
    print("암호를 바꾸었습니다.")


def append(row):
    FOLDER.mkdir(parents=True, exist_ok=True, mode=0o700)
    with _lock, os.fdopen(os.open(FILE, os.O_CREAT | os.O_APPEND | os.O_WRONLY, 0o600), "a", encoding="utf-8") as out:
        out.write(json.dumps({"time": time.time(), **row}, ensure_ascii=False) + "\n")


def add(text):
    key = f"{time.strftime('%m%d-%H%M%S')}-{secrets.token_hex(2)}"
    append({"id": key, "text": text})
    return key


def thread():
    found = {}
    for line in FILE.read_text(encoding="utf-8").splitlines() if FILE.exists() else []:
        r = json.loads(line)
        if "text" in r:
            found[r["id"]] = {"id": r["id"], "time": r["time"], "text": r["text"], "state": "waiting", "replies": []}
        elif r["id"] in found:
            found[r["id"]]["state"] = r["state"]
            found[r["id"]]["replies"].append({"time": r["time"], "text": r["reply"]})
    return list(found.values())


def connected():
    return BEAT.exists() and time.time() - BEAT.stat().st_mtime < 90


def main():
    if sys.argv[1] == "wait":
        FOLDER.mkdir(parents=True, exist_ok=True, mode=0o700)
        while not (new := [m for m in thread() if m["state"] == "waiting"]):
            BEAT.touch()
            time.sleep(3)
        for m in new:
            print(f"WEB INSTRUCTION {m['id']}:\n{m['text']}\n")
    elif sys.argv[1] == "passwd":
        choose()
    elif sys.argv[1] == "reply":
        working = "--working" in sys.argv
        args = [a for a in sys.argv[2:] if a != "--working"]
        append({"id": args[0], "reply": args[1], "state": "working" if working else "done"})
    else:
        for m in thread():
            print(json.dumps(m, ensure_ascii=False))


if __name__ == "__main__":
    main()
