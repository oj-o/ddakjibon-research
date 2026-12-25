#!/usr/bin/env python3
"""Encode pre-1946 public-domain texts of the Open Korean Historical Corpus (CC BY-NC 4.0) for pretraining.

Uses the vocabulary of the first experiment, so BPC stays comparable. Drops any text that shares long passages
with a held-out or validation work of that experiment, and texts that the vocabulary covers poorly.
"""
import array
import json
import random
import re
from collections import Counter
from pathlib import Path

import torch

from genre_transfer import UNK, Experiment

SOURCE = Path("data/external/okhc")
OUT = Path("data/external/okhc_pretrain.pt")
GRAM = 12


def grams(text):
    text = re.sub(r"[^가-힣-]+", "", text)
    return (text[i:i + GRAM] for i in range(len(text) - GRAM + 1))


def main():
    exp = Experiment(Path("data/transfer"))
    held = {g for d in [*exp.by_id.values(), *exp.pre_valid] for g in grams(d["text"])}
    print("protected 12-grams", len(held), flush=True)
    stats, kept, dropped = {}, [], []
    for path in sorted([*SOURCE.glob("news_archive*.jsonl"), SOURCE / "magazine.jsonl", SOURCE / "gongu.jsonl"]):
        c = Counter()
        for line in path.open(encoding="utf-8"):
            r = json.loads(line)
            text, year = r["text"].replace("\r", ""), str(r.get("year") or "")
            c["read"] += 1
            if r["copyright_status"] != "Public Domain" or "REMOVED DUE TO" in text:
                c["not_public"] += 1
            elif year[:4].isdigit() and int(year[:4]) > 1945:
                c["late"] += 1
            elif len(text) < 40:
                c["short"] += 1
            else:
                ids = [exp.stoi.get(ch, UNK) for ch in text]
                if ids.count(UNK) > 0.05 * len(ids):
                    c["poor_vocabulary"] += 1
                    continue
                shared = sum(g in held for g in grams(text))
                if shared >= 3:
                    c["overlap"] += 1
                    dropped.append((shared, r["id"], text[:60]))
                    continue
                c["kept"] += 1
                c["characters"] += len(ids)
                kept.append(array.array("i", ids))
        stats[path.name] = dict(c)
        print(path.name, dict(c), flush=True)
    random.Random(1).shuffle(kept)
    newline = array.array("i", [exp.stoi["\n"]] * 2)
    flat = array.array("i")
    for ids in kept:
        flat.extend(ids)
        flat.extend(newline)
    torch.save(torch.frombuffer(flat, dtype=torch.int32).clone(), OUT)
    dropped.sort(reverse=True)
    OUT.with_suffix(".json").write_text(json.dumps(
        {"characters": len(flat), "sources": stats, "dropped_for_overlap": dropped}, ensure_ascii=False, indent=1), encoding="utf-8")
    print("total characters", len(flat), "dropped for overlap", len(dropped), dropped[:15])


if __name__ == "__main__":
    main()
