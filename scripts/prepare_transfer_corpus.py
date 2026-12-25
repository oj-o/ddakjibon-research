#!/usr/bin/env python3
"""Build the leave-one-work-out genre-transfer corpus.

Holds out every mystery work and a matched set of non-mystery works from the same
series (조선신소설총서), and leaves the remaining original train/valid documents
for pretraining. Held-out works and validation documents are screened for textual
overlap because identical works occur under different titles in this corpus.
"""
import argparse
import itertools
import json
import math
import re
import statistics
from collections import defaultdict
from pathlib import Path

SERIES = "조선신소설총서"
# Labelled in the title as detective/adventure fiction, so unsuitable as controls.
GENRE_LABEL = re.compile(r"探偵|탐정|冒險|모험")


def shingles(text, n=5):
    text = re.sub(r"[^가-힣]+", "", text)
    return {text[i:i + n] for i in range(len(text) - n + 1)}


def containment(a, b):
    return len(a & b) / max(1, min(len(a), len(b)))


def features(docs):
    text = "".join(doc["text"] for doc in docs)
    size = len(text)
    years = [int(doc["metadata"]["발행년"][:4]) for doc in docs]
    return [
        statistics.mean(years),
        math.log(size),
        sum(0xE000 <= ord(c) <= 0xF8FF for c in text) / size,
        sum("㐀" <= c <= "鿿" for c in text) / size,
        text.count(" ") / size,
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("data/processed/documents.jsonl"))
    parser.add_argument("--classification", type=Path, default=Path("data/mystery/classification.json"))
    parser.add_argument("--output", type=Path, default=Path("data/transfer"))
    parser.add_argument("--max-control-overlap", type=float, default=0.03)
    parser.add_argument("--max-valid-overlap", type=float, default=0.05)
    args = parser.parse_args()

    docs = [json.loads(line) for line in args.input.open(encoding="utf-8")]
    mystery_ids = set(json.loads(args.classification.read_text())["local_found_record_ids"])
    sets = {doc["record_id"]: shingles(doc["text"]) for doc in docs}
    overlap = defaultdict(dict)
    for a, b in itertools.combinations(sets, 2):
        overlap[a][b] = overlap[b][a] = containment(sets[a], sets[b])

    works = defaultdict(list)
    for doc in docs:
        works[doc["work_key"]].append(doc)
    mystery = sorted({d["work_key"] for d in docs if d["record_id"] in mystery_ids})

    def outside_overlap(key):
        own = {d["record_id"] for d in works[key]}
        return max(v for i in own for j, v in overlap[i].items() if j not in own)

    pool = [
        key for key, group in works.items()
        if key not in mystery
        and all(SERIES in (d["metadata"].get("주제명") or "") for d in group)
        and all(re.match(r"\d{4}", d["metadata"].get("발행년") or "") for d in group)
        and not any(GENRE_LABEL.search(d["metadata"].get("표제") or "") for d in group)
        and outside_overlap(key) < args.max_control_overlap
    ]
    feats = {key: features(works[key]) for key in pool + mystery}
    scale = [statistics.pstdev(column) or 1.0 for column in zip(*feats.values())]

    def distance(a, b):
        return math.sqrt(sum(((x - y) / s) ** 2 for x, y, s in zip(feats[a], feats[b], scale)))

    # Greedy matching over all pairs, closest first; deterministic.
    matched = {}
    for _, m, c in sorted((distance(m, c), m, c) for m in mystery for c in pool):
        if m not in matched and c not in matched.values():
            matched[m] = c

    held = {d["record_id"] for m, c in matched.items() for d in works[m] + works[c]}
    train = [d for d in docs if d["split"] == "train" and d["record_id"] not in held]
    train_ids = {d["record_id"] for d in train}
    valid, dropped = [], []
    for d in docs:
        if d["split"] == "valid" and d["record_id"] not in held:
            worst = max(v for j, v in overlap[d["record_id"]].items() if j in train_ids)
            (valid if worst < args.max_valid_overlap else dropped).append(d)

    args.output.mkdir(parents=True, exist_ok=True)

    def dump(name, rows):
        with (args.output / name).open("w", encoding="utf-8") as out:
            for d in rows:
                out.write(json.dumps(d, ensure_ascii=False) + "\n")

    dump("pretrain_train.jsonl", train)
    dump("pretrain_valid.jsonl", valid)
    folds = []
    for index, m in enumerate(mystery):
        c = matched[m]
        folds.append({
            "index": index, "mystery": m, "control": c, "distance": distance(m, c),
            "mystery_ids": [d["record_id"] for d in works[m]],
            "control_ids": [d["record_id"] for d in works[c]],
            "mystery_features": feats[m], "control_features": feats[c],
            "mystery_max_overlap": outside_overlap(m),
            "control_max_overlap": outside_overlap(c),
        })
    dump("mystery.jsonl", [d for f in folds for d in works[f["mystery"]]])
    dump("control.jsonl", [d for f in folds for d in works[f["control"]]])
    leaks = [
        {"a": a, "b": b, "overlap": overlap[a][b]}
        for a, b in itertools.combinations(sets, 2) if overlap[a][b] >= args.max_valid_overlap
    ]
    split = {d["record_id"]: d["split"] for d in docs}
    title = {d["record_id"]: d["metadata"].get("표제") for d in docs}
    for row in leaks:
        for side in ("a", "b"):
            row[f"{side}_title"], row[f"{side}_split"] = title[row[side]], split[row[side]]
    manifest = {
        "feature_names": ["year", "log_characters", "pua_ratio", "hanja_ratio", "space_ratio"],
        "control_pool_size": len(pool),
        "folds": folds,
        "pretrain_train": {"documents": len(train), "characters": sum(len(d["text"]) for d in train)},
        "pretrain_valid": {"documents": len(valid), "characters": sum(len(d["text"]) for d in valid)},
        "valid_dropped_for_overlap": [d["metadata"].get("표제") for d in dropped],
        "cross_split_overlaps_in_original_split": [r for r in leaks if r["a_split"] != r["b_split"]],
    }
    (args.output / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for f in folds:
        print(f["index"], f["mystery"], "<->", f["control"], f"d={f['distance']:.2f}",
              [round(x, 3) for x in f["mystery_features"]], [round(x, 3) for x in f["control_features"]])
    print({k: manifest[k] for k in ("control_pool_size", "pretrain_train", "pretrain_valid", "valid_dropped_for_overlap")})
    print("cross-split overlaps in original split:", len(manifest["cross_split_overlaps_in_original_split"]))


if __name__ == "__main__":
    main()
