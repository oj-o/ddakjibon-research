#!/usr/bin/env python3
import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path


NL_MYSTERY_LIST = [
    "명금",
    "血淚의 美人(혈누의 미인)",
    "雙玉笛(쌍옥적)",
    "지킬과 하이드",
    "暗夜의 총소리(암야의 총소리)",
    "(偵探小說) 黑衣盜(흑의도)",
    "斷髮令(단발령)",
    "指環黨(지환당)",
    "신랑의 보쌈",
    "三快亭(삼쾌졍)",
    "西海風波(셔해풍파)",
    "우중행인",
    "구의산",
]

FOUND_RECORD_IDS = {
    "CNTS-00047818506",
    "CNTS-00047818588",
    "CNTS-00047818599",
    "CNTS-00047818606",
    "CNTS-00047818636",
    "CNTS-00047818672",
    "CNTS-00047818697",
    "CNTS-00047818753",
    "CNTS-00047818817",
    "CNTS-00047818935",
}


def allocate_work_groups(records, seed):
    groups = defaultdict(list)
    for record in records:
        groups[record["work_key"]].append(record)

    ordered = sorted(
        groups,
        key=lambda work_key: hashlib.sha256(
            f"{seed}:{work_key}".encode("utf-8")
        ).digest(),
    )
    total_documents = len(records)
    cumulative = 0
    split_by_work = {}
    counts = defaultdict(int)
    for work_key in ordered:
        group = groups[work_key]
        midpoint = cumulative + len(group) / 2
        fraction = midpoint / max(1, total_documents)
        if fraction < 0.8:
            split = "train"
        elif fraction < 0.9:
            split = "valid"
        else:
            split = "test"
        split_by_work[work_key] = split
        counts[split] += len(group)
        cumulative += len(group)
    return split_by_work, counts


def main():
    parser = argparse.ArgumentParser(
        description="Build a corpus of the 13 NL mystery novels found in the local dataset."
    )
    parser.add_argument("--input", type=Path, default=Path("data/processed/documents.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("data/mystery"))
    parser.add_argument("--seed", type=int, default=1729)
    args = parser.parse_args()

    records = []
    for line in args.input.open(encoding="utf-8"):
        record = json.loads(line)
        if record["record_id"] in FOUND_RECORD_IDS:
            record = dict(record)
            record["genre"] = "추리탐정소설"
            records.append(record)

    if len(records) != len(FOUND_RECORD_IDS):
        found = {record["record_id"] for record in records}
        missing = sorted(FOUND_RECORD_IDS - found)
        raise SystemExit(f"Missing configured records: {missing}")

    split_by_work, counts = allocate_work_groups(records, args.seed)
    args.output.mkdir(parents=True, exist_ok=True)

    classification = {
        "source": "National Library of Korea Korean paperback novel collection",
        "category": "추리탐정소설",
        "nl_list_titles": NL_MYSTERY_LIST,
        "nl_list_count": len(NL_MYSTERY_LIST),
        "local_found_record_ids": sorted(FOUND_RECORD_IDS),
        "local_found_document_count": len(records),
        "local_found_work_group_count": len(split_by_work),
    }
    (args.output / "classification.json").write_text(
        json.dumps(classification, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    stats = {
        "seed": args.seed,
        "category": "추리탐정소설",
        "document_count": len(records),
        "work_group_count": len(split_by_work),
        "split_document_counts": {},
        "splits": {},
    }
    for record in records:
        record["split"] = split_by_work[record["work_key"]]

    for split in ("train", "valid", "test"):
        selected = [record for record in records if record["split"] == split]
        stats["split_document_counts"][split] = len(selected)
        text = "".join(record["text"] + "\n\n" for record in selected)
        stats["splits"][split] = {
            "documents": len(selected),
            "works": sorted({record["work_key"] for record in selected}),
            "characters": len(text),
        }
        with (args.output / f"{split}.jsonl").open("w", encoding="utf-8") as out_json:
            for record in selected:
                out_json.write(json.dumps(record, ensure_ascii=False) + "\n")
        (args.output / f"{split}.txt").write_text(text, encoding="utf-8")

    (args.output / "documents.jsonl").write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
        encoding="utf-8",
    )
    (args.output / "stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
