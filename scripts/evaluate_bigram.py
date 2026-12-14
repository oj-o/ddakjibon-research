#!/usr/bin/env python3
import argparse
import json
import math
from collections import Counter
from pathlib import Path


def read_documents(path: Path):
    with path.open(encoding="utf-8") as source:
        for line in source:
            record = json.loads(line)
            if record.get("text"):
                yield record


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate an add-alpha character-bigram baseline."
    )
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--split", choices=("valid", "test"), default="valid")
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.alpha <= 0:
        parser.error("--alpha must be greater than zero")

    train_docs = [record["text"] for record in read_documents(args.data / "train.jsonl")]
    vocab = set("".join(train_docs))
    vocab_size = len(vocab) + 1
    unknown_id = 0
    stoi = {char: index + 1 for index, char in enumerate(sorted(vocab))}
    context_counts = [0] * (vocab_size + 1)
    pair_counts = Counter()

    for text in train_docs:
        previous = None
        for char in text:
            current = stoi.get(char, unknown_id)
            if previous is not None:
                pair_counts[previous * (vocab_size + 1) + current] += 1
                context_counts[previous] += 1
            previous = current

    test_docs = list(read_documents(args.data / f"{args.split}.jsonl"))
    total_nll = 0.0
    total_chars = 0
    per_doc = []

    for record in test_docs:
        text = record["text"]
        if not text:
            continue
        previous = stoi.get(text[0], unknown_id)
        doc_nll = 0.0
        for char in text[1:]:
            current = stoi.get(char, unknown_id)
            pair_key = previous * (vocab_size + 1) + current
            probability = (
                pair_counts[pair_key] + args.alpha
            ) / (
                context_counts[previous] + args.alpha * vocab_size
            )
            doc_nll -= math.log2(probability)
            total_chars += 1
            previous = current
        total_nll += doc_nll
        per_doc.append({
            "record_id": record["record_id"],
            "title": (record.get("metadata") or {}).get("표제"),
            "work_key": record.get("work_key", record["record_id"]),
            "characters_scored": max(0, len(text) - 1),
            "bpc": doc_nll / max(1, len(text) - 1),
        })

    if not total_chars:
        raise SystemExit(f"No characters to evaluate in {args.split}.jsonl")

    result = {
        "baseline": "character_bigram_add_alpha",
        "alpha": args.alpha,
        "split": args.split,
        "documents": len(per_doc),
        "characters_scored": total_chars,
        "vocabulary_size_including_unk": vocab_size,
        "bpc": total_nll / max(1, total_chars),
        "per_document": per_doc,
    }
    rendered = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
