#!/usr/bin/env python3
import argparse
import hashlib
import json
import re
import unicodedata
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

ID_RE = re.compile(r"CNTS-\d+")
PAGE_MARKER_RE = re.compile(r"^\s*\d{8}\s*$")
MAX_TEXT_SIZE = 50 * 1024 * 1024
MAX_JSON_SIZE = 20 * 1024 * 1024


def decode_utf8(data: bytes, label: str) -> str:
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError(f"{label}: not valid UTF-8: {exc}") from exc


def normalized_work_key(title: str) -> str:
    title = unicodedata.normalize("NFC", title)
    return "".join(
        char.lower()
        for char in title
        if unicodedata.category(char)[0] in {"L", "N"}
    )


def maybe_json(archive: zipfile.ZipFile, info: zipfile.ZipInfo):
    if info.file_size > MAX_JSON_SIZE:
        raise ValueError(f"Metadata JSON too large: {info.filename}")
    try:
        value = json.loads(decode_utf8(archive.read(info), info.filename))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{info.filename}: invalid metadata JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{info.filename}: expected a JSON object")
    return value


def read_archive(path: Path, strip_page_markers: bool):
    records = {}
    with zipfile.ZipFile(path) as archive:
        for info in archive.infolist():
            if info.is_dir():
                continue
            match = ID_RE.search(info.filename)
            if not match:
                continue
            record_id = match.group(0)
            suffix = Path(info.filename).suffix.lower()
            if suffix == ".txt" and Path(info.filename).stem == record_id:
                if info.file_size > MAX_TEXT_SIZE:
                    raise ValueError(f"TXT too large: {info.filename}")
                text = decode_utf8(archive.read(info), info.filename)
                if strip_page_markers:
                    text = "\n".join(
                        line for line in text.splitlines()
                        if not PAGE_MARKER_RE.fullmatch(line)
                    )
                records.setdefault(record_id, {})["text"] = text
                records[record_id]["source_txt"] = info.filename
            elif suffix == ".json" and "(책 내용)" in Path(info.filename).name:
                metadata = maybe_json(archive, info)
                if metadata is not None:
                    records.setdefault(record_id, {})["metadata"] = metadata
    return records


def allocate_splits(records, seed: int):
    groups = defaultdict(list)
    for record in records:
        metadata = record.get("metadata") or {}
        title = metadata.get("표제") or record["record_id"]
        key = normalized_work_key(str(title)) or record["record_id"]
        groups[key].append(record)

    ordered = sorted(
        groups.items(),
        key=lambda item: hashlib.sha256(
            f"{seed}:{item[0]}".encode("utf-8")
        ).digest(),
    )
    counts = Counter()
    targets = {"train": 0.8, "valid": 0.1, "test": 0.1}
    split_by_group = {}
    total_docs = len(records)
    cumulative = 0
    for key, group in ordered:
        midpoint = cumulative + len(group) / 2
        fraction = midpoint / max(1, total_docs)
        if fraction < targets["train"]:
            split = "train"
        elif fraction < targets["train"] + targets["valid"]:
            split = "valid"
        else:
            split = "test"
        split_by_group[key] = split
        counts[split] += len(group)
        cumulative += len(group)

    for record in records:
        metadata = record.get("metadata") or {}
        title = metadata.get("표제") or record["record_id"]
        record["work_key"] = normalized_work_key(str(title)) or record["record_id"]
        record["split"] = split_by_group[record["work_key"]]
    return len(groups), counts


def text_stats(text: str):
    return {
        "characters": len(text),
        "hangul_characters": sum("\uac00" <= char <= "\ud7a3" for char in text),
        "hanja_characters": sum("\u3400" <= char <= "\u9fff" for char in text),
        "private_use_count": sum(0xE000 <= ord(char) <= 0xF8FF for char in text),
        "replacement_char_count": text.count("\ufffd"),
        "page_marker_lines": sum(
            bool(PAGE_MARKER_RE.fullmatch(line)) for line in text.splitlines()
        ),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Extract TXT and matching book metadata from the five Drive ZIPs."
    )
    parser.add_argument("--input", type=Path, required=True, help="Directory containing ZIP files")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--strip-page-markers", action="store_true")
    args = parser.parse_args()

    zip_paths = sorted(args.input.glob("*.zip"))
    if not zip_paths:
        parser.error(f"No .zip files found in {args.input}")

    by_id = {}
    for zip_path in zip_paths:
        for record_id, data in read_archive(zip_path, args.strip_page_markers).items():
            current = by_id.setdefault(record_id, {"record_id": record_id})
            current.update(data)

    records = [r for r in by_id.values() if r.get("text") is not None]
    if not records:
        raise SystemExit("No matching CNTS-*.txt files found.")

    records.sort(key=lambda r: r["record_id"])
    num_groups, split_counts = allocate_splits(records, args.seed)
    args.output.mkdir(parents=True, exist_ok=True)

    manifest_path = args.output / "documents.jsonl"
    with manifest_path.open("w", encoding="utf-8") as manifest:
        for record in records:
            manifest.write(json.dumps(record, ensure_ascii=False) + "\n")

    stats = {
        "seed": args.seed,
        "page_markers_stripped": args.strip_page_markers,
        "archives": [p.name for p in zip_paths],
        "document_count": len(records),
        "work_group_count": num_groups,
        "split_document_counts": dict(split_counts),
        "splits": {},
        "exact_duplicate_text_groups": 0,
    }
    hashes = defaultdict(list)
    for split in ("train", "valid", "test"):
        selected = [r for r in records if r["split"] == split]
        split_stats = Counter()
        split_stats["documents"] = len(selected)
        with (args.output / f"{split}.jsonl").open("w", encoding="utf-8") as out_json, \
             (args.output / f"{split}.txt").open("w", encoding="utf-8") as out_text:
            for record in selected:
                text = record["text"]
                hashes[hashlib.sha256(text.encode("utf-8")).hexdigest()].append(record["record_id"])
                split_stats.update(text_stats(text))
                out_json.write(json.dumps(record, ensure_ascii=False) + "\n")
                out_text.write(text)
                out_text.write("\n\n")
        stats["splits"][split] = dict(split_stats)
        characters = max(1, split_stats["characters"])
        stats["splits"][split]["hangul_ratio"] = (
            split_stats["hangul_characters"] / characters
        )
        stats["splits"][split]["hanja_ratio"] = (
            split_stats["hanja_characters"] / characters
        )

    stats["exact_duplicate_text_groups"] = sum(len(ids) > 1 for ids in hashes.values())
    stats["duplicate_document_copies"] = sum(
        len(ids) - 1 for ids in hashes.values() if len(ids) > 1
    )
    (args.output / "stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
