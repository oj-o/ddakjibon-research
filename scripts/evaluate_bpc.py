#!/usr/bin/env python3
import argparse
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from train_char_lm import CharLM


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = CharLM(**checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    stoi = checkpoint["stoi"]
    unk = 0
    total_loss = 0.0
    total_chars = 0
    per_doc = []
    with (args.data / "test.jsonl").open(encoding="utf-8") as source, torch.no_grad():
        for line in source:
            record = json.loads(line)
            text = record["text"]
            ids = [stoi.get(char, 1) for char in text]
            doc_loss = 0.0
            doc_chars = 0
            unk += sum(token == 1 for token in ids)
            context = model.context
            stride = max(1, context // 4)
            for start in range(1, len(ids), stride):
                end = min(start + stride, len(ids))
                begin = max(0, end - context)
                x_ids = ids[begin:end - 1]
                y_ids = ids[begin + 1:end]
                score_from = start - (begin + 1)
                x = torch.tensor([x_ids], dtype=torch.long, device=device)
                y = torch.tensor([y_ids], dtype=torch.long, device=device)
                logits, _ = model(x)
                logits = logits[:, score_from:, :]
                y = y[:, score_from:]
                loss = F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)),
                    y.reshape(-1),
                    reduction="sum",
                ).item()
                count = y.numel()
                doc_loss += loss
                doc_chars += count
            if doc_chars:
                total_loss += doc_loss
                total_chars += doc_chars
                per_doc.append({
                    "record_id": record["record_id"],
                    "title": (record.get("metadata") or {}).get("표제"),
                    "work_key": record.get("work_key", record["record_id"]),
                    "characters_scored": doc_chars,
                    "bpc": doc_loss / doc_chars / math.log(2),
                })

    if not total_chars:
        raise SystemExit("No test characters were scored.")
    result = {
        "checkpoint": str(args.checkpoint),
        "split": "test",
        "step": checkpoint["step"],
        "test_documents": len(per_doc),
        "characters_scored": total_chars,
        "oov_characters": unk,
        "bpc": total_loss / total_chars / math.log(2),
        "documents": per_doc,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
