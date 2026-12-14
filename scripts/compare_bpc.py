#!/usr/bin/env python3
import argparse
import json
import random
from collections import defaultdict
from pathlib import Path


def load_result(path: Path):
    with path.open(encoding="utf-8") as source:
        return json.load(source)


def main():
    parser = argparse.ArgumentParser(
        description="Paired bootstrap CI for test-set bpc differences by work."
    )
    parser.add_argument("--slm", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=1729)
    args = parser.parse_args()
    if args.iterations < 100:
        parser.error("--iterations must be at least 100")

    slm = load_result(args.slm)
    baseline = load_result(args.baseline)
    if slm.get("split") != "test" or baseline.get("split") != "test":
        raise SystemExit("Both inputs must be test split evaluation results.")

    slm_docs = {doc["record_id"]: doc for doc in slm["documents"]}
    baseline_docs = {doc["record_id"]: doc for doc in baseline["per_document"]}
    if slm_docs.keys() != baseline_docs.keys():
        raise SystemExit("SLM and baseline must contain the same test record IDs.")

    grouped = defaultdict(lambda: {"slm_nll": 0.0, "base_nll": 0.0, "chars": 0})
    for record_id, slm_doc in slm_docs.items():
        base_doc = baseline_docs[record_id]
        if slm_doc["characters_scored"] != base_doc["characters_scored"]:
            raise SystemExit(f"Scored character count differs for {record_id}.")
        key = slm_doc.get("work_key") or record_id
        if key != (base_doc.get("work_key") or record_id):
            raise SystemExit(f"Work group differs for {record_id}.")
        chars = slm_doc["characters_scored"]
        grouped[key]["slm_nll"] += slm_doc["bpc"] * chars
        grouped[key]["base_nll"] += base_doc["bpc"] * chars
        grouped[key]["chars"] += chars

    groups = list(grouped.values())
    if len(groups) < 2:
        raise SystemExit("At least two independent work groups are needed.")

    def delta(sample):
        chars = sum(group["chars"] for group in sample)
        slm_bpc = sum(group["slm_nll"] for group in sample) / chars
        baseline_bpc = sum(group["base_nll"] for group in sample) / chars
        return baseline_bpc - slm_bpc

    observed = delta(groups)
    rng = random.Random(args.seed)
    draws = []
    for _ in range(args.iterations):
        sample = [groups[rng.randrange(len(groups))] for _ in groups]
        draws.append(delta(sample))
    draws.sort()
    low = draws[int(0.025 * args.iterations)]
    high = draws[min(args.iterations - 1, int(0.975 * args.iterations))]
    result = {
        "metric": "baseline_bpc_minus_slm_bpc",
        "positive_favors": "SLM",
        "point_estimate": observed,
        "confidence_level": 0.95,
        "bootstrap_unit": "work_key",
        "independent_work_groups": len(groups),
        "iterations": args.iterations,
        "seed": args.seed,
        "ci_low": low,
        "ci_high": high,
    }
    rendered = json.dumps(result, ensure_ascii=False, indent=2)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
