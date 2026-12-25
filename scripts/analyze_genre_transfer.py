#!/usr/bin/env python3
"""Work-level statistics for the genre-transfer experiment."""
import itertools
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, stdev

RUN = Path("runs/transfer")


def ci(values, iterations=20000, seed=1729):
    rng = random.Random(seed)
    draws = sorted(mean(rng.choices(values, k=len(values))) for _ in range(iterations))
    return draws[int(0.025 * iterations)], draws[int(0.975 * iterations)]


def sign_flip(values):
    observed = abs(sum(values)) - 1e-12
    flips = [abs(sum(s * v for s, v in zip(signs, values))) >= observed
             for signs in itertools.product((1, -1), repeat=len(values))]
    return sum(flips) / len(flips)


def main():
    rows = []
    for name in ("neural.jsonl", "ngram.jsonl"):
        rows += [json.loads(line) for line in (RUN / name).open(encoding="utf-8")]
    folds = json.loads(Path("data/transfer/manifest.json").read_text())["folds"]
    n = len(folds)
    cell = defaultdict(list)
    for r in rows:
        for genre, s in r["scores"].items():
            cell[r["condition"], genre, r["fold"]].append((r["seed"], s["bpc"]))
    for key, values in cell.items():
        expected = 1 if key[0].startswith("ngram") else 3
        if len(values) != expected or len({s for s, _ in values}) != expected:
            raise SystemExit(f"Incomplete or duplicate results for {key}: {values}")
    groups = sorted({k[:2] for k in cell})
    work = {g: [mean(b for _, b in cell[(*g, f)]) for f in range(n)] for g in groups}

    summary = {}
    for g in groups:
        entry = {"mean_bpc": mean(work[g]), "ci": ci(work[g]), "by_work": work[g]}
        seeds = sorted({s for f in range(n) for s, _ in cell[(*g, f)]})
        if len(seeds) > 1:
            entry["seed_means"] = [mean(dict(cell[(*g, f)])[s] for f in range(n)) for s in seeds]
            entry["seed_sd"] = stdev(entry["seed_means"])
        summary["/".join(g)] = entry

    def diff(a, b):
        return [x - y for x, y in zip(work[a], work[b])]

    M, C = "mystery", "control"
    on_mystery = diff(("adapt_control", M), ("adapt_mystery", M))
    on_control = diff(("adapt_mystery", C), ("adapt_control", C))
    contrasts = {
        "primary1_scratch_minus_adapt_mystery": diff(("scratch", M), ("adapt_mystery", M)),
        "primary2_genre_specificity": [(a + b) / 2 for a, b in zip(on_mystery, on_control)],
        "specificity_on_mystery_works": on_mystery,
        "specificity_on_control_works": on_control,
        "zero_shot_minus_adapt_mystery": diff(("zero_shot", M), ("adapt_mystery", M)),
        "zero_shot_minus_adapt_control_on_mystery": diff(("zero_shot", M), ("adapt_control", M)),
        "zero_shot_minus_adapt_control_on_control": diff(("zero_shot", C), ("adapt_control", C)),
        "scratch_minus_zero_shot": diff(("scratch", M), ("zero_shot", M)),
        "ngram_mystery_minus_scratch": diff(("ngram_mystery", M), ("scratch", M)),
        "ngram_pooled_minus_adapt_mystery": diff(("ngram_pooled", M), ("adapt_mystery", M)),
    }
    tests = {k: {"mean": mean(v), "ci": ci(v), "p": sign_flip(v), "positive_works": sum(x > 0 for x in v), "by_work": v}
             for k, v in contrasts.items()}
    primary = sorted((k for k in tests if k.startswith("primary")), key=lambda k: tests[k]["p"])
    running = 0.0
    for i, k in enumerate(primary):
        running = max(running, min(1.0, tests[k]["p"] * (len(primary) - i)))
        tests[k]["p_holm"] = running

    # Contribution of each character class to the adaptation gain, in BPC units.
    classes = defaultdict(lambda: defaultdict(list))
    for cond in ("zero_shot", "adapt_mystery", "adapt_control", "scratch"):
        for r in rows:
            if r["condition"] == cond:
                s = r["scores"][M]
                for k, bits in s["bits"].items():
                    classes[cond][k].append(bits / s["characters"])
    contribution = {c: {k: sum(v) / (3 * n) for k, v in d.items()} for c, d in classes.items()}
    selected = {c: {
        "lr": dict(Counter(r["lr"] for r in rows if r["condition"] == c)),
        "steps": sorted(r["step"] for r in rows if r["condition"] == c)} for c in ("adapt_mystery", "adapt_control")}
    selected["scratch"] = {"width": dict(Counter(r["width"] for r in rows if r["condition"] == "scratch")),
                           "steps": sorted(r["step"] for r in rows if r["condition"] == "scratch")}
    selected["ngram_order"] = {c: [r["order"] for r in rows if r["condition"] == c]
                               for c in ("ngram_mystery", "ngram_pretrain", "ngram_pooled")}
    result = {"works": [(f["mystery"], f["control"]) for f in folds], "conditions": summary, "contrasts": tests,
              "bpc_contribution_by_class_on_mystery": contribution, "selected": selected}
    (RUN / "analysis.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    for k, v in summary.items():
        print(f"{k:28s} {v['mean_bpc']:.4f} [{v['ci'][0]:.3f}, {v['ci'][1]:.3f}] seed_sd={v.get('seed_sd', 0):.4f}",
              " ".join(f"{x:.3f}" for x in v["by_work"]))
    print()
    for k, v in tests.items():
        print(f"{k:42s} {v['mean']:+.4f} [{v['ci'][0]:+.4f}, {v['ci'][1]:+.4f}] p={v['p']:.4f} "
              f"holm={v.get('p_holm', float('nan')):.4f} {v['positive_works']}/{n}",
              " ".join(f"{x:+.3f}" for x in v["by_work"]))
    print(json.dumps({"class": contribution, "selected": selected}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
