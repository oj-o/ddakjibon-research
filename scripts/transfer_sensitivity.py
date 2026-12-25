#!/usr/bin/env python3
"""EXPLORATORY dose-response of genre adaptation (designed after seeing seed-1 results).

Each adaptation run is scored at fixed doses on its validation work and on both
held-out works, for learning rates below and within the main grid.
"""
import argparse
import json
from pathlib import Path
from statistics import mean

import torch

import genre_transfer as gt
from analyze_genre_transfer import ci, sign_flip

DOSES = (0, 10, 25, 50, 100, 200, 400, 800)
RATES = (1e-5, 3e-5, 1e-4)


def run(exp, args, device):
    path = args.out / "sensitivity.jsonl"
    finished = gt.done_keys(path, ("source", "fold", "seed", "lr"))
    for seed in (1, 2, 3):
        args.seed = seed
        ckpt, model = gt.load_pretrained(args, device)
        for fold in range(len(exp.folds)):
            for source in ("mystery", "control"):
                train_docs, valid_docs = exp.split(source, fold)
                encoded = [exp.encode(d["text"]) for d in train_docs]
                for lr in RATES:
                    if (source, fold, seed, lr) in finished:
                        continue
                    gt.seed_all(seed * 100 + fold)
                    model.load_state_dict(ckpt["model"])
                    sampler = gt.Sampler(encoded, 256, device, seed * 100 + fold)
                    curve = []
                    step = -1

                    def probe():
                        nonlocal step
                        step += 1
                        if step not in DOSES:
                            return float("inf")
                        curve.append({"step": step, "valid": gt.bpc(exp, model, valid_docs, device),
                                      **{g: gt.bpc(exp, model, exp.docs(g, fold), device)
                                         for g in ("mystery", "control")}})
                        return float("inf")

                    gt.train(model, sampler, max(DOSES), lr, 32, probe, eval_every=1, patience=0,
                             warmup=20, cosine=False, log=False)
                    gt.append(path, {"source": source, "fold": fold, "seed": seed, "lr": lr, "curve": curve})
            print(f"sensitivity seed={seed} fold={fold}", flush=True)


def analyze(exp, out):
    rows = gt.read_jsonl(out / "sensitivity.jsonl")
    n = len(exp.folds)
    assert len(rows) == 3 * n * 2 * len(RATES), len(rows)
    value = {(r["source"], r["fold"], r["seed"], r["lr"], c["step"]): c for r in rows for c in r["curve"]}

    def stats(v):
        return {"mean": mean(v), "ci": ci(v), "p_uncorrected": sign_flip(v), "positive_works": sum(x > 0 for x in v)}

    def effects(pick):
        """pick(source, fold, seed) -> scores; returns specificity and the two zero-shot gains."""
        spec, gain_m, gain_c = [], [], []
        for f in range(n):
            s, gm, gc = [], [], []
            for seed in (1, 2, 3):
                m, c = pick("mystery", f, seed), pick("control", f, seed)
                zero = value["mystery", f, seed, RATES[0], 0]
                s.append(((c["mystery"] - m["mystery"]) + (m["control"] - c["control"])) / 2)
                gm.append(zero["mystery"] - m["mystery"])
                gc.append(zero["mystery"] - c["mystery"])
            spec.append(mean(s)); gain_m.append(mean(gm)); gain_c.append(mean(gc))
        return {"specificity": stats(spec), "gain_adapt_mystery": stats(gain_m), "gain_adapt_control": stats(gain_c)}

    result = {"status": "exploratory; p-values uncorrected", "fixed_dose": {}}
    for lr in RATES:
        for dose in DOSES[1:]:
            result["fixed_dose"][f"lr={lr:g},steps={dose}"] = effects(lambda s, f, k: value[s, f, k, lr, dose])
    chosen = []

    def validated(source, fold, seed):
        best = min(((value[source, fold, seed, lr, d]["valid"], lr, d) for lr in RATES for d in DOSES))
        chosen.append(best[1:])
        return value[source, fold, seed, best[1], best[2]]

    result["validation_selected"] = effects(validated)
    result["validation_selected_choices"] = {f"lr={k[0]:g},steps={k[1]}": chosen.count(k) for k in sorted(set(chosen))}
    (out / "sensitivity_analysis.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    for k, v in [*result["fixed_dose"].items(), ("validation_selected", result["validation_selected"])]:
        print(f"{k:24s}", "  ".join(f"{a}={b['mean']:+.4f}[{b['ci'][0]:+.4f},{b['ci'][1]:+.4f}]p={b['p_uncorrected']:.3f}"
                                    for a, b in v.items()))
    print(result["validation_selected_choices"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/transfer"))
    parser.add_argument("--out", type=Path, default=Path("runs/transfer"))
    args = parser.parse_args()
    torch.set_float32_matmul_precision("high")
    experiment = gt.Experiment(args.data)
    run(experiment, args, torch.device("cuda"))
    analyze(experiment, args.out)
