#!/usr/bin/env python3
"""Benchmarks on the held-out mystery works, plus a retraining reproducibility check.

1. Continuation choice: 128-character context, true 16-character continuation
   against three spans from the same work (chance 25%). Built automatically, not
   human-checked; it tests local coherence, not comprehension.
2. Generation: character-class profile and verbatim copying from training text.
3. Speed and size.
Adapted and scratch models are retrained from their recorded selections, and the
resulting BPC is compared with the recorded BPC.
"""
import argparse
import json
import random
import time
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

import torch
import torch.nn.functional as F

import genre_transfer as gt
from analyze_genre_transfer import ci, sign_flip

CONTEXT, SPAN, ITEMS = 128, 16, 200


def make_items(exp, fold):
    """Items for one held-out work; identical for every model and seed."""
    rng = random.Random(9000 + fold)
    docs = [exp.encode(d["text"]) for d in exp.docs("mystery", fold)]
    items = []
    while len(items) < ITEMS:
        ids = rng.choice(docs)
        at = rng.randrange(CONTEXT, len(ids) - SPAN)
        options = [ids[at:at + SPAN]]
        while len(options) < 4:
            j = rng.randrange(0, len(ids) - SPAN)
            span = ids[j:j + SPAN]
            # Distractors stay outside the context and answer, and must differ.
            if (j + SPAN <= at - CONTEXT or j >= at + SPAN) and span not in options:
                options.append(span)
        items.append((ids[at - CONTEXT:at], options))
    return items


@torch.no_grad()
def choose_neural(model, items, device):
    model.eval()
    correct = []
    for i in range(0, len(items), 50):
        part = items[i:i + 50]
        x = torch.tensor([c + o for c, opts in part for o in opts], device=device)
        logits, _ = model(x[:, :-1])
        nll = F.cross_entropy(logits[:, CONTEXT - 1:].transpose(1, 2), x[:, CONTEXT:], reduction="none").sum(1)
        correct += (nll.view(-1, 4).argmin(1) == 0).tolist()
    return correct


def choose_ngram(model, order, items):
    k = order - 1
    return [min(range(4), key=lambda j: model.nll(c[-8:] + o[j])[k][-SPAN:].sum().item()) == 0 for c, o in items]


@torch.no_grad()
def generate(model, prompts, length, seed, device, temperature=0.8, top_k=50):
    model.eval()
    gen = torch.Generator(device=device).manual_seed(seed)
    x = torch.tensor(prompts, device=device)
    for _ in range(length):
        logits, _ = model(x[:, -model.context:])
        logits = logits[:, -1] / temperature
        logits[:, :2] = -float("inf")  # never emit <pad>/<unk>
        top, index = logits.topk(top_k)
        x = torch.cat([x, index.gather(1, torch.multinomial(top.softmax(-1), 1, generator=gen))], 1)
    return x[:, len(prompts[0]):].tolist()


def profile(texts):
    counts = Counter(gt.char_class(c) for t in texts for c in t)
    total = sum(counts.values())
    return {k: counts[k] / total for k in ("hangul", "pua", "hanja", "space", "digit", "other")}


def copied(texts, corpus, n):
    """Share of generated n-grams that occur verbatim in the corpus n-gram set."""
    grams = [t[i:i + n] for t in texts for i in range(len(t) - n + 1)]
    return sum(g in corpus for g in grams) / len(grams)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/transfer"))
    parser.add_argument("--out", type=Path, default=Path("runs/transfer"))
    args = parser.parse_args()
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    exp = gt.Experiment(args.data)
    itos = {i: c for c, i in exp.stoi.items()}
    n = len(exp.folds)
    recorded = {(r["condition"], r["fold"], r["seed"]): r for r in gt.read_jsonl(args.out / "neural.jsonl")}
    items = [make_items(exp, f) for f in range(n)]
    accuracy = defaultdict(lambda: [[] for _ in range(n)])
    repro, samples = [], defaultdict(list)
    prompts = []
    for f in range(n):
        ids = exp.encode(exp.docs("mystery", f)[0]["text"])
        prompts.append([ids[len(ids) * k // 5:len(ids) * k // 5 + 64] for k in range(1, 5)])

    def record(name, model, fold, seed):
        accuracy[name][fold].append(mean(choose_neural(model, items[fold], device)))
        if seed == 1:
            out = generate(model, prompts[fold], 400, 77 + fold, device)
            samples[name] += [{"fold": fold, "prompt": "".join(itos.get(i, "�") for i in p),
                               "text": "".join(itos[i] for i in o)} for p, o in zip(prompts[fold], out)]
        score = gt.bpc(exp, model, exp.docs("mystery", fold), device)
        old = recorded[name, fold, seed]["scores"]["mystery"]["bpc"]
        repro.append({"condition": name, "fold": fold, "seed": seed, "recorded": old, "rerun": score})

    for seed in (1, 2, 3):
        args.seed = seed
        ckpt, model = gt.load_pretrained(args, device)
        for fold in range(n):
            model.load_state_dict(ckpt["model"])
            record("zero_shot", model, fold, seed)
            for name in ("adapt_mystery", "adapt_control", "scratch"):
                row = recorded[name, fold, seed]
                source = "control" if name == "adapt_control" else "mystery"
                encoded = [exp.encode(d["text"]) for d in exp.split(source, fold)[0]]
                gt.seed_all(seed * 100 + fold)
                if name == "scratch":
                    shape = (384, 6, 6, 0.1) if row["width"] == 384 else (192, 4, 4, 0.2)
                    target = gt.init_small(gt.CharLM(**gt.base_config(exp, *shape))).to(device)
                    lr, batch, warmup = 3e-4, 64, 100
                else:
                    model.load_state_dict(ckpt["model"])
                    target, lr, batch, warmup = model, row["lr"], 32, 20
                if row["step"]:
                    # Falling values make train() keep the final step, i.e. the recorded one.
                    ticks = iter(range(10 ** 6, 0, -1))
                    gt.train(target, gt.Sampler(encoded, 256, device, seed * 100 + fold), row["step"], lr, batch,
                             lambda: float(next(ticks)), eval_every=10 ** 9, patience=0, warmup=warmup,
                             cosine=False, log=False)
                record(name, target, fold, seed)
            print(f"benchmark seed={seed} fold={fold}", flush=True)

    orders = {(r["condition"], r["fold"]): r["order"] for r in gt.read_jsonl(args.out / "ngram.jsonl")}
    full = gt.WittenBell(5, len(exp.stoi) - 1)
    for d in exp.pre_train:
        full.update(exp.encode(d["text"]))
    for fold in range(n):
        train_ids = [exp.encode(d["text"]) for d in exp.split("mystery", fold)[0]]
        for ids in train_ids:
            full.update(ids)
        accuracy["ngram_pooled"][fold].append(mean(choose_ngram(full, orders["ngram_pooled", fold], items[fold])))
        for ids in train_ids:
            full.update(ids, -1)
    print("n-gram choice done", flush=True)

    work = {name: [mean(v) for v in folds] for name, folds in accuracy.items()}
    choice = {name: {"accuracy": mean(v), "ci": ci(v), "by_work": v} for name, v in work.items()}
    pairs = {}
    for a, b in (("adapt_mystery", "scratch"), ("adapt_mystery", "zero_shot"),
                 ("adapt_mystery", "adapt_control"), ("adapt_mystery", "ngram_pooled")):
        d = [x - y for x, y in zip(work[a], work[b])]
        pairs[f"{a} - {b}"] = {"mean": mean(d), "ci": ci(d), "p_uncorrected": sign_flip(d),
                               "positive_works": sum(x > 0 for x in d)}

    reference = profile([d["text"] for f in range(n) for d in exp.docs("mystery", f)])
    generation = {"reference_heldout_profile": reference}
    for size in (10, 20):
        pre = {d["text"][i:i + size] for d in exp.pre_train for i in range(len(d["text"]) - size + 1)}
        per_fold = [{d["text"][i:i + size] for d in exp.split("mystery", f)[0]
                     for i in range(len(d["text"]) - size + 1)} for f in range(n)]
        held = [{d["text"][i:i + size] for d in exp.docs("mystery", f)
                 for i in range(len(d["text"]) - size + 1)} for f in range(n)]
        for name, rows in samples.items():
            g = generation.setdefault(name, {"profile": profile([r["text"] for r in rows])})
            g[f"copied_{size}gram_pretrain"] = mean(copied([r["text"]], pre, size) for r in rows)
            g[f"copied_{size}gram_fold_mystery_train"] = mean(copied([r["text"]], per_fold[r["fold"]], size) for r in rows)
        # Natural rate at which unseen real text matches the pretraining text.
        generation[f"heldout_real_text_{size}gram_in_pretrain"] = mean(
            sum(g in pre for g in h) / len(h) for h in held)

    ckpt, model = gt.load_pretrained(args, device)
    ids = exp.encode(exp.pre_valid[0]["text"])
    gt.char_nll(model, ids, device)

    def timed(fn):
        torch.cuda.synchronize(); t = time.perf_counter(); fn(); torch.cuda.synchronize()
        return time.perf_counter() - t

    torch.cuda.reset_peak_memory_stats()
    score_s = timed(lambda: gt.char_nll(model, ids, device))
    gen1 = timed(lambda: generate(model, prompts[0][:1], 400, 1, device))
    gen64 = timed(lambda: generate(model, (prompts[0] * 16)[:64], 400, 1, device))
    infer_mem = torch.cuda.max_memory_allocated() / 2 ** 20
    torch.cuda.reset_peak_memory_stats()
    sampler = gt.Sampler([ids], 256, device, 1)
    train_s = timed(lambda: gt.train(model, sampler, 300, 1e-5, 64, lambda: 0.0, 10 ** 9, 0, 1, False, False))
    speed = {"device": torch.cuda.get_device_name(), "note": "GPU shared with other running processes",
             "parameters": sum(p.numel() for p in model.parameters()),
             "scoring_chars_per_s": len(ids) / score_s, "generation_chars_per_s_batch1": 400 / gen1,
             "generation_chars_per_s_batch64": 400 * 64 / gen64, "train_steps_per_s_batch64": 300 / train_s,
             "peak_inference_mib": infer_mem, "peak_training_mib": torch.cuda.max_memory_allocated() / 2 ** 20,
             "pretrain_seconds": [torch.load(args.out / f"pretrain_seed{s}.pt", map_location="cpu",
                                             weights_only=False)["seconds"] for s in (1, 2, 3)]}
    gaps = defaultdict(list)
    for r in repro:
        gaps[r["condition"]].append(abs(r["rerun"] - r["recorded"]))
    result = {"continuation_choice": {"items_per_work": ITEMS, "chance": 0.25, "conditions": choice, "contrasts": pairs},
              "generation": generation, "speed": speed,
              "reproducibility_abs_bpc_gap": {k: {"mean": mean(v), "max": max(v), "runs": len(v)} for k, v in gaps.items()},
              "reproducibility_runs": repro}
    (args.out / "benchmark.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    (args.out / "generation_samples.json").write_text(json.dumps(samples, ensure_ascii=False, indent=2) + "\n")
    result.pop("reproducibility_runs")
    print(json.dumps(result, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
