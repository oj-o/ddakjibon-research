#!/usr/bin/env python3
"""Context length x external pretraining (EXPERIMENT_FOLLOWUP.md, D), on the folds of the first experiment.

Arms: context 256/1024/2048, pretraining on the corpus alone or on external text first. Characters per batch are
equal in every arm. The 256/corpus arm is the first experiment itself and is not rerun. Resumable.
"""
import argparse
import functools
import json
import subprocess
import time
from pathlib import Path

import torch

import genre_transfer as g
from train_char_lm import CharLM, atomic_save

OUT = Path("runs/followup")
EXTERNAL = Path("data/external/okhc_pretrain.pt")
ARMS = [(1024, "corpus"), (2048, "corpus"), (256, "external"), (1024, "external"), (2048, "external")]
MINUTES = {"ext": 18.0, "pre": 10.0, "adapt": 0.8}  # rough minutes; only used to weight the progress bar
TOTAL = 3 * MINUTES["ext"] + len(ARMS) * (MINUTES["pre"] + 18 * MINUTES["adapt"])


class Progress:
    def __init__(self, seed):
        self.seed, self.done = seed, 0.0

    def show(self, part=0.0, state="running"):
        subprocess.run(["python3", "scripts/job_progress.py", f"add-3-gpu-{self.seed}", "--session", "딱지본 추가 연구",
                        "--title", f"3-{self.seed}. GPU 추가 학습 (seed {self.seed})", "--unit", "분량",
                        "--done", f"{self.done + part:.1f}", "--total", f"{TOTAL:.1f}", "--state", state], check=False)

    def add(self, kind):
        self.done += MINUTES[kind]
        self.show()


class Stream:
    """Random windows of one long token stream."""

    def __init__(self, flat, context, device, seed):
        self.flat, self.context = flat.to(device), context
        self.window = torch.arange(context + 1, device=device)
        self.gen = torch.Generator(device=device).manual_seed(seed)

    def batch(self, size):
        start = torch.randint(len(self.flat) - self.context, (size,), generator=self.gen, device=self.flat.device)
        chunk = self.flat[start[:, None] + self.window].long()
        return chunk[:, :-1], chunk[:, 1:]


def nll(model, ids, device):
    return g.char_nll(model, ids, device, batch=max(1, 128 * 256 // model.context))


def mean_bpc(exp, model, docs, device):
    values = [nll(model, exp.encode(d["text"]), device) for d in docs]
    return sum(v.sum().item() for v in values) / sum(map(len, values)) / g.LN2


def fit(exp, model, sampler, steps, device, progress, kind, label):
    """One pretraining phase; the best state on the corpus validation works is kept."""
    context, seen, started = model.context, [0], time.time()

    def evaluate():
        value = mean_bpc(exp, model, exp.pre_valid, device)
        part = min(1.0, seen[0] * 2000 / steps)
        seen[0] += 1
        progress.show(MINUTES[kind] * part)
        print(f"{label} {part:.0%} valid={value:.4f} {time.time() - started:.0f}s", flush=True)
        return value

    best, step, curve = g.train(model, sampler, steps, 6e-4, 64 * 256 // context, evaluate, eval_every=2000,
                                patience=0, warmup=500, cosine=True, log=False)
    return {"model": model.state_dict(), "step": step, "valid_bpc": best, "curve": curve, "steps": steps,
            "seconds": time.time() - started}


def new_model(exp, context, device):
    config = {**g.base_config(exp, 384, 6, 6, 0.1), "context": context}
    return g.init_small(CharLM(**config)).to(device)


def pretrain(exp, context, source, seed, args, device, progress):
    path = OUT / f"pre_{context}_{source}_seed{seed}.pt"
    if not path.exists():
        g.seed_all(seed)
        model = new_model(exp, context, device)
        if source == "external":
            first = OUT / f"ext_{context}_seed{seed}.pt"
            if not first.exists():
                flat = torch.load(EXTERNAL, weights_only=True)
                saved = fit(exp, model, Stream(flat, context, device, seed), args.external_steps, device, progress, "ext", first.stem)
                atomic_save(saved, first)
            model.load_state_dict(torch.load(first, map_location=device, weights_only=False)["model"])
            progress.add("ext")
        sampler = g.Sampler([exp.encode(d["text"]) for d in exp.pre_train], context, device, seed)
        atomic_save(fit(exp, model, sampler, args.steps, device, progress, "pre", path.stem), path)
    elif source == "external":
        progress.add("ext")
    progress.add("pre")
    saved = torch.load(path, map_location=device, weights_only=False)
    print(path.stem, f"best valid={saved['valid_bpc']:.4f} step={saved['step']}", flush=True)
    return saved["model"]


def adapt(exp, base, context, source, seed, args, device, progress):
    path = OUT / "neural.jsonl"
    finished = g.done_keys(path, ("context", "pretrain", "condition", "fold", "seed"))
    model = new_model(exp, context, device)
    scores = lambda fold: {k: g.score(exp, functools.partial(nll, model, device=device), exp.docs(k, fold)) for k in ("mystery", "control")}
    for fold in args.folds:
        key = (context, source, "zero_shot", fold, seed)
        if key not in finished:
            model.load_state_dict(base)
            g.append(path, {"context": context, "pretrain": source, "condition": "zero_shot", "fold": fold, "seed": seed, "scores": scores(fold)})
        for genre in ("mystery", "control"):
            if (context, source, f"adapt_{genre}", fold, seed) not in finished:
                train_docs, valid_docs = exp.split(genre, fold)
                encoded, trials = [exp.encode(d["text"]) for d in train_docs], []
                for lr in (3e-5, 1e-4, 3e-4):
                    g.seed_all(seed * 100 + fold)
                    model.load_state_dict(base)
                    sampler = g.Sampler(encoded, context, device, seed * 100 + fold)
                    best, step, curve = g.train(model, sampler, args.adapt_steps, lr, 32 * 256 // context, lambda: mean_bpc(exp, model, valid_docs, device),
                                                eval_every=50, patience=8, warmup=20, cosine=False, log=False)
                    trials.append((best, step, lr, {k: v.clone() for k, v in model.state_dict().items()}))
                best, step, lr, state = min(trials, key=lambda t: t[0])
                model.load_state_dict(state)
                row = {"context": context, "pretrain": source, "condition": f"adapt_{genre}", "fold": fold, "seed": seed,
                       "lr": lr, "step": step, "valid_bpc": best, "scores": scores(fold)}
                g.append(path, row)
                print(context, source, genre, fold, seed, lr, step, {k: round(s["bpc"], 4) for k, s in row["scores"].items()}, flush=True)
            progress.add("adapt")


def main():
    global OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--steps", type=int, default=30000)
    parser.add_argument("--external-steps", type=int, default=60000)
    parser.add_argument("--adapt-steps", type=int, default=3000)
    parser.add_argument("--folds", type=int, nargs="*", default=list(range(9)))
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    OUT = args.out
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_float32_matmul_precision("high")
    exp, device, progress = g.Experiment(Path("data/transfer")), torch.device("cuda"), Progress(args.seed)
    progress.show()
    for context, source in ARMS:
        base = pretrain(exp, context, source, args.seed, args, device, progress)
        adapt(exp, base, context, source, args.seed, args, device, progress)
    progress.show(state="done")


if __name__ == "__main__":
    main()
