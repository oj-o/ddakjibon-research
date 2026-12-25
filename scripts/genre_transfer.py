#!/usr/bin/env python3
"""Leave-one-work-out genre-transfer experiment (see EXPERIMENT_GENRE_TRANSFER.md).

Every condition shares one vocabulary and one <unk> event, so BPC is comparable
between neural and n-gram models regardless of their training text.
"""
import argparse
import json
import math
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F

from train_char_lm import CharLM, atomic_save

LN2 = math.log(2)
UNK = 1


def read_jsonl(path):
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source]


def build_vocab(docs, min_count=2):
    # Singletons become <unk>, so that <unk> is a trained event.
    counts = Counter()
    for doc in docs:
        counts.update(doc["text"])
    stoi = {"<pad>": 0, "<unk>": UNK}
    for char in sorted(c for c, n in counts.items() if n >= min_count):
        stoi[char] = len(stoi)
    return stoi


def char_class(char):
    code = ord(char)
    if 0xAC00 <= code <= 0xD7A3:
        return "hangul"
    if 0xE000 <= code <= 0xF8FF:
        return "pua"
    if 0x3400 <= code <= 0x9FFF or 0xF900 <= code <= 0xFAFF:
        return "hanja"
    if char.isspace():
        return "space"
    if char.isdigit():
        return "digit"
    return "other"


class Experiment:
    def __init__(self, data):
        self.manifest = json.loads((data / "manifest.json").read_text())
        self.folds = self.manifest["folds"]
        self.pre_train = read_jsonl(data / "pretrain_train.jsonl")
        self.pre_valid = read_jsonl(data / "pretrain_valid.jsonl")
        self.by_id = {d["record_id"]: d for g in ("mystery", "control") for d in read_jsonl(data / f"{g}.jsonl")}
        self.stoi = build_vocab(self.pre_train)

    def docs(self, genre, fold):
        return [self.by_id[i] for i in self.folds[fold][f"{genre}_ids"]]

    def split(self, genre, fold):
        """Test = fold, validation = the next fold, train = the other seven works."""
        n = len(self.folds)
        valid = (fold + 1) % n
        train = [d for k in range(n) if k not in (fold, valid) for d in self.docs(genre, k)]
        return train, self.docs(genre, valid)

    def encode(self, text):
        return [self.stoi.get(c, UNK) for c in text]


class Sampler:
    """Uniform random windows that never cross a document boundary."""

    def __init__(self, encoded, context, device, seed):
        flat, starts = [], []
        for ids in encoded:
            base = len(flat)
            flat.extend(ids)
            starts.extend(range(base, base + len(ids) - context))
        self.flat = torch.tensor(flat, device=device)
        self.starts = torch.tensor(starts, device=device)
        self.window = torch.arange(context + 1, device=device)
        self.gen = torch.Generator(device=device).manual_seed(seed)

    def batch(self, size):
        pick = torch.randint(len(self.starts), (size,), generator=self.gen, device=self.flat.device)
        chunk = self.flat[self.starts[pick][:, None] + self.window]
        return chunk[:, :-1], chunk[:, 1:]


@torch.no_grad()
def char_nll(model, ids, device, batch=128):
    """NLL (nats) of ids[1:], with the windowing used by evaluate_bpc.py."""
    model.eval()
    context, stride, n = model.context, max(1, model.context // 4), len(ids)
    out = torch.zeros(n, dtype=torch.float64)
    groups = defaultdict(list)
    for start in range(1, n, stride):
        end = min(start + stride, n)
        begin = max(0, end - context)
        groups[(end - begin, start - begin)].append((begin, start, end))
    ids_t = torch.tensor(ids, device=device)
    for (length, offset), windows in groups.items():
        for i in range(0, len(windows), batch):
            part = windows[i:i + batch]
            chunk = torch.stack([ids_t[b:b + length] for b, _, _ in part])
            logits, _ = model(chunk[:, :-1])
            logits = logits[:, offset - 1:]
            target = chunk[:, offset:]
            loss = F.cross_entropy(logits.transpose(1, 2), target, reduction="none").double().cpu()
            for row, (_, start, end) in zip(loss, part):
                out[start:end] = row
    model.train()
    return out[1:]


def score(exp, nll_fn, docs):
    """Pooled BPC over docs, plus bits and counts per character class."""
    bits, count = Counter(), Counter()
    for doc in docs:
        values = nll_fn(exp.encode(doc["text"]))
        for char, value in zip(doc["text"][1:], values.tolist()):
            kind = "oov" if char not in exp.stoi else char_class(char)
            bits[kind] += value / LN2
            count[kind] += 1
    total = sum(count.values())
    return {"bpc": sum(bits.values()) / total, "characters": total, "bits": dict(bits), "counts": dict(count)}


def bpc(exp, model, docs, device):
    nll = chars = 0
    for doc in docs:
        values = char_nll(model, exp.encode(doc["text"]), device)
        nll += values.sum().item()
        chars += len(values)
    return nll / chars / LN2


def seed_all(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train(model, sampler, steps, lr, batch_size, evaluate, eval_every, patience, warmup, cosine, log):
    """Train with early stopping; returns the best validation state, including step 0."""
    decay = [p for p in model.parameters() if p.dim() >= 2]
    rest = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.01}, {"params": rest, "weight_decay": 0.0}],
                            lr=lr, fused=True)

    def rate(step):
        if step < warmup:
            return (step + 1) / warmup
        if not cosine:
            return 1.0
        return 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, rate)
    best = {"bpc": evaluate(), "step": 0, "state": {k: v.clone() for k, v in model.state_dict().items()}}
    curve = [(0, None, best["bpc"])]
    bad = 0
    model.train()
    for step in range(1, steps + 1):
        x, y = sampler.batch(batch_size)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % eval_every == 0 or step == steps:
            value = evaluate()
            curve.append((step, loss.item() / LN2, value))
            if log:
                print(f"step={step} train_bpc={loss.item() / LN2:.4f} valid_bpc={value:.4f}", flush=True)
            if value < best["bpc"]:
                best = {"bpc": value, "step": step, "state": {k: v.clone() for k, v in model.state_dict().items()}}
                bad = 0
            else:
                bad += 1
                if patience and bad >= patience:
                    break
    model.load_state_dict(best["state"])
    return best["bpc"], best["step"], curve


def append(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as out:
        out.write(json.dumps(row, ensure_ascii=False) + "\n")


def done_keys(path, fields):
    return {tuple(r[f] for f in fields) for r in read_jsonl(path)} if path.exists() else set()


def base_config(exp, width, layers, heads, dropout):
    return {"context": 256, "width": width, "layers": layers, "heads": heads,
            "dropout": dropout, "vocab_size": len(exp.stoi)}


def init_small(model):
    # nn.Embedding's N(0,1) default is far too large for a tied output layer.
    torch.nn.init.normal_(model.token.weight, std=0.02)
    torch.nn.init.normal_(model.position.weight, std=0.02)
    return model


def cmd_pretrain(exp, args, device):
    path = args.out / f"pretrain_seed{args.seed}.pt"
    if path.exists():
        print(f"{path} exists; skipping")
        return
    seed_all(args.seed)
    config = base_config(exp, 384, 6, 6, 0.1)
    model = init_small(CharLM(**config)).to(device)
    sampler = Sampler([exp.encode(d["text"]) for d in exp.pre_train], 256, device, args.seed)
    started = time.time()
    best, step, curve = train(
        model, sampler, args.steps, args.lr, 64, lambda: bpc(exp, model, exp.pre_valid, device),
        eval_every=1000, patience=0, warmup=500, cosine=True, log=True)
    atomic_save({"model_config": config, "stoi": exp.stoi, "model": model.state_dict(), "step": step,
                 "valid_bpc": best, "curve": curve, "seed": args.seed, "steps": args.steps, "lr": args.lr,
                 "seconds": time.time() - started, "torch": torch.__version__}, path)
    print(f"best valid_bpc={best:.4f} step={step} seconds={time.time() - started:.0f}")


def load_pretrained(args, device):
    ckpt = torch.load(args.out / f"pretrain_seed{args.seed}.pt", map_location="cpu", weights_only=False)
    model = CharLM(**ckpt["model_config"]).to(device)
    model.load_state_dict(ckpt["model"])
    return ckpt, model


def cmd_adapt(exp, args, device):
    """Zero-shot scores, then mystery- and control-adaptation, scored on both held-out works."""
    path = args.out / "neural.jsonl"
    finished = done_keys(path, ("condition", "fold", "seed"))
    ckpt, model = load_pretrained(args, device)
    assert ckpt["stoi"] == exp.stoi
    for fold in range(len(exp.folds)):
        if ("zero_shot", fold, args.seed) not in finished:
            model.load_state_dict(ckpt["model"])
            append(path, {"condition": "zero_shot", "fold": fold, "seed": args.seed,
                          "scores": {g: score(exp, lambda ids: char_nll(model, ids, device), exp.docs(g, fold))
                                     for g in ("mystery", "control")}})
        for source in ("mystery", "control"):
            name = f"adapt_{source}"
            if (name, fold, args.seed) in finished:
                continue
            train_docs, valid_docs = exp.split(source, fold)
            encoded = [exp.encode(d["text"]) for d in train_docs]
            trials = []
            for lr in (3e-5, 1e-4, 3e-4):
                seed_all(args.seed * 100 + fold)
                model.load_state_dict(ckpt["model"])
                sampler = Sampler(encoded, 256, device, args.seed * 100 + fold)
                best, step, curve = train(
                    model, sampler, 3000, lr, 32, lambda: bpc(exp, model, valid_docs, device),
                    eval_every=50, patience=8, warmup=20, cosine=False, log=False)
                trials.append((best, step, lr, {k: v.clone() for k, v in model.state_dict().items()}, curve))
            best, step, lr, state, curve = min(trials, key=lambda t: t[0])
            model.load_state_dict(state)
            row = {"condition": name, "fold": fold, "seed": args.seed, "lr": lr, "step": step,
                   "valid_bpc": best, "curve": curve,
                   "scores": {g: score(exp, lambda ids: char_nll(model, ids, device), exp.docs(g, fold))
                              for g in ("mystery", "control")}}
            append(path, row)
            print(name, fold, args.seed, lr, step, f"valid={best:.4f}",
                  {g: round(s["bpc"], 4) for g, s in row["scores"].items()}, flush=True)


def cmd_scratch(exp, args, device):
    """Random initialisation on the seven training mysteries; size chosen on validation."""
    path = args.out / "neural.jsonl"
    finished = done_keys(path, ("condition", "fold", "seed"))
    for fold in range(len(exp.folds)):
        if ("scratch", fold, args.seed) in finished:
            continue
        train_docs, valid_docs = exp.split("mystery", fold)
        encoded = [exp.encode(d["text"]) for d in train_docs]
        trials = []
        for width, layers, heads, dropout in ((384, 6, 6, 0.1), (192, 4, 4, 0.2)):
            seed_all(args.seed * 100 + fold)
            model = init_small(CharLM(**base_config(exp, width, layers, heads, dropout))).to(device)
            sampler = Sampler(encoded, 256, device, args.seed * 100 + fold)
            best, step, curve = train(
                model, sampler, 10000, 3e-4, 64, lambda: bpc(exp, model, valid_docs, device),
                eval_every=250, patience=6, warmup=100, cosine=False, log=False)
            trials.append((best, step, width, model, curve))
        best, step, width, model, curve = min(trials, key=lambda t: t[0])
        row = {"condition": "scratch", "fold": fold, "seed": args.seed, "width": width, "step": step,
               "valid_bpc": best, "curve": curve,
               "trials": [{"width": t[2], "step": t[1], "valid_bpc": t[0]} for t in trials],
               "scores": {"mystery": score(exp, lambda ids: char_nll(model, ids, device), exp.docs("mystery", fold))}}
        append(path, row)
        print("scratch", fold, args.seed, width, step, f"valid={best:.4f}",
              round(row["scores"]["mystery"]["bpc"], 4), flush=True)


class WittenBell:
    """Interpolated Witten-Bell character n-gram with removable documents."""

    def __init__(self, order, vocab_size):
        self.order, self.vocab_size = order, vocab_size
        self.grams = [defaultdict(int) for _ in range(order)]
        self.total = [defaultdict(int) for _ in range(order)]
        self.types = [defaultdict(int) for _ in range(order)]

    def update(self, ids, sign=1):
        for k in range(self.order):
            grams, total, types = self.grams[k], self.total[k], self.types[k]
            for i in range(k, len(ids)):
                gram = tuple(ids[i - k:i + 1])
                context = gram[:-1]
                before = grams[gram]
                grams[gram] = before + sign
                total[context] += sign
                if sign > 0 and before == 0:
                    types[context] += 1
                elif sign < 0 and before == 1:
                    types[context] -= 1

    def nll(self, ids):
        """NLL by maximum order: one tensor per order, so order can be validated."""
        rows = [[] for _ in range(self.order)]
        for i in range(1, len(ids)):
            p = 1.0 / self.vocab_size
            for k in range(self.order):
                if k <= i:
                    gram = tuple(ids[i - k:i + 1])
                    context = gram[:-1]
                    n = self.total[k].get(context, 0)
                    if n:
                        t = self.types[k][context]
                        p = (self.grams[k].get(gram, 0) + t * p) / (n + t)
                rows[k].append(-math.log(p))
        return [torch.tensor(r, dtype=torch.float64) for r in rows]


def cmd_ngram(exp, args, device):
    path = args.out / "ngram.jsonl"
    finished = done_keys(path, ("condition", "fold"))

    def evaluate(model, fold, genre, name):
        _, valid_docs = exp.split("mystery", fold)
        cached = [model.nll(exp.encode(d["text"])) for d in valid_docs]
        valid = [sum(c[k].sum().item() for c in cached) / sum(len(c[k]) for c in cached) / LN2
                 for k in range(model.order)]
        order = min(range(model.order), key=valid.__getitem__)
        row = {"condition": name, "fold": fold, "seed": 0, "order": order + 1, "valid_bpc": valid[order],
               "valid_by_order": valid,
               "scores": {genre: score(exp, lambda ids: model.nll(ids)[order], exp.docs(genre, fold))}}
        append(path, row)
        print(name, fold, order + 1, round(row["scores"][genre]["bpc"], 4), flush=True)

    size = len(exp.stoi) - 1  # <pad> is never predicted
    full = WittenBell(5, size)
    for doc in exp.pre_train:
        full.update(exp.encode(doc["text"]))
    print("pretraining counts ready", flush=True)
    for fold in range(len(exp.folds)):
        train_ids = [exp.encode(d["text"]) for d in exp.split("mystery", fold)[0]]
        if ("ngram_mystery", fold) not in finished:
            small = WittenBell(5, size)
            for ids in train_ids:
                small.update(ids)
            evaluate(small, fold, "mystery", "ngram_mystery")
        if ("ngram_pretrain", fold) not in finished:
            evaluate(full, fold, "mystery", "ngram_pretrain")
        if ("ngram_pooled", fold) not in finished:
            for ids in train_ids:
                full.update(ids)
            evaluate(full, fold, "mystery", "ngram_pooled")
            for ids in train_ids:
                full.update(ids, -1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("pretrain", "adapt", "scratch", "ngram"))
    parser.add_argument("--data", type=Path, default=Path("data/transfer"))
    parser.add_argument("--out", type=Path, default=Path("runs/transfer"))
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--steps", type=int, default=30000)
    parser.add_argument("--lr", type=float, default=6e-4)
    args = parser.parse_args()
    if args.command != "ngram" and not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable.")
    torch.set_float32_matmul_precision("high")
    args.out.mkdir(parents=True, exist_ok=True)
    globals()[f"cmd_{args.command}"](Experiment(args.data), args, torch.device("cuda"))


if __name__ == "__main__":
    main()
