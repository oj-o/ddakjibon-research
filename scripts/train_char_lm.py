#!/usr/bin/env python3
import argparse
import hashlib
import json
import math
import os
import random
import tempfile
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalSelfAttention(nn.Module):
    def __init__(self, width: int, heads: int, dropout: float):
        super().__init__()
        if width % heads:
            raise ValueError("width must be divisible by heads")
        self.heads = heads
        self.head_width = width // heads
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.proj = nn.Linear(width, width, bias=False)
        self.dropout = dropout

    def forward(self, x):
        batch, length, width = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(batch, length, self.heads, self.head_width).transpose(1, 2)
        k = k.view(batch, length, self.heads, self.head_width).transpose(1, 2)
        v = v.view(batch, length, self.heads, self.head_width).transpose(1, 2)
        attended = F.scaled_dot_product_attention(
            q, k, v, is_causal=True,
            dropout_p=self.dropout if self.training else 0.0,
        )
        attended = attended.transpose(1, 2).contiguous().view(batch, length, width)
        return self.proj(attended)


class Block(nn.Module):
    def __init__(self, width: int, heads: int, dropout: float):
        super().__init__()
        self.norm1 = nn.LayerNorm(width)
        self.attn = CausalSelfAttention(width, heads, dropout)
        self.norm2 = nn.LayerNorm(width)
        self.mlp = nn.Sequential(
            nn.Linear(width, 4 * width),
            nn.GELU(),
            nn.Linear(4 * width, width),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class CharLM(nn.Module):
    def __init__(self, vocab_size: int, context: int, width: int, layers: int, heads: int, dropout: float):
        super().__init__()
        self.context = context
        self.token = nn.Embedding(vocab_size, width)
        self.position = nn.Embedding(context, width)
        self.blocks = nn.Sequential(*(Block(width, heads, dropout) for _ in range(layers)))
        self.norm = nn.LayerNorm(width)
        self.lm_head = nn.Linear(width, vocab_size, bias=False)
        self.lm_head.weight = self.token.weight

    def forward(self, idx, targets=None):
        _, length = idx.shape
        if length > self.context:
            raise ValueError(f"Sequence length {length} exceeds context {self.context}")
        pos = torch.arange(length, device=idx.device)
        x = self.token(idx) + self.position(pos)[None, :, :]
        logits = self.lm_head(self.norm(self.blocks(x)))
        loss = None if targets is None else F.cross_entropy(
            logits.reshape(-1, logits.size(-1)), targets.reshape(-1)
        )
        return logits, loss


def atomic_save(payload, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    os.close(fd)
    try:
        torch.save(payload, temp_name)
        os.replace(temp_name, path)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)


def read_documents(path: Path):
    docs = []
    with path.open(encoding="utf-8") as source:
        for line in source:
            record = json.loads(line)
            if record.get("text"):
                docs.append(record["text"])
    if not docs:
        raise ValueError(f"No documents in {path}")
    return docs


def file_sha256(path: Path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def make_batch(docs, stoi, batch_size, context, device):
    xs, ys = [], []
    eligible = [doc for doc in docs if len(doc) > context]
    if not eligible:
        raise ValueError(f"No document is longer than context={context}")
    for _ in range(batch_size):
        doc = random.choice(eligible)
        start = random.randrange(len(doc) - context)
        x = [stoi.get(char, 1) for char in doc[start:start + context]]
        y = [stoi.get(char, 1) for char in doc[start + 1:start + context + 1]]
        xs.append(x)
        ys.append(y)
    return (
        torch.tensor(xs, dtype=torch.long, device=device),
        torch.tensor(ys, dtype=torch.long, device=device),
    )


@torch.no_grad()
def estimate_loss(model, docs, stoi, batch_size, context, device, batches):
    model.eval()
    values = []
    for _ in range(batches):
        x, y = make_batch(docs, stoi, batch_size, context, device)
        _, loss = model(x, y)
        values.append(loss.item())
    model.train()
    return sum(values) / len(values)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--eval-batches", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--context", type=int, default=256)
    parser.add_argument("--width", type=int, default=384)
    parser.add_argument("--layers", type=int, default=6)
    parser.add_argument("--heads", type=int, default=6)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=1729)
    args = parser.parse_args()

    if args.steps < 1 or args.grad_accum < 1 or args.eval_every < 1:
        parser.error("steps, grad-accum, and eval-every must be positive")
    if not torch.cuda.is_available():
        raise SystemExit(
            "CUDA is unavailable. Verify the remote PyTorch/CUDA setup with "
            "scripts/check_gpu.py; CPU training requires a separate implementation."
        )
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda")
    print(f"Device: {device}")

    train_docs = read_documents(args.data / "train.jsonl")
    valid_docs = read_documents(args.data / "valid.jsonl")
    data_hashes = {
        "train": file_sha256(args.data / "train.jsonl"),
        "valid": file_sha256(args.data / "valid.jsonl"),
    }
    last_path = args.out / "last.pt"
    if not last_path.exists():
        vocab = sorted(set("".join(train_docs)))
        stoi = {"<pad>": 0, "<unk>": 1}
        stoi.update({char: index + 2 for index, char in enumerate(vocab)})
        config = {
            "context": args.context,
            "width": args.width,
            "layers": args.layers,
            "heads": args.heads,
            "dropout": args.dropout,
            "vocab_size": len(stoi),
        }
        model = CharLM(**config).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
        step = 0
        best_val = math.inf
    else:
        checkpoint = torch.load(last_path, map_location="cpu", weights_only=False)
        if checkpoint.get("data_hashes") != data_hashes:
            raise ValueError(
                "Train/validation data differs from checkpoint. Use a new --out path "
                "or --fresh to start a new run."
            )
        config = checkpoint["model_config"]
        stoi = checkpoint["stoi"]
        expected_config = {
            "context": args.context,
            "width": args.width,
            "layers": args.layers,
            "heads": args.heads,
            "dropout": args.dropout,
            "vocab_size": len(stoi),
        }
        if config != expected_config:
            raise ValueError("Model configuration differs from checkpoint.")
        expected_training = {
            "batch_size": args.batch_size,
            "grad_accum": args.grad_accum,
            "learning_rate": args.learning_rate,
            "seed": args.seed,
        }
        if checkpoint.get("training_config") != expected_training:
            raise ValueError("Training settings differ from checkpoint.")
        if len(set("".join(train_docs)) - set(stoi)) > 0:
            raise ValueError("Training data vocabulary differs from checkpoint.")
        model = CharLM(**config).to(device)
        model.load_state_dict(checkpoint["model"])
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
        optimizer.load_state_dict(checkpoint["optimizer"])
        step = checkpoint["step"]
        best_val = checkpoint["best_val"]
        random.setstate(checkpoint["python_rng"])
        torch.set_rng_state(checkpoint["torch_rng"])
        if torch.cuda.is_available() and checkpoint.get("cuda_rng"):
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng"])
        print(f"Resuming at step={step}; preserved best validation loss={best_val:.6f}")

    args.out.mkdir(parents=True, exist_ok=True)
    run_config = vars(args).copy()
    run_config["data"] = str(args.data)
    run_config["out"] = str(args.out)
    (args.out / "config.json").write_text(
        json.dumps(run_config, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    model.train()
    while step < args.steps:
        optimizer.zero_grad(set_to_none=True)
        for _ in range(args.grad_accum):
            x, y = make_batch(train_docs, stoi, args.batch_size, args.context, device)
            _, loss = model(x, y)
            (loss / args.grad_accum).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        step += 1

        if step % args.eval_every == 0 or step == args.steps:
            train_loss = estimate_loss(
                model, train_docs, stoi, args.batch_size, args.context, device,
                min(args.eval_batches, 10),
            )
            val_loss = estimate_loss(
                model, valid_docs, stoi, args.batch_size, args.context, device,
                args.eval_batches,
            )
            print(
                f"step={step} train_loss={train_loss:.4f} "
                f"valid_loss={val_loss:.4f} valid_bpc={val_loss / math.log(2):.4f}",
                flush=True,
            )
            state = {
                "step": step,
                "best_val": min(best_val, val_loss),
                "model_config": config,
                "stoi": stoi,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "seed": args.seed,
                "training_config": {
                    "batch_size": args.batch_size,
                    "grad_accum": args.grad_accum,
                    "learning_rate": args.learning_rate,
                    "seed": args.seed,
                },
                "data_hashes": data_hashes,
                "python_rng": random.getstate(),
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            }
            if val_loss < best_val:
                best_val = val_loss
                state["best_val"] = best_val
                atomic_save(state, args.out / "best.pt")
                print(f"Saved new best checkpoint (valid_loss={best_val:.6f})")
            state["best_val"] = best_val
            atomic_save(state, args.out / "last.pt")


if __name__ == "__main__":
    main()
