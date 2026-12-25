"""KURE-v1 embeddings of 24 evenly spaced passages per book (no labels used). CPU or GPU."""
import os, sys
import numpy as np, torch
from pathlib import Path
from transformers import AutoModel, AutoTokenizer
from dh_data import OUT, documents, progress

SNAP = next(Path.home().glob(".cache/huggingface/hub/models--nlpai-lab--KURE-v1/snapshots/*"))
N, SIZE = 24, 600


def passages(text, n=N, size=SIZE):
    step = max(1, (len(text) - size) // (n - 1))
    return [text[i * step:i * step + size] for i in range(n)]


def main():
    device = sys.argv[1] if len(sys.argv) > 1 else "cpu"
    torch.set_num_threads(16)
    docs = documents(); tok = AutoTokenizer.from_pretrained(SNAP)
    model = AutoModel.from_pretrained(SNAP, dtype=torch.bfloat16).to(device).eval()
    out = np.zeros((len(docs), N, 1024), dtype=np.float32)
    for k, d in enumerate(docs):
        x = tok(passages(d["plain"]), padding=True, truncation=True, max_length=512, return_tensors="pt").to(device)
        with torch.inference_mode(): v = model(**x).last_hidden_state[:, 0].float()
        out[k] = torch.nn.functional.normalize(v, dim=1).cpu().numpy()
        if k % 5 == 0: progress("1-embed", "1. 문장 임베딩 (KURE-v1)", k, len(docs), unit="책")
    np.savez(OUT / "kure.npz", x=out, ids=[d["id"] for d in docs])
    progress("1-embed", "1. 문장 임베딩 (KURE-v1)", len(docs), len(docs), "done", "책")


main() if __name__ == "__main__" else None
