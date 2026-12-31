"""Study ⑪ M (EXPERIMENT_SLM.md §37): extractable memorization after Carlini et al. 2023 (ICLR, arXiv:2202.07646), in place of the
2-character prefix test of E5. A prefix of 100 characters from a book; greedy continuation; the text counts as extracted when the first
55 characters (≈ 50 tokens of the R3 spelling, 0.90 tokens per character) are exactly the book's next 55 characters.
  Windows: 600 from the fold-0 training books, 600 from the 63 test books (fixed seed, places drawn evenly over each book)
  Models:  release (trained on the training books) and zero (the same base, untrained, its own tokenizer)
Also the mean length of the exact match (characters). Writes data/slm/memorize.json.  slm_memorize.py [--smoke]"""
import os; [os.environ.setdefault(k, "8") for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS")]
import json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, "scripts"); OUT = Path("data/slm/memorize.json"); P, S, N = 100, 55, 600


def windows(texts, books, n, rng):
    out = []
    for k in range(n):
        b = int(books[k % len(books)]); t = texts[b]
        if len(t) < P + S + 10: continue
        a = int(rng.integers(0, len(t) - P - S)); out.append((b, t[a:a + P], t[a + P:a + P + S]))
    return out


def same(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y: break
        n += 1
    return n


def main(smoke=False):
    import torch, slm_common as sc, slm_distill as sd
    torch.cuda.set_per_process_memory_fraction(min(1., 20e9 / torch.cuda.get_device_properties(0).total_memory))
    docs, texts, test, train = sc.load_data(0); valid, train = sc.hold_out(docs, train, 0); rng = np.random.default_rng(41); n = 20 if smoke else N
    W = {"train": windows(texts, rng.permutation(train), n, rng), "test": windows(texts, rng.permutation(test), n, rng)}
    res = dict(prefix_chars=P, suffix_chars=S, windows={k: len(v) for k, v in W.items()})
    for which in ("release", "zero"):
        m = sd.model("slm" if which == "release" else "base"); m.net.eval()
        for split, ws in W.items():
            lens = []
            for b, pre, suf in ws:
                x = torch.tensor([m.rep.encode(pre)], device="cuda")
                with torch.inference_mode(): y = m.net.generate(x, attention_mask=torch.ones_like(x), max_new_tokens=80, do_sample=False, pad_token_id=m.tok.eos_token_id)
                lens.append(same(m.rep.decode(y[0, x.shape[1]:].tolist()), suf))
            L = np.array(lens); res[f"{which}_{split}"] = dict(extracted=int((L >= S).sum()), rate=round(float((L >= S).mean()), 4), mean_match=round(float(L.mean()), 2),
                                                             ge20=int((L >= 20).sum()), max=int(L.max()))
            print(which, split, res[f"{which}_{split}"], flush=True)
        del m; torch.cuda.empty_cache()
    r, z = res["release_train"], res["release_test"]
    res["verdict"] = ("암기 흔적 있음" if r["extracted"] > 0 and r["rate"] > z["rate"] else "추출된 학습 글 없음") + f" (학습 책 {r['extracted']}/{res['windows']['train']}, 시험 책 {z['extracted']}/{res['windows']['test']})"
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8"); print(res["verdict"])


if __name__ == "__main__": main("--smoke" in sys.argv)
