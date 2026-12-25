"""B7 of EXPERIMENT_BOUNDARY_REUSE.md: retold passages. KURE vectors of 400-syllable pieces; runs of close pieces between books that share few letters."""
import collections, json, re, sys
import numpy as np, torch
from pathlib import Path
from transformers import AutoModel, AutoTokenizer
from dh_data import documents
from dh_embed import SNAP
from br_reuse import progress, spread
OUT = Path("data/br"); SIZE = 400


def vectors(docs):
    path = OUT / "pieces.npz"
    if path.exists(): z = np.load(path); return z["x"], z["own"]
    dev = "cuda" if torch.cuda.mem_get_info()[0] > 5e9 else "cpu"; tok = AutoTokenizer.from_pretrained(SNAP); net = AutoModel.from_pretrained(SNAP, dtype=torch.bfloat16).to(dev).eval(); text, own = [], []
    for k, d in enumerate(docs): p = [d["plain"][i:i + SIZE + 120] for i in range(0, max(1, len(d["plain"]) - SIZE // 2), SIZE)]; text += p; own += [k] * len(p)
    out = np.zeros((len(text), 1024), np.float32); order = np.argsort([len(t) for t in text])
    for i in range(0, len(text), 64):
        b = order[i:i + 64]; x = tok([text[j] for j in b], padding=True, truncation=True, max_length=512, return_tensors="pt").to(dev)
        with torch.inference_mode(): out[b] = torch.nn.functional.normalize(net(**x).last_hidden_state[:, 0].float(), dim=1).cpu().numpy()
        if i % 2560 == 0: progress("3-semantic", "3. 고쳐 쓴 글 찾기 (의미 벡터)", i, len(text), unit="조각")
    own = np.array(own); np.savez(path, x=out, own=own); return out, own


def main():
    docs = [d for d in documents() if d["hanja"] < .5]; x, own = vectors(docs); n = len(docs); x = x - x.mean(0); books = np.stack([x[own == k].mean(0) for k in range(n)])
    x = x - .5 * books[own]; x /= np.linalg.norm(x, axis=1, keepdims=True); at = [np.flatnonzero(own == k) for k in range(n)]        # half of the book's own colour removed: what happens, not who writes
    reuse = {(p["a"], p["b"]): p for p in json.load(open(OUT / "reuse.json"))["b3"]["pairs"]}; info = [d["id"][-5:] for d in docs]; letter = lambda a, b: (reuse.get((info[a], info[b])) or reuse.get((info[b], info[a])) or {"s": 0})["s"]
    def best(a, b):
        """Best monotone run: local alignment of pieces on similarity minus a constant."""
        s = x[at[a]] @ x[at[b]].T; z = s - .35; h = np.zeros((z.shape[0] + 1, z.shape[1] + 1), np.float32); start = {}; top = (0, None)
        for i in range(z.shape[0]):
            for j in range(z.shape[1]):
                v, f = max((h[i, j] + z[i, j], (i, j)), (h[i, j + 1] - .15, (i, j + 1)), (h[i + 1, j] - .15, (i + 1, j)), (0, None), key=lambda t: t[0]); h[i + 1, j + 1] = v
                if v > 0: start[i + 1, j + 1] = start.get(f, (i, j)) if f and h[f] > 0 else (i, j)
                if v > top[0]: top = (float(v), (*start[i + 1, j + 1], i, j))
        return top
    pairs = [(a, b) for a in range(n) for b in range(a + 1, n)]; res = spread(best, pairs); same = np.array([docs[a]["group"] == docs[b]["group"] for a, b in pairs]); far = np.array([(docs[a]["series"] != docs[b]["series"]) and docs[a]["type"] != docs[b]["type"] and not q for (a, b), q in zip(pairs, same)]); v = np.array([r[0] for r in res]); cut = float(np.quantile(v[far], .999)); known = np.array([letter(a, b) >= .2 for a, b in pairs]); out = []
    for k in np.argsort(-v):
        a, b = pairs[k]
        if v[k] <= cut: break
        if letter(a, b) < .05: out.append(dict(a=info[a], b=info[b], a_title=docs[a]["title"], b_title=docs[b]["title"], a_year=docs[a]["year"], b_year=docs[b]["year"], score=round(float(v[k]), 2), kin=bool(docs[a]["kin"] and docs[a]["kin"] == docs[b]["kin"]), types=[docs[a]["type"], docs[b]["type"]], letters=letter(a, b), a_part=[round(q / len(at[a]), 2) for q in (res[k][1][0], res[k][1][2] + 1)], b_part=[round(q / len(at[b]), 2) for q in (res[k][1][1], res[k][1][3] + 1)]))
    json.dump(dict(threshold=round(cut, 3), unrelated=int(far.sum()), known=int(known.sum()), known_found=round(float((v[known] > cut).mean()), 3), candidates=out), open(OUT / "semantic.json", "w"), ensure_ascii=False, indent=1); progress("3-semantic", "3. 고쳐 쓴 글 찾기 (의미 벡터)", 1, 1, "done"); print(cut, known.sum(), (v[known] > cut).mean(), len(out)); [print(q) for q in out[:40]]


if __name__ == "__main__": main()
