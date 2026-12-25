"""Part 1 of EXPERIMENT_NARRATIVE.md: one reference model per fold, then separate models for each type, period and book. Resumes."""
import collections, json, re, subprocess, sys, time, zlib
import numpy as np, torch
from pathlib import Path
from sklearn.model_selection import StratifiedGroupKFold
import genre_transfer as gt
from dh_data import documents
from dh_neural import raw_texts
from train_char_lm import CharLM

OUT, DEV, SEEDS, CTX = Path("data/nv"), "cuda", (1, 2, 3), 1024
CURVE, BOOK_CURVE, MAIN, BOOK_MAIN = (100, 200, 400, 800, 1600), (10, 20, 40, 80, 160), 400, 40     # every point is kept; the main value was fixed before (EXPERIMENT_NARRATIVE.md)
RESULTS = OUT / "models.jsonl"; LN2 = gt.LN2
PERIODS = {"1913년까지": (0, 1913), "1914~16": (1914, 1916), "1917~19": (1917, 1919), "1920년부터": (1920, 2000)}


def progress(name, title, done, total, state="running", unit="모델"):
    subprocess.run(["python3", "scripts/job_progress.py", "nv-" + name, "--session", "서사 분석과 언어모델", "--title", title, "--done", str(done), "--total", str(total), "--unit", unit, "--state", state], check=False)


def period(d): return next((k for k, (a, b) in PERIODS.items() if d["year"] and a <= d["year"] <= b), None)


def split(docs):
    y = np.array([d["type"] for d in docs]); g = np.array([d["group"] for d in docs]); return [b.tolist() for _, b in StratifiedGroupKFold(5, shuffle=True, random_state=0).split(y, y, g)]


class Books:
    """Windows: a pool, then a book of the pool, then a place in it, each with equal chance."""
    def __init__(self, pools, ids, seed): self.pools, self.ids, self.rng = [p for p in pools if p], ids, np.random.default_rng(seed)

    def batch(self, size):
        out = []
        for _ in range(size):
            p = self.pools[self.rng.integers(len(self.pools))]; t = self.ids[p[self.rng.integers(len(p))]]; a = self.rng.integers(max(1, len(t) - CTX)); out.append(t[a:a + CTX + 1])
        n = min(map(len, out)); x = torch.stack([t[:n] for t in out]).long().to(DEV); return x[:, :-1], x[:, 1:]


def learn(model, data, steps, lr, warm=20, cosine=False, batch=16, opt=None):
    """opt: pass the returned optimiser back to go on training as one run (the step count and Adam's moments carry on)."""
    if opt is None: opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=.01, fused=True); opt.k = 0
    model.train()
    for _ in range(steps):
        k = opt.k; opt.k += 1
        for q in opt.param_groups: q["lr"] = lr * (min(1, (k + 1) / warm) if not cosine or k < warm else .05 + .95 * .5 * (1 + np.cos(np.pi * (k - warm) / (steps - warm))))
        x, y = data.batch(batch)
        with torch.autocast("cuda", torch.bfloat16): _, loss = model(x, y)
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.); opt.step()
    return opt


def bits(model, t):
    with torch.autocast("cuda", torch.bfloat16): return (gt.char_nll(model, t.tolist(), DEV, batch=48) / LN2).numpy()


def matched(wanted, pool, docs, rng, same, differ):
    """For each wanted book a book of the pool with the same `same` (when there is one) and another `differ`; no book twice while others remain."""
    used = collections.Counter(); out = []
    for i in wanted:
        c = [j for j in pool if docs[j][differ] != docs[i][differ]]; near = [j for j in c if docs[j][same] == docs[i][same]] or c; least = min(used[j] for j in near); j = rng.choice([j for j in near if used[j] == least]); used[j] += 1; out.append(int(j))
    return out


def main():
    docs = documents(); [d.update(period=period(d)) for d in docs]; exp = gt.Experiment(Path("data/transfer")); ids = [torch.tensor(exp.encode(t), dtype=torch.int32) for t in raw_texts(docs)]; parts = split(docs); types = sorted({d["type"] for d in docs}); torch.set_float32_matmul_precision("high")
    quick = "quick" in sys.argv; done = {tuple(json.loads(l)["key"]) for l in RESULTS.open()} if RESULTS.exists() and not quick else set(); cats = [("type", t) for t in types] + [("period", p) for p in PERIODS]
    total = len(SEEDS) * 5 * (1 + 2 * len(cats)) + len(SEEDS) * len(docs); count = len(done); title = "1. 장르·시기·작품마다 따로 배우기"
    def save(key, **row):
        nonlocal count
        count += 1
        if quick: print(key, json.dumps(row, ensure_ascii=False)[:300], flush=True); return
        with RESULTS.open("a") as f: f.write(json.dumps(dict(key=list(key), **row), ensure_ascii=False) + "\n")
        if count % 4 == 0: progress("1-models", title, count, total)
    fresh = lambda: CharLM(**{**gt.base_config(exp, 384, 6, 6, .1), "context": CTX}).to(DEV)
    progress("1-models", title, count, total) if not quick else None
    for seed in SEEDS:
        ext = torch.load(f"runs/followup/ext_1024_seed{seed}.pt", map_location=DEV, weights_only=False)["model"]
        for f, test in enumerate(parts):
            train = [i for k, p in enumerate(parts) if k != f for i in p]; path = OUT / f"ref_fold{f}_seed{seed}.pt"; model = fresh(); began = time.time()
            if path.exists(): ref = torch.load(path, map_location=DEV, weights_only=True)
            else:
                torch.manual_seed(seed); model.load_state_dict(ext); learn(model, Books([[i for i in train if docs[i]["type"] == t] for t in types], ids, seed), 200 if quick else 4000, 6e-4, 300, True); ref = {k: v.detach().clone() for k, v in model.state_dict().items()}; None if quick else torch.save(ref, path)
            if ("ref", f, seed) not in done:
                model.load_state_dict(ref); b = [bits(model, ids[i]) for i in test]; model.load_state_dict(ext); z = [float(bits(model, ids[i]).mean()) for i in test]
                save(("ref", f, seed), seconds=round(time.time() - began), books={docs[i]["id"]: dict(bpc=round(float(v.mean()), 4), outside=round(q, 4), curve=[round(float(c.mean()), 3) for c in np.array_split(v, 20)], fine=[round(float(c.mean()), 2) for c in np.array_split(v, max(20, len(v) // 500))]) for i, v, q in zip(test, b, z)})
            for field, name in cats if not quick else cats[:1] + cats[-1:]:
                rng = np.random.default_rng([seed, f, zlib.crc32(name.encode())]); own = [i for i in train if docs[i][field] == name]; other = matched(own, [i for i in train if docs[i]["period"]] if field == "period" else train, docs, rng, "type" if field == "period" else "period", field)
                for arm, books in (("own", own), ("control", other)):
                    if (field, name, arm, f, seed) in done: continue
                    torch.manual_seed(seed); model.load_state_dict(ref); data = Books([books], ids, seed); curve, last, opt = {}, 0, None
                    for k in CURVE: opt = learn(model, data, k - last, 1e-4, 20, opt=opt); last = k; curve[k] = {docs[i]["id"]: round(float(bits(model, ids[i] if k == MAIN else ids[i][:30000]).mean()), 4) for i in test}      # points off the main one: first 30,000 characters only
                    save((field, name, arm, f, seed), n=len(books), books=curve[MAIN], curve=curve)
            for i in test if not quick else test[:2]:
                if ("book", docs[i]["id"], seed) in done: continue
                rng = np.random.default_rng([seed, i]); mates = [j for j in range(len(docs)) if docs[j]["type"] == docs[i]["type"] and docs[j]["group"] != docs[i]["group"] and j in test] or [j for j in test if docs[j]["group"] != docs[i]["group"]]; mate = int(rng.choice(mates)); n = len(ids[i]); size = min(n // 2, len(ids[mate]) // 2); late = ids[i][int(n * .6):]; r = {}
                for arm, text in (("own", ids[i][n // 2 - size:n // 2]), ("mate", ids[mate][:size])):
                    torch.manual_seed(seed); model.load_state_dict(ref); data = Books([[0]], [text], seed); last, opt = 0, None; c = {}
                    for k in BOOK_CURVE: opt = learn(model, data, k - last, 1e-4, 5, opt=opt); last = k; c[k] = round(float(bits(model, late).mean()), 4)
                    r[arm] = c[BOOK_MAIN]; r[arm + "_curve"] = c
                model.load_state_dict(ref); save(("book", docs[i]["id"], seed), **r, ref=round(float(bits(model, late).mean()), 4), mate_id=docs[mate]["id"], size=size)
            print(time.strftime("%H:%M:%S"), "seed", seed, "fold", f, f"{time.time() - began:.0f}s", flush=True)
            if quick: return
    progress("1-models", title, total, total, "done")


if __name__ == "__main__": main()
