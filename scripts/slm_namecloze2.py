"""Study ⑪ G2b (EXPERIMENT_SLM.md §37, after the G2 verdict of 01-01): the name-cloze audit by likelihood instead of generation.
G2 asked the models to answer with the name. The release model does not follow the question (it continues the text), and the untrained
model left 36% blank, so G2 measured the answer format more than knowledge. Here each model only scores text: for every passage of G2
(data/slm/namecloze_items.jsonl) the [MASK] is filled with each candidate name of the same book and the whole 400-character window is
scored; the model's choice is the candidate with the lowest NLL. Chance is 1/k for k candidates.

  Candidates: the book's names from the teacher reading (2-4 Hangul syllables, as G2), none a part of the true name or containing it;
              the true name plus up to 7 others (fixed seed). Passages with fewer than 2 candidates are left out.
  Models:     zero (the untrained base, R1 jamo text) and release (the release adaptation, R3 printed spelling), as G2.
Verdicts (fixed before the run, §37 G2b):
  K1 prior knowledge: zero accuracy - chance over all passages, book-bootstrap 95% CI; per type the same. A type whose excess is >= 0.1 with
     the CI above 0 is a "known type" (the base model picks the right name of these books more often than the window alone would let it).
  K2: Spearman over the 63 test books between zero excess (accuracy - chance) and the adaptation gain (zero BPC - release BPC, G2 zero_bpc
     and select.jsonl); |rho| >= 0.3 with the CI away from 0 is "related".
  K3: (release train acc - release test acc) - (zero train acc - zero test acc) >= 0.1 with the book-bootstrap CI above 0 is
     "learned the names of the training books".
Writes data/slm/namecloze2.json (+ namecloze2_items.jsonl).   slm_namecloze2.py run [--smoke]     slm_namecloze2.py judge"""
import os; [os.environ.setdefault(k, "8") for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS")]
import json, re, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, "scripts"); sys.path.insert(0, ".")
OUT = Path("data/slm"); SRC = OUT / "namecloze_items.jsonl"; G2 = OUT / "namecloze.json"
ITEMS = OUT / "namecloze2_items.jsonl"; RES = OUT / "namecloze2.json"; K = 8
HANGUL = re.compile("^[가-힣]{2,4}$")


def items(smoke=False):
    lab = {json.loads(l)["doc"]: json.loads(l) for l in open(OUT / "distill.jsonl", encoding="utf-8")}
    rng = np.random.default_rng(38); out = []
    for l in open(SRC, encoding="utf-8"):
        x = json.loads(l); g = (lab.get(x["doc"]) or {}).get("label_gemma") or {}
        names = sorted({p["name"].strip() for p in g.get("people", []) if HANGUL.match(p.get("name", "").strip())})
        n = x["name"]; others = [m for m in names if m != n and m not in n and n not in m]
        if not others: continue
        pick = [others[i] for i in rng.permutation(len(others))[:K - 1]]
        out.append(dict(doc=x["doc"], book=x["book"], type=x["type"], split=x["split"], name=n, cands=[n] + pick, passage=x["passage"]))
        if smoke and len(out) >= 20: break
    return out


def sc_pua(p):
    from ddakjibon_slm.hangul import to_pua; return to_pua(p)


def run(smoke=False):
    import torch, slm_distill as sd
    its = items(smoke); print("items", len(its), "mean candidates", round(np.mean([len(x["cands"]) for x in its]), 2), flush=True)
    torch.cuda.set_per_process_memory_fraction(min(1., 20e9 / torch.cuda.get_device_properties(0).total_memory))
    for which in ("zero", "release"):
        m = sd.model("base" if which == "zero" else "slm"); m.net.eval()
        for j, x in enumerate(its):
            texts = [x["passage"].replace("[MASK]", c, 1) for c in x["cands"]]
            if which == "release": texts = [sc_pua(t) for t in texts]
            nll = m.nll(texts); k = int(np.argmin(nll))
            x[f"{which}_pick"] = x["cands"][k]; x[f"{which}_ok"] = int(k == 0)
            if j % 200 == 0: print(which, j, flush=True)
        del m; torch.cuda.empty_cache()
        print(which, "accuracy", round(np.mean([x[f"{which}_ok"] for x in its]), 3), "chance", round(np.mean([1 / len(x["cands"]) for x in its]), 3), flush=True)
    ITEMS.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in its), encoding="utf-8"); judge()


def bootstrap(books, f, n=10000, seed=0):
    r = np.random.default_rng(seed); keys = list(books); v = []
    for _ in range(n):
        s = [books[keys[i]] for i in r.integers(0, len(keys), len(keys))]; v.append(f(s))
    return [round(float(x), 3) for x in np.nanpercentile(v, [2.5, 97.5])]


def judge():
    from scipy.stats import spearmanr
    its = [json.loads(l) for l in open(ITEMS, encoding="utf-8")]; books = {}
    for x in its: books.setdefault(x["doc"], []).append(x)
    def exc(s, w="zero"): a = [x for b in s for x in b]; return np.mean([x[f"{w}_ok"] - 1 / len(x["cands"]) for x in a])
    out = {"items": len(its), "books": len(books), "chance": round(float(np.mean([1 / len(x["cands"]) for x in its])), 3)}
    for w in ("zero", "release"):
        out[w] = dict(acc=round(float(np.mean([x[f"{w}_ok"] for x in its])), 3), excess=round(float(exc(books.values(), w)), 3), ci=bootstrap(books, lambda s: exc(s, w)))
    types = {}
    for d, b in books.items(): types.setdefault(b[0]["type"], {})[d] = b
    out["K1"] = {t: dict(books=len(bs), excess=round(float(exc(bs.values())), 3), ci=bootstrap(bs, exc, 2000)) for t, bs in sorted(types.items())}
    out["K1_known_types"] = [t for t, v in out["K1"].items() if v["excess"] >= 0.1 and v["ci"][0] > 0]
    # K2: test books
    zb = json.loads(G2.read_text(encoding="utf-8")).get("zero_bpc", {})
    src = json.loads((Path("runs/slm/release") / "card.json").read_text(encoding="utf-8"))["source_run"]
    r0 = next(json.loads(l) for l in open(OUT / "select.jsonl", encoding="utf-8") if json.loads(l)["key"] == src); rel = dict(zip(r0["books"], r0["bpc"]))
    tb = [d for d, b in books.items() if b[0]["split"] == "test" and d in zb and d in rel]
    if len(tb) >= 10:
        e = np.array([exc([books[d]]) for d in tb]); g = np.array([zb[d] - rel[d] for d in tb]); rho = spearmanr(e, g).statistic
        r = np.random.default_rng(1); bs = [spearmanr(e[i], g[i]).statistic for i in (r.integers(0, len(tb), len(tb)) for _ in range(5000))]
        ci = [round(float(x), 3) for x in np.nanpercentile(bs, [2.5, 97.5])]
        out["K2"] = dict(books=len(tb), spearman=round(float(rho), 3), ci=ci, verdict="관계 있음" if abs(rho) >= .3 and (ci[0] > 0 or ci[1] < 0) else "관계 기준 안")
    else: out["K2"] = dict(books=len(tb), verdict="책별 BPC를 찾지 못함")
    tr = {d: b for d, b in books.items() if b[0]["split"] == "train"}; te = {d: b for d, b in books.items() if b[0]["split"] == "test"}
    def acc(s, w): a = [x for b in s for x in b]; return np.mean([x[f"{w}_ok"] for x in a]) if a else np.nan
    def k3(a, b): return (acc(a, "release") - acc(b, "release")) - (acc(a, "zero") - acc(b, "zero"))
    r = np.random.default_rng(2); ka, kb = list(tr), list(te); v = []
    for _ in range(5000):
        a = [tr[ka[i]] for i in r.integers(0, len(ka), len(ka))]; b = [te[kb[i]] for i in r.integers(0, len(kb), len(kb))]; v.append(k3(a, b))
    d = k3(tr.values(), te.values()); ci = [round(float(x), 3) for x in np.nanpercentile(v, [2.5, 97.5])]
    out["K3"] = dict(train_books=len(tr), test_books=len(te), release_train=round(float(acc(tr.values(), "release")), 3), release_test=round(float(acc(te.values(), "release")), 3),
                     zero_train=round(float(acc(tr.values(), "zero")), 3), zero_test=round(float(acc(te.values(), "zero")), 3), diff=round(float(d), 3), ci=ci,
                     verdict="학습 책 이름을 익힘" if d >= .1 and ci[0] > 0 else "기준 안")
    RES.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8"); print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    if sys.argv[1:2] == ["judge"]: judge()
    else: run("--smoke" in sys.argv)
