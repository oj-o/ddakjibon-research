"""Study ⑪ G2 (EXPERIMENT_SLM.md §37): does the base model already know these books? A name-cloze audit after Chang et al. 2023
("Speak, Memory", EMNLP 2023): a passage of 400 characters with one character name replaced by [MASK]; the model answers with the name only.

  Names:    the teacher reading of each book (data/slm/distill.jsonl, gemma; 2-4 Hangul syllables, people of the book)
  Passages: up to 8 per book, from the whole book text (as printed, old Hangul turned into standard jamo so the base model can read it);
            the name occurs exactly once in the window and is not part of a longer name of the same book
  Models:   zero = Kanana-1.5-8B instruct, its own tokenizer, untrained (what the base model knows);
            release = the released adaptation (trained on the fold-0 training books, never on the 63 test books)
  Also the per-book BPC of the zero model on the 63 test books (first 12,000 characters, as stage A/B), to relate prior knowledge to the gain.
Writes data/slm/namecloze.json (+ namecloze_items.jsonl). Verdicts are fixed in §37 and computed by slm_namecloze.py judge.
  slm_namecloze.py run [--smoke]     slm_namecloze.py judge"""
import os; [os.environ.setdefault(k, "8") for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS")]
import json, re, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, "scripts"); sys.path.insert(0, ".")
OUT = Path("data/slm"); ITEMS = OUT / "namecloze_items.jsonl"; RES = OUT / "namecloze.json"; W, PER = 400, 8
ASK = "다음은 옛 한국 소설의 한 대목이다. [MASK] 자리에 들어갈 인물 이름을 이름만 답하라.\n\n{p}"
HANGUL = re.compile("^[가-힣]{2,4}$")


def items(smoke=False):
    import slm_common as sc
    docs, texts, test, train = sc.load_data(0); test = set(test); lab = {json.loads(l)["doc"]: json.loads(l) for l in open(OUT / "distill.jsonl", encoding="utf-8")}
    rng = np.random.default_rng(37); out = []
    for i, d in enumerate(docs):
        L = lab.get(d["id"]); g = (L or {}).get("label_gemma") or {}
        names = sorted({p["name"].strip() for p in g.get("people", []) if HANGUL.match(p.get("name", "").strip())})
        if not names: continue
        t = sc.jamo(texts[i]); got = []   # the window is found on the jamo text; the release model gets the same window as printed (PUA), below
        for n in names:
            longer = [m for m in names if m != n and n in m]
            for m in re.finditer(re.escape(n), t):
                a = max(0, m.start() - W // 2); w = t[a:a + W]
                if w.count(n) != 1 or any(x in w for x in longer): continue
                got.append(dict(doc=d["id"], book=i, type=d["type"], split="test" if i in test else "train", name=n, passage=w.replace(n, "[MASK]", 1), a=a))
        if got:
            for k in rng.permutation(len(got))[:PER]: out.append(got[k])
        if smoke and len(out) > 30: break
    return out


def answer(m, tok, prompts, gen):
    import torch
    res = []
    for p in prompts:
        ids = gen(p)
        with torch.inference_mode():
            y = m.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=8, do_sample=False, pad_token_id=tok.eos_token_id)
        res.append(y[0, ids.shape[1]:])
    return res


def clean(s): return re.sub(r"[^가-힣]", "", s.split("\n")[0])[:6]


def run(smoke=False):
    import torch, slm_distill as sd
    its = items(smoke); ITEMS.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in its), encoding="utf-8"); print("items", len(its), flush=True)
    torch.cuda.set_per_process_memory_fraction(min(1., 20e9 / torch.cuda.get_device_properties(0).total_memory))
    out = {"items": len(its)}
    for which in ("zero", "release"):
        m = sd.model("base" if which == "zero" else "slm"); m.net.eval(); tok = m.tok
        a_, b_ = tok.apply_chat_template([{"role": "user", "content": "\x00"}], add_generation_prompt=True, tokenize=False).split("\x00")
        head, tail = tok(a_, add_special_tokens=False)["input_ids"], tok(b_, add_special_tokens=False)["input_ids"]
        def gen(p):   # zero: R1, the jamo text; release: R3, the passage turned back into the printed PUA spelling
            body = m.rep.encode(sc_pua(p) if which == "release" else p); return torch.tensor([head + body + tail], device="cuda")
        ys = answer(m.net, tok, [ASK.format(p=x["passage"]) for x in its], gen)
        got = [clean(to_jamo(m.rep.decode(y.tolist()))) for y in ys]
        for x, g in zip(its, got): x[f"{which}_answer"] = g; x[f"{which}_ok"] = int(g == x["name"])
        if which == "zero":   # per-book BPC of the untrained model on the 63 test books (the gain = this - the release BPC of select.jsonl)
            import slm_common as sc
            docs, texts, test, train = sc.load_data(0)
            out["zero_bpc"] = {docs[i]["id"]: round(m.bpc(texts[i][:12000]), 4) for i in (test[:3] if smoke else test)}
        del m; torch.cuda.empty_cache()
        print(which, "accuracy", round(np.mean([x[f"{which}_ok"] for x in its]), 3), flush=True)
    ITEMS.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in its), encoding="utf-8")
    RES.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8"); judge()


def sc_pua(p):
    from ddakjibon_slm.hangul import to_pua; return to_pua(p)


def to_jamo(s):
    from ddakjibon_slm.hangul import to_jamo as f; return f(s)


def boot(v, n=10000, seed=0):
    v = np.asarray(v, float); r = np.random.default_rng(seed); b = v[r.integers(0, len(v), (n, len(v)))].mean(1); return [round(float(x), 3) for x in np.percentile(b, [2.5, 97.5])]


def judge():
    from scipy.stats import spearmanr, rankdata
    its = [json.loads(l) for l in open(ITEMS, encoding="utf-8")]; res = json.loads(RES.read_text(encoding="utf-8"))
    book = {}
    for x in its: book.setdefault(x["doc"], dict(type=x["type"], split=x["split"], z=[], r=[]))["z"].append(x["zero_ok"]); book[x["doc"]]["r"].append(x["release_ok"])
    B = {d: dict(v, zacc=float(np.mean(v["z"])), racc=float(np.mean(v["r"])), n=len(v["z"])) for d, v in book.items()}
    # V1: known books by type (zero accuracy >= 0.5 over >= 4 passages)
    types = {}
    for d, v in B.items():
        if v["n"] >= 4: types.setdefault(v["type"], []).append(v["zacc"] >= .5)
    res["V1"] = {t: dict(books=len(k), known=int(sum(k)), share=round(float(np.mean(k)), 3)) for t, k in sorted(types.items(), key=lambda kv: -np.mean(kv[1]))}
    res["V1_any_type_20pct"] = [t for t, v in res["V1"].items() if v["share"] >= .2]
    res["zero_acc_all"] = round(float(np.mean([x["zero_ok"] for x in its])), 3); res["release_acc_all"] = round(float(np.mean([x["release_ok"] for x in its])), 3)
    # V2: prior knowledge against the adaptation gain on the 63 test books, also with the old-Hangul share partialled out (ranks)
    rel = next(json.loads(l) for l in open(OUT / "select.jsonl", encoding="utf-8") if json.loads(l)["key"] == json.loads(open("runs/slm/release/card.json", encoding="utf-8").read())["source_run"])   # the release run (F11, 01-01: F10-8b-lr1e4-s3)
    rb = dict(zip(rel["books"], rel["bpc"])); zb = res.get("zero_bpc", {})
    import slm_common as sc
    docs, texts, test, train = sc.load_data(0); idx = {d["id"]: i for i, d in enumerate(docs)}
    pua = {d: float(np.mean([sc.is_pua(c) for c in texts[idx[d]][:12000]])) for d in zb}
    ds = [d for d in zb if d in rb and d in B]
    if len(ds) > 10:
        acc = np.array([B[d]["zacc"] for d in ds]); gain = np.array([zb[d] - rb[d] for d in ds]); p = np.array([pua[d] for d in ds])
        rho = spearmanr(acc, gain).correlation
        ra, rg, rp = rankdata(acc), rankdata(gain), rankdata(p)
        res_a = ra - np.polyval(np.polyfit(rp, ra, 1), rp); res_g = rg - np.polyval(np.polyfit(rp, rg, 1), rp); part = float(np.corrcoef(res_a, res_g)[0, 1])
        rng = np.random.default_rng(0); bs = []
        for _ in range(5000):
            k = rng.integers(0, len(ds), len(ds))
            if np.std(acc[k]) > 0: bs.append(spearmanr(acc[k], gain[k]).correlation)
        lo, hi = np.percentile(bs, [2.5, 97.5])
        res["V2"] = dict(books=len(ds), spearman=round(float(rho), 3), ci=[round(float(lo), 3), round(float(hi), 3)], partial_pua=round(part, 3),
                         verdict="사전 지식이 이득과 관계 있음" if abs(rho) >= .3 and (lo > 0 or hi < 0) else "관계 기준 안")
    # V3: the release model on training books against test books (does adaptation teach the names of the books it read?)
    tr = [v["racc"] for v in B.values() if v["split"] == "train"]; te = [v["racc"] for v in B.values() if v["split"] == "test"]
    ztr = [v["zacc"] for v in B.values() if v["split"] == "train"]; zte = [v["zacc"] for v in B.values() if v["split"] == "test"]
    rng = np.random.default_rng(1); diffs = [np.mean(rng.choice(tr, len(tr))) - np.mean(rng.choice(te, len(te))) for _ in range(10000)]
    lo, hi = np.percentile(diffs, [2.5, 97.5]); d = float(np.mean(tr) - np.mean(te)); dz = float(np.mean(ztr) - np.mean(zte))
    res["V3"] = dict(release_train=round(float(np.mean(tr)), 3), release_test=round(float(np.mean(te)), 3), diff=round(d, 3), ci=[round(float(lo), 3), round(float(hi), 3)],
                     zero_train_minus_test=round(dz, 3), verdict="학습 책 이름을 익힘" if d - dz >= .1 and lo > 0 else "기준 안")
    RES.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8"); print(json.dumps({k: v for k, v in res.items() if k != "zero_bpc"}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "judge": judge()
    else: run("--smoke" in sys.argv)
