"""Study ⑪ §44 (01-01): the SLM as a model of the reader. Surprisal measures from psycholinguistics on the 63 test books, read by two
"readers": zero = Kanana-1.5-8B instruct untrained (a reader of today's Korean), release = the adaptation (a reader trained on 240 other
ddakjibon books). Both see each book's first 30,000 characters as printed (the same text as every BPC of the study).

  C1 Uniform information density (Meister et al. 2021, EMNLP; Jaeger 2010): per sentence the variance of character surprisal around the
     sentence mean (local UID) and around the book mean (global); per book their means. Related to formulaicity (rep8, as G1 §37) with
     the old-Hangul share partialled out, 5000 book resamples.
  C2 Sequentiality (after Sap et al. 2022, PNAS; caution: Piper et al. 2026 find the contrast depends on the specification): per sentence
     bits/char without context (the sentence alone) minus with the book context before it. Our variant drops the topic prompt.
  C3 Repetition (oral-formulaic memory, Rubin 1995): characters of a 10-character string that already occurred at least 200 characters
     earlier in the book, against the same string at its first occurrence (bits/char, per book).
  run (GPU) writes runs/slm/cognition_raw.json; report (CPU) writes data/slm/cognition.json. Verdict rules are in EXPERIMENT_SLM.md §44."""
import os; [os.environ.setdefault(k, "8") for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS")]
import json, math, re, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, "scripts"); sys.path.insert(0, ".")          # scripts/ helpers and the ddakjibon_slm package (repository root)
RAW = Path("runs/slm/cognition_raw.json"); OUT = Path("data/slm/cognition.json"); N, LN2 = 30000, math.log(2)
END = re.compile(r"[。.?!」』\n]+"); SMOKE = "--smoke" in sys.argv


def char_bits(m, t):
    """Per-character bits of t: token losses over windows of 1024 with 256 tokens of overlap, each token's bits spread over its characters.
    Returns (decoded text, bits) or None when decoding does not give t back."""
    import torch
    x = m.ids(t); loss = np.zeros(len(x)); size, step = 1024, 768
    for a in range(0, max(1, len(x) - 1), step):
        v = m.losses(x[a:a + size]).cpu().numpy() / LN2; k = 0 if a == 0 else size - step - 1
        loss[a + 1 + k:a + 1 + len(v)] = v[k:]
        if a + size >= len(x): break
    chars, bits, run, acc = [], [], [], 0.
    for i, b in zip(x.tolist(), loss):
        run.append(i); acc += b; piece = m.rep.decode(run)
        if "\ufffd" in piece and len(run) < 8: continue          # an old-Hangul character can take up to 8 byte tokens in R1 (01-01: cap 4 dropped 29 books)
        chars.append(piece); bits += [acc / max(1, len(piece))] * len(piece); run, acc = [], 0.
    s = "".join(chars)
    if s == t: return s, bits
    from ddakjibon_slm.hangul import to_jamo          # R1 (zero reader) spells old Hangul as jamo: give each printed character the bits of its jamo
    out, k = [], 0
    for c in t:
        j = to_jamo(c) or c; L = len(j)
        if s[k:k + L] != j: return None
        out.append(sum(bits[k:k + L])); k += L
    return (t, out) if k == len(s) else None


def sentences(t):
    out, a = [], 0
    for mm in END.finditer(t):
        if mm.end() - a >= 10: out.append((a, mm.end()))
        a = mm.end()
    return out


def run():
    import torch, slm_common as sc, slm_distill as sd
    torch.cuda.set_per_process_memory_fraction(min(1., 20e9 / torch.cuda.get_device_properties(0).total_memory))
    docs, texts, test, _ = sc.load_data(0); test = test[:2] if SMOKE else test; res = {}
    for which in ("zero", "release"):
        m = sd.model("base" if which == "zero" else "slm"); m.net.eval(); rng = np.random.default_rng(44); R = res[which] = {}
        for i in test:
            t = texts[i][:3000 if SMOKE else N]; got = char_bits(m, t)
            if got is None: R[docs[i]["id"]] = dict(error="decode mismatch"); continue
            _, bits = got; S = sentences(t); pick = sorted(rng.choice(len(S), min(len(S), 20 if SMOKE else 300), replace=False)) if S else []
            seq = []
            for k in pick:                                   # C2: the sentence alone (its first token has nothing to predict it: left out of both)
                a, b = S[k]; ids = m.ids(t[a:b])
                if len(ids) < 3: continue
                alone = float(m.losses(ids).sum()) / LN2; first = m.rep.decode(ids[:1].tolist()); c0 = a + len(first)
                seq.append([a, b, c0, alone])
            R[docs[i]["id"]] = dict(bits=[round(float(v), 3) for v in bits], sent=S, seq=seq)
            print(which, docs[i]["id"], len(bits), len(seq), flush=True)
        del m; torch.cuda.empty_cache()
    RAW.parent.mkdir(parents=True, exist_ok=True); RAW.write_text(json.dumps(res), encoding="utf-8")
    if not SMOKE: report()


def boot(v, rng, n=5000):
    v = np.asarray(v, float); m = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(n)]
    return [round(float(v.mean()), 4), round(float(np.percentile(m, 2.5)), 4), round(float(np.percentile(m, 97.5)), 4)]


def report():
    import warnings; warnings.filterwarnings("ignore")
    from collections import Counter
    from scipy.stats import rankdata
    import slm_common as sc
    docs, texts, _, _ = sc.load_data(0); idx = {d["id"]: i for i, d in enumerate(docs)}; raw = json.loads(RAW.read_text(encoding="utf-8"))
    rng = np.random.default_rng(0); out = {}; feats = {}
    for d in raw["release"]:
        w = texts[idx[d]][:12000]; c8 = Counter(w[a:a + 8] for a in range(len(w) - 8))
        feats[d] = dict(rep8=sum(v for v in c8.values() if v > 1) / max(1, sum(c8.values())), pua=float(np.mean([sc.is_pua(c) for c in w])), type=docs[idx[d]]["type"])
    for which, R in raw.items():
        books = {}
        for d, r in R.items():
            if "bits" not in r: continue
            b = np.array(r["bits"]); t = texts[idx[d]][:len(b)]; mu = b.mean()
            loc = [float(np.var(b[a:e])) for a, e in r["sent"] if e <= len(b)]; glo = [float(np.mean((b[a:e] - mu) ** 2)) for a, e in r["sent"] if e <= len(b)]
            seq = [(alone - b[c0:e].sum()) / max(1, e - c0) for a, e, c0, alone in r["seq"] if e <= len(b) and e > c0]   # bits/char saved by the context
            first, again = {}, []
            for a in range(len(t) - 10):                     # C3
                g = t[a:a + 10]; f = first.get(g)
                if f is None: first[g] = a
                elif a - f >= 200: again.append(b[f:f + 10].mean() - b[a:a + 10].mean())
            books[d] = dict(bpc=float(mu), uid_local=float(np.mean(loc)) if loc else None, uid_global=float(np.mean(glo)) if glo else None,
                            seq=float(np.mean(seq)) if seq else None, rep_drop=float(np.mean(again)) if again else None, n_again=len(again))
        o = out[which] = {k: boot([v[k] for v in books.values() if v[k] is not None], rng) for k in ("bpc", "uid_local", "uid_global", "seq", "rep_drop")}
        ds = sorted(d for d in books if books[d]["uid_local"] is not None and d in feats); p = np.array([feats[d]["pua"] for d in ds]); x = np.array([feats[d]["rep8"] for d in ds])
        def partial(xv, yv, pv):
            rp = rankdata(pv); res = lambda v: rankdata(v) - np.polyval(np.polyfit(rp, rankdata(v), 1), rp); return float(np.corrcoef(res(xv), res(yv))[0, 1])
        for k in ("uid_local", "seq", "rep_drop"):
            y = np.array([books[d][k] if books[d][k] is not None else np.nan for d in ds]); ok = ~np.isnan(y); bs = []
            for _ in range(5000):
                j = rng.choice(np.where(ok)[0], ok.sum()); bs.append(partial(x[j], y[j], p[j]))
            o[f"rep8_vs_{k}_partial"] = [round(partial(x[ok], y[ok], p[ok]), 3), round(float(np.nanpercentile(bs, 2.5)), 3), round(float(np.nanpercentile(bs, 97.5)), 3)]
        by = {}
        for d in ds: by.setdefault(feats[d]["type"], []).append(books[d])
        o["by_type"] = {ty: dict(books=len(v), **{k: round(float(np.mean([z[k] for z in v if z[k] is not None])), 3) for k in ("bpc", "uid_local", "seq", "rep_drop")}) for ty, v in by.items() if len(v) >= 3}
        o["books"] = books
    if "zero" in out and "release" in out:                   # the two readers, same books: paired differences
        com = [d for d in out["release"]["books"] if d in out["zero"]["books"]]
        out["release_minus_zero"] = {k: boot([out["release"]["books"][d][k] - out["zero"]["books"][d][k] for d in com if out["release"]["books"][d][k] is not None and out["zero"]["books"][d][k] is not None], rng)
                                     for k in ("bpc", "uid_local", "seq", "rep_drop")}
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: (v if k == "release_minus_zero" else {a: b for a, b in v.items() if a not in ("books", "by_type")}) for k, v in out.items()}, ensure_ascii=False, indent=1))


if __name__ == "__main__": {"run": run, "report": report}[sys.argv[1]]()
