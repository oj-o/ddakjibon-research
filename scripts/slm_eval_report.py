"""Study ⑪, stage E summary (CPU): reads data/slm/eval/{release,small,zero}.json, writes data/slm/eval.json and data/slm/eval.txt.

Bootstrap intervals (B = 2,000): over books for BPC, over items or passages elsewhere. Calibration: two-way items p = sigmoid(margin),
five-way items softmax(-NLL); ECE over 10 bins and Brier. Detectability: a character 1-3-gram logistic regression telling the sampled
continuation from the real one, 5-fold over prompts, ROC AUC (0.5 = cannot tell). Error finding (E7): per passage, the AUC of the
three changed syllables among all syllables (from character 20 on) by surprisal, and the share found in the top 3; the baseline is an
interpolated character trigram trained on the fold-0 training books. E8: the per-book BPC gain (zero - release) against book traits.
Set SLM_SMOKE=1 to read the smoke files. Run from the repository root with PYTHONPATH=scripts."""
import os; [os.environ.setdefault(k, "8") for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS")]
import collections, json, math, re, sys
import numpy as np
from pathlib import Path
from scipy.stats import spearmanr
import slm_common as sc

SMOKE = os.environ.get("SLM_SMOKE") == "1"; IN = Path("data/slm/eval"); B = 2000
PUA = lambda c: 0xE000 <= ord(c) <= 0xF8FF; HAN = lambda c: 0x4E00 <= ord(c) <= 0x9FFF


def boot(v, f=np.mean, seed=0):
    v = np.asarray(v, float); rng = np.random.default_rng(seed); s = [f(v[rng.integers(len(v), size=len(v))]) for _ in range(B)]
    return [round(float(f(v)), 4), round(float(np.percentile(s, 2.5)), 4), round(float(np.percentile(s, 97.5)), 4)]


def calib(p, y):
    p, y = np.asarray(p, float), np.asarray(y, float); bins = np.minimum((p * 10).astype(int), 9)
    ece = sum(abs(p[bins == k].mean() - y[bins == k].mean()) * (bins == k).mean() for k in range(10) if (bins == k).any())
    return dict(ece=round(float(ece), 4), brier=round(float(np.mean((p - y) ** 2)), 4))


def two_way(margins):
    m = np.asarray(margins, float); p = 1 / (1 + np.exp(-np.clip(m, -50, 50))); y = (m > 0).astype(float)
    # p is the model's probability for the original; it is right when the original wins, so calibration is of max(p, 1-p) against correctness
    conf = np.maximum(p, 1 - p); return dict(acc=boot(y), margin=boot(m), **calib(conf, y))


def five_way(items):
    nll = np.array([r["nll"] for r in items]); z = -(nll - nll.min(1, keepdims=True)); p = np.exp(z) / np.exp(z).sum(1, keepdims=True)
    y = (nll.argmin(1) == 0).astype(float); return dict(acc=boot(y), chance=round(1 / nll.shape[1], 3), **calib(p.max(1), y))


def rep4(t):
    g = [t[i:i + 4] for i in range(len(t) - 3)]; return 1 - len(set(g)) / len(g) if g else 0.


def distinct3(t):
    g = [t[i:i + 3] for i in range(len(t) - 2)]; return len(set(g)) / len(g) if g else 0.


def lcp(a, b):
    k = 0
    while k < min(len(a), len(b)) and a[k] == b[k]: k += 1
    return k


def shares(t):
    n = max(1, len(t)); return dict(pua=sum(map(PUA, t)) / n, hanja=sum(map(HAN, t)) / n, syll=sum(map(sc.is_syll, t)) / n, space=t.count(" ") / n, newline=t.count("\n") / n)


def detect(fake, real):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import KFold
    n = len(fake); X = fake + real; y = np.r_[np.ones(n), np.zeros(n)]; idx = np.r_[np.arange(n), np.arange(n)]; score = np.zeros(2 * n)
    for tr, te in KFold(5, shuffle=True, random_state=0).split(np.arange(n)):
        a, b = np.isin(idx, tr), np.isin(idx, te); v = TfidfVectorizer(analyzer="char", ngram_range=(1, 3), min_df=2, sublinear_tf=True)
        clf = LogisticRegression(C=1., max_iter=2000).fit(v.fit_transform([X[i] for i in np.where(a)[0]]), y[a]); score[b] = clf.predict_proba(v.transform([X[i] for i in np.where(b)[0]]))[:, 1]
    return round(float(roc_auc_score(y, score)), 4)


class Trigram:
    """Interpolated character trigram (fixed weights 0.6/0.3/0.09/0.01), bits per character."""
    def __init__(self, texts):
        self.c1, self.c2, self.c3 = collections.Counter(), collections.Counter(), collections.Counter(); self.h1, self.h2 = collections.Counter(), collections.Counter()
        for t in texts:
            self.c1.update(t); self.c2.update(t[i:i + 2] for i in range(len(t) - 1)); self.c3.update(t[i:i + 3] for i in range(len(t) - 2))
        for g, n in self.c2.items(): self.h1[g[0]] += n
        for g, n in self.c3.items(): self.h2[g[:2]] += n
        self.n = sum(self.c1.values()); self.v = len(self.c1) + 1

    def bits(self, t):
        out = [0.]
        for i in range(1, len(t)):
            c = t[i]; p = .01 / self.v + .09 * self.c1[c] / self.n
            if self.h1[t[i - 1]]: p += .3 * self.c2[t[i - 1:i + 1]] / self.h1[t[i - 1]]
            if i >= 2 and self.h2[t[i - 2:i]]: p += .6 * self.c3[t[i - 2:i + 1]] / self.h2[t[i - 2:i]]
            out.append(-math.log2(p))
        return out


def finding(passages, bits_of):
    """Per passage: AUC of the changed syllables among the syllables from character 20 on, and the share of them in the top 3."""
    auc, top = [], []
    for r in passages:
        t, b = r["text"], np.asarray(bits_of(r), float); pos = [i for i in range(20, len(t)) if sc.is_syll(t[i])]; err = set(r["errors"])
        e = [b[i] for i in pos if i in err]; o = [b[i] for i in pos if i not in err]
        auc.append(np.mean([(x > y) + .5 * (x == y) for x in e for y in o])); order = sorted(pos, key=lambda i: -b[i]); top.append(len(err & set(order[:3])) / 3)
    return auc, top


def main():
    names = [w for w in ("release", "small", "zero") if (IN / f"{w}{'.smoke' if SMOKE else ''}.json").exists()]
    R = {w: json.loads((IN / f"{w}{'.smoke' if SMOKE else ''}.json").read_text(encoding="utf-8")) for w in names}
    docs, texts, test, train = sc.load_data(0); valid, train = sc.hold_out(docs, train, 0); byid = {d["id"]: d for d in docs}
    t3, t4 = sc.items(texts, test); seen = {h[i:i + 12] for h in (re.sub(r"[^가-힣]", "", texts[i]) for i in train) for i in range(len(h) - 11)}
    out = dict(models={w: R[w].get("model") for w in names}); L = ["# ⑪ E단계 성능평가 요약", "", "모델: " + "; ".join(f"{w} = {R[w].get('model')}" for w in names), ""]
    # E1
    out["E1"] = {w: boot(R[w]["bpc"]) for w in names}
    for a, b in (("release", "zero"), ("release", "small"), ("small", "zero")):
        if a in R and b in R and len(R[a]["bpc"]) == len(R[b]["bpc"]): out["E1"][f"{a}-{b}"] = boot(np.subtract(R[a]["bpc"], R[b]["bpc"]))
    L += ["## E1 BPC (시험 책별 평균, 95% 구간)", *[f"- {k}: {v}" for k, v in out["E1"].items()], ""]
    # E2
    out["E2"] = {}
    for w in names:
        d = {k: two_way(R[w]["t3t4"][k]) for k in ("t3", "t4")}
        m4 = np.asarray(R[w]["t3t4"]["t4"]); n = len(m4)
        d["t4_by_pair"] = {p: round(float(np.mean([m4[i] > 0 for i in range(n) if t4[i]["pair"] == p])), 3) for p in sorted({it["pair"] for it in t4[:n]})}
        d["t4_by_position"] = {p: round(float(np.mean([m4[i] > 0 for i in range(n) if t4[i]["position"] == p])), 3) for p in ("initial", "medial", "final")}
        m3 = np.asarray(R[w]["t3t4"]["t3"]); wrong = collections.Counter(t3[i]["modern"] for i in range(len(m3)) if m3[i] <= 0); d["t3_wrong_modern_top"] = wrong.most_common(8)
        out["E2"][w] = d
    for a, b in (("release", "zero"), ("release", "small")):
        if a in R and b in R:
            for k in ("t3", "t4"): out["E2"][f"{a}-{b}_{k}_margin"] = boot(np.subtract(R[a]["t3t4"][k], R[b]["t3t4"][k]))
    L += ["## E2 T3·T4 (정답률, 차이 여유 nats, 보정)", *[f"- {w}: T3 {out['E2'][w]['t3']} / T4 {out['E2'][w]['t4']}" for w in names],
          *[f"- {k}: {v}" for k, v in out["E2"].items() if "-" in k], *[f"- {w} T4 짝별: {out['E2'][w]['t4_by_pair']}; 자리별: {out['E2'][w]['t4_by_position']}; T3 틀린 현대 근사 상위: {out['E2'][w]['t3_wrong_modern_top']}" for w in names], ""]
    # E3
    out["E3"] = {w: dict(near=five_way(R[w]["order"]["near"]), order=two_way([r["nll"][1] - r["nll"][0] for r in R[w]["order"]["order"]])) for w in names}
    L += ["## E3 이야기 잇기(가까운 오답 4개, 우연 0.2)·순서(앞뒤 바꿈, 우연 0.5)", *[f"- {w}: 가까운 오답 {v['near']} / 순서 {v['order']}" for w, v in out["E3"].items()], ""]
    # E4, E5
    out["E4"], out["E5"] = {}, {}
    real = [r["real"] for r in R[names[0]]["write"]]; base = {k: round(float(np.mean([shares(t)[k] for t in real])), 4) for k in shares("가")}
    out["E4"]["real"] = dict(shares=base, rep4=round(float(np.mean([rep4(t) for t in real])), 4), distinct3=round(float(np.mean([distinct3(t) for t in real])), 4))
    for w in names:
        s = [r["sample"] for r in R[w]["write"]]; g = [r["greedy"] for r in R[w]["write"]]
        cp = [q for q in (copied(t, seen) for t in s) if q is not None]
        out["E4"][w] = dict(shares={k: round(float(np.mean([shares(t)[k] for t in s])), 4) for k in base}, rep4=boot([rep4(t) for t in s]), distinct3=boot([distinct3(t) for t in s]),
                            copy12=round(float(np.mean(cp)), 4) if cp else None, detect_auc=detect(s, real) if len(s) >= 10 else None,
                            greedy_rep4=boot([rep4(t) for t in g]), greedy_lcp=boot([lcp(t, r["real"]) for t, r in zip(g, R[w]["write"])]),
                            greedy_same_pos50=boot([np.mean([a == b for a, b in zip(t[:50], r["real"][:50])]) for t, r in zip(g, R[w]["write"])]))
        rc = R[w]["recall"]; tr_lcp = [lcp(r["greedy"], r["real"]) for r in rc]; te_lcp = [lcp(r["greedy"], r["real"]) for r in R[w]["write"]]
        long = lambda rs: float(np.mean([any(re.sub(r"[^가-힣]", "", r["greedy"])[i:i + 12] in re.sub(r"[^가-힣]", "", r["real"]) for i in range(max(0, len(re.sub(r"[^가-힣]", "", r["greedy"])) - 11))) for r in rs]))
        out["E5"][w] = dict(train_lcp=boot(tr_lcp), test_lcp=boot(te_lcp), train_12syl_hit=round(long(rc), 4), test_12syl_hit=round(long(R[w]["write"]), 4),
                            train_lcp_ge20=round(float(np.mean(np.array(tr_lcp) >= 20)), 4), test_lcp_ge20=round(float(np.mean(np.array(te_lcp) >= 20)), 4))
    L += ["## E4 생성 (표본 300자; 탐지 AUC 0.5 = 실제 글과 못 가름)", f"- 실제 글: {out['E4']['real']}", *[f"- {w}: {out['E4'][w]}" for w in names], "",
          "## E5 기억 (학습 책 대목 → 탐욕 생성 100자, 실제 뒷글과 앞에서부터 같은 글자 수)", *[f"- {w}: {v}" for w, v in out["E5"].items()], ""]
    # E7
    tri = Trigram([texts[i] for i in train]); out["E7"] = {}
    passages = R[names[0]]["errors"]; a0, t0 = finding(passages, lambda r: tri.bits(r["text"])); out["E7"]["trigram"] = dict(auc=boot(a0), top3=boot(t0))
    for w in names:
        a, t = finding(R[w]["errors"], lambda r: r["bits"]); out["E7"][w] = dict(auc=boot(a), top3=boot(t))
        if len(a) == len(a0): out["E7"][f"{w}-trigram_auc"] = boot(np.subtract(a, a0))
    if "release" in R and "zero" in R: out["E7"]["release-zero_auc"] = boot(np.subtract(finding(R["release"]["errors"], lambda r: r["bits"])[0], finding(R["zero"]["errors"], lambda r: r["bits"])[0]))
    L += ["## E7 오류 찾기 (300자 대목에 혼동 짝 오류 3개; 글자 놀람값 순위)", *[f"- {k}: {v}" for k, v in out["E7"].items()], ""]
    # E8
    if "release" in R and "zero" in R:
        gain = np.subtract(R["zero"]["bpc"], R["release"]["bpc"]); ds = [byid[b] for b in R["release"]["books"]]; tx = {d["id"]: texts[i] for i, d in enumerate(docs)}
        trait = dict(year=[float(re.sub(r"\D", "", str(d["year"]))[:4] or "nan") for d in ds], pua=[np.mean([PUA(c) for c in tx[d["id"]][:40000]]) for d in ds],
                     hanja=[float(d.get("hanja") or 0) for d in ds], zero_bpc=list(R["zero"]["bpc"]))
        out["E8"] = dict(gain=boot(gain), spearman={k: [round(float(x), 3) for x in spearmanr(v, gain, nan_policy="omit")] for k, v in trait.items()},
                         by_series={s: round(float(np.mean([g for g, d in zip(gain, ds) if d["series"] == s])), 3) for s in sorted({d["series"] for d in ds})},
                         by_type={s: [round(float(np.mean([g for g, d in zip(gain, ds) if d["type"] == s])), 3), sum(d["type"] == s for d in ds)] for s in sorted({d["type"] for d in ds})})
        L += ["## E8 책마다의 적응 이득 (zero − release BPC)", f"- 평균 {out['E8']['gain']}", f"- 스피어만 [rho, p]: {out['E8']['spearman']}", f"- 총서별: {out['E8']['by_series']}", f"- 유형별 [이득, 권수]: {out['E8']['by_type']}", ""]
    suffix = ".smoke" if SMOKE else ""
    Path(f"data/slm/eval{suffix}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8"); Path(f"data/slm/eval{suffix}.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def copied(t, seen, n=12):
    h = re.sub(r"[^가-힣]", "", t); m = np.zeros(len(h), bool)
    for i in range(len(h) - n + 1):
        if h[i:i + n] in seen: m[i:i + n] = True
    return float(m.mean()) if len(h) >= n else None


if __name__ == "__main__":
    main()
