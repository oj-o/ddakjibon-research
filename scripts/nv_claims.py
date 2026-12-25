"""Parts 2 and 3 of EXPERIMENT_NARRATIVE.md: telling and society from the two open models, and the seven claims (주1~주7). CPU only.
  nv_claims.py            both models; only answers the two models agree on (the rule of the protocol)
  nv_claims.py qwen-only  a dry run of the code on Qwen's answers alone; not a result

Details the protocol left open, fixed here on 2026-12-22 before Gemma's answers exist:
- scene opening (주3) = '장면이나 풍경 묘사' or '주고받는 대화'.
- the enlightenment agenda (주4, 주7) = women_school, study_abroad, free_marriage, superstition, status, nation, corruption, hygiene;
  a book's agenda score = the sum of the two models' mean score over these eight; 'has the agenda' (주7) = some item with mean score >= 2.
- 신소설 (주2, 주7) = the library's new-novel series; in 주2 the new-novel types N and M against hero novels (H) and the 1920s type (R).
- motif order (주1, 주2): a motif counts when both models mark it present; its place is where one of their quotes is found in the text
  (spelling flattened); pairs of motifs seen fewer than 3 times in training are not scored.
- 주5: the two conflicts = a stepmother (계모) or a wife or concubine (처, 첩) as the perpetrator.
- 주6: unhappy ending share among the 1920s type (R), and the spread (SD) of the boundary score of books from 1920 on against books before 1920;
  the claim's p is twice the smaller of the two p values.
- a claim is not judged when the kappa of an item it rests on is below 0.4.
"""
import json, re, sys, warnings
warnings.filterwarnings("ignore", category=FutureWarning)
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold
sys.path.insert(0, "scripts")
from dh_data import documents
from genre_reuse import flat

DRY = "qwen-only" in sys.argv; MODELS = ("qwen",) if DRY else ("qwen", "gemma"); B = 2000; rng = np.random.default_rng(0)
OUT = Path("data/nv/claims_dry.json" if DRY else "data/nv/claims.json")
AGENDA = ["women_school", "study_abroad", "free_marriage", "superstition", "status", "nation", "corruption", "hygiene"]
SCENE = {"장면이나 풍경 묘사", "주고받는 대화"}; MOTIFS = ["noble_birth", "prayer_birth", "gifted", "slander", "separation", "near_death", "rescuer", "master", "magic_gear", "betrothal", "disguise", "office", "war", "victory", "reunion", "punish", "glory"]


def load(path, skip=()):
    out = defaultdict(dict)
    for r in map(json.loads, open(path, encoding="utf-8")):
        if r["status"] == "ok" and r["model"] in MODELS and not r["module"].startswith("check") and r["module"] not in skip: out[(r["doc"], r["module"])][r["model"]] = r["output"]
    return out


docs = documents(); D = {d["id"]: d for d in docs}; RAW = {d["record_id"]: d["text"] for d in map(json.loads, open("data/processed/documents.jsonl", encoding="utf-8"))}
A = load("data/genres/results.jsonl"); A.update(load("data/nv/read.jsonl"))       # nv_read asks 'motif' only of the types the first study did not


def both(doc, module):
    v = A.get((doc, module), {}); return [v[m] for m in MODELS] if all(m in v for m in MODELS) else None


def agreed(doc, module, field):
    v = both(doc, module)
    if v is None: return None
    a = [x[field] for x in v]; return a[0] if len(set(map(str, a))) == 1 else None


def kappa(module, field, f=lambda x: x):
    if DRY: return None
    pairs = [(f(v[0][field]), f(v[1][field])) for d in D if (v := both(d, module))]
    return round(float(cohen_kappa_score([str(a) for a, _ in pairs], [str(b) for _, b in pairs])), 3) if len(pairs) > 10 else None


def gboot(ids, stat):
    """Statistic over books, resampling leakage groups."""
    g = defaultdict(list)
    for i in ids: g[D[i]["group"]].append(i)
    keys = list(g); out = []
    for _ in range(B):
        pick = [i for k in rng.choice(keys, len(keys)) for i in g[k]]
        try: out.append(stat(pick))
        except (ValueError, ZeroDivisionError): pass
    return np.array([x for x in out if x == x])


def ci(a): return [round(float(np.quantile(a, .025)), 3), round(float(np.quantile(a, .975)), 3)]


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i]); out, top = [None] * len(ps), 0.
    for k, i in enumerate(order): top = max(top, min(1., ps[i] * (len(ps) - k))); out[i] = round(top, 4)
    return out


# ---- motif places
def places(doc):
    v = both(doc, "motif")
    if v is None: return None
    text = flat(RAW[doc], ready=True); out = {}
    for m in MOTIFS:
        if not all(x[m]["present"] for x in v): continue
        for x in v:
            q = flat(x[m]["quote"], ready=True)
            for piece in (q, q[:12], q[-12:]):
                if len(piece) >= 6 and (k := text.find(piece)) >= 0: out[m] = k / len(text); break
            if m in out: break
    return out


P = {d: p for d in D if (p := places(d)) is not None}


def order_model(train):
    c = Counter()
    for d in train:
        p = P[d]
        for a in p:
            for b in p:
                if a != b and p[a] < p[b]: c[a, b] += 1
    return c


def agreement(model, books, shuffle=None):
    hit = n = 0
    for d in books:
        p = dict(P[d])
        if shuffle is not None: p = dict(zip(p, shuffle.permutation(list(p.values()))))
        for a in p:
            for b in p:
                if a < b and model[a, b] + model[b, a] >= 3 and model[a, b] != model[b, a]:
                    n += 1; hit += (model[a, b] > model[b, a]) == (p[a] < p[b])
    return hit / n if n else float("nan"), n


def order_test(model, books):
    obs, n = agreement(model, books); null = np.array([agreement(model, books, np.random.default_rng(k))[0] for k in range(1000)])
    return dict(books=len(books), pairs=n, agreement=round(obs, 3), shuffled=round(float(np.nanmean(null)), 3), p=round((1 + int((null >= obs).sum())) / 1001, 4))


def claim1():
    hero = [d for d in P if D[d]["code"] == "H" and len(P[d]) >= 2]; g = np.array([D[d]["group"] for d in hero]); hit = n = 0; nulls = np.zeros(1000)
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=0).split(hero, ["H"] * len(hero), g):
        m = order_model([hero[i] for i in tr]); te = [hero[i] for i in te]; a, k = agreement(m, te); hit += a * k; n += k
        nulls += np.array([agreement(m, te, np.random.default_rng(s))[0] * k for s in range(1000)])
    obs, null = hit / n, nulls / n; p = (1 + int((null >= obs).sum())) / 1001
    return dict(books=len(hero), pairs=n, agreement=round(obs, 3), shuffled=round(float(null.mean()), 3), p=round(p, 4), supported=bool(obs >= .8 and p < .05))


def claim2():
    hero = [d for d in P if D[d]["code"] == "H"]; m = order_model(hero); out = {}
    for name, codes in (("신소설(N·M)", "NM"), ("1920년대(R)", "R")):
        books = [d for d in P if D[d]["code"] in codes and D[d]["series"] == "신"]; out[name] = order_test(m, [d for d in books if len(P[d]) >= 2]) | dict(motifs=round(float(np.mean([len(P[d]) for d in books])), 2), all_books=len(books))
    new = [d for d in P if D[d]["code"] in "NM" and D[d]["series"] == "신"]; old = [d for d in P if D[d]["code"] == "R"]
    diff = gboot(new + old, lambda b: np.mean([len(P[d]) for d in b if d in set(new)]) - np.mean([len(P[d]) for d in b if d in set(old)]))
    s = out["신소설(N·M)"]; out["motif_gap"] = dict(diff=round(float(np.mean([len(P[d]) for d in new]) - np.mean([len(P[d]) for d in old])), 2), ci=ci(diff))
    out["p"] = round(max(s["p"], float((diff <= 0).mean())), 4); out["supported"] = bool(s["p"] < .05 and out["motif_gap"]["ci"][0] > 0); return out


def claim3():
    ids = [d for d in D if D[d]["series"] in ("고대", "신") and agreed(d, "tell", "opening")]
    share = lambda b, s: np.mean([agreed(d, "tell", "opening") in SCENE for d in b if D[d]["series"] == s])
    by = {s: round(float(share(ids, s)), 3) for s in ("고대", "신")}; diff = gboot(ids, lambda b: share(b, "신") - share(b, "고대"))
    # the first 500 characters against a random 500 from the middle, the same classifier and folds
    books = [d for d in D if D[d]["series"] in ("고대", "신")]; y = np.array([D[d]["series"] for d in books]); g = np.array([D[d]["group"] for d in books]); f1 = {}
    for name, cut in (("첫 500자", lambda t: t[:500]), ("가운데 무작위 500자", lambda t: (lambda k: t[k:k + 500])(np.random.default_rng(len(t)).integers(len(t) // 4, max(len(t) // 4 + 1, 3 * len(t) // 4 - 500))))):
        x = [cut(D[d]["plain"]) for d in books]; pred = np.empty(len(books), object)
        for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=0).split(x, y, g):
            v = TfidfVectorizer(analyzer="char", ngram_range=(1, 3), sublinear_tf=True); clf = LogisticRegression(C=1, class_weight="balanced", max_iter=2000).fit(v.fit_transform([x[i] for i in tr]), y[tr]); pred[te] = clf.predict(v.transform([x[i] for i in te]))
        f1[name] = round(float(f1_score(y, pred, average="macro")), 3)
    p = float(2 * min((diff <= 0).mean(), (diff >= 0).mean()))
    return dict(books=len(ids), scene_share=by, diff=round(by["신"] - by["고대"], 3), ci=ci(diff), p=round(max(p, 1 / B), 4), first500_f1=f1, supported=bool(ci(diff)[0] > 0), kappa=kappa("tell", "opening"))


def agenda(d):
    v = both(d, "topic")
    return None if v is None else float(np.mean([sum(x[k]["score"] for k in AGENDA) for x in v]))


def claim4():
    ids = [d for d in D if D[d]["series"] == "신" and D[d]["year"] and agenda(d) is not None]
    rho = lambda b: spearmanr([agenda(d) for d in b], [D[d]["year"] for d in b])[0]; boot = gboot(ids, rho)
    return dict(books=len(ids), rho=round(float(rho(ids)), 3), ci=ci(boot), p=round(max(float((boot >= 0).mean()), 1 / B), 4), supported=bool(ci(boot)[1] < 0),
                kappa=kappa("topic", "women_school", lambda x: x["score"] >= 2), note="발행년은 남은 판본의 해다. 재간본이면 초간보다 늦게 잡힌다.")


def claim5():
    out, ps = {}, []
    for name, code in (("고전 가정(F)", "F"), ("신소설 가정(N)", "N")):
        ids = [d for d in D if D[d]["code"] == code and agreed(d, "harm", "perpetrator") is not None]
        sh = lambda b: np.mean([agreed(d, "harm", "perpetrator") in ("계모", "처", "첩") for d in b]); boot = gboot(ids, sh)
        out[name] = dict(books=len(ids), share=round(float(sh(ids)), 3), ci=ci(boot), each=Counter(agreed(d, "harm", "perpetrator") for d in ids).most_common(6)); ps.append(float((boot <= .5).mean()))
    out["p"] = round(max(max(ps), 1 / B), 4); out["supported"] = all(out[k]["ci"][0] > .5 for k in out if isinstance(out[k], dict)); out["kappa"] = kappa("harm", "perpetrator"); return out


def claim6():
    ids = [d for d in D if D[d]["code"] == "R" and agreed(d, "base", "ending")]; sad = lambda b: np.mean([agreed(d, "base", "ending") == "불행" for d in b]); boot = gboot(ids, sad)
    bd = {b["id"]: float(np.mean(b["windows"])) for b in json.load(open("data/br/boundary.json"))["a4"]["books"]}
    late = [d for d in D if d[-5:] in bd and D[d]["year"] and D[d]["year"] >= 1920]; early = [d for d in D if d[-5:] in bd and D[d]["year"] and D[d]["year"] < 1920]
    ratio = lambda b: np.std([bd[d[-5:]] for d in b if d in set(late)]) / np.std([bd[d[-5:]] for d in b if d in set(early)]); rb = gboot(late + early, ratio)
    p1, p2 = float((boot >= .5).mean()), float((rb <= 1).mean())
    return dict(ending=dict(books=len(ids), unhappy=round(float(sad(ids)), 3), ci=ci(boot), each=Counter(agreed(d, "base", "ending") for d in ids).most_common()),
                spread=dict(late=len(late), early=len(early), sd_ratio=round(float(ratio(late + early)), 3), ci=ci(rb)),
                p=round(min(1., max(2 * min(p1, p2), 1 / B)), 4), supported=bool(ci(boot)[1] <= .5 or ci(rb)[0] > 1), kappa=kappa("base", "ending"))


def claim7():
    def has(d):
        v = both(d, "topic"); return v is not None and any(np.mean([x[k]["score"] for x in v]) >= 2 for k in AGENDA)
    ids = [d for d in D if D[d]["series"] == "신" and has(d) and agreed(d, "tell", "value")]
    old = lambda b: np.mean([agreed(d, "tell", "value") in ("충성", "효도", "정절", "우애·의리") for d in b]); boot = gboot(ids, old)
    return dict(books=len(ids), share=round(float(old(ids)), 3), ci=ci(boot), each=Counter(agreed(d, "tell", "value") for d in ids).most_common(), p=round(max(float((boot <= .5).mean()), 1 / B), 4),
                supported=bool(ci(boot)[0] > .5), kappa=kappa("tell", "value"))


def part2():
    """Telling and society by series and type, agreed answers only, with the kappa of each item."""
    out = {}
    for f in ("opening", "order", "start", "end", "rise", "closer", "value"):
        rows = {s: Counter(agreed(d, "tell", f) for d in D if D[d]["series"] == s and agreed(d, "tell", f) is not None) for s in ("고대", "신")}
        out[f] = dict(kappa=kappa("tell", f), agreed=sum(sum(c.values()) for c in rows.values()), by_series={s: {k: round(v / sum(c.values()), 3) for k, v in c.most_common()} for s, c in rows.items()})
    nar = {s: [np.mean([x["narrator"] for x in v]) for d in D if D[d]["series"] == s and (v := both(d, "tell"))] for s in ("고대", "신")}
    out["narrator"] = dict(mean={s: round(float(np.mean(v)), 2) for s, v in nar.items()}, kappa=kappa("tell", "narrator"))
    # status: share of books whose hero ends higher than they began, by series
    rank = {"기생·노비·천민": 0, "농민·평민": 1, "중인·아전·장사꾼": 2, "학생·신식 지식인": 2, "시골 양반·선비": 3, "왕족·귀족·고관": 4}
    up = {s: [rank[e] > rank[a] for d in D if D[d]["series"] == s and (a := agreed(d, "tell", "start")) in rank and (e := agreed(d, "tell", "end")) in rank] for s in ("고대", "신")}
    out["rose"] = {s: dict(books=len(v), share=round(float(np.mean(v)), 3)) for s, v in up.items()}
    # the society baseline of the protocol: books to 1913 against later, within type
    by = defaultdict(lambda: defaultdict(list))
    for d in D:
        if (v := agreed(d, "tell", "closer")) is not None and D[d]["year"]: by[D[d]["code"]]["~1913" if D[d]["year"] <= 1913 else "1914~"].append(v in ("경찰·근대 재판",))
    out["modern_closer_within_type"] = {c: {k: [len(v), round(float(np.mean(v)), 3)] for k, v in t.items()} for c, t in sorted(by.items()) if len(t) == 2}
    return out


def main():
    res = dict(models=MODELS, dry=DRY, motif_kappa=kappa("motif", "war", lambda x: x["present"]), part2=part2())
    claims = {"주1": claim1(), "주2": claim2(), "주3": claim3(), "주4": claim4(), "주5": claim5(), "주6": claim6(), "주7": claim7()}
    for c, k in zip(claims.values(), holm([c["p"] for c in claims.values()])): c["holm_p"] = k
    for c in claims.values():
        if c.get("kappa") is not None and c["kappa"] < .4: c["judged"] = "보류(카파 0.4 미만)"
    res["claims"] = claims; OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)), encoding="utf-8")
    for k, c in claims.items(): print(k, json.dumps({x: y for x, y in c.items() if x not in ("each",)}, ensure_ascii=False, default=str)[:400])


if __name__ == "__main__": main()
