"""Puts the results of the type-and-relation study together: page data, RESULTS_DH.md, the monitoring panel. `watch` repeats when a result changes."""
import collections, json, re, subprocess, sys, time
import numpy as np
from pathlib import Path
from sklearn.metrics import f1_score
from dh_data import OUT, documents, unknown

ERA = {**{c: "고전" for c in "HWPLFSE"}, **{c: "신소설" for c in "NMCD"}, "R": "1920년대"}
clean = lambda t: re.sub(r"\(.*?\)\s*", "", t).replace("고ᄃᆡ", "고대")
pct = lambda x: f"{x:.0%}"
SRC = [OUT / n for n in ("learn.json", "map.json", "neural.jsonl", "notes.json", "readings.json")]


def neural(groups):
    """Seeds averaged per book; macro F1 with a group bootstrap, for the arms whose 15 runs are all in."""
    if not (OUT / "neural.jsonl").exists(): return {}, {}
    runs = collections.defaultdict(list); con = collections.defaultdict(list)
    for r in map(json.loads, (OUT / "neural.jsonl").open()):
        (runs if r["key"][0] == "분류" else con)[tuple(r["key"][1:3])].append(r)
    out, rng = {}, np.random.default_rng(0); names = None
    for k, rs in runs.items():
        if len(rs) < 15: continue
        seeds = []
        for s in (1, 2, 3):
            p = {}; t = {}
            for r in rs:
                if r["key"][4] == s:
                    for i, a, b in zip(r["ids"], r["prob"], r["truth"]): p[i] = r["names"][int(np.argmax(a))]; t[i] = b
            seeds.append(p)
        ids = sorted(t); y = np.array([t[i] for i in ids]); ps = [np.array([p[i] for i in ids]) for p in seeds]; g = np.array([groups[i] for i in ids]); ug = np.unique(g); wh = [np.flatnonzero(g == q) for q in ug]; f = lambda w: np.mean([f1_score(y[w], p[w], average="macro") for p in ps]); b = []
        for _ in range(1000):
            w = np.concatenate([wh[i] for i in rng.integers(len(ug), size=len(ug))])
            if len(set(y[w])) == len(set(y)): b.append(f(w))
        out["|".join(k)] = dict(f1=round(float(f(np.arange(len(y)))), 4), ci=[round(float(q), 4) for q in np.percentile(b, [2.5, 97.5])], accuracy=round(float(np.mean([(p == y).mean() for p in ps])), 4), seeds=[round(float(f1_score(y, p, average="macro")), 3) for p in ps])
    con = {k[1]: {w: {m: round(float(np.mean([r[w][m] for r in rs])), 3) for m in rs[0][w]} for w in ("before", "after")} for k, rs in con.items() if len(rs) == 5}
    return out, con


def gather():
    docs = documents(); info = {d["id"]: d for d in docs}; L = json.load(open(OUT / "learn.json")); M = json.load(open(OUT / "map.json"))
    nets, con = neural({d["id"]: d["group"] for d in docs}); lib = {b["id"]: b for b in L["tasks"]["총서 구분"]["books"]}; typ = {b["id"]: b for b in L["tasks"]["12유형"]["books"]}
    node_of = {n["id"]: k for k, n in enumerate(M["layout"]["nodes"])}; rep = {info[i]["group"]: k for i, k in node_of.items()}
    books = []
    for d in docs:
        a, b = lib.get(d["id"]), typ[d["id"]]
        books.append(dict(id=d["id"][-5:], title=d["title"], year=d["year"], publisher="" if unknown(d["publisher"]) else d["publisher"], issuer=d["issuer"], series={"고대": "고대소설", "신": "신소설"}.get(d["series"], ""), type=d["type"], era=ERA[d["code"]], node=rep.get(d["group"]),
                          lib=dict(to={"고대": "고대소설", "신": "신소설"}[a["predicted"]], p=a["p"], agree=sum(v == a["predicted"] for k, v in a["votes"].items() if k != "모두")) if a else None, guess=b["predicted"], gp=b["p"], second=b["second"]))
    return docs, L, M, nets, con, books


def page(L, M, nets, con, books):
    n = M["network"]; nodes = [dict(id=x["id"][-5:], x=x["x"], y=x["y"], c=x["community"]) for x in M["layout"]["nodes"]]
    t = {k: dict(results={a: b for a, b in v["results"].items()}, shuffled=v["shuffled"], names=v["names"], confusion=v["confusion"], per_class=v["per_class"], n=v["n"], compare=v["compare"]) for k, v in L["tasks"].items()}
    return dict(books=books, nodes=nodes, edges=M["layout"]["edges"], tasks=t, neural=nets, contrast=con, year=L["year"]["results"], topics=M["topics"], clusters=M["clusters"], network={k: n[k] for k in ("nodes", "edges", "alone", "same_type", "same_type_shuffled", "assortativity_type", "assortativity_series", "modularity", "cross")},
                periods=M["by_period"], ties={k: M["ties_" + k] for k in ("시기", "발행처", "발행자")}, curves=M["curves"], made=time.strftime("%Y-%m-%d %H:%M"))


def markdown(L, M, nets, con, books):
    f = lambda r: f"{r['f1']:.2f}" + (f" [{r['ci'][0]:.2f}, {r['ci'][1]:.2f}]" if r.get("ci") else "")
    a, b, c = (L["tasks"][k]["results"] for k in ("총서 구분", "12유형", "발행처")); o = []
    o += ["# 딱지본 소설의 유형과 관계: 학습 결과", "", f"자동 생성 {time.strftime('%Y-%m-%d %H:%M')}. 설계는 [EXPERIMENT_DH.md](EXPERIMENT_DH.md)에 결과를 보기 전에 적었다. {L['n']}문서, 이본과 개작을 묶은 {L['groups']}묶음. 묶음째 학습과 시험에 나누었다.", "", "12유형은 Claude가 정한 1차 분류다. 이 과제의 점수는 분류가 옳은 정도가 아니라 본문에서 되찾을 수 있는 정도다.", "", "## 1. 분류 학습 (매크로 F1, 95% 구간)", "", "| 재료·방법 | 고대/신소설 (도서관) | 12유형 (Claude) | 발행처 11곳 |", "|---|---|---|---|"]
    for k in dict.fromkeys([*a, *c]): o.append(f"| {k} | " + " | ".join(f(t[k]) if k in t else "–" for t in (a, b, c)) + " |")
    for k in ("딱지본 사전학습", "처음부터", "KURE 미세조정"): o.append(f"| 신경망: {k} | " + " | ".join(f(nets[q]) if (q := f"{t}|{k}") in nets else "실행 중" for t in ("총서 구분", "12유형")) + " | – |")
    for k in L["tasks"]: o += ["", f"**{k}**: 라벨을 섞은 200번의 평균 {L['tasks'][k]['shuffled']['mean']:.2f}, 최고 {L['tasks'][k]['shuffled']['max']:.2f}. " + "; ".join(f"{q} = {v['diff']:+.3f} [{v['ci'][0]:+.3f}, {v['ci'][1]:+.3f}]" for q, v in L["tasks"][k]["compare"].items())]
    o += ["", "신경망은 나누기 1번에 seed 3개이고 위의 분류기들은 나누기 5번의 평균이라 곧바로 견주기 어렵다.", "", "## 2. 유형별 F1 (모두 재료)", "", "| 유형 | F1 | 가장 많이 흘러간 유형 |", "|---|---|---|"]
    T = L["tasks"]["12유형"]
    for i, n in enumerate(T["names"]):
        r = T["confusion"][i]; j = max((j for j in range(len(r)) if j != i), key=lambda j: r[j]); o.append(f"| {n} | {T['per_class'][n]:.2f} | {T['names'][j]} {r[j]}/{sum(r)} |")
    o += ["", "## 3. 총서 구분과 본문이 어긋난 책", "", "네 재료 가운데 셋 이상이 반대쪽으로 읽은 책이다. 오류가 아니라 다시 읽을 후보다.", "", "| 책 | 총서 | 본문 | 확률 | 유형 |", "|---|---|---|---|---|"]
    for k in sorted((k for k in books if k["lib"] and k["lib"]["to"] != k["series"] and k["lib"]["agree"] >= 3), key=lambda k: (k["series"], -k["lib"]["p"])): o.append(f"| {clean(k['title'])} ({k['id']}) | {k['series']} | {k['lib']['to']} | {k['lib']['p']:.2f} | {k['type']} |")
    o += ["", "## 4. 정답 없이 묶기 (조정 랜드 지수)", "", "| 재료·방법·묶음 수 | 유형 | 총서 | 시기 | 발행처 |", "|---|---|---|---|---|"] + [f"| {k.replace('|', ' ')} | " + " | ".join(f"{v[x]['ari']:.2f}" for x in ("유형", "총서", "시기", "발행처")) + " |" for k, v in M["clusters"].items()]
    o += ["", "## 5. 화제 (NMF, 안정도는 시작점 10개에서 같은 낱말이 다시 나온 정도)", "", "| 안정도 | 낱말 | 두드러진 유형 |", "|---|---|---|"] + [f"| {t['stability']:.2f} | {', '.join(t['words'][:10])} | {', '.join(x for x, _ in t['types'][:2])} |" for t in M["topics"]]
    n = M["network"]; o += ["", "## 6. 이웃 관계망", "", f"{n['nodes']}묶음, {n['edges']}연결, 홀로 남은 묶음 {n['alone']}. 이웃이 같은 유형인 비율 {pct(n['same_type'])}, 유형을 섞으면 {pct(n['same_type_shuffled'])}. 동류 결합: 총서 {n['assortativity_series']:.2f}, 유형 {n['assortativity_type']:.2f}.", "", "유형을 넘는 연결: " + "; ".join(f"{' – '.join(x['pair'])} {x['n']}" for x in n["cross"][:8])]
    o += ["", "## 7. 시기와 출판", "", "| 유형 | " + " | ".join(M["by_period"]) + " |", "|---|" + "---|" * len(M["by_period"])] + [f"| {t} | " + " | ".join(str(v[t]) for v in M["by_period"].values()) + " |" for t in T["names"]]
    for k in ("시기", "발행처", "발행자"): v = M["ties_" + k]; o += ["", f"**{k}와 유형**: 크라메르 V {v['v']:.2f}, p={v['p']:.4f}. 모든 짝을 함께 본 한계를 넘은 짝: " + ("; ".join(f"{x['left']} – {x['right']} {x['n']}종(기대 {x['expected']:.1f})" for x in v["pairs"] if x["clear"]) or "없음")]
    o += ["", "## 8. 본문으로 짐작한 발행년 (평균 절대 오차, 년)", "", "| 재료 | 오차 | 상관 |", "|---|---|---|"] + [f"| {k} | {v['mae']:.2f} [{v['ci'][0]:.2f}, {v['ci'][1]:.2f}] | {v['r']} |" for k, v in L["year"]["results"].items()]
    o += ["", "재간본은 발행년이 본문이 지어진 해보다 늦다. 이 오차에는 그 차이가 섞여 있다.", "", "## 9. 서사 곡선 (검정 %d개, 본페로니 기준을 넘은 것만)" % (N := sum(len(v) for v in M["curves"].values())), "", "| 어휘 | 유형 | 작품군 | 10등분 값 (1이 평균) | p |", "|---|---|---|---|---|"] + [f"| {w} | {t} | {r['books']} | {' '.join(str(x) for x in r['curve'])} | {r['p']} |" for w, v in M["curves"].items() for t, r in v.items() if r["p"] < .05 / N]
    if con: o += ["", "## 10. 대조학습 (정답 없음, 처음 보는 책)", "", "| 모델 | 같은 책 찾기 전 → 후 | 우연 | 이웃이 같은 유형 전 → 후 | 우연 |", "|---|---|---|---|---|"] + [f"| {k} | {pct(v['before']['same_book'])} → {pct(v['after']['same_book'])} | {pct(v['after']['chance_book'])} | {pct(v['before']['same_type'])} → {pct(v['after']['same_type'])} | {pct(v['after']['chance_type'])} |" for k, v in con.items()]
    o += ["", "## 한계", "", "- 12유형과 작품군은 사람이 확인하지 않았다.", "- 전사본의 오류와 띄어쓰기 차이가 표기와 낱말 세기에 섞여 있다.", "- 임베딩 모델과 낱말 가중치는 시험 책의 본문을 라벨 없이 보았다. 딱지본 문자 모델도 시험 책 대부분을 사전학습에서 라벨 없이 읽었다.", "- 시기에 따른 낱말 변화는 책 길이와 얽혀 결론을 내지 않는다. 오르는 낱말은 한계를 넘은 것이 없다."]
    Path("RESULTS_DH.md").write_text("\n".join(o) + "\n", encoding="utf-8")


def monitor(L, M, nets, con, books):
    notes = json.load(open(OUT / "notes.json")); a, b = L["tasks"]["총서 구분"]["results"], L["tasks"]["12유형"]["results"]; n = M["network"]; s2 = lambda r: [f"{r['f1']:.2f}", f"{r['ci'][0]:.2f}~{r['ci'][1]:.2f}" if r.get("ci") else ""]
    odd = [k for k in books if k["lib"] and k["lib"]["to"] != k["series"] and k["lib"]["agree"] >= 3]; T = L["tasks"]["12유형"]
    learn = [{"title": "고대소설과 신소설을 본문으로 가르기", "brief": f"도서관이 붙인 총서 구분을 매크로 F1 {a['모두']['f1']:.2f}로 맞혔습니다. 발행년과 발행처만으로는 {a['서지(발행년·발행처)']['f1']:.2f}입니다.", "head": ["재료·방법", "매크로 F1", "95% 신뢰구간"], "rows": [[k, *s2(v)] for k, v in a.items()]},
             {"title": "12유형 가르기", "brief": f"가장 나은 재료는 어휘({b['어휘']['f1']:.2f})입니다. 유형은 Claude의 1차 분류라서, 점수는 본문에서 되찾을 수 있는 정도를 뜻합니다.", "head": ["재료·방법", "매크로 F1", "95% 신뢰구간"], "rows": [[k, *s2(v)] for k, v in b.items()]},
             {"title": "신경망", "brief": "딱지본을 미리 배운 문자 모델, 처음부터 배운 모델, 한국어 임베딩 모델을 견줍니다." + ("" if len(nets) == 6 else " 실행 중입니다."), "head": ["과제", "모델", "매크로 F1", "95% 신뢰구간"], "rows": [[*k.split("|"), *s2(v)] for k, v in nets.items()]},
             {"title": "유형마다 되찾은 정도", "brief": "신소설 애정·혼사는 하나도 되찾지 못하고 대부분 신소설 가정으로 흘러갔습니다.", "head": ["유형", "F1"], "rows": [[k, f"{v:.2f}"] for k, v in sorted(T["per_class"].items(), key=lambda x: -x[1])]}]
    if con: learn.append({"title": "정답 없이 배운 작품 표현", "brief": "같은 책의 앞뒤 대목을 가깝게 두도록 학습했습니다. 처음 보는 책에서 쟀습니다.", "head": ["모델", "같은 책 찾기 전", "후", "같은 유형 이웃 전", "후"], "rows": [[k, pct(v["before"]["same_book"]), pct(v["after"]["same_book"]), pct(v["before"]["same_type"]), pct(v["after"]["same_type"])] for k, v in con.items()]})
    rel = [{"title": "총서 구분과 본문이 어긋난 책", "brief": f"{len(odd)}권입니다. 오류가 아니라 다시 읽을 후보입니다.", "head": ["책", "총서", "본문", "유형"], "rows": [[clean(k["title"]), k["series"], k["lib"]["to"], k["type"]] for k in odd]},
           {"title": "가까운 작품의 관계망", "brief": f"이웃한 두 작품이 같은 유형일 비율은 {pct(n['same_type'])}입니다. 유형을 섞으면 {pct(n['same_type_shuffled'])}입니다.", "head": ["유형을 넘는 연결", "수"], "rows": [[" – ".join(x["pair"]), str(x["n"])] for x in n["cross"][:12]]},
           {"title": "정답 없이 묶기", "brief": "둘로 묶으면 여섯 재료 모두 고대/신소설 구분과 가장 닮았습니다.", "text": "조정 랜드 지수입니다. 1은 완전히 같음, 0은 우연입니다.", "head": ["재료", "방법", "묶음", "유형", "총서", "시기", "발행처"], "rows": [[*k.split("|"), *(f"{v[x]['ari']:.2f}" for x in ("유형", "총서", "시기", "발행처"))] for k, v in M["clusters"].items()]},
           {"title": "화제 16개", "brief": "사전 없이 조사만으로 명사를 찾아 화제를 뽑았습니다.", "head": ["낱말", "두드러진 유형", "안정도"], "rows": [[", ".join(t["words"][:10]), t["types"][0][0], f"{t['stability']:.2f}"] for t in M["topics"]]}]
    when = [{"title": "시기별 유형", "brief": "작품군마다 한 표입니다.", "head": ["유형", *M["by_period"]], "rows": [[t, *(str(v[t]) for v in M["by_period"].values())] for t in T["names"]]},
            {"title": "발행년 짐작", "brief": f"본문으로 짐작한 발행년은 평균 {L['year']['results']['모두']['mae']:.1f}년 빗나갑니다. 중앙값으로 찍으면 {L['year']['results']['중앙값']['mae']:.1f}년입니다.", "head": ["재료", "평균 오차(년)"], "rows": [[k, f"{v['mae']:.2f}"] for k, v in L["year"]["results"].items()]}]
    groups = [{"title": "요약", "entries": [{"title": x, "brief": y} for x, y in notes["brief"]]}, {"title": "연구 방법", "entries": notes["methods"]}, {"title": "학습 결과", "entries": learn}, {"title": "작품의 관계", "entries": rel}, {"title": "시기", "entries": when}, {"title": "문제점", "entries": [{"title": "문제점과 보완 상황", "brief": "", "head": ["문제", "상태", "내용"], "rows": notes["issues"]}]}]
    Path("data/monitor/research_types.json").write_text(json.dumps(dict(updated=time.strftime("%m-%d %H:%M"), now=notes["now"], groups=groups), ensure_ascii=False), encoding="utf-8")


def build():
    docs, L, M, nets, con, books = gather(); (OUT / "page").mkdir(exist_ok=True)
    (OUT / "page/data.json").write_text(json.dumps(page(L, M, nets, con, books), ensure_ascii=False), encoding="utf-8"); markdown(L, M, nets, con, books); monitor(L, M, nets, con, books)


if __name__ == "__main__":
    build(); seen = None
    while "watch" in sys.argv:
        stamp = [p.stat().st_mtime if p.exists() else 0 for p in SRC]
        if seen and stamp != seen:
            try: build()
            except (OSError, ValueError, KeyError) as e: print(time.strftime("%H:%M:%S"), repr(e), flush=True)
        seen = stamp; time.sleep(60)
