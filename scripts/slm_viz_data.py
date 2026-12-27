"""Study ⑪: the data files of the performance dashboard (the user, 12-27: "학습에 따른 성능 변화/분포/개선점 표시 및 분석").

    slm_viz_data.py        writes output/viz/<name>.json, each {rows, meta}, meta carrying this script's text; run from the repository root
                           with PYTHONPATH=scripts. Reads only result files of study ⑪ (select.jsonl, eval/*.json, eval.json, distill runs, fix.json).
"""
import json, re, sys
from pathlib import Path
import numpy as np
import slm_common as sc

OUT = Path("output/viz"); CODE = Path(__file__).read_text(encoding="utf-8"); SLM = Path("data/slm")
PUA = lambda c: 0xE000 <= ord(c) <= 0xF8FF
NAME = {"kanana-2.1b-instruct": "Kanana 2.1B instruct", "kanana-2.1b-base": "Kanana 2.1B base", "kanana-8b-instruct": "Kanana 8B instruct",
        "midm-2.0-mini": "Midm 2.0 mini", "qwen3-0.6b": "Qwen3 0.6B"}


def save(name, rows, inputs):
    OUT.mkdir(parents=True, exist_ok=True)
    meta = [{"label": "slm_viz_data.py", "value": CODE, "type": "code", "lang": "python"}, {"label": "Input", "value": ", ".join(inputs)}]
    (OUT / f"{name}.json").write_text(json.dumps({"rows": rows, "meta": meta}, ensure_ascii=False), encoding="utf-8"); print(name, len(rows))


def label(r):
    c = r["config"]; s = f"{NAME.get(c['model'], c['model'])} · {c['rep']} · r{c['r']}" + (" +emb" if c.get("emb") else "")
    if c.get("data"): s += f" · 자료 {int(c['data'] * 100)}%"
    return s


def main():
    sel = [json.loads(l) for l in open(SLM / "select.jsonl", encoding="utf-8")]; sel = [r for r in sel if r.get("status") == "done" and not r.get("smoke")]
    # 1. validation curves (bits per character on the validation books), x in passes over the training text
    rows = []
    for r in sel:
        per = r["steps"] / 4
        for step, v in r["curve"]:
            rows.append(dict(run=r["key"], stage=r["stage"], label=label(r), seed=r["config"].get("seed"), fold=r["config"].get("fold", 0),
                             step=step, epoch=round(step / per, 3), valid_bpc=v, best=int(step == r["best_step"])))
    save("curves", rows, ["data/slm/select.jsonl (curve, steps, best_step)"])
    # 2. every run's test result
    rows = [dict(run=r["key"], stage=r["stage"], label=label(r), model=NAME.get(r["config"]["model"]), rep=r["config"]["rep"], r=r["config"]["r"],
                 seed=r["config"].get("seed"), fold=r["config"].get("fold", 0), data=r["config"].get("data", 1.0), bpc=r["bpc_mean"], t3=r["t3"], t4=r["t4"],
                 follow=r["follow"], peak_gb=r["peak_gb"], train_minutes=round(r["train_seconds"] / 60), best_epoch=round(r["best_step"] / (r["steps"] / 4), 2)) for r in sel]
    save("runs", rows, ["data/slm/select.jsonl"])
    # 3. per-book BPC of the three evaluated models, with book traits
    docs, texts, test, train = sc.load_data(0); byid = {d["id"]: (d, texts[i]) for i, d in enumerate(docs)}
    E = {w: json.loads((SLM / "eval" / f"{w}.json").read_text(encoding="utf-8")) for w in ("release", "small", "zero")}
    rows = []
    for k, b in enumerate(E["release"]["books"]):
        d, t = byid[b]
        rows.append(dict(book=b, title=d.get("title", b), type=d["type"], series=d["series"], year=str(d.get("year") or ""),
                         pua=round(float(np.mean([PUA(c) for c in t[:40000]])), 4), zero=E["zero"]["bpc"][k], small=E["small"]["bpc"][k],
                         release=E["release"]["bpc"][k], gain=round(E["zero"]["bpc"][k] - E["release"]["bpc"][k], 4)))
    save("books", rows, ["data/slm/eval/release.json, small.json, zero.json (bpc, books)", "study ⑥ documents (type, series, year)", "test texts (PUA share of the first 40,000 characters)"])
    # 4. test scores of the three models with 95% intervals (from eval.json)
    ev = json.loads((SLM / "eval.json").read_text(encoding="utf-8")); rows = []
    NM = {"release": "공개판 8B", "small": "2.1B", "zero": "학습 전 8B"}
    for w in ("zero", "small", "release"):
        def add(test, what, v, chance=None):
            rows.append(dict(model=NM[w], key=w, test=test, what=what, value=v[0], lo=v[1], hi=v[2], chance=chance))
        add("T3 옛 표기 고르기", "정답률", ev["E2"][w]["t3"]["acc"], .5); add("T4 혼동 오류 고르기", "정답률", ev["E2"][w]["t4"]["acc"], .5)
        add("E3 가까운 대목 잇기", "정답률", ev["E3"][w]["near"]["acc"], .2); add("E7 오류 찾기", "AUC", ev["E7"][w]["auc"], .5)
    rows.append(dict(model="글자 3-gram", key="trigram", test="E7 오류 찾기", what="AUC", value=ev["E7"]["trigram"]["auc"][0], lo=ev["E7"]["trigram"]["auc"][1], hi=ev["E7"]["trigram"]["auc"][2], chance=.5))
    save("tests", rows, ["data/slm/eval.json (E2, E3, E7)"])
    # 5. T4 accuracy by confusion pair
    import re as _re
    txt = (SLM / "eval.txt").read_text(encoding="utf-8"); rows = []
    for w in ("zero", "small", "release"):
        m = _re.search(rf"^- {w} T4 짝별: (\{{.*?\}});", txt, _re.M); pairs = eval(m.group(1))
        rows += [dict(model=NM[w], key=w, pair=p, acc=a) for p, a in pairs.items()]
    save("t4pairs", rows, ["data/slm/eval.txt (T4 짝별)"])
    # 6. stage C and F5: open reading and relation classification
    rows = []
    for f, size in (("distill_runs.jsonl", "8B"), ("distill_runs_21b.jsonl", "2.1B")):
        for l in open(SLM / f, encoding="utf-8"):
            r = json.loads(l)
            if r["status"] != "done": continue
            base = dict(run=r["key"], size=size, task="열린 판독" if r["task"] == "a" else "관계 분류", adapted="딱지본 적응" if r["model"] == "slm" else "적응 없음",
                        teacher=r.get("teacher") or "없음", epochs=(6 if "-ep6" in r["key"] else 12 if "-ep12" in r["key"] else 2) if r.get("teacher") else 0,
                        prefill=int("-prefill" in r["key"]))
            if r["task"] == "a":
                rows.append(dict(base, metric="이름 Jaccard (qwen 기준)", value=r["agreement"]["qwen"]["name_jaccard"], bar=r["bar"]["name_jaccard"], parsed=r["parsed"]))
            else:
                rows.append(dict(base, metric="정답률", value=r["acc_sum"], lo=r["acc_sum_ci"][0], hi=r["acc_sum_ci"][1], majority=r["majority"]))
    save("distill", rows, ["data/slm/distill_runs.jsonl", "data/slm/distill_runs_21b.jsonl"])
    # 7. SFT loss curves
    rows = []
    for f, size in (("distill_runs.jsonl", "8B"), ("distill_runs_21b.jsonl", "2.1B")):
        for l in open(SLM / f, encoding="utf-8"):
            r = json.loads(l)
            s = r.get("sft")
            if not isinstance(s, dict): continue
            n = len(s["curve"]); last = s["curve"][-1][0] or 1
            rows += [dict(run=r["key"], size=size, task="열린 판독" if r["task"] == "a" else "관계 분류", step=k, progress=round(k / last, 3), loss=v) for k, v in s["curve"]]
    save("sft", rows, ["data/slm/distill_runs*.jsonl (sft.curve)"])
    # 8. F2 correction suggestions
    fx = json.loads((SLM / "fix.json").read_text(encoding="utf-8")); rows = []
    for k, v in fx.items():
        who, rule = [x.strip() for x in k.split("|")]
        for m in ("oracle_fix", "decoy_keep", "e2e_fixed", "e2e_broken", "net"):
            rows.append(dict(scorer=who, rule=rule, metric=m, value=v[m][0], lo=v[m][1], hi=v[m][2]))
    save("fix", rows, ["data/slm/fix.json"])


if __name__ == "__main__":
    main()
