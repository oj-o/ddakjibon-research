"""Study ⑪ stage C (EXPERIMENT_SLM.md §5): distillation data. The two teachers (Gemma-4-31B, Qwen3.8-27B) read whole books
(data/dh/people.jsonl). A small model can read only the opening, so the task is: from the first PREFIX characters (the same readable,
title-masked text the teachers saw), list the people and ties that the teacher gave AND that appear in that opening (a person whose name
occurs in it; a tie whose two ends are kept and whose quote is found in it). The same restriction applies to both teachers, so the
teacher-teacher agreement on it is the bar for the student. Folds are study ⑥'s (nv_models.split). Writes data/slm/distill.jsonl and
data/slm/distill_baseline.json. Run: PYTHONHASHSEED=0 PYTHONPATH=scripts .venv-dh/bin/python scripts/slm_distill_data.py"""
import json, os
from pathlib import Path
import numpy as np
os.environ.setdefault("OMP_NUM_THREADS", "4")
import openai_study as s   # only its text helpers (readable, masked); no API call is made
from dh_data import documents
from genre_reuse import flat
from nv_models import split

PREFIX = 6000; OUT = Path("data/slm"); OUT.mkdir(exist_ok=True)


def restrict(output, key, text):
    people = [p for p in output["people"] if len(flat(p["name"])) >= 1 and flat(p["name"]) in key]
    names = {p["name"] for p in people}
    ties = [t for t in output["ties"] if t["a"] in names and t["b"] in names and t["a"] != t["b"] and len(flat(t["quote"])) >= 6 and flat(t["quote"]) in key]
    return {"people": people, "ties": ties}


def jaccard(x, y): return len(x & y) / len(x | y) if x | y else 1.0


def tie_f1(x, y):
    if not x and not y: return 1.0
    hit = len(x & y); p = hit / len(x) if x else 0; r = hit / len(y) if y else 0
    return 2 * p * r / (p + r) if p + r else 0.0


def keys(o):
    names = {flat(p["name"]) for p in o["people"]}
    ties = {(frozenset((flat(t["a"]), flat(t["b"]))), t["tie"]) for t in o["ties"]}
    return names, ties


def main():
    docs = documents(); fold = {}
    for k, part in enumerate(split(docs)):
        for i in part: fold[docs[i]["id"]] = k
    meta = {d["id"]: d for d in docs}
    byid = {d["record_id"]: d for d in map(json.loads, open("data/processed/documents.jsonl", encoding="utf-8")) if d["record_id"] in meta}; rows = {}
    for line in open("data/dh/people.jsonl", encoding="utf-8"):
        r = json.loads(line)
        if r["status"] == "ok" and r["doc"] in byid: rows[(r["doc"], r["model"])] = r["output"]
    out = []; base = {"name_jaccard": [], "tie_f1": [], "fold": []}
    for rid, d in byid.items():
        if (rid, "gemma") not in rows or (rid, "qwen") not in rows: continue
        text = s.masked(s.readable(d["text"]), d["metadata"]["표제"])[:PREFIX]; key = flat(text); lab = {}
        for m in ("gemma", "qwen"): lab[m] = restrict(rows[(rid, m)], key, text)
        out.append(dict(doc=rid, fold=fold[rid], type=meta[rid]["type"], prefix=text, **{f"label_{m}": lab[m] for m in lab}))
        (gn, gt), (qn, qt) = keys(lab["gemma"]), keys(lab["qwen"])
        base["name_jaccard"].append(jaccard(gn, qn)); base["tie_f1"].append(tie_f1(gt, qt)); base["fold"].append(fold[rid])
    with open(OUT / "distill.jsonl", "w", encoding="utf-8") as f:
        for r in out: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    f0 = [i for i, k in enumerate(base["fold"]) if k == 0]
    kept = {m: (np.mean([len(r[f"label_{m}"]["people"]) for r in out]), np.mean([len(r[f"label_{m}"]["ties"]) for r in out])) for m in ("gemma", "qwen")}
    summary = dict(prefix_chars=PREFIX, books=len(out), kept_people_ties={m: [round(a, 2), round(b, 2)] for m, (a, b) in kept.items()},
                   teacher_agreement_all=dict(name_jaccard=round(float(np.mean(base["name_jaccard"])), 3), tie_f1=round(float(np.mean(base["tie_f1"])), 3)),
                   teacher_agreement_fold0_test=dict(books=len(f0), name_jaccard=round(float(np.mean([base["name_jaccard"][i] for i in f0])), 3), tie_f1=round(float(np.mean([base["tie_f1"][i] for i in f0])), 3)),
                   bar_80pct=dict(name_jaccard=round(0.8 * float(np.mean(base["name_jaccard"])), 3), tie_f1=round(0.8 * float(np.mean(base["tie_f1"])), 3)))
    json.dump(summary, open(OUT / "distill_baseline.json", "w"), ensure_ascii=False, indent=1); print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__": main()
