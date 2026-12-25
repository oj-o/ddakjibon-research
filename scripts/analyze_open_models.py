"""Analyse data/openmodels/results.jsonl as fixed in EXPERIMENT_OPEN_MODELS.md. Works on partial data; writes data/openmodels/summary.json."""
import json
import re
import unicodedata
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from statistics import mean

import open_models as om
import openai_followup as f
import openai_study as s
from analyze_genre_transfer import ci, sign_flip
from analyze_openai import INDEX, kappa, letters

ORDER = {"일치": 2, "다름": 1, "없음": 0}
COMPANY = {"openai": "OpenAI (Astra·Sol)", "ministral": "Mistral (Ministral 14B)", "gemma": "Google (Gemma 31B)",
           "exaone": "LG (EXAONE 33B)", "qwen": "Alibaba (Qwen 27B)"}


def ranks(v):
    order = sorted(v)
    return [order.index(x) + (order.count(x) - 1) / 2 for x in v]


def spearman(a, b):
    a, b = ranks(a), ranks(b)
    ma, mb = mean(a), mean(b)
    va, vb = sum((x - ma) ** 2 for x in a), sum((y - mb) ** 2 for y in b)
    return sum((x - ma) * (y - mb) for x, y in zip(a, b)) / (va * vb) ** 0.5 if va and vb else None


def compare(pairs):
    diff = [a - b for a, b in pairs]
    low, high = ci(diff)
    return {"pairs": pairs, "n": len(pairs), "mystery": mean(a for a, _ in pairs), "control": mean(b for _, b in pairs), "diff": mean(diff),
            "ci": [low, high], "p": sign_flip(diff), "wins": sum(d > 0 for d in diff)}


def main():
    rows = om.rows()
    ok = {(r["model"], r["task"]): r for r in rows if r["status"] == "ok"}
    folds = json.loads(Path("data/transfer/manifest.json").read_text())["folds"]
    swap = json.loads(Path("data/transfer/replacement_controls.json").read_text())
    docs = {d["record_id"]: d for d in om.works()}
    core = [i for x in folds for i in x["mystery_ids"] + x["control_ids"]]
    good = s.load_results()[0]
    item = defaultdict(dict)  # item[model, seed][record][scale]
    for (model, task), r in ok.items():
        kind, record, seed = task.split("/")
        if kind == "score":
            out = json.loads(r["output"])
            item[model, int(seed)][record] = {k: out[k]["score"] for k in s.SCALES}
    for model in (s.ASTRA, s.SOL):
        for record in docs:
            r = good.get(f"annotate_masked/{record}/{model}")
            if r:
                out = json.loads(r["output"])
                item[model, 1][record] = {k: out[k]["score"] for k in s.SCALES}
    index = defaultdict(dict)  # index[company][record]: mean over its runs, only when all runs are there
    for c in COMPANY:
        runs = [(s.ASTRA, 1), (s.SOL, 1)] if c == "openai" else [(c, n) for n in (1, 2, 3)]
        for record in docs:
            got = [mean(item[r][record][k] for k in INDEX) for r in runs if record in item[r]]
            if len(got) == len(runs) or (c == "openai" and got):  # replacements were rescored by Sol only
                index[c][record] = mean(got)
    result = {"status": {m: dict(Counter(r["status"] for r in rows if r["model"] == m)) for m in om.WEIGHTS}, "contrast": {}, "replaced": {}, "seven": {}}
    complete = [c for c in COMPANY if all(i in index[c] for i in core)]

    def pair_up(score, control=lambda x: x["control_ids"], chosen=folds):
        return [(mean(score[i] for i in x["mystery_ids"]), mean(score[i] for i in control(x))) for x in chosen]

    new_control = lambda x: swap.get(x["mystery"], {}).get("control_ids", x["control_ids"])
    scores = {c: index[c] for c in complete}
    if len(complete) > 1:
        scores["all"] = {i: mean(index[c][i] for c in complete) for i in docs if all(i in index[c] for c in complete)}
        scores["open"] = {i: mean(index[c][i] for c in complete if c != "openai") for i in docs if all(i in index[c] for c in complete if c != "openai")}
    for c, score in scores.items():
        result["contrast"][c] = compare(pair_up(score))
        result["seven"][c] = compare(pair_up(score, chosen=[x for x in folds if x["mystery"] not in swap]))
        if all(i in score for x in folds for i in new_control(x)):
            result["replaced"][c] = compare(pair_up(score, new_control))
    result["companies"] = complete
    result["rank"] = {f"{a}|{b}": spearman([index[a][i] for i in core], [index[b][i] for i in core]) for a, b in combinations(complete, 2)}

    def agreement(a, b):
        values = [kappa([item[a][i][k] for i in core], [item[b][i][k] for i in core]) for k in INDEX]
        values = [v for v in values if v is not None]
        return mean(values) if values else None

    first = {c: (s.SOL, 1) if c == "openai" else (c, 1) for c in complete}
    result["kappa"] = {f"{a}|{b}": agreement(first[a], first[b]) for a, b in combinations(complete, 2)}
    result["self_kappa"] = {c: mean(agreement((c, a), (c, b)) for a, b in combinations((1, 2, 3), 2)) for c in complete if c != "openai"}
    result["docs"] = {i: {"title": docs[i]["metadata"]["표제"], "role": next((("mystery" if i in x["mystery_ids"] else "control") for x in folds if i in x["mystery_ids"] + x["control_ids"]),
                          "redpond" if i in {v[0] for v in f.RED.values()} else "replacement"), **{c: index[c].get(i) for c in COMPANY}} for i in docs}
    sources = {i: letters(s.readable(d["text"])) for i, d in docs.items()}
    quotes = defaultdict(list)
    for (model, task), r in ok.items():
        if task.startswith("score"):
            out = json.loads(r["output"])
            quotes[model] += [letters(q) in sources[task.split("/")[1]] for k in s.SCALES for q in out[k]["evidence"] if letters(q)]
    result["quotes"] = {m: [len(v), mean(v)] for m, v in quotes.items() if v}
    genres = defaultdict(dict)
    for (model, task), r in ok.items():
        if task.startswith("score") and task.endswith("/1"):
            genres[task.split("/")[1]][model] = json.loads(r["output"])["primary_genre"]
    result["genres"] = genres

    court = defaultdict(dict)
    for (model, task), r in ok.items():
        if task.startswith("songsa"):
            out = json.loads(r["output"])
            court[model][task.split("/")[1]] = {k: out[k]["score"] for k in om.SONGSA}
    whole = [m for m in court if all(i in court[m] for i in core)]
    result["songsa"] = {"models": whole}
    if whole:
        score = {i: mean(mean(court[m][i].values()) for m in whole) for i in docs if all(i in court[m] for m in whole)}
        result["songsa"].update(contrast=compare(pair_up(score)), docs=score, items={k: compare(pair_up({i: mean(court[m][i][k] for m in whole) for i in core})) for k in om.SONGSA},
                                per_model={m: compare(pair_up({i: mean(court[m][i].values()) for i in core})) for m in whole})
        if "open" in scores:
            result["songsa"]["rank_with_index"] = spearman([score[i] for i in core], [scores["open"][i] for i in core])

    # Alignment: strongest verdict over the pieces, accepted only with a quote that is really in that piece.
    tasks = {t[0]: t[1] for t in om.build() if t[0].startswith("align")}
    expected = Counter(k.split("/")[1] for k in tasks)
    verdict, strict = defaultdict(dict), defaultdict(dict)
    result["align"] = {}
    for name in expected:
        for m in om.WEIGHTS:
            got = [(k, ok[m, k]) for k in tasks if k.split("/")[1] == name and (m, k) in ok]
            if len(got) < expected[name]:
                continue
            best, bad, support = {n: "없음" for n in range(1, 41)}, 0, defaultdict(list)
            for k, r in got:
                source = letters(tasks[k].split("<대조본>")[1])
                for v in json.loads(r["output"])["details"]:
                    if v["verdict"] == "없음" or v["number"] not in best:
                        continue
                    if len(letters(v["quote"])) < 4 or letters(v["quote"]) not in source:
                        bad += 1
                        continue
                    support[letters(v["quote"])].append((v["number"], v["verdict"]))
                    if ORDER[v["verdict"]] > ORDER[best[v["number"]]]:
                        best[v["number"]] = v["verdict"]
            # Strict count (rule added after seeing the data): a quote offered for three or more details supports none of them.
            firm = {n: "없음" for n in range(1, 41)}
            for uses in support.values():
                if len({n for n, _ in uses}) < 3:
                    for n, word in uses:
                        firm[n] = max(firm[n], word, key=ORDER.get)
            verdict[name][m], strict[name][m] = best, firm
            result["align"][f"{name}|{m}"] = {**Counter(best.values()), "unsupported": bad, "엄격 일치": sum(w == "일치" for w in firm.values())}
        if len(verdict[name]) >= 3:
            votes = [Counter(verdict[name][m][n] for m in verdict[name]) for n in range(1, 41)]
            need = len(verdict[name]) // 2 + 1
            result["align"][f"{name}|majority"] = {"models": len(verdict[name]), "일치": sum(v["일치"] >= need for v in votes), "없음": sum(v["없음"] >= need for v in votes),
                                                   "대목 있음": sum(v["일치"] + v["다름"] >= need for v in votes),
                                                   "엄격 일치": sum(sum(strict[name][m][n] == "일치" for m in strict[name]) >= need for n in range(1, 41)),
                                                   "엄격 2표 이상": sum(sum(strict[name][m][n] == "일치" for m in strict[name]) >= 2 for n in range(1, 41))}
    (om.OUT / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    for k in ("status", "companies", "rank", "kappa", "self_kappa", "quotes", "align"):
        print(k, json.dumps(result[k], ensure_ascii=False))
    for block in ("contrast", "replaced", "seven"):
        for c, v in result[block].items():
            print(block, c, {k: round(x, 2) if isinstance(x, float) else x for k, x in v.items() if k != "pairs"})
    if whole:
        print("songsa", {k: v for k, v in result["songsa"]["contrast"].items() if k != "pairs"}, result["songsa"].get("rank_with_index"))


if __name__ == "__main__":
    main()
