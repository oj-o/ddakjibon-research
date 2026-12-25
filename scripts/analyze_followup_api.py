#!/usr/bin/env python3
"""Results of the follow-up API tasks (EXPERIMENT_FOLLOWUP.md, A-C) and a cost breakdown of the whole ledger."""
import collections
import json
import random
import re
import statistics as st

import openai_followup as f
import openai_study as s
from analyze_genre_transfer import ci
from analyze_openai import distance, letters

ITEMS = f.ITEMS
NAME = {s.ASTRA: "Astra", s.SOL: "Sol", s.TERRA: "Terra", s.LUNA: "Luna"}


def index(row):
    out = json.loads(row["output"])
    return st.mean(out[i]["score"] for i in ITEMS)


def main():
    good, spent, _ = s.load_results()
    rows = [json.loads(l) for l in s.RESULTS.open(encoding="utf-8")]
    failed = [r for r in rows if r["status"] != "completed"]
    data = {"spent": spent, "completed": len(good), "failed": len(failed), "failed_cost": sum(r["cost"] for r in failed),
            "input_tokens": sum((r.get("usage") or {}).get("input_tokens", 0) for r in rows),
            "output_tokens": sum((r.get("usage") or {}).get("output_tokens", 0) for r in rows)}
    print(data)
    cost = collections.defaultdict(lambda: [0, 0.0])
    for r in rows:
        c = cost[r["id"].split("/")[0], NAME.get(r["model"], "보정")]
        c[0] += r["status"] == "completed"
        c[1] += r["cost"]
    data["cost"] = [[*k, n, c] for k, (n, c) in sorted(cost.items(), key=lambda x: -x[1][1])]
    for row in data["cost"]:
        print("  %-16s %-6s %5d $%.2f" % tuple(row))

    docs, top, chance = f.rescoring(good)
    title = {d["record_id"]: d["metadata"]["표제"] for d in docs}
    print("\nRescoring without labels (Sol against its own first score)")
    for name, group in (("top40", top), ("random20", chance)):
        ids = [d["record_id"] for d in group if f"annotate_masked/{d['record_id']}/{s.SOL}" in good]
        change = [index(good[f"annotate_masked/{i}/{s.SOL}"]) - index(good[f"annotate/{i}/{s.SOL}"]) for i in ids]
        repeat = [index(good[f"annotate_repeat/{i}/{s.SOL}"]) - index(good[f"annotate/{i}/{s.SOL}"]) for i in ids if f"annotate_repeat/{i}/{s.SOL}" in good]
        data[name] = {"n": len(ids), "change": st.mean(change), "ci": ci(change), "repeat_change": st.mean(repeat), "max_abs": max(map(abs, change))}
        print(name, data[name])
    table = []
    for d in top:
        i = d["record_id"]
        first, again = f.mystery_index(good, i), [index(good[k]) for m in (s.ASTRA, s.SOL) if (k := f"annotate_masked/{i}/{m}") in good]
        genre = [json.loads(good[k]["output"])["primary_genre"] for m in (s.ASTRA, s.SOL) if (k := f"annotate_masked/{i}/{m}") in good]
        if again:
            table.append([i, title[i], first, st.mean(again), len(again), genre])
    table.sort(key=lambda r: -r[3])
    data["rescored"] = table
    for r in table[:14]:
        print("  ", *r)

    print("\nCharacter error rate on pages read by Astra and Sol")
    reference = {(r, p): letters(s.jamo(t)) for r, p, t in s.page_sample(docs)}
    errors = collections.defaultdict(lambda: ([0, 0], [0, 0], 0))
    per = {}
    for (r, p), ref in reference.items():
        a, b = (good.get(f"read/{r}:{p}/{m}") for m in (s.ASTRA, s.SOL))
        if a and b and ref:
            e = [distance((letters(s.jamo(x["output"])), ref)) for x in (a, b)]
            w = per.setdefault(r, [0, 0, 0, 0])
            for k, v in enumerate((e[0], e[1], len(ref), 1)):
                w[k] += v
    works, rng = list(per.values()), random.Random(5)
    rate = lambda ws, k: 100 * sum(w[k] for w in ws) / sum(w[2] for w in ws)
    draws = sorted(rate(x, 0) - rate(x, 1) for x in (rng.choices(works, k=len(works)) for _ in range(5000)))
    data["cer"] = {"pages": sum(w[3] for w in works), "works": len(works), "astra": rate(works, 0), "sol": rate(works, 1), "difference_ci": [draws[125], draws[4874]]}
    print(data["cer"])

    print("\nSource comparison of 도리원")
    sources = {"ruiko": f.ruiko(), "english": f.english()}
    plain = lambda t: re.sub(r"\W+", "", t)
    verdicts = {}
    for k, source in sources.items():
        text = plain(source)
        for m in (s.ASTRA, s.SOL):
            for v in json.loads(good[f"align/{k}/{m}"]["output"])["details"]:
                ok = v["verdict"] == "없음" or (len(plain(v["quote"])) > 3 and plain(v["quote"]) in text)
                verdicts[k, v["number"], NAME[m]] = v["verdict"] if ok else "인용 불일치"
    # Details 37-40 belong to the confession, which the English excerpt stops short of: checked by hand instead.
    count = {}
    for k in sources:
        both = [(verdicts[k, n, "Astra"], verdicts[k, n, "Sol"]) for n in range(1, 41 if k == "ruiko" else 38)]
        count[k] = {"details": len(both), "agree": sum(a == b for a, b in both), **collections.Counter(a for a, b in both if a == b)}
    data["align"] = count
    print(count)
    json.dump(data, open("data/openai/followup_analysis.json", "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
