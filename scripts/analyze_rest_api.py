"""Analyse section E of EXPERIMENT_FOLLOWUP.md: 홍루지 against 『妾の罪』, the negative controls, rescoring beyond rank 40."""
import collections
import json
import math
import random
import re
import statistics

import openai_followup as f
import openai_study as s

INDEX = ("enigma_driven", "investigation", "clue_reasoning", "culprit_concealment", "misdirection")
plain = lambda t: re.sub(r"\W+", "", t)


def wilson(k, n, z=1.96):
    p, d = k / n, 1 + z * z / n
    mid, half = (p + z * z / 2 / n) / d, z * math.sqrt(p * (1 - p) / n + z * z / 4 / n / n) / d
    return [round(100 * (mid - half), 1), round(100 * (mid + half), 1)]


def tally(verdicts, numbers):
    """Only verdicts given by both models and backed by a quote found in the source count."""
    pairs = [(verdicts["Astra"][n], verdicts["Sol"][n]) for n in numbers]
    agreed = collections.Counter(a for a, b in pairs if a == b and a != "인용 불일치")
    n = sum(agreed.values())
    raw = collections.Counter(f"{a}/{b}" for a, b in pairs)
    return {"details": len(pairs), "agreed": n, "same": agreed["일치"], "changed": agreed["다름"], "absent": agreed["없음"],
            "same_share": round(100 * agreed["일치"] / n, 1) if n else None, "ci": wilson(agreed["일치"], n) if n else None, "pairs": raw}


def main():
    good = s.load_results()[0]
    book = f.OWN.read_text(encoding="utf-8")
    texts = {"ruiko": f.ruiko(), "english": f.ENGLISH.read_text(encoding="utf-8"), "warawa": book}
    out, notes = {}, {}

    def read(name, source):
        got = {}
        for label, model in (("Astra", s.ASTRA), ("Sol", s.SOL)):
            row = good.get(f"align/{name}/{model}")
            if row:
                body = json.loads(row["output"])
                notes[name, label] = body
                got[label] = {v["number"]: v["verdict"] if v["verdict"] == "없음" or (len(plain(v["quote"])) > 3 and plain(v["quote"]) in plain(texts[source]))
                              else "인용 불일치" for v in body["details"]}
        return got

    upper, lower = read("hongruji_upper", "warawa"), read("hongruji_lower", "warawa")
    out["hongruji_upper"], out["hongruji_lower"] = tally(upper, range(1, 41)), tally(lower, range(1, 41))
    both = {m: {**{n: v for n, v in upper[m].items()}, **{n + 100: v for n, v in lower[m].items()}} for m in upper}
    out["hongruji"] = tally(both, sorted(both["Sol"]))
    ruiko, english = read("ruiko", "ruiko"), read("english", "english")
    tail = read("english_confession", "english")
    for m in english:
        english[m] = {**{n: v for n, v in english[m].items() if n < 38}, **tail[m]}
    out["doriwon_ruiko"], out["doriwon_english"] = tally(ruiko, range(1, 41)), tally(english, range(1, 41))
    for name, source in (("control_hongruji_yuzai", "ruiko"), ("control_doriwon_warawa", "warawa")):
        out[name] = dict(collections.Counter(read(name, source)["Sol"].values()))
    for k, v in out.items():
        print(k, v)

    print("\nChapter similarity (0-4)")
    for (name, label), body in notes.items():
        c = [x["similarity"] for x in body["chapters"]]
        print(name, label, c, round(statistics.mean(c), 2) if c else "-")
        out[f"similarity/{name}/{label}"] = c

    detail = {v: json.loads(good[f"align_details/hongruji_{v}/{s.ASTRA}"]["output"])["details"] for v in ("upper", "lower")}
    print("\nDetails both models call 일치 (or 없음)")
    for v, got in (("upper", upper), ("lower", lower)):
        for n in range(1, 41):
            if got["Astra"][n] == got["Sol"][n] and got["Sol"][n] in ("일치", "없음"):
                print(v, n, got["Sol"][n], detail[v][n - 1]["detail"])
    for m in tail:
        print("confession", m, [(d["number"], d["verdict"], d["note"]) for d in notes["english_confession", m]["details"]])

    docs, core = s.load_docs()
    diff = []
    for d in docs:
        a, b = (good.get(f"{k}/{d['record_id']}/{s.SOL}") for k in ("annotate", "annotate_masked"))
        if d["record_id"] not in core and a and b:
            x, y = (statistics.mean(json.loads(r["output"])[i]["score"] for i in INDEX) for r in (a, b))
            diff.append((y - x, d["metadata"]["표제"], x, y))
    rng = random.Random(7)
    means = sorted(statistics.mean(rng.choices([x[0] for x in diff], k=len(diff))) for _ in range(5000))
    out["masked"] = {"works": len(diff), "mean_change": statistics.mean(x[0] for x in diff), "ci": [means[125], means[4874]],
                     "unchanged": sum(abs(x[0]) < 1e-9 for x in diff), "up_1": sum(x[0] >= 1 for x in diff), "down_1": sum(x[0] <= -1 for x in diff),
                     "largest": sorted(diff, key=lambda x: -abs(x[0]))[:8], "reach_2_masked": sum(x[3] >= 2 for x in diff), "reach_2": sum(x[2] >= 2 for x in diff)}
    print("\nmasked", json.dumps(out["masked"], ensure_ascii=False))
    json.dump(out, open("data/openai/rest_analysis.json", "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
