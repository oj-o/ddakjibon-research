"""Do the scoring models rest their scores on the same passages? Exploratory: rules were set after the scores were known, before these counts.
Uses stored results only; writes data/openmodels/evidence.json."""
import json
import random
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from statistics import mean, median

import open_models as om
import openai_study as s
from analyze_open_models import compare
from analyze_openai import INDEX, letters

NEAR = 300  # letters between two quotes that still count as the same passage
DRAWS = 200
RUNS = {"astra": (s.ASTRA, 1), "sol": (s.SOL, 1), **{m: (m, 1) for m in om.WEIGHTS}}
TRUSTED = ("astra", "sol", "gemma", "qwen")
COMPANY = {"astra": "openai", "sol": "openai"}


def grams(text):
    where = defaultdict(list)
    for i in range(len(text) - 4):
        where[text[i:i + 5]].append(i)
    return where


def locate(quote, source, where):
    """(position, how): exact place, or the place where at least half of the 5-letter pieces line up."""
    q = letters(quote)
    if len(q) < 5:
        return None, "short"
    at = source.find(q)
    if at >= 0:
        return at, "exact"
    votes, pieces = Counter(), len(q) - 4
    for j in range(pieces):
        for bucket in {(i - j) // 20 for i in where.get(q[j:j + 5], ())}:
            votes[bucket] += 1
    if votes:
        bucket = max(votes, key=lambda b: votes[b] + votes[b + 1] if b + 1 in votes else votes[b])
        if votes[bucket] + votes.get(bucket + 1, 0) >= pieces / 2:
            return max(0, bucket * 20), "near"
    return None, "lost"


def meet(a, b, near=NEAR):
    return any(abs(x - y) <= near for x in a for y in b)


def boot(per_work, draws=20000):
    """Ratio of sums with whole works resampled; per_work: [(hits, total)]."""
    rng = random.Random(1217)
    per_work = [w for w in per_work if w[1]]
    values = []
    for _ in range(draws):
        pick = rng.choices(per_work, k=len(per_work))
        values.append(sum(h for h, _ in pick) / sum(n for _, n in pick))
    values.sort()
    return [values[int(draws * .025)], values[int(draws * .975)]]


def main():
    rng = random.Random(1217)
    folds = json.loads(Path("data/transfer/manifest.json").read_text())["folds"]
    role = {i: r for x in folds for r, ids in (("mystery", x["mystery_ids"]), ("control", x["control_ids"])) for i in ids}
    docs = {d["record_id"]: d for d in om.works() if d["record_id"] in role}
    good = s.load_results()[0]
    ok = {(r["model"], r["task"]): json.loads(r["output"]) for r in om.rows() if r["status"] == "ok" and r["task"].startswith("score")}
    source = {i: letters(s.masked(s.readable(d["text"]), d["metadata"]["표제"])) for i, d in docs.items()}
    index = {i: grams(t) for i, t in source.items()}

    def output(name, seed, i):
        if name in COMPANY:
            r = good.get(f"annotate_masked/{i}/{RUNS[name][0]}")
            return json.loads(r["output"]) if r else None
        return ok.get((name, f"score/{i}/{seed}"))

    runs = [(n, 1) for n in RUNS] + [(m, k) for m in om.WEIGHTS for k in (2, 3)]
    score, place, text, how = {}, {}, {}, defaultdict(Counter)
    for run in runs:
        for i in docs:
            out = output(*run, i)
            if out is None:
                print("missing", run, i)
                continue
            for k in s.SCALES:
                score[run, i, k] = out[k]["score"]
                found = []
                for q in out[k]["evidence"]:
                    at, kind = locate(q, source[i], index[i])
                    how[run[0]][kind] += 1
                    if at is not None:
                        found.append((at, q))
                place[run, i, k] = [a for a, _ in found]
                text[run, i, k] = found
    result = {"near": NEAR, "quotes": {m: dict(c) for m, c in how.items()}, "works": len(docs), "letters_median": median(map(len, source.values()))}

    def overlap(a, b, keys=tuple(s.SCALES), ids=tuple(docs), near=NEAR, chance=True):
        hits, cells, other, lucky = defaultdict(int), defaultdict(int), [0, 0], [0, 0]
        for i in ids:
            size = len(source[i])
            for k in keys:
                x, y = place.get((a, i, k)), place.get((b, i, k))
                if not x or not y:
                    continue
                cells[i] += 1
                hits[i] += meet(x, y, near)
                if not chance:
                    continue
                for k2 in keys:  # same two models, evidence for a different question
                    z = place.get((b, i, k2))
                    if k2 != k and z:
                        other[0] += meet(x, z, near)
                        other[1] += 1
                for _ in range(DRAWS):
                    move = rng.randrange(size)
                    lucky[0] += meet(x, [(p + move) % size for p in y], near)
                    lucky[1] += 1
        n = sum(cells.values())
        if not n:
            return None
        return {"cells": n, "same": sum(hits.values()) / n, "ci": boot([(hits[i], cells[i]) for i in cells]) if chance else None,
                "other_item": other[0] / other[1] if other[1] else None, "random": lucky[0] / lucky[1] if lucky[1] else None}

    pairs = list(combinations(RUNS, 2))
    result["pairs"] = {f"{a}|{b}": overlap((a, 1), (b, 1)) for a, b in pairs}
    result["pairs_index"] = {f"{a}|{b}": overlap((a, 1), (b, 1), INDEX) for a, b in pairs}
    result["sensitivity"] = {near: {f"{a}|{b}": overlap((a, 1), (b, 1), near=near, chance=False)["same"] for a, b in combinations(TRUSTED, 2)} for near in (50, 100, 300, 1000)}
    result["self"] = {m: mean(overlap((m, a), (m, b), chance=False)["same"] for a, b in combinations((1, 2, 3), 2)) for m in om.WEIGHTS}
    cross = [(a, b) for a, b in combinations(TRUSTED, 2) if COMPANY.get(a, a) != COMPANY.get(b, b)]

    def pooled(keys=tuple(s.SCALES), ids=tuple(docs), test=lambda a, b, i, k: True):
        per = {i: [0, 0] for i in ids}
        for a, b in cross:
            for i in ids:
                for k in keys:
                    x, y = place.get(((a, 1), i, k)), place.get(((b, 1), i, k))
                    if x and y and test(a, b, i, k):
                        per[i][0] += meet(x, y)
                        per[i][1] += 1
        n = sum(v[1] for v in per.values())
        return {"cells": n, "same": sum(v[0] for v in per.values()) / n if n else None, "ci": boot(list(per.values())) if n else None}

    gap = lambda a, b, i, k: abs(score[(a, 1), i, k] - score[(b, 1), i, k])
    result["trusted"] = {"all": pooled(), "index": pooled(INDEX), "items": {k: pooled((k,)) for k in s.SCALES},
                         "mystery": pooled(INDEX, tuple(i for i in docs if role[i] == "mystery")), "control": pooled(INDEX, tuple(i for i in docs if role[i] == "control")),
                         "by_gap": {g: pooled(test=lambda a, b, i, k, g=g: min(gap(a, b, i, k), 2) == g) for g in (0, 1, 2)}}
    rates = {}
    for i in docs:
        cells = [(a, b, k) for a, b in cross for k in INDEX if place.get(((a, 1), i, k)) and place.get(((b, 1), i, k))]
        if cells:
            rates[i] = mean(meet(place[(a, 1), i, k], place[(b, 1), i, k]) for a, b, k in cells)
    result["rate_pairs"] = compare([(mean(rates[i] for i in x["mystery_ids"]), mean(rates[i] for i in x["control_ids"])) for x in folds if all(i in rates for i in x["mystery_ids"] + x["control_ids"])])
    # What lies behind equal and unequal scores.
    table = Counter()
    for a, b in cross:
        for i in docs:
            for k in s.SCALES:
                x, y = place.get(((a, 1), i, k)), place.get(((b, 1), i, k))
                if ((a, 1), i, k) not in score or ((b, 1), i, k) not in score:
                    continue
                g = "같은 점수" if gap(a, b, i, k) == 0 else "1점 차" if gap(a, b, i, k) == 1 else "2점 이상 차"
                sa, sb = score[(a, 1), i, k], score[(b, 1), i, k]
                e = "둘 다 0점" if sa == sb == 0 else "한쪽만 0점" if not sa or not sb else "찾지 못함" if not x or not y else "같은 대목" if meet(x, y) else "다른 대목"
                table[g, e] += 1
    result["behind"] = {f"{g}|{e}": n for (g, e), n in table.items()}
    # One passage offered for several questions.
    result["reuse"] = {}
    for n in RUNS:
        uses = [Counter(letters(q) for k in s.SCALES for _, q in text.get(((n, 1), i, k), [])) for i in docs]
        result["reuse"][n] = sum(c for u in uses for c in u.values() if c > 1) / max(1, sum(sum(u.values()) for u in uses))
    result["where"] = {n: {r: [mean(v), len(v)] for r in ("mystery", "control") if (v := [p / len(source[i]) for i in docs if role[i] == r for k in INDEX for p in place.get(((n, 1), i, k), [])])} for n in RUNS}
    # Passages that every trusted company cites for the same question.
    shared, wide = [], []
    for i in docs:
        for k in s.SCALES:
            spots = [(p, n, q) for n in TRUSTED for p, q in text.get(((n, 1), i, k), [])]
            best = max(([x for x in spots if 0 <= x[0] - p <= NEAR] for p, _, _ in spots), key=lambda g: len({COMPANY.get(n, n) for _, n, _ in g}), default=[])
            if len({COMPANY.get(n, n) for _, n, _ in best}) == 3:
                shared.append({"record": i, "title": docs[i]["metadata"]["표제"], "role": role[i], "item": k, "at": best[0][0] / len(source[i]),
                               "scores": {n: score.get(((n, 1), i, k)) for n in TRUSTED}, "quotes": [[n, q] for _, n, q in best]})
            got = {n: score[(n, 1), i, k] for n in TRUSTED if ((n, 1), i, k) in score}
            if max(got.values()) - min(got.values()) >= 3:
                wide.append({"record": i, "title": docs[i]["metadata"]["표제"], "role": role[i], "item": k, "scores": got, "quotes": {n: [q for _, q in text[(n, 1), i, k]] for n in got}})
    result["shared"], result["wide"] = shared, wide
    (om.OUT / "evidence.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    for k in ("quotes", "letters_median", "pairs", "pairs_index", "sensitivity", "self", "trusted", "rate_pairs", "behind", "reuse", "where"):
        print(k)
        for a, b in result[k].items() if isinstance(result[k], dict) else [("", result[k])]:
            print("  ", a, json.dumps(b, ensure_ascii=False))
    print("shared", len(shared), Counter(x["role"] for x in shared), Counter(x["item"] for x in shared))
    print("wide", len(wide), Counter(x["item"] for x in wide), Counter(x["title"] for x in wide))


if __name__ == "__main__":
    main()
