"""Study ⑪ stage C: why do the two teachers agree so little on ties (F1 0.34 on the opening-restricted task)? Splits tie agreement into
(1) the pair (who with whom, type ignored) and (2) the type given the same pair, with a confusion table of types. Also the same on the
whole-book readings. Reads data/slm/distill.jsonl and data/dh/people.jsonl; writes data/slm/ties_agree.json.
Run: PYTHONHASHSEED=0 PYTHONPATH=scripts .venv-dh/bin/python scripts/slm_ties_agree.py"""
import collections, json
import numpy as np
from genre_reuse import flat


def f1(x, y):
    if not x and not y: return None
    hit = len(x & y); p = hit / len(x) if x else 0; r = hit / len(y) if y else 0
    return 2 * p * r / (p + r) if p + r else 0.0


def pairs(o):
    d = collections.defaultdict(set)
    for t in o["ties"]: d[frozenset((flat(t["a"]), flat(t["b"])))].add(t["tie"])
    return d


def compare(items):
    pf, tf, same_type, conf, n_pairs = [], [], [], collections.Counter(), 0
    for g, q in items:
        pg, pq = pairs(g), pairs(q)
        v = f1(set(pg), set(pq)); v is not None and pf.append(v)
        full = f1({(k, t) for k, ts in pg.items() for t in ts}, {(k, t) for k, ts in pq.items() for t in ts}); full is not None and tf.append(full)
        for k in set(pg) & set(pq):
            n_pairs += 1; same_type.append(bool(pg[k] & pq[k]))
            if not pg[k] & pq[k]: conf[(sorted(pg[k])[0], sorted(pq[k])[0])] += 1
    return dict(books=len(items), pair_f1=round(float(np.mean(pf)), 3), pair_and_type_f1=round(float(np.mean(tf)), 3), shared_pairs=n_pairs,
                same_type_given_pair=round(float(np.mean(same_type)), 3), top_type_confusions=[[a, b, n] for (a, b), n in conf.most_common(12)])


def main():
    rows = [json.loads(l) for l in open("data/slm/distill.jsonl", encoding="utf-8")]
    opening = compare([(r["label_gemma"], r["label_qwen"]) for r in rows])
    whole = {}
    for l in open("data/dh/people.jsonl", encoding="utf-8"):
        r = json.loads(l)
        if r["status"] == "ok": whole.setdefault(r["doc"], {})[r["model"]] = r["output"]
    book = compare([(v["gemma"], v["qwen"]) for v in whole.values() if len(v) == 2])
    out = dict(opening_6000=opening, whole_book=book); json.dump(out, open("data/slm/ties_agree.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__": main()
