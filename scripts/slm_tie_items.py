"""Study ⑪ stage C, task C-b: pair-given tie type. The teachers mostly disagree on WHICH pairs to list (pair F1 0.42 on whole books),
but given the same pair they give the same type 83% of the time (slm_ties_agree.py). So a second, better-posed relation task: given a
passage around the quote and the two names, which tie type? Gold = the type both teachers gave (pairs where they agree). The passage is
WINDOW characters of the readable, title-masked text centred on the first teacher quote that is found verbatim (spaces ignored).
Folds are study ⑥'s. Writes data/slm/tie_items.jsonl and data/slm/tie_items_summary.json.
Run: PYTHONHASHSEED=0 PYTHONPATH=scripts .venv-dh/bin/python scripts/slm_tie_items.py"""
import collections, json, re
import openai_study as s   # text helpers only; no API call
from dh_data import documents
from genre_reuse import flat
from nv_models import split

WINDOW = 1200


def locate(text, quote):
    """Index of quote in text ignoring whitespace, or -1."""
    q = re.sub(r"\s+", "", quote)
    if len(q) < 6: return -1
    keep = [i for i, c in enumerate(text) if not c.isspace()]; squeezed = "".join(text[i] for i in keep); k = squeezed.find(q)
    return keep[k] if k >= 0 else -1


def main():
    docs = documents(); fold = {}
    for k, part in enumerate(split(docs)):
        for i in part: fold[docs[i]["id"]] = k
    meta = {d["id"]: d for d in docs}
    texts = {d["record_id"]: s.masked(s.readable(d["text"]), d["metadata"]["표제"]) for d in map(json.loads, open("data/processed/documents.jsonl", encoding="utf-8")) if d["record_id"] in meta}
    whole = collections.defaultdict(dict)
    for l in open("data/dh/people.jsonl", encoding="utf-8"):
        r = json.loads(l)
        if r["status"] == "ok" and r["doc"] in texts: whole[r["doc"]][r["model"]] = r["output"]
    items, lost = [], collections.Counter()
    for rid, v in whole.items():
        if len(v) < 2: continue
        by = {m: collections.defaultdict(list) for m in v}
        for m, o in v.items():
            for t in o["ties"]: by[m][frozenset((flat(t["a"]), flat(t["b"])))].append(t)
        for key in set(by["gemma"]) & set(by["qwen"]):
            tg, tq = {t["tie"] for t in by["gemma"][key]}, {t["tie"] for t in by["qwen"][key]}; agreed = tg & tq
            if len(agreed) != 1: lost["types differ or several"] += 1; continue
            gold = agreed.pop(); text = texts[rid]; at = -1
            for t in by["gemma"][key] + by["qwen"][key]:
                at = locate(text, t["quote"])
                if at >= 0: break
            if at < 0: lost["no quote found"] += 1; continue
            a, b = by["gemma"][key][0]["a"], by["gemma"][key][0]["b"]; lo = max(0, at - WINDOW // 2)
            items.append(dict(doc=rid, fold=fold[rid], type=meta[rid]["type"], a=a, b=b, passage=text[lo:lo + WINDOW], gold=gold))
    with open("data/slm/tie_items.jsonl", "w", encoding="utf-8") as f:
        for it in items: f.write(json.dumps(it, ensure_ascii=False) + "\n")
    golds = collections.Counter(it["gold"] for it in items); f0 = [it for it in items if it["fold"] == 0]
    summary = dict(window=WINDOW, items=len(items), fold0_test_items=len(f0), lost=dict(lost), gold_types=golds.most_common(),
                   majority_baseline_fold0=round(max(collections.Counter(it["gold"] for it in f0).values()) / len(f0), 3))
    json.dump(summary, open("data/slm/tie_items_summary.json", "w"), ensure_ascii=False, indent=1); print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__": main()
