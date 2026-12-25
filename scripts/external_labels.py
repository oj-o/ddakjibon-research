#!/usr/bin/env python3
"""Match the corpus to the list of mystery works in Park Jinyoung's study (via Korean-Mystery-Novel-DB, CC BY 4.0).

Only exact matches of normalised titles are accepted automatically; near matches are printed for a person to judge.
Writes data/external/labels.json.
"""
import csv
import difflib
import json
import re
import unicodedata
from pathlib import Path

from openai_study import readable

SOURCE = Path("data/external/mystdb/Korean-Mystery-Novel-DB-main/data/01_review/P1_review.csv")
# Old spelling to modern spelling, applied to both sides, so that 쌍옥젹 = 쌍옥적 and 셔해풍파 = 서해풍파.
VOWELS = str.maketrans("ㅑㅕㅛㅠㅒㅖ", "ㅏㅓㅗㅜㅐㅔ")


def key(title):
    title = re.sub(r"\(.*?\)|\[.*?\]|[上下]編|[^가-힣ᄀ-ᇿ一-龥]", "", readable(title))
    out = []
    for c in unicodedata.normalize("NFD", title):
        n = ord(c)
        if 0x1161 <= n <= 0x1175:  # y-vowels lose the glide after ㅅ ㅈ ㅊ ㄷ ㅌ; apply everywhere
            c = {"ᅣ": "ᅡ", "ᅧ": "ᅥ", "ᅭ": "ᅩ", "ᅲ": "ᅮ", "ᅤ": "ᅢ", "ᅨ": "ᅦ", "ᅴ": "ᅵ"}.get(c, c)
        out.append(c)
    return unicodedata.normalize("NFC", "".join(out))


def main():
    rows = [r for r in csv.DictReader(SOURCE.open(encoding="utf-8-sig")) if "T" in r["Source"]]
    docs = [json.loads(line) for line in open("data/processed/documents.jsonl", encoding="utf-8")]
    listed = {}
    for r in rows:
        listed.setdefault(key(r["Title"]), []).append(r)
    exact, near = {}, []
    for d in docs:
        k = key(d["metadata"]["표제"])
        if k in listed:
            exact[d["record_id"]] = [{f: r[f] for f in ("No.", "Author", "Title", "Publication", "Start_Year")} for r in listed[k]]
            print("EXACT", d["record_id"], d["metadata"]["표제"], "=", [(r["Title"], r["Author"], r["Publication"], r["Start_Year"]) for r in listed[k]])
        else:
            for other in listed:
                if len(other) > 2 and len(k) > 2 and (difflib.SequenceMatcher(None, k, other).ratio() >= 0.75 or other in k or k in other):
                    near.append((d["record_id"], d["metadata"]["표제"], listed[other][0]["Title"], listed[other][0]["Publication"], listed[other][0]["Start_Year"]))
    for n in near:
        print("NEAR ", *n)
    Path("data/external/labels.json").write_text(json.dumps({"exact": exact, "near": near}, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
