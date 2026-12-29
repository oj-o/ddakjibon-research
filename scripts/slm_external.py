"""Study ⑪ follow-up F9 (12-29, EXPERIMENT_SLM.md §28): text from outside the corpus as more training data. F3 found that more ddakjibon
text still helps (each doubling −0.13..0.20 bits), but there are no more ddakjibon books. The Open Korean Historical Corpus
(data/external/okhc, CC BY-NC 4.0; only its public-domain parts are used) has magazines, newspapers and public texts written before 1946.

Kept: copyright_status "Public Domain", year <= 1945, at least 300 characters, at least 60% of the letters Hangul (ddakjibon are written
in Hangul; Hanja-heavy articles are a different script). Dropped: any text sharing 3 or more 12-syllable runs (Hangul only) with a
validation or test book of fold 0 (the books the SLM is scored on), so no scored passage is seen in training.
Then documents are drawn in a fixed random order (seed 41) until 1x and 3x the characters of the ddakjibon training books.

Writes runs/slm/external/okhc_{1,3}x.jsonl (texts; not in git: CC BY-NC, and large) and data/slm/external_okhc.json (counts).
Run: PYTHONHASHSEED=0 PYTHONPATH=scripts .venv-dh/bin/python scripts/slm_external.py   (CPU)"""
import os; [os.environ.setdefault(k, "8") for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS")]
import json, re
from collections import Counter
from pathlib import Path
import numpy as np
import slm_common as sc

SRC = Path("data/external/okhc"); FILES = ["gongu.jsonl", "magazine.jsonl", "news_archive_part_001_of_003.jsonl", "news_archive_part_002_of_003.jsonl", "news_archive_part_003_of_003.jsonl"]
OUT = Path("runs/slm/external"); GRAM = 12; HANGUL = re.compile(r"[가-힣]"); LETTER = re.compile(r"[가-힣一-鿿]")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    docs, texts, test, train = sc.load_data(0); valid, train = sc.hold_out(docs, train, 0)
    scored = set()
    for i in list(test) + list(valid):
        h = re.sub(r"[^가-힣]", "", texts[i]); scored.update(h[k:k + GRAM] for k in range(len(h) - GRAM + 1))
    target = sum(len(texts[i]) for i in train); why = Counter(); keep = []
    for name in FILES:
        for line in open(SRC / name, encoding="utf-8"):
            d = json.loads(line); t = (d.get("text") or "").strip()
            if d.get("copyright_status") != "Public Domain": why["not public domain"] += 1; continue
            if not isinstance(d.get("year"), int) or d["year"] > 1945: why["after 1945 or no year"] += 1; continue
            if len(t) < 300: why["short"] += 1; continue
            letters = len(LETTER.findall(t))
            if not letters or len(HANGUL.findall(t)) / letters < .6: why["hanja-heavy"] += 1; continue
            h = re.sub(r"[^가-힣]", "", t); hits = 0
            for k in range(0, len(h) - GRAM + 1):
                if h[k:k + GRAM] in scored:
                    hits += 1
                    if hits >= 3: break
            if hits >= 3: why["overlap with scored books"] += 1; continue
            keep.append(dict(id=d["id"], year=d["year"], source=name.split("_part")[0].replace(".jsonl", ""), text=re.sub(r"[ \t]+", " ", t)))
    order = np.random.default_rng(41).permutation(len(keep)); summary = dict(train_chars=target, kept_docs=len(keep), kept_chars=sum(len(k["text"]) for k in keep), dropped=dict(why), sets={})
    for mult in (1, 3):
        n, out = 0, []
        for j in order:
            if n >= mult * target: break
            out.append(keep[j]); n += len(keep[j]["text"])
        (OUT / f"okhc_{mult}x.jsonl").write_text("".join(json.dumps(o, ensure_ascii=False) + "\n" for o in out), encoding="utf-8")
        summary["sets"][f"{mult}x"] = dict(docs=len(out), chars=n, by_source=dict(Counter(o["source"] for o in out)), years=[int(np.min([o["year"] for o in out])), int(np.median([o["year"] for o in out])), int(np.max([o["year"] for o in out]))])
    Path("data/slm/external_okhc.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8"); print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__": main()
