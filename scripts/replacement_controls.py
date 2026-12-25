"""Next-closest controls for the two pairs whose control is itself treated as detective fiction in prior studies (도리원, 고의성).
Same pool, features and greedy rule as prepare_transfer_corpus.py; the nine mystery works and the other seven pairs stay as they are."""
import itertools
import json
import math
import re
import statistics
from collections import defaultdict
from pathlib import Path

from prepare_transfer_corpus import GENRE_LABEL, SERIES, containment, features, shingles

docs = [json.loads(line) for line in open("data/processed/documents.jsonl", encoding="utf-8")]
mystery_ids = set(json.loads(Path("data/mystery/classification.json").read_text())["local_found_record_ids"])
folds = json.loads(Path("data/transfer/manifest.json").read_text())["folds"]
sets = {d["record_id"]: shingles(d["text"]) for d in docs}
worst = defaultdict(float)
work = {d["record_id"]: d["work_key"] for d in docs}
for a, b in itertools.combinations(sets, 2):
    if work[a] != work[b]:
        v = containment(sets[a], sets[b])
        worst[work[a]], worst[work[b]] = max(worst[work[a]], v), max(worst[work[b]], v)
works = defaultdict(list)
for d in docs:
    works[d["work_key"]].append(d)
mystery = {f["mystery"] for f in folds}
pool = [k for k, g in works.items() if k not in mystery and all(SERIES in (d["metadata"].get("주제명") or "") for d in g)
        and all(re.match(r"\d{4}", d["metadata"].get("발행년") or "") for d in g)
        and not any(GENRE_LABEL.search(d["metadata"].get("표제") or "") for d in g) and worst[k] < 0.03]
feats = {k: features(works[k]) for k in pool + sorted(mystery)}
scale = [statistics.pstdev(c) or 1.0 for c in zip(*feats.values())]
far = lambda a, b: math.sqrt(sum(((x - y) / s) ** 2 for x, y, s in zip(feats[a], feats[b], scale)))
assert len(pool) == 104
drop = [f for f in folds if any(w in f["control"] for w in ("도리원", "고의셩"))]
used = {f["control"] for f in folds}
chosen = {}
for d, m, c in sorted((far(f["mystery"], c), f["mystery"], c) for f in drop for c in pool if c not in used):
    if m not in chosen and c not in {v["control"] for v in chosen.values()}:
        chosen[m] = {"control": c, "control_ids": [x["record_id"] for x in works[c]], "distance": d}
for f in drop:
    chosen[f["mystery"]].update(replaces=f["control"], old_distance=f["distance"])
json.dump(chosen, open("data/transfer/replacement_controls.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps(chosen, ensure_ascii=False, indent=1))
