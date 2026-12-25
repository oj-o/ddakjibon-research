"""How much of the reading difference is spelling modernisation: drop 아래아 confusion, then single/double vowels after ㅅ·ㅈ·ㅊ."""
import collections
import json
import random

import openai_study as s
from analyze_errors import align, clusters, kind, parts
from analyze_openai import letters

SIBILANT = set("ᄉᄊᄌᄍᄎ")
GLIDE = {"ᅣ": "ᅡ", "ᅤ": "ᅢ", "ᅧ": "ᅥ", "ᅨ": "ᅦ", "ᅭ": "ᅩ", "ᅲ": "ᅮ"}


def main():
    good = s.load_results()[0]
    docs, _ = s.load_docs()
    per = {m: collections.defaultdict(lambda: [0, 0, 0, 0]) for m in (s.SOL, s.ASTRA)}
    for r, p, t in s.page_sample(docs):
        if not all(f"read/{r}:{p}/{m}" in good for m in per):
            continue
        ref = clusters(letters(s.jamo(t)))
        for m in per:
            row = per[m][r]
            row[0] += len(ref)
            for a, b in align(ref, clusters(letters(s.jamo(good[f"read/{r}:{p}/{m}"]["output"])))):
                if a == b:
                    continue
                row[1] += 1
                k = kind(a, b)
                if k and k.startswith("아래아"):
                    continue
                row[2] += 1
                if k == "모음만 다름" and parts(a)[0] in SIBILANT and GLIDE.get(parts(a)[1], parts(a)[1]) == GLIDE.get(parts(b)[1], parts(b)[1]):
                    continue
                row[3] += 1
    out, rng = {}, random.Random(11)
    for m, works in per.items():
        rows = list(works.values())
        rate = lambda w, k: 100 * sum(x[k] for x in w) / sum(x[0] for x in w)
        draws = [rng.choices(rows, k=len(rows)) for _ in range(2000)]
        out[m] = {name: [round(rate(rows, k), 2)] + [round(v, 2) for v in (lambda d: (d[50], d[1949]))(sorted(rate(x, k) for x in draws))]
                  for k, name in ((1, "all"), (2, "without_araea"), (3, "without_modern_spelling"))}
        print(m, out[m])
    json.dump(out, open("data/openai/normalised_errors.json", "w"), indent=1)


if __name__ == "__main__":
    main()
