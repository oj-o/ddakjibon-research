#!/usr/bin/env python3
"""Places where Sol and Astra give the same reading against the library's text: shared mistakes or errors in that text."""
import collections
import json
import random

import openai_study as s
from analyze_errors import align, clusters, kind
from analyze_openai import letters


def main():
    good, _, _ = s.load_results()
    docs, _ = s.load_docs()
    both = sol = 0
    kinds, pairs, spots = collections.Counter(), collections.Counter(), []
    for r, p, text in s.page_sample(docs):
        ids = [f"read/{r}:{p}/{m}" for m in (s.SOL, s.ASTRA)]
        if not all(i in good for i in ids):
            continue
        ref = clusters(letters(s.jamo(text)))
        maps = []
        for i in ids:
            at, m = 0, {}
            for a, b in align(ref, clusters(letters(s.jamo(good[i]["output"])))):
                if a:
                    m[at] = b
                    at += 1
            maps.append(m)
        for k, c in enumerate(ref):
            x, y = maps[0][k], maps[1][k]
            if x and x != c:
                sol += 1
                if x == y:
                    both += 1
                    kinds[kind(c, x)] += 1
                    pairs[c, x] += 1
                    spots.append((r, p, "".join(ref[max(0, k - 8):k]) + f"[{c}→{x}]" + "".join(ref[k + 1:k + 8])))
    print("Sol substitutions", sol, "same reading by Astra", both, round(both / sol, 3))
    print(kinds.most_common())
    print([(f"{a}→{b}", n) for (a, b), n in pairs.most_common(40)])
    json.dump({"sol": sol, "both": both, "kinds": dict(kinds), "pairs": [[a, b, n] for (a, b), n in pairs.most_common(80)]}, open("data/openai/shared_errors.json", "w"), ensure_ascii=False, indent=1)
    plain = [x for x in spots if "→" in x[2] and not any(c in x[2].split("[")[1].split("]")[0] for c in "ᆞᆡ")]
    for x in random.Random(3).sample(plain, 25):
        print(*x)


if __name__ == "__main__":
    main()
