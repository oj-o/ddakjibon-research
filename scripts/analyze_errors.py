#!/usr/bin/env python3
"""What kind of differences make up the character error rate (Sol and Astra, same pages), against the library's text."""
import collections
import json
import re
import unicodedata

import openai_study as s
from analyze_openai import letters


def align(a, b):
    """Levenshtein backtrace: pairs (reference char or '', output char or '')."""
    n, m = len(a), len(b)
    rows = [list(range(m + 1))]
    for i in range(1, n + 1):
        prev, row = rows[-1], [i] + [0] * m
        for j in range(1, m + 1):
            row[j] = min(prev[j] + 1, row[j - 1] + 1, prev[j - 1] + (a[i - 1] != b[j - 1]))
        rows.append(row)
    i, j, out = n, m, []
    while i or j:
        if i and j and rows[i][j] == rows[i - 1][j - 1] + (a[i - 1] != b[j - 1]):
            out.append((a[i - 1], b[j - 1])); i -= 1; j -= 1
        elif i and rows[i][j] == rows[i - 1][j] + 1:
            out.append((a[i - 1], "")); i -= 1
        else:
            out.append(("", b[j - 1])); j -= 1
    return out[::-1]


def clusters(text):
    """Old Hangul as one unit per syllable, so that a wrong vowel is one substitution, not several."""
    return re.findall(r"[ᄀ-ᅟꥠ-ꥼ][ᅠ-ᆧힰ-ퟆ]*[ᆨ-ᇿퟋ-ퟻ]*|.", unicodedata.normalize("NFC", text))


def hanja(c):
    return any("㐀" <= x <= "鿿" or "豈" <= x <= "﫿" for x in c)


def parts(c):
    d = unicodedata.normalize("NFD", c)
    return (re.sub(r"[^ᄀ-ᅟꥠ-ꥼ]", "", d), re.sub(r"[^ᅠ-ᆧힰ-ퟆ]", "", d), re.sub(r"[^ᆨ-ᇿퟋ-ퟻ]", "", d))


def kind(a, b):
    if not a or not b:
        return None
    if hanja(a) or hanja(b):
        return "한자가 걸린 치환"
    if not (parts(a)[1] and parts(b)[1]):
        return "숫자·기호·판독 불가(□)"
    x, y = parts(a), parts(b)
    diff = [p != q for p, q in zip(x, y)]
    if diff == [False, True, False]:
        return "아래아와 ㅏ·ㅡ 등의 혼동" if ("ᆞ" in x[1] + y[1] or "ᆡ" in x[1] + y[1]) else "모음만 다름"
    if diff == [True, False, False]:
        return "첫소리만 다름(된시옷 포함)" 
    if diff == [False, False, True]:
        return "받침만 다름"
    return "글자가 통째로 다름"


def main():
    good, _, _ = s.load_results()
    docs, _ = s.load_docs()
    result = {}
    sample = {(r, p): t for r, p, t in s.page_sample(docs)}
    pages = [k for k in sample if all(f"read/{k[0]}:{k[1]}/{m}" in good for m in (s.ASTRA, s.SOL))]
    print("pages", len(pages))
    for model in (s.SOL, s.ASTRA):
        count, pairs, total, worst = collections.Counter(), collections.Counter(), 0, []
        for r, p in pages:
            ref, out = clusters(letters(s.jamo(sample[r, p]))), clusters(letters(s.jamo(good[f"read/{r}:{p}/{model}"]["output"])))
            total += len(ref)
            path = align(ref, out)
            errors, i = 0, 0
            while i < len(path):
                j = i
                while j < len(path) and path[i][0] != path[i][1] and (not path[j][0] or not path[j][1]) and bool(path[j][0]) == bool(path[i][0]) and bool(path[j][1]) == bool(path[i][1]):
                    j += 1
                if j > i:
                    name = "빠뜨림" if path[i][0] else "더 적음"
                    count[f"{name} ({'10자 이상 연속' if j - i >= 10 else '짧은 것'})"] += j - i
                    errors += j - i
                    i = j
                    continue
                a, b = path[i]
                if a != b:
                    count[kind(a, b)] += 1
                    pairs[a, b] += 1
                    errors += 1
                i += 1
            worst.append((errors / max(1, len(ref)), r, p))
        wrong = sum(count.values())
        print(f"\n{model}: 기준 {total}글자, 차이 {wrong} ({100 * wrong / total:.1f}%)")
        for k, n in count.most_common():
            print(f"  {k:24s} {n:6d} {100 * n / wrong:5.1f}%  (전체 글자의 {100 * n / total:.2f}%)")
        print("  잦은 치환", [(f"{a}→{b}", n) for (a, b), n in pairs.most_common(30)])
        worst.sort(reverse=True)
        print("  가장 나쁜 쪽", [(round(e, 2), r, p) for e, r, p in worst[:8]], "상위 5% 쪽의 오류 몫", round(sum(e for e, _, _ in worst[:len(worst) // 20]) / sum(e for e, _, _ in worst), 3))
        result[model] = {"reference": total, "errors": wrong, "kinds": dict(count), "pairs": [[a, b, n] for (a, b), n in pairs.most_common(60)], "worst": worst[:20]}
    json.dump(result, open("data/openai/error_analysis.json", "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
