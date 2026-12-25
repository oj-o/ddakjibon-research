"""Text reuse among all 306 documents: which books share wording (variants, excerpts, retitled reprints)?

Spelling is flattened first (arae-a, palatalisation, iotised vowels, ㅐ/ㅔ, initial ㄹ/ㄴ, tense consonants), hanja and spaces dropped.
A pair's score is the share of the shorter book's 8-syllable strings that also occur in the longer one.
"""
import json, re, sys, unicodedata, collections
sys.path.insert(0, 'scripts')
import openai_study as s
from genre_catalog import load

N = 8


def flat(text, places=False, ready=False):
    """A coarse spelling key: one character per syllable. places: also the index of each in the text; ready: text is already readable()."""
    out, where = [], []
    for k, c in enumerate(text if ready else unicodedata.normalize('NFC', s.readable(text))):
        o = ord(c) - 0xAC00
        if not 0 <= o < 11172:
            continue
        a, b, t = o // 588, o % 588 // 28, o % 28
        iot = b in (2, 3, 6, 7, 12, 17, 20)                       # ㅑ ㅒ ㅕ ㅖ ㅛ ㅠ ㅣ
        if iot and a in (3, 4): a = 12                             # 뎌 -> 저
        if iot and a == 16: a = 14                                 # 텨 -> 처
        a = {1: 0, 4: 3, 8: 7, 10: 9, 13: 12}.get(a, a)            # tense -> plain
        b = {2: 0, 3: 1, 6: 4, 7: 5, 12: 8, 17: 13}.get(b, b)      # drop the glide
        b = {5: 1, 10: 11, 15: 11, 18: 13, 19: 20}.get(b, b)       # ㅔ->ㅐ, ㅙㅞ->ㅚ, ㅡ->ㅜ, ㅢ->ㅣ
        if a in (2, 5) and (iot or b == 20): a = 11                # 녀, 려 -> 여
        if a == 5: a = 2                                           # initial ㄹ ~ ㄴ
        t = {2: 1, 3: 1, 9: 8, 5: 4, 6: 4, 7: 19, 18: 17, 20: 19, 22: 19, 23: 19, 25: 19}.get(t, t)
        out.append(chr(0xAC00 + a * 588 + b * 28 + t))
        where.append(k)
    return (''.join(out), where) if places else ''.join(out)


def find(quote, key):
    """Where a model's quotation stands in the flattened text: (index, 'same' | 'near') or None."""
    q = flat(quote, ready=True)
    if len(q) < 6:
        return None
    if (i := key.find(q)) >= 0:
        return i, "same"
    grams = {q[i:i + 5] for i in range(len(q) - 4)}
    hits = sorted(m.start() for g in grams for m in re.finditer(g, key))
    best = max(((sum(1 for h in hits if a <= h < a + 2 * len(q)), a) for a in hits), default=(0, 0))
    return (best[1], "near") if best[0] >= max(2, len(grams) / 2) else None


def main():
    rows = load()
    texts = [flat(r['text']) for r in rows]
    sets = [set(hash(t[i:i + N]) for i in range(len(t) - N + 1)) for t in texts]
    where = collections.defaultdict(list)
    for k, x in enumerate(sets):
        for h in x: where[h].append(k)
    shared = collections.Counter()
    for ks in where.values():
        if 1 < len(ks) <= 40:
            for i, a in enumerate(ks):
                for b in ks[i + 1:]: shared[a, b] += 1
    out = []
    for (a, b), n in shared.items():
        short = min(len(sets[a]), len(sets[b]))
        if n / short >= .02:
            small, big = (a, b) if len(sets[a]) <= len(sets[b]) else (b, a)
            out.append(dict(small=rows[small]['id'], small_title=rows[small]['title'], big=rows[big]['id'], big_title=rows[big]['title'],
                            share=round(n / short, 3), small_len=len(texts[small]), big_len=len(texts[big])))
    out.sort(key=lambda r: -r['share'])
    n = len(rows) * (len(rows) - 1) // 2
    allshare = sorted([0] * (n - len(shared)) + [v / min(len(sets[a]), len(sets[b])) for (a, b), v in shared.items()])
    q = {x: round(allshare[int(x * (n - 1))], 4) for x in (.5, .9, .99, .995, .998)}
    json.dump(dict(pairs=out, quantiles=q), open('data/genres/reuse.json', 'w'), ensure_ascii=False, indent=1)
    print(q, len(out))
    for r in out: print(f"{r['share']:.3f} {r['small_title']} {r['small'][-5:]} ({r['small_len']//1000}) ⊂ {r['big_title']} {r['big'][-5:]} ({r['big_len']//1000})")


if __name__ == '__main__':
    main()
