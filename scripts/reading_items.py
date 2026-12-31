"""§44 C5 (01-01): passages for the self-paced reading study on the demo page (/reading). From the 63 test books (never trained on):
passages of 110-190 characters that start after a sentence end, use only modern Hangul syllables, spaces and common punctuation (old Hangul
allowed: shown as conjoining jamo in a subset of Noto Sans CJK KR served with the page, every syllable checked to shape into one syllable box, no missing glyph), and have 14-40 eojeol. At most three passages per book (1,000+ characters apart), 24 in all; each gets a probe word (one of
its own eojeol of 2+ syllables, from the middle) and a foil (an eojeol of another passage that is not in this one).
Writes runs/reading/passages.json (server only, not in git)."""
import json, re, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, "scripts")
OK = re.compile(r"^[가-힣\ue000-\uf8ff 、。々〱,.?!「」『』…·\-~:;'\"]+$")
OUT = Path("runs/reading/passages.json")
UNIT = re.compile(r"[^ ]+?(?:[、。,.?!」』]+|(?= )|$)")     # display units: eojeol as printed, also cut after 、 and 。 (the books space little); OUT = Path("runs/reading/passages.json")


def shapes(p):
    """True when every old-Hangul syllable of p shapes to one glyph in Noto Sans CJK KR (HarfBuzz)."""
    import uharfbuzz as hb
    from ddakjibon_slm.hangul import to_jamo
    global FONT
    if "FONT" not in globals(): FONT = hb.Font(hb.Face(hb.Blob.from_file_path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"), 1))
    for c in set(p):
        if 0xE000 <= ord(c) <= 0xF8FF:
            b = hb.Buffer(); b.add_str(to_jamo(c)); b.guess_segment_properties(); hb.shape(FONT, b)
            if any(g.codepoint == 0 for g in b.glyph_infos) or sum(q.x_advance for q in b.glyph_positions) != 920: return False   # one syllable box
    return True


def main():
    import slm_common as sc
    from dh_neural import load
    docs, texts, test, _ = sc.load_data(0); rows = {r["id"]: r for r in load()}; rng = np.random.default_rng(45); out = []
    for i in rng.permutation(test):
        t = re.sub(r"[ \t]+", " ", re.sub(r"^\s*\d{8}\s*$", "", rows[docs[i]["id"]]["text"], flags=re.M)).replace("\r", ""); ends = [m.end() for m in re.finditer(r"[。?!」]\s?", t)]
        took = []                                            # up to 3 passages a book, 1,000+ characters apart (Chinese characters are common)
        for a in rng.permutation(ends)[:2000]:
            b = next((e for e in ends if 80 <= e - a <= 200), None)
            if b is None or any(abs(a - x) < 1000 for x in took): continue
            p = re.sub(r"\s+", " ", t[a:b]).strip(); w = UNIT.findall(p)
            if OK.match(p) and 10 <= len(w) <= 40 and max(len(x) for x in w) <= 12 and shapes(p):
                took.append(a); out.append(dict(id=f"p{len(out) + 1:02d}", doc=docs[i]["id"], type=docs[i]["type"], text=p))
            if len(took) == 3 or len(out) == 24: break
        if len(out) == 24: break
    words = [set(UNIT.findall(x["text"])) for x in out]
    for k, x in enumerate(out):
        w = UNIT.findall(x["text"]); x["units"] = w; mid = [v for v in w[len(w) // 4:3 * len(w) // 4] if len(re.sub("[^가-힣]", "", v)) >= 2]
        x["probe"] = str(rng.choice(mid)).strip(",.?!「」『』、。")
        other = [v.strip(",.?!「」『』、。") for j, s in enumerate(words) if j != k for v in s if len(re.sub("[^가-힣]", "", v)) >= 2 and v not in words[k]]
        x["foil"] = str(rng.choice(other))
    OUT.parent.mkdir(parents=True, exist_ok=True); OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(len(out), "passages"); [print(x["id"], x["type"], len(x["text"]), x["text"][:60], "|", x["probe"], x["foil"]) for x in out[:6]]


if __name__ == "__main__": main()
