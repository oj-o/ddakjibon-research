"""Study ⑪ (EXPERIMENT_SLM.md): shared parts. Three ways to write old Hangul for a pretrained tokenizer, and the T3/T4 item sets.

R1  text as printed: Hanyang PUA characters as they are (the tokenizer cuts them into UTF-8 byte pieces). Same as study ⑥.
R2  PUA -> standard old-Hangul jamo (data/openai/pua2jamo.json) + NFC, as scripts/openai_study.py does. Not lossless (11 targets shared).
R3  new tokens: every PUA character of the corpus, and the Hangul syllables and Hanja the tokenizer cuts into more than one token
    that occur at least 200 times. A new row starts as the mean of the rows of its old pieces. Exactly reversible.
BPC is always total bits / number of ORIGINAL characters (the caller divides by len(original) - 1, as study ⑥ did).
"""
import collections, json, re, unicodedata
import numpy as np
from pathlib import Path

OUT = Path("data/slm")
PUA_MAP = json.loads(Path("data/openai/pua2jamo.json").read_text(encoding="utf-8"))
MIN_COUNT = 200
is_pua = lambda c: 0xE000 <= ord(c) <= 0xF8FF
is_syll = lambda c: "가" <= c <= "힣"
is_hanja = lambda c: "\u4e00" <= c <= "\u9fff" or "\u3400" <= c <= "\u4dbf" or "\uf900" <= c <= "\ufaff"


def jamo(text):
    """R2: Hanyang PUA to standard Unicode old Hangul (the same function as openai_study.jamo)."""
    return unicodedata.normalize("NFC", "".join(PUA_MAP.get(c, c) for c in text))


def corpus_pua():
    """Every PUA character of the whole printed corpus (Hanja and all, before raw_texts trims it)."""
    from genre_catalog import load
    return sorted({c for r in load() for c in r["text"] if is_pua(c)})


def new_chars(tok, texts, pua=None):
    """R3 vocabulary for one tokenizer: all corpus PUA + syllables/Hanja cut into >1 token with >= MIN_COUNT occurrences in `texts`."""
    pua = pua if pua is not None else corpus_pua(); count = collections.Counter(c for t in texts for c in t)
    split = [c for c, n in count.items() if n >= MIN_COUNT and (is_syll(c) or is_hanja(c)) and len(tok(c, add_special_tokens=False)["input_ids"]) > 1]
    return pua + sorted(split), dict(pua=len(pua), syllables=sum(map(is_syll, split)), hanja=sum(map(is_hanja, split)))


class Rep:
    """Text <-> token ids for one representation. `base` is the old vocabulary size (len(tok)); new ids start there."""
    def __init__(self, kind, tok, chars=None, base=None):
        self.kind, self.tok, self.ntok = kind, tok, len(tok); self.base = base or self.ntok; self.chars = list(chars or []); self.new = {c: self.base + i for i, c in enumerate(self.chars)}
        self.back = {v: k for k, v in self.new.items()}; self.cut = re.compile("([" + re.escape("".join(self.chars)) + "])") if self.chars else None

    def encode(self, t):
        if self.kind == "R1": return self.tok(t, add_special_tokens=False)["input_ids"]
        if self.kind == "R2": return self.tok(jamo(t), add_special_tokens=False)["input_ids"]
        parts = [p for p in self.cut.split(t) if p]; plain = [p for p in parts if p not in self.new]
        ids = iter(self.tok(plain, add_special_tokens=False)["input_ids"]) if plain else iter(()); out = []
        for p in parts: out.extend([self.new[p]] if p in self.new else next(ids))
        return out

    def decode(self, ids):
        if self.kind != "R3": return self.tok.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        out, run = [], []
        for i in list(ids) + [None]:
            if i is None or i in self.back:
                if run: out.append(self.tok.decode(run, skip_special_tokens=True, clean_up_tokenization_spaces=False)); run = []
                if i is not None: out.append(self.back[i])
            elif i < self.ntok: run.append(i)                  # ids between the tokenizer and the embedding size are padding rows
        return "".join(out)

    def pieces(self, c): return self.tok(c, add_special_tokens=False)["input_ids"]


def r2_extra_bits(train_texts):
    """R2 throws away which of several PUA characters stood where they share one jamo spelling. The bits to tell them apart again
    (frequencies of the training books, add-one) make R2 a real code length: -log2 p(char | its jamo spelling) per character."""
    count = collections.Counter(c for t in train_texts for c in t if is_pua(c)); groups = collections.defaultdict(list)
    for c in set(count) | set(corpus_pua()): groups[jamo(c)].append(c)
    cost = {}
    for cs in groups.values():
        if len(cs) < 2: continue
        tot = sum(count[c] + 1 for c in cs)
        for c in cs: cost[c] = -np.log2((count[c] + 1) / tot)
    return cost, {k: v for k, v in groups.items() if len(v) > 1}


# ---------- T3: old orthography against a modern approximation ----------
MODERN_L = {unicodedata.name(chr(c)).split()[-1]: chr(c) for c in range(0x1100, 0x1113)}
MODERN_V = {unicodedata.name(chr(c)).split()[-1]: chr(c) for c in range(0x1161, 0x1176)}
MODERN_T = {unicodedata.name(chr(c)).split()[-1]: chr(c) for c in range(0x11A8, 0x11C3)}
TENSE = {"KIYEOK": "SSANGKIYEOK", "TIKEUT": "SSANGTIKEUT", "PIEUP": "SSANGPIEUP", "SIOS": "SSANGSIOS", "CIEUC": "SSANGCIEUC"}
OLD_SINGLE = {"PANSIOS": "IEUNG", "YESIEUNG": "IEUNG", "YEORINHIEUH": "IEUNG", "SSANGHIEUH": "HIEUH", "SSANGIEUNG": "IEUNG", "SSANGNIEUN": "NIEUN", "SSANGRIEUL": "RIEUL",
              "KAPYEOUNPIEUP": "PIEUP", "KAPYEOUNMIEUM": "MIEUM", "KAPYEOUNSSANGPIEUP": "SSANGPIEUP", "KAPYEOUNPHIEUPH": "PHIEUPH", "KAPYEOUNRIEUL": "RIEUL"}


def _initial(ch):
    n = unicodedata.name(ch, "").replace("HANGUL CHOSEONG ", "")
    if n in MODERN_L: return MODERN_L[n]
    n = re.sub(r"^(CHITUEUM|CEONGCHIEUM)", "", n)
    if n in MODERN_L: return MODERN_L[n]
    if n in OLD_SINGLE: return MODERN_L[OLD_SINGLE[n]]
    p = n.split("-")
    if len(p) > 1 and p[0] in ("SIOS", "PIEUP"):            # s- and p- clusters: the nearest modern sound is the tense last letter (ᄭ->ㄲ, ᄠ->ㄸ, ᄢ->ㄲ)
        last = p[-1]; return MODERN_L.get(TENSE.get(last, last)) or MODERN_L.get(OLD_SINGLE.get(last, ""))
    if len(p) > 1: return MODERN_L.get(p[0])
    return None


def _vowel(ch):
    n = unicodedata.name(ch, "").replace("HANGUL JUNGSEONG ", "")
    return MODERN_V.get(n) or {"ARAEA": MODERN_V["A"], "SSANGARAEA": MODERN_V["EU"], "ARAEA-I": MODERN_V["AE"]}.get(n)


def _final(ch):
    n = unicodedata.name(ch, "").replace("HANGUL JONGSEONG ", "")
    if n in MODERN_T: return MODERN_T[n]
    if n == "YEORINHIEUH": return ""
    if n in OLD_SINGLE: return MODERN_T.get(OLD_SINGLE[n])
    p = n.split("-")
    return MODERN_T.get(p[0]) if len(p) > 1 else None


def modern(c):
    """Modern syllable nearest to PUA syllable c (arae-a ᆞ->ㅏ, ᆢ->ㅡ, ᆡ->ㅐ, old initials -> nearest modern initial), or None."""
    j = PUA_MAP.get(c)
    if not j: return None
    j = unicodedata.normalize("NFD", j)
    if len(j) not in (2, 3): return None
    L, V = _initial(j[0]), _vowel(j[1]); T = _final(j[2]) if len(j) == 3 else ""
    if not L or not V or T is None: return None
    s = unicodedata.normalize("NFC", L + V + T)
    return s if len(s) == 1 and is_syll(s) else None


def _window(t, rng, ok, size=160, tries=2000):
    for _ in range(tries):
        a = int(rng.integers(len(t) - size)); w = t[a:a + size]
        if len(re.findall("[가-힣]", w)) < 60: continue
        spots = [i for i in range(20, size - 20) if ok(w[i])]
        if spots: return a, w, spots
    return None


def items_t3(texts, test, n=600, seed=11):
    rng = np.random.default_rng(seed); out = []; fails = 0
    while len(out) < n and fails < 50 * n:
        b = int(test[rng.integers(len(test))]); got = _window(texts[b], rng, lambda c: is_pua(c) and modern(c) is not None)
        if not got: fails += 1; continue
        a, w, spots = got; i = int(rng.choice(spots)); m = modern(w[i])
        out.append(dict(book=b, at=a + i, char=w[i], jamo=PUA_MAP[w[i]], modern=m, orig=w, alt=w[:i] + m + w[i + 1:]))
    return out


PAIRS_V = [(4, 6), (8, 12), (0, 2), (13, 17)]                   # ㅓ/ㅕ ㅗ/ㅛ ㅏ/ㅑ ㅜ/ㅠ (medial index)
PAIRS_L = [(0, 15), (3, 16), (7, 17), (9, 10)]                  # ㄱ/ㅋ ㄷ/ㅌ ㅂ/ㅍ ㅅ/ㅆ (initial index)
PAIRS_T = [(1, 24), (7, 25), (17, 26), (19, 20)]                # the same consonant pairs as finals
NAMES = ["ㅓ/ㅕ", "ㅗ/ㅛ", "ㅏ/ㅑ", "ㅜ/ㅠ", "ㄱ/ㅋ", "ㄷ/ㅌ", "ㅂ/ㅍ", "ㅅ/ㅆ"]


def swaps(c, known):
    """Every confusion-pair change of modern syllable c whose result occurs in the corpus: [(new syllable, pair name, position)]."""
    o = ord(c) - 0xAC00; L, V, T = o // 588, o % 588 // 28, o % 28; out = []
    for k, (x, y) in enumerate(PAIRS_V):
        if V in (x, y): out.append((L, x + y - V, T, NAMES[k], "medial"))
    for k, (x, y) in enumerate(PAIRS_L):
        if L in (x, y): out.append((x + y - L, V, T, NAMES[4 + k], "initial"))
    for k, (x, y) in enumerate(PAIRS_T):
        if T in (x, y): out.append((L, V, x + y - T, NAMES[4 + k], "final"))
    res = [(chr(0xAC00 + a * 588 + b * 28 + e), name, pos) for a, b, e, name, pos in out]
    return [r for r in res if r[0] in known]


def items_t4(texts, test, known, n=600, seed=12):
    rng = np.random.default_rng(seed); out = []; fails = 0
    while len(out) < n and fails < 50 * n:
        b = int(test[rng.integers(len(test))]); got = _window(texts[b], rng, lambda c: is_syll(c) and bool(swaps(c, known)))
        if not got: fails += 1; continue
        a, w, spots = got; i = int(rng.choice(spots)); opts = swaps(w[i], known); q, name, pos = opts[int(rng.integers(len(opts)))]
        out.append(dict(book=b, at=a + i, char=w[i], swapped=q, pair=name, position=pos, orig=w, alt=w[:i] + q + w[i + 1:]))
    return out


def load_data(f=0):
    """Study ⑥'s data and fold f (0 = '첫 겹'): docs, texts, test, train (before the 10% validation books are held out)."""
    from dh_data import documents
    from dh_neural import raw_texts
    from nv_models import split
    docs = documents(); texts = raw_texts(docs); parts = split(docs); test = parts[f]; train = [i for k, p in enumerate(parts) if k != f for i in p]
    return docs, texts, test, train


def hold_out(docs, train, f=0):
    """Study ⑥'s validation books (same rng, same rule): 10% of the training groups; at most 12 books used for scoring."""
    gs = sorted({docs[i]["group"] for i in train}); hold = set(np.random.default_rng(f).choice(gs, max(3, len(gs) // 10), replace=False).tolist())
    return [i for i in train if docs[i]["group"] in hold][:12], [i for i in train if docs[i]["group"] not in hold]


def items(texts, test, out=OUT):
    """The T3/T4 item sets, made once and saved; every arm reads the same files."""
    out.mkdir(parents=True, exist_ok=True); p3, p4 = out / "items_t3.json", out / "items_t4.json"
    if not p3.exists(): p3.write_text(json.dumps(items_t3(texts, test), ensure_ascii=False), encoding="utf-8")
    if not p4.exists():
        known = {c for t in texts for c in t if is_syll(c)}; p4.write_text(json.dumps(items_t4(texts, test, known), ensure_ascii=False), encoding="utf-8")
    return json.loads(p3.read_text(encoding="utf-8")), json.loads(p4.read_text(encoding="utf-8"))


HUB = Path.home() / ".cache/huggingface/hub"
MODELS = {"kanana-2.1b-instruct": "models--kakaocorp--kanana-1.5-2.1b-instruct-2505", "kanana-2.1b-base": "models--kakaocorp--kanana-1.5-2.1b-base",
          "midm-2.0-mini": "models--K-intelligence--Midm-2.0-Mini-Instruct", "qwen3-0.6b": "models--Qwen--Qwen3-0.6B", "kanana-8b-instruct": "models--kakaocorp--kanana-1.5-8b-instruct-2505"}


def patch_llama():
    """Kanana sets head_dim itself; the installed transformers' architecture check refuses it wrongly (the same patch as ml_compare.py)."""
    import transformers.models.llama.configuration_llama as ll
    ll.LlamaConfig.__class_validators__ = [v for v in ll.LlamaConfig.__class_validators__ if v.__name__ != "validate_architecture"]


def snapshot(name): return next((HUB / MODELS[name] / "snapshots").iterdir())


def vocab(name, tok=None, texts=None):
    """The R3 character list of one model, made once from the training corpus (all 303 books' raw text) and saved."""
    p = OUT / f"vocab_{name}.json"
    if p.exists(): return json.loads(p.read_text(encoding="utf-8"))["chars"]
    chars, parts = new_chars(tok, texts); OUT.mkdir(parents=True, exist_ok=True); p.write_text(json.dumps(dict(model=name, min_count=MIN_COUNT, **parts, chars=chars), ensure_ascii=False), encoding="utf-8"); return chars


def stats():
    """Tokens per original character for R1/R2/R3 in every model, the R3 vocabulary, and the exact round trip of R3 (and R1) on the whole corpus."""
    from transformers import AutoTokenizer
    patch_llama(); docs, texts, test, train = load_data(); n = sum(map(len, texts)); out = dict(chars=n, pua_share=round(sum(is_pua(c) for t in texts for c in t) / n, 4), models={})
    _, groups = r2_extra_bits([texts[i] for i in train]); out["r2_shared_targets"] = {k: v for k, v in groups.items()}
    for name in MODELS:
        if not (HUB / MODELS[name]).exists(): out["models"][name] = "not available"; continue
        tok = AutoTokenizer.from_pretrained(snapshot(name)); chars = vocab(name, tok, texts); row = dict(new_tokens=len(chars))
        for kind in ("R1", "R2", "R3"):
            rep = Rep(kind, tok, chars if kind == "R3" else None); ids = [rep.encode(t) for t in texts]; row[kind] = round(sum(map(len, ids)) / n, 4)
            if kind != "R2": row[kind + "_roundtrip"] = sum(rep.decode(i) == t for i, t in zip(ids, texts)); row[kind + "_roundtrip_of"] = len(texts)
        out["models"][name] = row; print(name, row, flush=True)
    (OUT / "tokens.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__": stats()
