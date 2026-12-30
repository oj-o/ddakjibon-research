"""Old Hangul spelling: Hanyang PUA characters (the spelling of the corpus and of the model) <-> standard Unicode conjoining jamo.

The corpus writes old-Hangul syllables (arae-a, old initials ...) as Private Use Area characters of the Hanyang font. They show as boxes
without that font. `to_jamo` turns them into standard conjoining jamo that any modern Korean font draws; `to_pua` turns typed jamo back
into the PUA characters the model was trained on.
"""
import json, re, unicodedata
from functools import lru_cache
from pathlib import Path

JAMO = re.compile("[\u1100-\u11ff\ua960-\ua97f\ud7b0-\ud7ff]+")
is_pua = lambda c: 0xE000 <= ord(c) <= 0xF8FF


@lru_cache(1)
def _maps():
    m = json.loads((Path(__file__).parent / "pua2jamo.json").read_text(encoding="utf-8")); inv = {}
    for p, j in m.items(): inv.setdefault(unicodedata.normalize("NFC", j), p)
    return m, inv


def to_jamo(text):
    """PUA old Hangul -> standard conjoining jamo (readable with any modern font)."""
    m, _ = _maps(); return unicodedata.normalize("NFC", "".join(m.get(c, c) for c in text))


def to_pua(text):
    """Runs of conjoining jamo -> the Hanyang PUA characters they spell (longest match first); modern syllables stay as they are."""
    _, inv = _maps()

    def one(run):
        out, s = [], run.group(0)
        while s:
            for n in range(min(5, len(s)), 0, -1):
                if s[:n] in inv: out.append(inv[s[:n]]); s = s[n:]; break
            else: out.append(s[0]); s = s[1:]
        return "".join(out)
    return JAMO.sub(one, unicodedata.normalize("NFC", text))
