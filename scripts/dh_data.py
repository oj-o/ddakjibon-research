"""Common data of the type-and-relation study (EXPERIMENT_DH.md): trimmed Hangul text, human and Claude labels, leakage groups."""
import json, re, subprocess, sys, unicodedata
from pathlib import Path
import networkx as nx
sys.path.insert(0, "scripts")
import openai_study as s
from genre_catalog import load
from genre_reuse import flat
from genre_types import KIN, TYPE, TYPES

OUT = Path("data/dh")
SESSION = "딱지본 유형·관계 학습"
HANJA_BOOK = .5     # more Chinese characters than this share: a Chinese-text edition with Korean particles
TAIL = re.compile(r"(실긔|실기|젼긔|젼|전|뎐|긔|기|록)$")


def progress(name, title, done, total, state="running", unit="건"):
    subprocess.run(["python3", "scripts/job_progress.py", "dh-" + name, "--session", SESSION, "--title", title, "--done", str(done), "--total", str(total), "--unit", unit, "--state", state], check=False)


def unknown(publisher): return unicodedata.normalize("NFKC", publisher).startswith(("發行者", "발행자"))


def prepare(r):
    """(spelling kept, spelling flattened), Hangul only, without the first and last 3% and without the words of the title."""
    text = s.masked(s.jamo(re.sub(r"^\s*\d{8}\s*$", "", r["text"], flags=re.M)), r["title"])
    cut = int(len(text) * .03); text = text[cut:len(text) - cut]
    names = [w for w in re.findall(r"[가-힣]{2,}", s.readable(re.sub(r"\(.*?\)", "", r["title"])))]
    names = {n for w in names for n in (w, TAIL.sub("", w)) if len(n) >= 2}
    plain = s.readable(text)
    key, where = flat(plain, places=True, ready=True)
    hide = bytearray(len(key))
    for n in {flat(n, ready=True) for n in names}:
        for m in re.finditer(n, key): hide[m.start():m.end()] = b"\1" * len(n)
    key_masked = "".join(" " if h else c for c, h in zip(key, hide))
    hidden = {w for w, h in zip(where, hide) if h}
    plain = "".join("○" if i in hidden else c for i, c in enumerate(plain))
    kept = re.sub(r"[^가-힣ᄀ-ᇿㆍ]", "", unicodedata.normalize("NFC", text))
    for n in names: kept = kept.replace(n, "")
    return kept, re.sub(r" +", " ", key_masked), plain


def documents(stories=True):
    rows, graph = load(), nx.Graph()
    ids = {r["id"] for r in rows}; graph.add_nodes_from(ids)
    first = {}
    for r in rows:
        if k := KIN.get(r["id"][-5:]): graph.add_edge(first.setdefault(k, r["id"]), r["id"])
    for p in json.load(open("data/genres/reuse.json"))["pairs"]:
        if p["share"] >= .05: graph.add_edge(p["small"], p["big"])
    group = {i: n for n, c in enumerate(sorted(nx.connected_components(graph), key=min)) for i in c}
    out = []
    for r in rows:
        code = TYPE[r["id"][-5:]]
        if stories and code == "X": continue
        kept, key, plain = prepare(r)
        hanja = len(re.findall(r"[一-鿿]", r["text"])); hangul = len(key)
        out.append(dict(id=r["id"], title=r["title"], year=int(r["year"][:4]) if r["year"][:4].isdigit() else None, publisher=r["publisher"], issuer=r["author"], series=r["series"],
                        code=code, type=TYPES[code], group=group[r["id"]], kin=KIN.get(r["id"][-5:], ""), kept=kept, key=key, plain=plain, hanja=round(hanja / (hanja + hangul), 3)))
    return out


if __name__ == "__main__":
    d = documents()
    print(len(d), "groups", len({x["group"] for x in d}), "hanja books", [(x["title"], x["hanja"]) for x in d if x["hanja"] > .3])
    big = {}
    for x in d: big.setdefault(x["group"], []).append(x["title"])
    print([v for v in big.values() if len(v) > 4])
    print(min(len(x["key"]) for x in d)); print(d[10]["title"], d[10]["plain"][:200], d[10]["key"][:100], d[10]["kept"][:100], sep="\n")
