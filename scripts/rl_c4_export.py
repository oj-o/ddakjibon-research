"""C4 corpus for the query language (EXPERIMENT_RUST_LANG.md, C4). Reads only.
Writes data/rl/c4_corpus.jsonl (derived, not kept in git) and data/rl/c4_corpus.sha256.
Three spelling layers from dh_data.prepare(): kept (spelling as printed), plain (arae-a read as a), key (flattened spelling).
Run: PYTHONHASHSEED=0 .venv-dh/bin/python scripts/rl_c4_export.py"""
import hashlib, json, sys
sys.path.insert(0, "scripts")
from dh_data import documents
from rl_c3_export import publishers


def main():
    docs = documents(False); path = "data/rl/c4_corpus.jsonl"
    with open(path, "w", encoding="utf-8") as f:
        for d in docs:
            ps = publishers(d["publisher"])
            f.write(json.dumps(dict(id=d["id"][-5:], title=d["title"], year=d["year"] or 0, publisher=ps[0] if ps else "", series=d["series"], type=d["type"],
                                    kin=d["kin"], kept=d["kept"], plain=d["plain"], key=d["key"]), ensure_ascii=False) + "\n")
    h = hashlib.sha256(open(path, "rb").read()).hexdigest()
    open("data/rl/c4_corpus.sha256", "w").write(f"{h}  {path}\n"); print(len(docs), h)


if __name__ == "__main__": main()
