"""C4: a saved query file alone reproduces its result.
1) Runs the ten queries here and keeps their outputs (data/rl/c4_results.json).
2) In an empty directory with only the query file and the corpus, runs each again: same bytes?
3) Changes one character of the corpus: the interpreter must refuse (D011), not give another number.
Writes data/rl/c4_results.json and data/rl/c4_reproduce.json. Run: PYTHONHASHSEED=0 .venv-dh/bin/python scripts/rl_c4_reproduce.py <scratch dir>"""
import glob, hashlib, json, os, shutil, subprocess, sys

BIN = os.path.abspath("rust_lang_study/c3c4/target/release/c4")
H = lambda b: hashlib.sha256(b).hexdigest()


def run(q, cwd="."):
    return subprocess.run([BIN, "run", q], capture_output=True, cwd=cwd)


def main():
    scratch = sys.argv[1]; qs = sorted(glob.glob("rust_lang_study/c3c4/queries/q*.dq"))
    results, rows = {}, []
    for q in qs:
        r = run(q); assert r.returncode == 0, r.stderr.decode()
        results[os.path.basename(q)] = dict(query_sha256=H(open(q, "rb").read()), output_sha256=H(r.stdout), output=json.loads(r.stdout), table=r.stderr.decode())
    json.dump(dict(binary_sha256=H(open(BIN, "rb").read()), results=results), open("data/rl/c4_results.json", "w"), ensure_ascii=False, indent=1)
    alone = os.path.join(scratch, "c4_alone"); shutil.rmtree(alone, ignore_errors=True); os.makedirs(os.path.join(alone, "data/rl"))
    os.link("data/rl/c4_corpus.jsonl", os.path.join(alone, "data/rl/c4_corpus.jsonl")) if os.stat("data/rl").st_dev == os.stat(scratch).st_dev else shutil.copy("data/rl/c4_corpus.jsonl", os.path.join(alone, "data/rl/"))
    for q in qs:
        name = os.path.basename(q); shutil.copy(q, os.path.join(alone, name))
        r1, r2 = run(name, alone), run(name, alone)
        rows.append(dict(file=name, files_in_dir=sorted(os.listdir(alone)), same_as_saved=H(r1.stdout) == results[name]["output_sha256"], same_twice=r1.stdout == r2.stdout))
        os.remove(os.path.join(alone, name))
    bad = os.path.join(scratch, "c4_tampered"); shutil.rmtree(bad, ignore_errors=True); os.makedirs(os.path.join(bad, "data/rl"))
    text = open("data/rl/c4_corpus.jsonl", encoding="utf-8").read(); i = text.index("순사")
    open(os.path.join(bad, "data/rl/c4_corpus.jsonl"), "w", encoding="utf-8").write(text[:i] + "숸사" + text[i + 2:])      # one syllable changed
    shutil.copy(qs[0], os.path.join(bad, "q01.dq")); r = run("q01.dq", bad)
    tamper = dict(changed="첫 '순사' 한 곳을 '숸사'로", exit=r.returncode, stdout_bytes=len(r.stdout), message=r.stderr.decode()[:600])
    out = dict(alone=rows, all_same=all(x["same_as_saved"] and x["same_twice"] for x in rows), tampered=tamper)
    json.dump(out, open("data/rl/c4_reproduce.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps(dict(all_same=out["all_same"], tamper_exit=tamper["exit"], tamper_stdout=tamper["stdout_bytes"]), ensure_ascii=False)); print(tamper["message"])
    shutil.rmtree(alone); shutil.rmtree(bad)


if __name__ == "__main__": main()
