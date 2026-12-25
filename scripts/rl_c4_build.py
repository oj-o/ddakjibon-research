"""C3/C4 build cost and one compiler check: lines of code, dependency crates, clean and incremental build time, binary size,
and the 'extra_op' test (add one enum variant: how many places must be fixed, as reported by the compiler, E0004).
Uses its own target directory in the scratch folder; at most 8 jobs. Writes data/rl/c4_build.json.
Run: PYTHONHASHSEED=0 .venv-dh/bin/python scripts/rl_c4_build.py <scratch dir>"""
import glob, json, os, re, shutil, subprocess, sys, time

CRATE = "rust_lang_study/c3c4"
CARGO = os.path.expanduser("~/.cargo/bin/cargo")


def loc(path):
    n = c = 0
    for l in open(path, encoding="utf-8"):
        s = l.strip()
        if not s: continue
        if s.startswith(("//", "#")) and not s.startswith(("#[", "#!")): c += 1
        else: n += 1
    return dict(code=n, comment=c)


def cargo(args, tgt):
    t = time.perf_counter(); r = subprocess.run([CARGO, *args, "-j", "8", "--target-dir", tgt], cwd=CRATE, capture_output=True, text=True); return r, round(time.perf_counter() - t, 2)


def main():
    scratch = sys.argv[1]; tgt = os.path.abspath(os.path.join(scratch, "c3c4_target")); shutil.rmtree(tgt, ignore_errors=True)
    env_path = os.path.dirname(CARGO); os.environ["PATH"] = env_path + ":" + os.environ["PATH"]
    rust = {p[len(CRATE) + 1:]: loc(p) for p in sorted(glob.glob(f"{CRATE}/src/**/*.rs", recursive=True))}
    py = {p: loc(p) for p in sorted(glob.glob("scripts/rl_c3_*.py") + glob.glob("scripts/rl_c4_*.py"))}
    tree = subprocess.run([CARGO, "tree", "--prefix", "none", "-e", "normal,build"], cwd=CRATE, capture_output=True, text=True).stdout
    crates = sorted({l.split(" (")[0].strip() for l in tree.splitlines() if l.strip()})
    r, clean_release = cargo(["build", "--release"], tgt)
    assert r.returncode == 0, r.stderr
    os.utime(f"{CRATE}/src/dq/check.rs")
    r, incr_release = cargo(["build", "--release"], tgt)
    shutil.rmtree(os.path.join(tgt, "debug"), ignore_errors=True)
    r, check_debug = cargo(["check"], tgt)
    os.utime(f"{CRATE}/src/ownership.rs"); r, incr_check = cargo(["check"], tgt)
    sizes = {b: os.path.getsize(os.path.join(tgt, "release", b)) for b in ("c3", "c4")}
    r, t_extra = cargo(["check", "--features", "extra_op", "--message-format", "short"], tgt)
    e0004 = [l for l in r.stderr.splitlines() if "E0004" in l]
    out = dict(rust_loc=rust, rust_loc_total=sum(v["code"] for v in rust.values()), python_loc=py, python_loc_total=sum(v["code"] for v in py.values()),
               crates=crates, crate_count=len(crates), seconds=dict(clean_release=clean_release, incremental_release_after_touch=incr_release, check_debug_from_deps=check_debug, incremental_check=incr_check, check_extra_op=t_extra),
               binary_bytes=sizes, extra_op=dict(errors_E0004=len(e0004), places=e0004))
    json.dump(out, open("data/rl/c4_build.json", "w"), ensure_ascii=False, indent=1); print(json.dumps(out, ensure_ascii=False, indent=1)[:3000])
    shutil.rmtree(tgt)


if __name__ == "__main__": main()
