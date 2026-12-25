"""C5 of study ⑩: (1) do all build variants (codegen units, LTO, target-cpu=native, portable-math, debuginfo) give the same
kernel outputs? (2) an archive test: the crate with `cargo vendor` sources, rebuilt offline in an empty CARGO_HOME, must give
the same artifact hashes as the online build; (3) sizes of what one would have to archive (Rust vs the Python venv).
Needs the artifacts of rl_c5_build.py. Writes data/rl/c5_archive.json."""
import hashlib, json, os, shutil, subprocess, sys, time
from pathlib import Path

ROOT = Path.cwd(); SRC = ROOT / "rust_lang_study/c5"; SCR = Path(os.environ.get("SCRATCH", "/tmp/claude-1000/s/790160340990/scratchpad")) / "c5"
ART = SCR / "artifacts"; CARGO = Path.home() / ".cargo/bin/cargo"; OUT = ROOT / "data/rl"
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def du(p):
    r = subprocess.run(["du", "-sb", str(p)], capture_output=True, text=True); return int(r.stdout.split()[0]) if r.returncode == 0 else None


def files(p): return sum(len(f) for _, _, f in os.walk(p))


def variants():
    ref = {k: sha(SCR / f"nat_{k}.out") for k in ("gboot", "fitch", "flat")}; out = {}
    js = ("const fs=require('fs'),C5=require(process.argv[1]);const i=new WebAssembly.Instance(new WebAssembly.Module(fs.readFileSync(process.argv[2])),{});"
          "for(const k of ['gboot','fitch','flat'])fs.writeFileSync(process.argv[3]+'/v_'+k+'.out',C5.runWasm(i,C5.KIND[k],new Uint8Array(fs.readFileSync(process.argv[3]+'/in_'+k+'.blob'))).out)")
    tmp = SCR / "variants"; tmp.mkdir(exist_ok=True)
    for cfg in sorted(os.listdir(ART)):
        row = {}
        for k in ref:
            subprocess.run([str(ART / cfg / "A/c5"), k, str(SCR / f"in_{k}.blob"), str(tmp / f"n_{k}.out")], check=True, capture_output=True)
            for b in ("in_gboot.blob", "in_fitch.blob", "in_flat.blob"): (tmp / b).unlink(missing_ok=True); os.symlink(SCR / b, tmp / b)
        subprocess.run(["node", "-e", js, str(SRC / "js/c5.js"), str(ART / cfg / "A/c5k.wasm"), str(tmp)], check=True)
        for k in ref: row[k] = dict(native=sha(tmp / f"n_{k}.out") == ref[k], wasm=sha(tmp / f"v_{k}.out") == ref[k])
        out[cfg] = row; print(cfg, row, flush=True)
    return out


def archive():
    """Vendored sources + Cargo.lock + toolchain pin, rebuilt with --offline --frozen in an empty CARGO_HOME."""
    arc = SCR / "archive";
    if arc.exists(): shutil.rmtree(arc)
    src = arc / "c5"; src.mkdir(parents=True)
    for f in ("Cargo.toml", "Cargo.lock", "rust-toolchain.toml"): shutil.copy2(SRC / f, src / f)
    shutil.copytree(SRC / "src", src / "src")
    r = subprocess.run([str(CARGO), "vendor", "--locked", "vendor"], cwd=src, capture_output=True, text=True, check=True)
    (src / ".cargo").mkdir(); (src / ".cargo/config.toml").write_text(r.stdout)
    home = arc / "empty_cargo_home"; home.mkdir()
    env = dict(os.environ, CARGO_HOME=str(home), RUSTUP_HOME=str(Path.home() / ".rustup"))
    env["CARGO_ENCODED_RUSTFLAGS"] = "\x1f".join([f"--remap-path-prefix={src}=/build/c5", f"--remap-path-prefix={home}=/cargo"])
    res = dict(vendor_bytes=du(src / "vendor"), vendor_files=files(src / "vendor"), source_bytes=du(src / "src") + (src / "Cargo.toml").stat().st_size + (src / "Cargo.lock").stat().st_size)
    t0 = time.perf_counter()
    for triple, art, name in (("x86_64-unknown-linux-gnu", "release/c5", "c5"), ("wasm32-unknown-unknown", "release/c5k.wasm", "c5k.wasm")):
        b = subprocess.run([str(CARGO), "build", "--release", "--offline", "--frozen", "--features", "portable-math", "--target", triple] + (["--lib"] if "wasm" in triple else []), cwd=src, env=env, capture_output=True, text=True)
        f = src / "target" / triple / art
        res[triple] = dict(ok=b.returncode == 0, sha256=sha(f) if f.exists() else None, same_as_online_build_with_remap=(sha(f) == sha(ART / "own_cargo_home_remap/A" / name)) if f.exists() else None, err=b.stderr[-600:] if b.returncode else "")
    res["offline_build_seconds"] = round(time.perf_counter() - t0, 2)
    tar = arc / "c5_archive.tar.xz"
    subprocess.run(["tar", "-cJf", str(tar), "--exclude=target", "-C", str(arc), "c5"], check=True); res["archive_tar_xz_bytes"] = tar.stat().st_size
    return res


def sizes():
    tc = Path.home() / ".rustup/toolchains/1.97.1-x86_64-unknown-linux-gnu"; venv = ROOT / ".venv-dh"
    pip = subprocess.run([str(venv / "bin/python"), "-m", "pip", "freeze"], capture_output=True, text=True).stdout.split("\n")
    out = dict(rust_toolchain_bytes=du(tc), rust_toolchain_files=files(tc), rust_std_wasm32_bytes=du(tc / "lib/rustlib/wasm32-unknown-unknown"),
               python_venv_bytes=du(venv), python_venv_files=files(venv), python_packages=len([x for x in pip if x.strip()]),
               python_torch_in_venv=any(x.lower().startswith("torch") for x in pip),
               docker_available=shutil.which("docker") is not None, podman_available=shutil.which("podman") is not None,
               artifacts={c: {f: (ART / c / "A" / f).stat().st_size for f in ("c5", "c5k.wasm")} for c in sorted(os.listdir(ART))})
    return out


if __name__ == "__main__":
    res = dict(variants=variants(), archive=archive(), sizes=sizes())
    json.dump(res, open(OUT / "c5_archive.json", "w"), indent=1); print(json.dumps(res["archive"], indent=1)); print(json.dumps(res["sizes"], indent=1)[:1500])
