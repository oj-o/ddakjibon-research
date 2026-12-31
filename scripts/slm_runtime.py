"""Study ⑪ §41 (12-31): the merged SLM (scripts/slm_compile.py save) on the CPU in different compiled runtimes. Runs in .venv-compile
(CPU torch, transformers, optimum, ONNX Runtime, OpenVINO, llama.cpp tools), 8 threads.

  Variants  torch-bf16 (what the web page does, as reference), torch-fp32,
            ort-fp32 (ONNX export, ONNX Runtime), ort-int8 (dynamic int8 of that graph),
            ov-fp (OpenVINO IR, no weight compression), ov-int8 (8-bit weights, NNCF), ov-int4 (4-bit weights, symmetric, group 128)
            gguf-* (llama.cpp; see slm_runtime.py gguf)
  Measures  BPC on 5 test passages of 600 characters (bits of every token after the first / its characters; the same function for all
            variants), scoring time of one passage, greedy generation tokens/s (32 tokens after 200 characters), export time, files' size
Pre-registered (§41): a variant may replace the page's runtime if it is >= 1.5x faster on both scoring and generation and its BPC is
within 0.02 of torch-fp32. Rows: data/slm/runtime.jsonl (ignored) and runtime.json (tracked).
  slm_runtime.py run --model 2.1B|8B [--only v1,v2]      slm_runtime.py gguf --model ..."""
import os; [os.environ.setdefault(k, "8") for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS")]
import argparse, json, math, shutil, subprocess, sys, time
from pathlib import Path
import numpy as np

OUT = Path("data/slm"); M = Path("runs/slm/merged"); TH = 8
VARIANTS = ["torch-bf16", "torch-fp32", "ort-fp32", "ort-int8", "ov-fp", "ov-int8", "ov-int4"]


def put(row):
    row["at"] = time.strftime("%F %T"); print(json.dumps(row, ensure_ascii=False), flush=True)
    with open(OUT / "runtime.jsonl", "a", encoding="utf-8") as f: f.write(json.dumps(row, ensure_ascii=False) + "\n")
    (OUT / "runtime.json").write_text(json.dumps([json.loads(l) for l in open(OUT / "runtime.jsonl", encoding="utf-8")], ensure_ascii=False, indent=1), encoding="utf-8")


def passages():
    t = open("data/processed/test.txt", encoding="utf-8").read(); return [t[30000 + k * 20000:30600 + k * 20000] for k in range(5)]


def bits_per_char(logits, ids, tok):
    """logits [n, V] for ids [n]: bits of ids[1:] over the characters they spell."""
    x = logits[:-1].astype(np.float64); x -= x.max(-1, keepdims=True); lp = x - np.log(np.exp(x).sum(-1, keepdims=True))
    bits = -lp[np.arange(len(ids) - 1), ids[1:]].sum() / math.log(2); return bits / max(1, len(tok.decode(ids[1:])))


def du(p): p = Path(p); return round(sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / 1e9, 2) if p.exists() else None


def hd(m):
    """optimum (ORT) takes the KV head size as hidden/heads for Llama; Kanana 2.1B sets head_dim 128 (1792/24 is not whole): use the config's."""
    h = getattr(m.config, "head_dim", None)
    if h:
        for k in ("embed_size_per_head", "qk_head_dim", "v_head_dim"): setattr(m, k, h)
    return m


def build(v, src, tok):
    import torch
    t0 = time.time(); out = M / f"{src.name.replace('-hf', '')}-{v}"
    if v.startswith("torch"):
        from transformers import AutoModelForCausalLM
        m = AutoModelForCausalLM.from_pretrained(src, dtype=torch.bfloat16 if v == "torch-bf16" else torch.float32).eval(); return m, None, round(time.time() - t0, 1)
    if v.startswith("ort"):
        from optimum.onnxruntime import ORTModelForCausalLM
        import onnxruntime as ort
        so = ort.SessionOptions(); so.intra_op_num_threads = TH; so.inter_op_num_threads = 1
        fp = M / f"{src.name.replace('-hf', '')}-ort-fp32"
        if not (fp / "model.onnx").exists(): ORTModelForCausalLM.from_pretrained(src, export=True, use_cache=True).save_pretrained(fp); tok.save_pretrained(fp)
        if v == "ort-int8":
            if not (out / "model_quantized.onnx").exists():
                shutil.rmtree(out, ignore_errors=True)
                from optimum.onnxruntime import ORTQuantizer
                from optimum.onnxruntime.configuration import AutoQuantizationConfig
                q = ORTQuantizer.from_pretrained(fp, file_name="model.onnx"); q.quantize(save_dir=out, quantization_config=AutoQuantizationConfig.avx2(is_static=False, per_channel=True), use_external_data_format=True)
                for f in fp.iterdir():
                    if f.suffix in (".json", ".txt", ".jinja") and not (out / f.name).exists(): shutil.copy(f, out / f.name)
            m = ORTModelForCausalLM.from_pretrained(out, file_name="model_quantized.onnx", session_options=so, use_cache=True); return hd(m), out, round(time.time() - t0, 1)
        m = ORTModelForCausalLM.from_pretrained(fp, session_options=so, use_cache=True); return hd(m), fp, round(time.time() - t0, 1)
    if v.startswith("ov"):
        from optimum.intel import OVModelForCausalLM, OVWeightQuantizationConfig
        cfg = {"ov-fp": dict(load_in_8bit=False), "ov-int8": dict(load_in_8bit=True), "ov-int4": dict(quantization_config=OVWeightQuantizationConfig(bits=4, sym=True, group_size=128, ratio=1.0))}[v]
        if not (out / "openvino_model.xml").exists():
            shutil.rmtree(out, ignore_errors=True); OVModelForCausalLM.from_pretrained(src, export=True, **cfg).save_pretrained(out); tok.save_pretrained(out)
        m = OVModelForCausalLM.from_pretrained(out, ov_config={"INFERENCE_NUM_THREADS": str(TH), "PERFORMANCE_HINT": "LATENCY"}); return m, out, round(time.time() - t0, 1)
    raise ValueError(v)


def patch():
    """transformers 5 checks hidden_size % heads for Llama; Kanana 2.1B (1792 / 24, head_dim 128) fails it: the same patch as the package."""
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent)); from ddakjibon_slm.model import _patch_llama; _patch_llama()
    except Exception: pass


def run(a):
    import torch; torch.set_num_threads(TH); patch()
    from transformers import AutoTokenizer
    src = M / f"{a.model}-hf"; tok = AutoTokenizer.from_pretrained(src); P = passages()
    for v in (a.only.split(",") if a.only else VARIANTS):
        row = dict(mode="run", model=a.model, variant=v, threads=TH)
        try:
            m, folder, row["build_s"] = build(v, src, tok); row["files_gb"] = du(folder) if folder else None; b, secs = [], []
            for p in P:
                ids = tok(p, add_special_tokens=False, return_tensors="pt").input_ids; t0 = time.time()
                with torch.inference_mode(): lg = m(input_ids=ids, attention_mask=torch.ones_like(ids)).logits[0]
                secs.append(time.time() - t0); b.append(bits_per_char(lg.float().numpy(), ids[0].tolist(), tok))
            x = tok(P[0][:200], add_special_tokens=False, return_tensors="pt").input_ids; m.generate(x, attention_mask=torch.ones_like(x), max_new_tokens=4, do_sample=False)
            t0 = time.time(); y = m.generate(x, attention_mask=torch.ones_like(x), max_new_tokens=32, min_new_tokens=32, do_sample=False); g = time.time() - t0
            row.update(bpc=round(float(np.mean(b)), 4), bpc_each=[round(float(z), 4) for z in b], score600_s=round(float(np.median(secs[1:])), 2), gen_tok_s=round(32 / g, 2),
                       sample=tok.decode(y[0, x.shape[1]:])[:60], status="ok")
            del m
        except Exception as e: row.update(status="error", error=f"{type(e).__name__}: {e}"[:300])
        put(row)


def gguf(a):
    """llama.cpp: build (CPU, native), convert the merged folder to GGUF (f16), quantize (Q8_0, Q4_K_M); speed with llama-bench and BPC
    with llama-perplexity's token log-likelihoods over the same 5 passages (converted to bits per character)."""
    root = Path("runs/tools/llama.cpp"); py = sys.executable; cm = str(Path(sys.executable).parent / "cmake"); src = M / f"{a.model}-hf"; base = M / f"{a.model}-gguf"
    row = dict(mode="gguf", model=a.model)
    try:
        if not root.exists(): subprocess.run(["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp", str(root)], check=True)
        if not (root / "build/bin/llama-bench").exists():
            subprocess.run([cm, "-S", str(root), "-B", str(root / "build"), "-DGGML_NATIVE=ON", "-DLLAMA_CURL=OFF", "-DCMAKE_BUILD_TYPE=Release"], check=True)
            subprocess.run([cm, "--build", str(root / "build"), "-j", str(TH), "--target", "llama-bench", "llama-quantize", "llama-perplexity", "llama-cli"], check=True)
        base.mkdir(parents=True, exist_ok=True); f16 = base / "f16.gguf"
        if not f16.exists():
            t0 = time.time(); r = subprocess.run([py, str(root / "convert_hf_to_gguf.py"), str(src), "--outtype", "f16", "--outfile", str(f16)], capture_output=True, text=True)
            if r.returncode: raise RuntimeError("convert: " + r.stderr[-400:])
            row["convert_s"] = round(time.time() - t0)
        for q in ("Q8_0", "Q4_K_M"):
            f = base / f"{q}.gguf"
            if not f.exists(): subprocess.run([str(root / "build/bin/llama-quantize"), str(f16), str(f), q, str(TH)], check=True, capture_output=True)
        txt = base / "passages.txt"; P = passages(); txt.write_text("\n\n".join(P), encoding="utf-8")
        for q in ("f16", "Q8_0", "Q4_K_M"):
            f = base / f"{q}.gguf"; r2 = dict(mode="gguf", model=a.model, variant=f"gguf-{q}", files_gb=round(f.stat().st_size / 1e9, 2), threads=TH)
            b = subprocess.run([str(root / "build/bin/llama-bench"), "-m", str(f), "-t", str(TH), "-p", "512", "-n", "32", "-o", "json"], capture_output=True, text=True)
            try:
                for e in json.loads(b.stdout):
                    if e.get("n_prompt"): r2["prompt512_tok_s"] = round(e["avg_ts"], 1); r2["score600_s_est"] = round(512 / e["avg_ts"] * 1.07, 2)
                    if e.get("n_gen"): r2["gen_tok_s"] = round(e["avg_ts"], 2)
            except Exception: r2["bench_error"] = b.stderr[-300:]
            p = subprocess.run([str(root / "build/bin/llama-perplexity"), "-m", str(f), "-f", str(txt), "-t", str(TH), "-c", "512", "-b", "512"], capture_output=True, text=True)
            mm = [l for l in (p.stdout + p.stderr).splitlines() if "Final estimate: PPL" in l]
            if mm:   # PPL over tokens of the scored halves -> bits per character with the tokenizer's tokens per character on these passages
                ppl = float(mm[-1].split("=")[1].split()[0]); from transformers import AutoTokenizer
                tok = AutoTokenizer.from_pretrained(src); tpc = np.mean([len(tok(x, add_special_tokens=False).input_ids) / len(x) for x in P])
                r2.update(ppl=round(ppl, 3), bpc_est=round(math.log2(ppl) * tpc, 4), note="llama-perplexity scores the second half of each 512-token window: not the same tokens as run's BPC")
            else: r2["ppl_error"] = (p.stdout + p.stderr)[-300:]
            put(r2)
        return
    except Exception as e: row.update(status="error", error=f"{type(e).__name__}: {e}"[:400])
    put(row)


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("mode", choices=["run", "gguf"]); p.add_argument("--model", default="2.1B"); p.add_argument("--only", default=""); a = p.parse_args()
    {"run": run, "gguf": gguf}[a.mode](a)
