"""Study ⑪, 12-31 (EXPERIMENT_SLM.md §35): the compute side of the model choices, measured.

  slm_compute.py logs     from data/slm/select.jsonl: GPU hours per run, tokens per character by representation, hours to the best
                          checkpoint, and BPC gained per extra GPU hour for each lever (model size, data, rank, passes, outside text)
  slm_compute.py cpu      CPU (8 threads): the 2.1B and 8B adaptation in fp32 and bf16: load time, memory, scoring 600 characters,
                          generating 64 tokens
  slm_compute.py gpu      GPU, inside the 20 GB budget (run from the queue): for 2.1B and 8B, a LoRA training step (micro-batch 1/4/16 of
                          512 tokens, with and without gradient checkpointing) and inference (bf16 / 8-bit / 4-bit: prefill 512 and 2048
                          tokens, 64 generated tokens); then a 31B-class model (gemma-4-31B-it, read from the local cache) in 4 bit:
                          load, forward 512 tokens, one QLoRA step
Each mode appends rows to data/slm/compute.jsonl ({"mode", "name", ...}); an out-of-memory is a result (status "oom")."""
import os; [os.environ.setdefault(k, "8") for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS")]
import gc, json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # the ddakjibon_slm package at the repository root

OUT = Path("data/slm/compute.jsonl"); LIMIT = 20e9
SLM8, SLM21 = "runs/slm/public", "runs/slm/compute_21b"           # 2.1B: the A2-kanana-base run (R3, r16) in the same folder layout
TEXT = lambda n: open("data/processed/test.txt", encoding="utf-8").read()[30000:30000 + n]


def put(row):
    row["at"] = time.strftime("%F %T"); OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "a", encoding="utf-8") as f: f.write(json.dumps(row, ensure_ascii=False) + "\n")
    rows = [json.loads(l) for l in open(OUT, encoding="utf-8")]                  # data/slm/compute.json: the same rows, kept in git
    OUT.with_suffix(".json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(row, ensure_ascii=False), flush=True)


def prep21():
    p = Path(SLM21)
    if (p / "card.json").exists(): return
    p.mkdir(parents=True, exist_ok=True); v = json.loads(Path("data/slm/vocab_kanana-2.1b-base.json").read_text(encoding="utf-8"))
    (p / "card.json").write_text(json.dumps(dict(config=dict(model="kanana-2.1b-base", rep="R3", r=16), snapshot=None, new_chars=v["chars"]), ensure_ascii=False), encoding="utf-8")
    (p / "adapter.pt").symlink_to(Path("runs/slm/A2-kanana-base.pt").resolve())


# ------------------------------------------------------------------ logs
def logs():
    R = {}
    for l in open("data/slm/select.jsonl", encoding="utf-8"):
        r = json.loads(l)
        if r.get("status") == "done" and not r.get("smoke"): R[r["key"]] = r
    h = lambda k: R[k]["seconds"] / 3600
    for k in ("A1-R1", "A1-R2", "A1-R3"):
        r = R[k]; put(dict(mode="logs", name=f"rep {r['config']['rep']}", tokens_per_char=r["tokens_per_char"], train_tokens=r["train_tokens"], train_h=round(r["train_seconds"] / 3600, 3), bpc=r["bpc_mean"]))
    for m in ("kanana-8b-instruct", "kanana-2.1b-base"):
        rs = [r for r in R.values() if r["config"]["model"] == m and r["config"].get("data", 1.) == 1. and not r["config"].get("ext") and r["config"].get("passes", 4) == 4]
        share = sorted(r["best_step"] / r["steps"] for r in rs)
        put(dict(mode="logs", name=f"to best checkpoint {m}", runs=len(rs), best_share_median=round(share[len(share) // 2], 2), best_share_range=[round(share[0], 2), round(share[-1], 2)],
                 run_h_median=round(sorted(r["seconds"] for r in rs)[len(rs) // 2] / 3600, 2), micro_batches=sorted({r.get("micro_batches") for r in rs})))
    # levers: (name, cheaper arm, dearer arm); gain = BPC drop, cost = extra GPU hours of one run
    L = [("model 2.1B base -> 8B instruct", "A2-kanana-base", "A2-kanana8b"), ("data 50% -> 100% (8B)", "F3-8b-d50", "A2-kanana8b"),
         ("data 50% -> 100% (2.1B)", "F3-21b-d50", "A2-kanana-base"), ("rank 16 -> 64 (2.1B base)", "A2-kanana-base", "X-base-r64"),
         ("rank 16 -> 64 (8B)", "A2-kanana8b", "A3-r64"), ("4 -> 6 passes (2.1B, lr 1e-4)", "F7-21b-lr1e4-s1", "F8-21b-lr1e4-p6-s1"),
         ("outside text 3x (2.1B)", "F3-21b-d100-s2", "F9-21b-ext3-s2"), ("outside text 1x (8B)", "F3-8b-d100-s2", "F9-8b-ext1-s2"),
         ("representation R1 -> R3 (2.1B instruct)", "A1-R1", "A1-R3")]
    for n, a, b in L:
        gain, cost = R[a]["bpc_mean"] - R[b]["bpc_mean"], h(b) - h(a)
        put(dict(mode="logs", name=f"lever {n}", gain_bits=round(gain, 4), extra_gpu_h=round(cost, 2), bits_per_gpu_h=round(gain / cost, 4) if cost > .05 else None, from_=a, to=b))
    put(dict(mode="logs", name="all study runs", gpu_h=round(sum(r["seconds"] for r in R.values()) / 3600, 1), runs=len(R)))


# ------------------------------------------------------------------ CPU
def rss_gb():
    for l in open("/proc/self/status"):
        if l.startswith("VmRSS"): return round(int(l.split()[1]) / 1e6, 1)


def cpu():
    import torch; from ddakjibon_slm import load
    torch.set_num_threads(8); prep21(); t = TEXT(600)
    for folder, name in ((SLM21, "2.1B"), (SLM8, "8B")):
        for dt in (torch.float32, torch.bfloat16):
            gc.collect(); t0 = time.time(); slm = load(folder, device="cpu", dtype=dt); lt = time.time() - t0
            slm.surprisal(t[:50]); t0 = time.time(); slm.surprisal(t); sc = time.time() - t0
            x = torch.tensor([slm.rep.encode(t[-300:])])
            with torch.inference_mode():
                t0 = time.time(); slm.net.generate(x, attention_mask=torch.ones_like(x), max_new_tokens=64, min_new_tokens=64, do_sample=False, pad_token_id=slm.tok.eos_token_id); g = time.time() - t0
            put(dict(mode="cpu", name=f"{name} {str(dt).split('.')[-1]}", threads=8, load_s=round(lt, 1), rss_gb=rss_gb(), score600_s=round(sc, 2), gen64_s=round(g, 1), gen_tok_s=round(64 / g, 2)))
            del slm; gc.collect()


# ------------------------------------------------------------------ GPU
def gpu():
    import torch; from ddakjibon_slm import load
    torch.cuda.set_per_process_memory_fraction(min(1., LIMIT / torch.cuda.get_device_properties(0).total_memory)); prep21()
    text = open("data/processed/test.txt", encoding="utf-8").read()[:400000]

    def peak(): return round(torch.cuda.max_memory_allocated() / 1e9, 2)

    for folder, name in ((SLM21, "2.1B"), (SLM8, "8B")):
        # training steps (bf16 base, LoRA + new rows trainable), batch of 16 x 512 tokens split in micro-batches
        slm = load(folder, device="cuda"); net = slm.net; ids = torch.tensor(slm.rep.encode(text))
        for n, p in net.named_parameters(): p.requires_grad_(n.endswith((".a", ".b", ".new")))
        opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=1e-5)
        x16 = torch.stack([ids[i * 512:(i + 1) * 512] for i in range(16)]).cuda()
        for ckpt in (True, False):
            if ckpt: net.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False}); net.config.use_cache = False
            else: net.gradient_checkpointing_disable()
            net.train()
            for micro in (16, 4, 1):
                torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); row = dict(mode="gpu", name=f"{name} train", ckpt=ckpt, micro_batches=micro, seq=512, batch=16)
                try:
                    for rep in range(3):                       # the first step warms up; the last two are timed
                        if rep == 1: torch.cuda.synchronize(); t0 = time.time()
                        for xs in x16.chunk(micro):
                            with torch.autocast("cuda", torch.bfloat16): (net(input_ids=xs, labels=xs).loss / micro).backward()
                        opt.step(); opt.zero_grad(set_to_none=True)
                    torch.cuda.synchronize(); s = (time.time() - t0) / 2; row.update(status="ok", step_s=round(s, 3), tokens_s=round(16 * 512 / s), peak_gb=peak())
                except torch.cuda.OutOfMemoryError: row.update(status="oom")
                except Exception as e: row.update(status="error", error=f"{type(e).__name__}: {e}"[:200])
                opt.zero_grad(set_to_none=True); gc.collect(); torch.cuda.empty_cache(); put(row)
        net.gradient_checkpointing_disable(); net.eval(); del opt, slm, net; gc.collect(); torch.cuda.empty_cache()
        # inference by precision
        for q in (None, "8bit", "4bit"):
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); row = dict(mode="gpu", name=f"{name} infer", precision=q or "bf16")
            try:
                t0 = time.time(); slm = load(folder, device="cuda", quant=q); row["load_s"] = round(time.time() - t0, 1); row["weights_gb"] = peak(); ids = slm.rep.encode(text)
                with torch.inference_mode():
                    for L in (512, 2048):
                        x = torch.tensor([ids[:L]], device="cuda"); slm.net(input_ids=x); torch.cuda.synchronize(); t0 = time.time(); slm.net(input_ids=x); torch.cuda.synchronize()
                        row[f"prefill{L}_tok_s"] = round(L / (time.time() - t0))
                    x = torch.tensor([ids[:300]], device="cuda"); torch.cuda.synchronize(); t0 = time.time()
                    slm.net.generate(x, attention_mask=torch.ones_like(x), max_new_tokens=64, min_new_tokens=64, do_sample=False, pad_token_id=slm.tok.eos_token_id); torch.cuda.synchronize()
                    row["gen_tok_s"] = round(64 / (time.time() - t0), 1)
                row["bpc600"] = round(slm.bpc(text[30000:30600]), 4); row.update(status="ok", peak_gb=peak()); del slm
            except torch.cuda.OutOfMemoryError: row.update(status="oom")
            except Exception as e: row.update(status="error", error=f"{type(e).__name__}: {e}"[:200])
            gc.collect(); torch.cuda.empty_cache(); put(row)
    # a 31B-class model in 4 bit (QLoRA): can it be adapted inside 20 GB?
    big()


def big():
    import torch, torch.nn as nn
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from ddakjibon_slm.model import Lora
    src = next((Path.home() / ".cache/huggingface/hub/models--google--gemma-4-31B-it/snapshots").iterdir())
    row = dict(mode="gpu", name="31B-class 4-bit QLoRA", model="google/gemma-4-31B-it (local cache)", seq=512); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    try:
        tok = AutoTokenizer.from_pretrained(src); t0 = time.time()
        net = AutoModelForCausalLM.from_pretrained(src, dtype=torch.bfloat16, device_map={"": 0},
                                                   quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True))
        row.update(load_s=round(time.time() - t0), weights_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2), params_b=round(sum(p.numel() for p in net.parameters()) / 1e9, 1))
        ids = tok(open("data/processed/test.txt", encoding="utf-8").read()[30000:31500], add_special_tokens=False, return_tensors="pt").input_ids[:, :512].cuda()
        with torch.inference_mode():
            net(input_ids=ids); torch.cuda.synchronize(); t0 = time.time(); net(input_ids=ids); torch.cuda.synchronize(); row["prefill512_tok_s"] = round(ids.shape[1] / (time.time() - t0))
        for p in net.parameters(): p.requires_grad_(False)
        n = 0
        for m in list(net.modules()):
            for k, c in list(m.named_children()):
                if k in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj") and hasattr(c, "in_features"): setattr(m, k, Lora(c, 16)); n += 1
        net.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False}); net.config.use_cache = False; net.train()
        opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=1e-5); row["lora_modules"] = n
        for rep in range(3):
            if rep == 1: torch.cuda.synchronize(); t0 = time.time()
            with torch.autocast("cuda", torch.bfloat16): net(input_ids=ids, labels=ids).loss.backward()
            opt.step(); opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize(); s = (time.time() - t0) / 2
        row.update(status="ok", step_s_1x512=round(s, 2), tokens_s=round(512 / s), peak_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2))
    except torch.cuda.OutOfMemoryError: row.update(status="oom", peak_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2))
    except Exception as e: row.update(status="error", error=f"{type(e).__name__}: {e}"[:300])
    put(row)


def quant():
    """§35 again after installing accelerate (12-31): inference in 8 and 4 bit; 8B training steps with a 4-bit base (QLoRA) and with bf16 at
    8 micro-batches (not in the first bench); then the 31B-class QLoRA step."""
    import torch; from ddakjibon_slm import load
    torch.cuda.set_per_process_memory_fraction(min(1., LIMIT / torch.cuda.get_device_properties(0).total_memory)); prep21()
    text = open("data/processed/test.txt", encoding="utf-8").read()[:400000]
    def peak(): return round(torch.cuda.max_memory_allocated() / 1e9, 2)
    for folder, name in ((SLM21, "2.1B"), (SLM8, "8B")):
        for q in ("8bit", "4bit"):
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); row = dict(mode="gpu", name=f"{name} infer", precision=q)
            try:
                t0 = time.time(); slm = load(folder, device="cuda", quant=q); row["load_s"] = round(time.time() - t0, 1); row["weights_gb"] = peak(); ids = slm.rep.encode(text)
                with torch.inference_mode():
                    for L in (512, 2048):
                        x = torch.tensor([ids[:L]], device="cuda"); slm.net(input_ids=x); torch.cuda.synchronize(); t0 = time.time(); slm.net(input_ids=x); torch.cuda.synchronize()
                        row[f"prefill{L}_tok_s"] = round(L / (time.time() - t0))
                    x = torch.tensor([ids[:300]], device="cuda"); torch.cuda.synchronize(); t0 = time.time()
                    slm.net.generate(x, attention_mask=torch.ones_like(x), max_new_tokens=64, min_new_tokens=64, do_sample=False, pad_token_id=slm.tok.eos_token_id); torch.cuda.synchronize()
                    row["gen_tok_s"] = round(64 / (time.time() - t0), 1)
                row["bpc600"] = round(slm.bpc(text[30000:30600]), 4); row.update(status="ok", peak_gb=peak()); del slm
            except torch.cuda.OutOfMemoryError: row.update(status="oom")
            except Exception as e: row.update(status="error", error=f"{type(e).__name__}: {e}"[:200])
            gc.collect(); torch.cuda.empty_cache(); put(row)
    for q, grid in ((None, ((True, 8),)), ("4bit", ((True, 16), (True, 8), (True, 4), (False, 16), (False, 8), (False, 4)))):
        slm = load(SLM8, device="cuda", quant=q); net = slm.net; ids = torch.tensor(slm.rep.encode(text))
        for n, p in net.named_parameters(): p.requires_grad_(n.endswith((".a", ".b", ".new")))
        opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=1e-5); x16 = torch.stack([ids[i * 512:(i + 1) * 512] for i in range(16)]).cuda()
        for ckpt, micro in grid:
            if ckpt: net.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False}); net.config.use_cache = False
            else: net.gradient_checkpointing_disable()
            net.train(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); row = dict(mode="gpu", name="8B train", base=q or "bf16", ckpt=ckpt, micro_batches=micro, seq=512, batch=16)
            try:
                for rep in range(3):
                    if rep == 1: torch.cuda.synchronize(); t0 = time.time()
                    for xs in x16.chunk(micro):
                        with torch.autocast("cuda", torch.bfloat16): (net(input_ids=xs, labels=xs).loss / micro).backward()
                    opt.step(); opt.zero_grad(set_to_none=True)
                torch.cuda.synchronize(); s = (time.time() - t0) / 2; row.update(status="ok", step_s=round(s, 3), tokens_s=round(16 * 512 / s), peak_gb=peak())
            except torch.cuda.OutOfMemoryError: row.update(status="oom")
            except Exception as e: row.update(status="error", error=f"{type(e).__name__}: {e}"[:200])
            opt.zero_grad(set_to_none=True); gc.collect(); torch.cuda.empty_cache(); put(row)
        net.gradient_checkpointing_disable(); del opt, slm, net; gc.collect(); torch.cuda.empty_cache()
    big()


if __name__ == "__main__":
    {"logs": logs, "cpu": cpu, "gpu": gpu, "big": big, "quant": quant}[sys.argv[1]]()
