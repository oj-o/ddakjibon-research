"""Study ⑪ §40 (12-31): can the SLM be built and run in compiled form? The adapter (LoRA + new character rows) is merged into a plain
Llama model first (W' = W + 2·(A·B)ᵀ; embedding and output = old rows ++ new rows), so any compiler that takes a Llama graph can take it.
Merged weights stay under runs/ (never published, as the adapter itself).

  check  [--model 2.1B|8B] [--device cpu|cuda]  merge, then: BPC of the merged model against the adapter model (must agree within 1e-3),
         eager against torch.compile (Inductor) scoring time on 600 / 2000 characters, compile time, and greedy output equality
  aoti   [--model ...] [--device ...]           torch.export + AOTInductor: the forward pass as one compiled package (.pt2); load and score
Rows: data/slm/compile.jsonl (ignored) and data/slm/compile.json (tracked)."""
import os, sys; [os.environ.setdefault(k, "8") for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS")]
import argparse, gc, json, time
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent.parent), str(Path(__file__).resolve().parent)]
OUT = Path("data/slm"); FOLD = {"2.1B": "runs/slm/compute_21b", "8B": "runs/slm/public"}; MERGED = Path("runs/slm/merged")


def put(row):
    row["at"] = time.strftime("%F %T"); print(json.dumps(row, ensure_ascii=False), flush=True)
    with open(OUT / "compile.jsonl", "a", encoding="utf-8") as f: f.write(json.dumps(row, ensure_ascii=False) + "\n")
    (OUT / "compile.json").write_text(json.dumps([json.loads(l) for l in open(OUT / "compile.jsonl", encoding="utf-8")], ensure_ascii=False, indent=1), encoding="utf-8")


def merge(slm):
    """Fold the adapter into plain modules, in place: Lora -> nn.Linear with W + 2·(A·B)ᵀ; NewRowsEmb/Head -> nn.Embedding / nn.Linear."""
    import torch, torch.nn as nn
    from ddakjibon_slm.model import Lora
    net = slm.net
    with torch.no_grad():
        for m in list(net.modules()):
            for k, c in list(m.named_children()):
                if isinstance(c, Lora):
                    lin = c.inner; lin.weight += (2 * (c.a.float() @ c.b.float())).T.to(lin.weight.dtype); setattr(m, k, lin)
        E, H = net.get_input_embeddings(), net.get_output_embeddings(); dt = E.old.dtype
        emb = nn.Embedding(E.old.shape[0] + E.new.shape[0], E.old.shape[1], device=E.old.device, dtype=dt); emb.weight.copy_(torch.cat([E.old, E.new.to(dt)]))
        head = nn.Linear(H.old.shape[1], H.old.shape[0] + H.new.shape[0], bias=False, device=H.old.device, dtype=dt); head.weight.copy_(torch.cat([H.old, H.new.to(dt)]))
        net.set_input_embeddings(emb); net.set_output_embeddings(head); net.config.vocab_size = emb.weight.shape[0]
    return slm


def timed(f, n=2):
    import torch
    out = None; best = 1e9
    for _ in range(n):
        if torch.cuda.is_available(): torch.cuda.synchronize()
        t0 = time.time(); out = f()
        if torch.cuda.is_available(): torch.cuda.synchronize()
        best = min(best, time.time() - t0)
    return out, best


def check(a):
    import torch; from ddakjibon_slm import load
    dt = torch.float32 if a.dtype == "fp32" else torch.bfloat16
    if a.device == "cuda": torch.cuda.set_per_process_memory_fraction(min(1., 20e9 / torch.cuda.get_device_properties(0).total_memory))
    text = open("data/processed/test.txt", encoding="utf-8").read()[30000:32000]
    s = load(FOLD[a.model], device=a.device, dtype=dt); ref = {L: s.bpc(text[:L]) for L in (600, 2000)}
    x = torch.tensor([s.rep.encode(text[:200])], device=a.device)
    with torch.inference_mode(): g_ref = s.net.generate(x, attention_mask=torch.ones_like(x), max_new_tokens=24, do_sample=False, pad_token_id=s.tok.eos_token_id)[0].tolist()
    merge(s); row = dict(mode="check", model=a.model, device=a.device, dtype=a.dtype)
    row["merged_bpc_diff"] = {L: round(s.bpc(text[:L]) - ref[L], 5) for L in ref}
    with torch.inference_mode(): g_m = s.net.generate(x, attention_mask=torch.ones_like(x), max_new_tokens=24, do_sample=False, pad_token_id=s.tok.eos_token_id)[0].tolist()
    row["merged_same_greedy"] = g_m == g_ref
    for L in (600, 2000): _, row[f"eager_score{L}_s"] = timed(lambda: s.bpc(text[:L]))
    t0 = time.time(); s.net.forward = torch.compile(s.net.forward, dynamic=True); s.bpc(text[:600]); row["compile_first_call_s"] = round(time.time() - t0, 1)
    for L in (600, 2000): b, row[f"compiled_score{L}_s"] = timed(lambda: s.bpc(text[:L])); row[f"compiled_bpc{L}_diff"] = round(b - ref[L], 5)
    for k in list(row):
        if k.endswith("_s") and isinstance(row[k], float): row[k] = round(row[k], 2)
    put(row)


def aoti(a):
    import torch; from ddakjibon_slm import load
    if a.device == "cuda": torch.cuda.set_per_process_memory_fraction(min(1., 20e9 / torch.cuda.get_device_properties(0).total_memory))
    text = open("data/processed/test.txt", encoding="utf-8").read()[30000:30600]
    s = merge(load(FOLD[a.model], device=a.device, dtype=torch.bfloat16)); ids = s.rep.encode(text); x = torch.tensor([ids], device=a.device); row = dict(mode="aoti", model=a.model, device=a.device)

    class F(torch.nn.Module):          # logits only: the graph AOTInductor compiles
        def __init__(self, net): super().__init__(); self.net = net
        def forward(self, ids): return self.net(input_ids=ids, use_cache=False).logits
    try:
        f = F(s.net).eval(); seq = torch.export.Dim("seq", min=2, max=4096)
        t0 = time.time(); ep = torch.export.export(f, (x,), dynamic_shapes={"ids": {1: seq}}); row["export_s"] = round(time.time() - t0, 1)
        MERGED.mkdir(parents=True, exist_ok=True); pkg = MERGED / f"{a.model}-{a.device}.pt2"
        t0 = time.time(); torch._inductor.aoti_compile_and_package(ep, package_path=str(pkg)); row["compile_s"] = round(time.time() - t0, 1); row["package_mb"] = round(pkg.stat().st_size / 1e6)
        run = torch._inductor.aoti_load_package(str(pkg))
        with torch.inference_mode():
            ref = f(x).float(); out, sec = timed(lambda: run(x)); _, sec_e = timed(lambda: f(x))
        row.update(max_logit_diff=round(float((out.float() - ref).abs().max()), 4), aoti_forward600_s=round(sec, 2), eager_forward600_s=round(sec_e, 2), status="ok")
    except Exception as e: row.update(status="error", error=f"{type(e).__name__}: {e}"[:300])
    put(row)


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("mode", choices=["check", "aoti"]); p.add_argument("--model", default="2.1B"); p.add_argument("--device", default="cpu"); p.add_argument("--dtype", default="bf16"); a = p.parse_args()
    {"check": check, "aoti": aoti}[a.mode](a)
