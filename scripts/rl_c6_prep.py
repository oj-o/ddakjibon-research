"""C6 of the Rust-as-language study (EXPERIMENT_RUST_LANG.md), route 1 (candle): PyTorch side.
Prepares the shared inputs and the PyTorch reference values. Nothing in data/nv or runs is changed (read only).

prep   : fold-0 test books of nv_models (same split, same encoding) -> WORK/test.{off,dat} (u32 ids);
         data/nv/ref_fold0_seed1.pt -> WORK/ref.safetensors (fp32; the tied output layer is token.weight);
         a fresh model (gt.init_small, seed 1, dropout 0, context 1024) -> WORK/init.safetensors;
         STEPS batches of 16 windows from nv_models.Books over the fold-0 training books -> WORK/batches.u32 (steps x 16 x 1025).
eval   : per-book BPC with gt.char_nll's windowing, fp32 (TF32 off) and bf16 autocast (as nv_models.bits).
train  : STEPS steps from init.safetensors on the saved batches, AdamW as nv_models.learn (lr 6e-4, warm 30, cosine,
         wd .01, clip 1), fp32, no autocast, dropout 0; loss per step and step times; run twice (determinism).
Writes data/rl/c6_torch.json. GPU memory capped at 20 GB (set_per_process_memory_fraction)."""
import hashlib, json, os, sys, time
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, "scripts")
import genre_transfer as gt
from dh_data import documents
from dh_neural import raw_texts
from train_char_lm import CharLM
import nv_models as NV
from safetensors.torch import save_file, load_file

WORK = Path(os.environ.get("C6_WORK", "/tmp/claude-1000/s/790160340990/scratchpad/c6")); WORK.mkdir(parents=True, exist_ok=True)
OUT = Path("data/rl/c6_torch.json"); DEV = "cuda"; CTX = 1024; STEPS = int(os.environ.get("C6_STEPS", "300")); BATCH = 16
torch.cuda.set_per_process_memory_fraction(20e9 / torch.cuda.get_device_properties(0).total_memory)
torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False; torch.set_float32_matmul_precision("highest")


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def setup():
    docs = documents(); exp = gt.Experiment(Path("data/transfer")); ids = [torch.tensor(exp.encode(t), dtype=torch.int32) for t in raw_texts(docs)]
    parts = NV.split(docs); types = sorted({d["type"] for d in docs}); return docs, exp, ids, parts, types


def model(exp, dropout=.1): return CharLM(**{**gt.base_config(exp, 384, 6, 6, dropout), "context": CTX})


def prep():
    docs, exp, ids, parts, types = setup(); test = parts[0]; train = [i for k, p in enumerate(parts) if k != 0 for i in p]
    off = np.zeros(len(test) + 1, np.int64); off[1:] = np.cumsum([len(ids[i]) for i in test])
    off.tofile(WORK / "test.off"); np.concatenate([ids[i].numpy().astype(np.uint32) for i in test]).tofile(WORK / "test.dat")
    sd = torch.load("data/nv/ref_fold0_seed1.pt", map_location="cpu", weights_only=True)
    save_file({k: v.float().contiguous() for k, v in sd.items() if k != "lm_head.weight"}, WORK / "ref.safetensors")
    torch.manual_seed(1); m = gt.init_small(model(exp, 0.0))
    save_file({k: v.float().contiguous().clone() for k, v in m.state_dict().items() if k != "lm_head.weight"}, WORK / "init.safetensors")
    data = NV.Books([[i for i in train if docs[i]["type"] == t] for t in types], ids, 1); NV.DEV = "cpu"
    xs = []
    for _ in range(STEPS):
        x, y = data.batch(BATCH); assert x.shape[1] == CTX; xs.append(torch.cat([x, y[:, -1:]], 1).numpy().astype(np.uint32))
    np.stack(xs).tofile(WORK / "batches.u32")
    meta = dict(test_books=[docs[i]["id"] for i in test], test_chars=int(off[-1]), vocab=len(exp.stoi), steps=STEPS, batch=BATCH, context=CTX,
                params=sum(p.numel() for p in m.parameters()), sha256={f: sha(WORK / f) for f in ("test.off", "test.dat", "ref.safetensors", "init.safetensors", "batches.u32")})
    json.dump(meta, open(WORK / "meta.json", "w"), ensure_ascii=False, indent=1); print(json.dumps({k: v for k, v in meta.items() if k != "test_books"}))


def load(exp, path, dropout=.1):
    m = model(exp, dropout); sd = load_file(path); sd["lm_head.weight"] = sd["token.weight"]; m.load_state_dict(sd); return m.to(DEV)


def books():
    off = np.fromfile(WORK / "test.off", np.int64); dat = np.fromfile(WORK / "test.dat", np.uint32).astype(np.int64)
    return [dat[off[k]:off[k + 1]] for k in range(len(off) - 1)]


def evaluate(out):
    exp = gt.Experiment(Path("data/transfer")); m = load(exp, WORK / "ref.safetensors"); meta = json.load(open(WORK / "meta.json")); bs = books(); res = {}
    for mode in ("fp32", "bf16"):
        torch.cuda.synchronize(); t0 = time.perf_counter(); v = []
        for b in bs:
            if mode == "bf16":
                with torch.autocast("cuda", torch.bfloat16): nll = gt.char_nll(m, b.tolist(), DEV, batch=48)
            else: nll = gt.char_nll(m, b.tolist(), DEV, batch=16)
            v.append(float((nll / gt.LN2).mean()))
        torch.cuda.synchronize(); res[mode] = dict(books=v, mean=float(np.mean(v)), seconds=time.perf_counter() - t0)
    rec = next(json.loads(l) for l in open("data/nv/models.jsonl") if json.loads(l)["key"] == ["ref", 0, 1])
    res["recorded_nv_models"] = [rec["books"][i]["bpc"] for i in meta["test_books"]]
    res["peak_gb"] = torch.cuda.max_memory_allocated() / 1e9; out["eval"] = res
    print("eval", res["fp32"]["mean"], res["bf16"]["mean"], res["fp32"]["seconds"], flush=True)


def train(out):
    exp = gt.Experiment(Path("data/transfer")); meta = json.load(open(WORK / "meta.json")); S, B = meta["steps"], meta["batch"]
    X = torch.from_numpy(np.fromfile(WORK / "batches.u32", np.uint32).astype(np.int64).reshape(S, B, CTX + 1))
    runs = []
    for run in range(2):
        torch.manual_seed(1); m = load(exp, WORK / "init.safetensors", 0.0); m.train()
        opt = torch.optim.AdamW(m.parameters(), lr=6e-4, weight_decay=.01, foreach=False, fused=False); lr, warm = 6e-4, 30
        losses, times, norms = [], [], []
        for k in range(S):
            for q in opt.param_groups: q["lr"] = lr * (min(1, (k + 1) / warm) if k < warm else .05 + .95 * .5 * (1 + np.cos(np.pi * (k - warm) / (S - warm))))
            torch.cuda.synchronize(); t0 = time.perf_counter()
            x = X[k].to(DEV); _, loss = m(x[:, :-1], x[:, 1:])
            opt.zero_grad(set_to_none=True); loss.backward(); n = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.); opt.step()
            losses.append(float(loss)); norms.append(float(n)); torch.cuda.synchronize(); times.append(time.perf_counter() - t0)
        h = hashlib.sha256(b"".join(p.detach().cpu().numpy().tobytes() for p in m.parameters())).hexdigest()
        runs.append(dict(loss=losses, grad_norm=norms, step_seconds=times, params_sha256=h, median_step=float(np.median(times[10:]))))
        print("train", run, losses[0], losses[-1], runs[-1]["median_step"], h[:12], flush=True)
    out["train"] = dict(runs=runs, identical_runs=runs[0]["loss"] == runs[1]["loss"] and runs[0]["params_sha256"] == runs[1]["params_sha256"],
                        peak_gb=torch.cuda.max_memory_allocated() / 1e9)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "prep": prep(); sys.exit()
    out = json.load(open(OUT)) if OUT.exists() else {}
    out.update(torch=torch.__version__, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0), meta=json.load(open(WORK / "meta.json")))
    if cmd in ("eval", "all"): evaluate(out)
    if cmd in ("train", "all"): train(out)
    json.dump(out, open(OUT, "w"), ensure_ascii=False)
