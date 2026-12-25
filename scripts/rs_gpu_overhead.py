"""Rust study, step 1b (RESULTS_RUST.md): host-side (Python) cost of one training step of nv_models, measured on the CPU with the GPU hidden.
A Rust ML stack (tch-rs, candle, burn) runs the same CUDA kernels; it can only remove this host-side part, and only where the GPU waits for it.
1. Books.batch(16): the data pipeline of one step, with the real books.  2. One step of the same CharLM (384 wide, 6 layers) on a 1 x 8 input:
almost no arithmetic, so the time is the dispatch overhead of the ~ops of forward, backward, clipping and AdamW.  3. The GPU step time from data/nv/models.log."""
import os, sys, json, re, time, statistics
os.environ["CUDA_VISIBLE_DEVICES"] = ""; os.environ["OMP_NUM_THREADS"] = "1"
sys.path.insert(0, "scripts")
import numpy as np, torch
torch.set_num_threads(1)
from pathlib import Path
import genre_transfer as gt, nv_models as NV
from dh_data import documents
from dh_neural import raw_texts
from train_char_lm import CharLM

NV.DEV = "cpu"
docs = documents(); exp = gt.Experiment(Path("data/transfer")); ids = [torch.tensor(exp.encode(t), dtype=torch.int32) for t in raw_texts(docs)]
types = sorted({d["type"] for d in docs}); data = NV.Books([[i for i in range(len(docs)) if docs[i]["type"] == t] for t in types], ids, 1)
def med(f, n):
    t = []
    for _ in range(n): a = time.perf_counter(); f(); t.append(time.perf_counter() - a)
    return statistics.median(t)
batch = med(lambda: data.batch(16), 200)
model = CharLM(**{**gt.base_config(exp, 384, 6, 6, .1), "context": NV.CTX}); opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=.01)
x = torch.randint(0, len(exp.stoi), (1, 8)); model.train()
def step():
    _, loss = model(x, x); opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.); opt.step()
def fb():
    _, loss = model(x, x); opt.zero_grad(set_to_none=True); loss.backward()
for _ in range(5): step()
tiny = med(step, 50); tiny_fb = med(fb, 50)
with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof2: fb()
ops_fb = sum(e.count for e in prof2.key_averages() if e.key.startswith("aten::"))
one = torch.ones(1); per_op = med(lambda: [one.add(1.0) for _ in range(1000)], 20) / 1000
with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof: step()
ops = sum(e.count for e in prof.key_averages() if e.key.startswith("aten::"))
# GPU step time: one fold = 4000 reference steps (when not cached) + 32 arms x 1600 + about 61 test books x 2 x 160, plus evaluation
log = [int(m) for m in re.findall(r"fold \d (\d+)s", open("data/nv/models.log").read())]; steps = 4000 + 32 * 1600 + 61 * 2 * 160
out = dict(params=sum(p.numel() for p in model.parameters()), batch16_ms=round(batch * 1e3, 3), tiny_step_ms_cpu_adamw=round(tiny * 1e3, 3), aten_ops_per_step_cpu_adamw=ops, tiny_fwd_bwd_ms=round(tiny_fb * 1e3, 3), aten_ops_fwd_bwd=ops_fb, python_op_dispatch_us=round(per_op * 1e6, 2), dispatch_floor_fwd_bwd_ms=round(ops_fb * per_op * 1e3, 2), fold_seconds_median=statistics.median(log), steps_per_fold_approx=steps,
           gpu_step_ms_upper=round(statistics.median(log) / steps * 1e3, 2))
out["host_share_if_serial"] = round((out["batch16_ms"] + out["dispatch_floor_fwd_bwd_ms"]) / out["gpu_step_ms_upper"], 3)
out["note_cpu_adamw"] = "CPU의 AdamW는 매개변수마다 연산을 따로 부른다(GPU에서는 fused=True로 몇 개). 그래서 tiny_step은 실제 산술이 섞인 위쪽 한계일 뿐이다."
out["note"] = "host_share_if_serial: 데이터+디스패치(연산 수 x 연산 하나 부르는 시간)를 GPU 한 걸음 시간으로 나눈 값. 비동기 실행이라 GPU가 기다리지 않으면 실제 손실은 0에 가깝다(nv_models 동안 GPU 사용률 97.6%)."
Path("data/rs/gpu_overhead.json").write_text(json.dumps(out, ensure_ascii=False, indent=1)); print(out)
