"""C6: collects the outputs of the three routes (data/rl/c6_*.json) and checks them against the reference values
(PyTorch for route 1; CPU Rust and the stored values of the Rust study ⑨ in data/rs for route 2; CPU Rust for route 3).
Writes data/rl/c6_summary.json. CPU only; reads only.
Values that the programs do not write themselves (peak GPU memory from nvidia-smi samples of our own PID, build times)
were measured by hand and are given in MEASURED with their source."""
import json
from pathlib import Path
import numpy as np

D = Path("data/rl"); J = lambda f: json.load(open(D / f))
MEASURED = {
    "peak_gpu_MiB": {"candle_eval_batch16": 2084, "candle_train_batch16_whole": 29540, "candle_train_micro4": 8964,
                     "cuda_kernels_max": 744, "wgpu_gotoh": 167, "source": "nvidia-smi --query-compute-apps, own PID, every 0.5 s"},
    "build_seconds": {"c6_lm_clean_incl_candle_and_kernels": 59.7, "c6_kern_clean_after_lm": 3.3, "c6_wg_clean_after_kern": 15.6,
                      "c6_lm_incremental": 0.78, "c6_kern_incremental": 0.91, "c6_wg_incremental": 0.50, "c6_kern_after_editing_c6_cu": 2.17,
                      "source": "cargo build --release -j 8 into an empty target dir, crates in this order"},
}


def route1():
    t, ce, ct = J("c6_torch.json"), J("c6_candle_eval.json"), J("c6_candle_train.json")
    x, y = np.array(t["eval"]["fp32"]["books"]), np.array(ce["books"]); z, r = np.array(t["eval"]["bf16"]["books"]), np.array(t["eval"]["recorded_nv_models"])
    tl = [np.array(q["loss"]) for q in t["train"]["runs"]]; cl = [np.array(q["loss"]) for q in ct["runs"]]
    old = J("c6_candle_train_b16_over20GB.json"); ol = np.array(old["runs"][0]["loss"])
    return dict(
        eval=dict(books=len(x), chars=t["meta"]["test_chars"], torch_fp32=x.mean(), candle_fp32=y.mean(), diff_mean=float(y.mean() - x.mean()),
                  max_abs_book_diff=float(np.abs(x - y).max()), within_1e3=bool(abs(y.mean() - x.mean()) <= 1e-3 and np.abs(x - y).max() <= 1e-3),
                  torch_bf16=z.mean(), recorded_nv_models_bf16=r.mean(), max_abs_bf16_vs_recorded=float(np.abs(z - r).max()), fp32_minus_bf16=float(x.mean() - z.mean()),
                  seconds=dict(torch_fp32_b16=t["eval"]["fp32"]["seconds"], torch_bf16_b48=t["eval"]["bf16"]["seconds"], candle_fp32_b16=ce["seconds"])),
        train=dict(steps=len(tl[0]), loss_first=[tl[0][0], cl[0][0]], loss_last=[tl[0][-1], cl[0][-1]], max_abs_loss_diff=float(np.abs(tl[0] - cl[0]).max()),
                   mean_last50=[float(tl[0][-50:].mean()), float(cl[0][-50:].mean())], max_abs_loss_diff_whole_batch_run=float(np.abs(tl[0] - ol).max()),
                   torch_runs_identical=t["train"]["identical_runs"], torch_run_loss_diff=float(np.abs(tl[0] - tl[1]).max()),
                   candle_runs_identical=ct["identical_runs"], candle_whole_batch_runs_identical=old["identical_runs"],
                   median_step_seconds=dict(torch=t["train"]["runs"][0]["median_step"], candle_micro4=ct["runs"][0]["median_step"], candle_whole_batch=old["runs"][0]["median_step"]),
                   torch_peak_gb=t["train"]["peak_gb"]))


def route2():
    rs = J("../rs/methods_gboot.json"); st = {x["id"]: x for x in rs["tests"]}; out = {}
    g = J("c6_gboot_given.json")["given"]; out["gboot_given_B500"] = g
    a = J("c6_gboot_1e5.json")["chunks"]; rows = a["results"]
    ci = max(max(abs(r["ci"][0] - st[r["id"]]["ci_B100k"][0]), abs(r["ci"][1] - st[r["id"]]["ci_B100k"][1])) for r in rows)
    p = max(abs(r["p"] - st[r["id"]]["p_B100k"][0]) for r in rows)
    out["gboot_B1e5_chunk10000"] = dict(tests=len(rows), replicates_bit_equal=a["replicates_bit_equal"], replicates=a["replicates"], counts_equal_cpu=a["counts_equal"],
                                        max_abs_ci_vs_data_rs=ci, max_abs_p_vs_data_rs_seed1=p, gpu=a["gpu_kernel_seconds"], cpu8=a["cpu_seconds"])
    c = J("c6_gboot_1e5_c500.json")["chunks"]
    out["gboot_B1e5_chunk500"] = dict(replicates_bit_equal=c["replicates_bit_equal"], replicates=c["replicates"], counts_equal_cpu=c["counts_equal"], gpu=c["gpu_kernel_seconds"], cpu8=c["cpu_seconds"])
    for f, k in (("c6_gboot_1e7.json", "gboot_B1e7_chunk10000"), ("c6_gboot_1e7_c1000.json", "gboot_B1e7_chunk1000")):
        e = J(f)["chunks"]; rows = e["results"]; o = dict(counts_equal_cpu=e["counts_equal"], gpu=e["gpu_kernel_seconds"], cpu8=e["cpu_seconds"], threads_gpu=e["threads_gpu"])
        if e["chunk"] == 10000:
            o.update(tail_equal_data_rs=sum(min(r["le0"], r["ge0"]) == st[r["id"]]["tail_B1e7"] for r in rows), tests=len(rows),
                     max_abs_p_vs_data_rs=max(abs(r["p"] - st[r["id"]]["p_B1e7"]) for r in rows), max_abs_p_holm_vs_data_rs=max(abs(r["p_holm"] - st[r["id"]]["p_holm_B1e7"]) for r in rows),
                     data_rs_cpu8_seconds=rs["times"]["rust_B1e7_seconds"])
        out[k] = o
    for f, k in (("c6_signflip_run.json", "signflip_run"), ("c6_signflip_run_nofma.json", "signflip_run_fmad_false")):
        s = J(f); sc = s["scenarios"]; reps = sum(x["reps"] for x in sc)
        out[k] = dict(scenarios=len(sc), reps=reps, exact_p_bit_equal=sum(x["exact_bit_equal"] for x in sc), mc_p_bit_equal=sum(x["mc_bit_equal"] for x in sc),
                      rejection_rates_equal=all(x["gpu"] == x["cpu"] for x in sc), gpu=s["gpu_kernel_seconds"], cpu8=s["cpu_seconds"])
    rr = {x["name"]: x for x in J("../rs/methods_signflip.json")["run"]}
    out["signflip_run"]["rates_equal_data_rs"] = sum(all(x["gpu"][q] == rr[x["name"]][q] for q in ("reject_05_exact", "reject_05_mc", "reject_01_exact", "reject_01_mc")) for x in J("c6_signflip_run.json")["scenarios"])
    out["signflip_exact"] = J("c6_signflip_exact.json")["rows"]
    gt = J("c6_gotoh_cuda.json")
    out["gotoh"] = {k: gt[k] for k in ("P", "L", "cells", "equal", "warp_equal", "gpu_kernel_seconds", "warp_kernel_seconds", "cpu_seconds", "cpu_ns_per_cell", "gpu_ns_per_cell", "warp_ns_per_cell")}
    out["gotoh"]["data_rs_rust8_ns_per_cell_two_long_pairs"] = J("../rs/bench_align.json")["rust_8_ns_per_cell"]
    out["module_load"] = J("c6_kern_load.json")
    return out


def route3():
    w, c = J("c6_gotoh_wgpu.json"), J("c6_gotoh_cuda.json")
    return dict(adapter=w["adapters"][0], equal_cpu=sum(a == b for a, b in zip(w["scores"], c["scores"])) if c["equal"] == c["P"] else None, P=w["P"],
                runs_seconds=w["run_seconds"], ns_per_cell=w["ns_per_cell"], shader_compile_seconds=w["shader_compile_seconds"], init_seconds=w["init_seconds"],
                features=dict(f64=w["shader_f64"], int64=w["shader_int64"], i16=w["shader_i16"], subgroup=w["subgroup"]))


def faults(): return {k: J(f"c6_{k}.json") for k in ("lm_faults", "kern_faults", "wg_faults")}


if __name__ == "__main__":
    s = dict(route1_candle=route1(), route2_cuda_kernels=route2(), route3_wgpu=route3(), faults=faults(), measured=MEASURED)
    json.dump(s, open(D / "c6_summary.json", "w"), ensure_ascii=False, indent=1, default=float)
    print(json.dumps({k: v for k, v in s.items() if k != "faults"}, ensure_ascii=False, indent=1, default=float)[:9000])
