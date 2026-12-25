//! Where do mistakes surface with nvcc + cudarc? Run-time cases; the build-time cases are run by scripts/rl_c6_faults.py.
//! Kernel arguments are untyped at the Rust/CUDA boundary: cudarc pushes bytes, the kernel reads its own signature.
use cudarc::driver::{CudaContext, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::Ptx;
use serde_json::json;
const CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/c6.cubin"));
fn main() {
    let ctx = CudaContext::new(0).unwrap(); let st = ctx.default_stream(); let m = ctx.load_module(Ptx::from_binary(CUBIN.to_vec())).unwrap(); let mut rows = vec![];
    rows.push(json!({"case": "kernel name misspelt", "result": format!("{:?}", m.load_function("gotoh_pair").err())}));
    // P = 64 pairs of length 16; the right call, then wrong argument types
    let (p, l) = (64usize, 16usize); let a: Vec<u16> = (0..p * l).map(|i| (i % 7) as u16).collect(); let b: Vec<u16> = (0..p * l).map(|i| (i % 5) as u16).collect();
    let (da, db) = (st.clone_htod(&a).unwrap(), st.clone_htod(&b).unwrap()); let f = m.load_function("gotoh_pairs").unwrap();
    let cfg = LaunchConfig { grid_dim: (1, 1, 1), block_dim: (64, 1, 1), shared_mem_bytes: 0 };
    // the borrow checker refused a closure version: kernel arguments must outlive the launch (E0597), so a macro
    macro_rules! run { ($x:expr, $y:expr) => {{
        let mut h = st.alloc_zeros::<i32>((l + 1) * p).unwrap(); let mut ff = st.alloc_zeros::<i32>((l + 1) * p).unwrap(); let mut o = st.alloc_zeros::<i32>(p).unwrap();
        let (x, y) = ($x, $y); let mut lb = st.launch_builder(&f); lb.arg(&da).arg(&db).arg(&x).arg(&y).arg(&mut h).arg(&mut ff).arg(&mut o);
        let r = unsafe { lb.launch(cfg) }; let s = st.synchronize();
        (format!("launch {:?}, sync {:?}", r.err(), s.err()), st.clone_dtoh(&o).unwrap_or_default()) }} }
    let (ok, good) = run!(p as i32, l as i32);
    rows.push(json!({"case": "correct call", "result": ok, "first_scores": good[..4].to_vec()}));
    let (r, s) = run!(l as i32, p as i32);
    rows.push(json!({"case": "P and L swapped (same type)", "result": r, "scores_equal_to_correct": s == good}));
    let (r, s) = run!(p as i64, l as i64);
    rows.push(json!({"case": "P, L passed as i64 where the kernel takes int", "result": r, "scores_equal_to_correct": s == good, "first_scores": s.get(..4).map(|x| x.to_vec())}));
    println!("{}", serde_json::to_string_pretty(&rows).unwrap());
}
