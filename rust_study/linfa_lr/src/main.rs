//! linfa_lr <dir> <alpha> <reps>: the 5 folds of rs_bench.py k_logreg (dense_1208) with linfa-logistic (no class weights: the crate has none).
use linfa::prelude::*;
use linfa_logistic::LogisticRegression;
use ndarray::{Array1, Array2};
use std::{fs, path::Path, time::Instant};

fn raw<T: Copy>(p: &Path) -> Vec<T> {
    let b = fs::read(p).unwrap(); let n = b.len() / std::mem::size_of::<T>(); let mut v = Vec::<T>::with_capacity(n);
    unsafe { std::ptr::copy_nonoverlapping(b.as_ptr(), v.as_mut_ptr() as *mut u8, b.len()); v.set_len(n) } v
}
fn ragged(d: &Path, name: &str) -> Vec<Vec<usize>> {
    let off: Vec<i64> = raw(&d.join(format!("{name}.off"))); let dat: Vec<i64> = raw(&d.join(format!("{name}.dat")));
    off.windows(2).map(|w| dat[w[0] as usize..w[1] as usize].iter().map(|&x| x as usize).collect()).collect()
}
fn main() {
    let a: Vec<String> = std::env::args().collect(); let d = Path::new(&a[1]); let alpha: f64 = a[2].parse().unwrap(); let reps: usize = a[3].parse().unwrap();
    let meta: Vec<i64> = raw(&d.join("meta.bin")); let (n, m) = (meta[0] as usize, meta[1] as usize);
    let (ip, ix, dv): (Vec<i64>, Vec<i32>, Vec<f64>) = (raw(&d.join("indptr.bin")), raw(&d.join("indices.bin")), raw(&d.join("data.bin")));
    let mut x = Array2::<f64>::zeros((n, m)); for r in 0..n { for k in ip[r] as usize..ip[r + 1] as usize { x[[r, ix[k] as usize]] = dv[k] } }
    let y: Vec<u8> = raw(&d.join("y.bin")); let (train, test) = (ragged(d, "train"), ragged(d, "test"));
    let mut out = vec![0.0f64; n]; let mut times = vec![];
    for _ in 0..reps {
        let t = Instant::now();
        for (tr, te) in train.iter().zip(&test) {
            let xt = x.select(ndarray::Axis(0), tr); let yt: Array1<usize> = tr.iter().map(|&r| y[r] as usize).collect();
            let model = LogisticRegression::default().alpha(alpha).gradient_tolerance(1e-8).max_iterations(20000).fit(&Dataset::new(xt, yt)).unwrap();
            let p = model.predict_probabilities(&x.select(ndarray::Axis(0), te));
            for (q, &r) in te.iter().enumerate() { out[r] = p[q] }
        }
        times.push(t.elapsed().as_secs_f64());
    }
    let b: Vec<u8> = out.iter().flat_map(|v| v.to_le_bytes()).collect(); fs::write(d.join("out_linfa_prob.bin"), b).unwrap();
    println!("{{\"times\": {:?}}}", times);
}
