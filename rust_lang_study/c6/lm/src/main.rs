//! C6 route 1: the character language model of nv_models (train_char_lm.CharLM, width 384, 6 layers, 6 heads,
//! context 1024, tied output layer) re-implemented on candle (CUDA). Weights come from safetensors written by
//! scripts/rl_c6_prep.py.
//! Usage: c6-lm eval WORK OUT.json [batch]   per-book BPC with genre_transfer.char_nll's windowing (stride 256)
//!        c6-lm train WORK OUT.json [runs] [micro]   the saved batches in micro-batches of `micro` windows, AdamW as nv_models.learn, fp32, dropout 0
use candle_core::{DType, Device, Module, Result, Tensor, Var, D};
use candle_nn::{Embedding, Linear, Optimizer};
use serde_json::json;
use std::collections::{BTreeMap, HashMap};
use std::time::Instant;

const W: usize = 384; const LAYERS: usize = 6; const HEADS: usize = 6; const CTX: usize = 1024; const EPS: f64 = 1e-5;

/// LayerNorm as torch.nn.LayerNorm. fast: candle's fused kernel (no backward); else plain ops (autograd).
fn ln(x: &Tensor, w: &Tensor, b: &Tensor, fast: bool) -> Result<Tensor> {
    if fast { return candle_nn::ops::layer_norm(&x.contiguous()?, w, b, EPS as f32); }
    let mu = x.mean_keepdim(D::Minus1)?; let xc = x.broadcast_sub(&mu)?;
    let var = xc.sqr()?.mean_keepdim(D::Minus1)?;
    xc.broadcast_div(&(var + EPS)?.sqrt()?)?.broadcast_mul(w)?.broadcast_add(b)
}

struct Block { n1: (Tensor, Tensor), qkv: Linear, proj: Linear, n2: (Tensor, Tensor), fc: Linear, out: Linear }
struct Lm { token: Tensor, emb: Embedding, pos: Tensor, blocks: Vec<Block>, norm: (Tensor, Tensor), fast: bool }

impl Lm {
    fn new(p: &HashMap<String, Tensor>, fast: bool) -> Self {
        let g = |k: &str| p.get(k).unwrap_or_else(|| panic!("missing {k}")).clone();
        let blocks = (0..LAYERS).map(|i| {
            let k = |s: &str| format!("blocks.{i}.{s}");
            Block { n1: (g(&k("norm1.weight")), g(&k("norm1.bias"))), qkv: Linear::new(g(&k("attn.qkv.weight")), None),
                    proj: Linear::new(g(&k("attn.proj.weight")), None), n2: (g(&k("norm2.weight")), g(&k("norm2.bias"))),
                    fc: Linear::new(g(&k("mlp.0.weight")), Some(g(&k("mlp.0.bias")))), out: Linear::new(g(&k("mlp.2.weight")), Some(g(&k("mlp.2.bias")))) }
        }).collect();
        let token = g("token.weight");
        Lm { emb: Embedding::new(token.clone(), W), token, pos: g("position.weight"), blocks, norm: (g("norm.weight"), g("norm.bias")), fast }
    }

    fn forward(&self, idx: &Tensor, mask: &Tensor) -> Result<Tensor> {
        let (b, l) = idx.dims2()?; let hw = W / HEADS; let scale = 1.0 / (hw as f64).sqrt();
        let mut x = self.emb.forward(idx)?.broadcast_add(&self.pos.narrow(0, 0, l)?.unsqueeze(0)?)?;
        let mask = mask.narrow(0, 0, l)?.narrow(1, 0, l)?;
        for bl in &self.blocks {
            let h = ln(&x, &bl.n1.0, &bl.n1.1, self.fast)?;
            let qkv = bl.qkv.forward(&h)?;
            let split = |k: usize| qkv.narrow(D::Minus1, k * W, W)?.reshape((b, l, HEADS, hw))?.transpose(1, 2)?.contiguous();
            let (q, k, v) = (split(0)?, split(1)?, split(2)?);
            let att = (q.matmul(&k.t()?.contiguous()?)? * scale)?.broadcast_add(&mask)?;
            let att = if self.fast { candle_nn::ops::softmax_last_dim(&att)? } else { candle_nn::ops::softmax(&att, D::Minus1)? };
            let y = att.matmul(&v)?.transpose(1, 2)?.contiguous()?.reshape((b, l, W))?;
            x = (x + bl.proj.forward(&y)?)?;
            let h = ln(&x, &bl.n2.0, &bl.n2.1, self.fast)?;
            x = (&x + bl.out.forward(&bl.fc.forward(&h)?.gelu_erf()?)?)?;
        }
        ln(&x, &self.norm.0, &self.norm.1, self.fast)?.broadcast_matmul(&self.token.t()?)
    }
}

fn causal(dev: &Device) -> Result<Tensor> {
    let m: Vec<f32> = (0..CTX * CTX).map(|i| if i % CTX > i / CTX { f32::NEG_INFINITY } else { 0.0 }).collect();
    Tensor::from_vec(m, (CTX, CTX), dev)
}

fn read<T: Copy + Default>(p: &std::path::Path) -> Vec<T> {
    let b = std::fs::read(p).unwrap(); let n = b.len() / std::mem::size_of::<T>(); let mut v = vec![T::default(); n];
    unsafe { std::ptr::copy_nonoverlapping(b.as_ptr(), v.as_mut_ptr() as *mut u8, n * std::mem::size_of::<T>()) }; v
}

fn eval(work: &std::path::Path, out: &str, batch: usize) -> Result<()> {
    let dev = Device::new_cuda(0)?; let t_load = Instant::now();
    let p = candle_core::safetensors::load(work.join("ref.safetensors"), &dev)?; let lm = Lm::new(&p, true); let mask = causal(&dev)?;
    dev.synchronize()?; let load_s = t_load.elapsed().as_secs_f64();
    let off: Vec<i64> = read(&work.join("test.off")); let dat: Vec<u32> = read(&work.join("test.dat"));
    let t0 = Instant::now(); let mut books = Vec::new();
    for k in 0..off.len() - 1 {
        let ids = &dat[off[k] as usize..off[k + 1] as usize]; let n = ids.len(); let stride = CTX / 4;
        let mut nll = vec![0f64; n];
        // windows grouped by (length, offset) as char_nll
        let mut groups: BTreeMap<(usize, usize), Vec<(usize, usize, usize)>> = BTreeMap::new();
        let mut s = 1; while s < n { let e = (s + stride).min(n); let b0 = e.saturating_sub(CTX); groups.entry((e - b0, s - b0)).or_default().push((b0, s, e)); s += stride; }
        for ((len, offs), wins) in &groups {
            for part in wins.chunks(batch) {
                let mut x = Vec::with_capacity(part.len() * (len - 1)); let mut y = Vec::with_capacity(part.len() * (len - offs));
                for &(b0, _, e) in part { x.extend_from_slice(&ids[b0..e - 1]); y.extend_from_slice(&ids[b0 + offs..e]); }
                let x = Tensor::from_vec(x, (part.len(), len - 1), &dev)?; let y = Tensor::from_vec(y, (part.len(), len - offs), &dev)?;
                let logits = lm.forward(&x, &mask)?.narrow(1, offs - 1, len - offs)?;
                let lp = candle_nn::ops::log_softmax(&logits, D::Minus1)?;
                let v: Vec<Vec<f32>> = lp.gather(&y.unsqueeze(D::Minus1)?, D::Minus1)?.squeeze(D::Minus1)?.neg()?.to_vec2()?;
                for (row, &(_, s, e)) in v.iter().zip(part) { for (j, q) in (s..e).enumerate() { nll[q] = row[j] as f64 } }
            }
        }
        let m = nll[1..].iter().sum::<f64>() / (n - 1) as f64 / std::f64::consts::LN_2; books.push(m);
    }
    dev.synchronize()?; let secs = t0.elapsed().as_secs_f64();
    let mean = books.iter().sum::<f64>() / books.len() as f64;
    eprintln!("eval mean BPC {mean:.6} in {secs:.1}s");
    std::fs::write(out, serde_json::to_string(&json!({"books": books, "mean": mean, "seconds": secs, "load_seconds": load_s, "batch": batch})).unwrap()).unwrap();
    Ok(())
}

fn train(work: &std::path::Path, out: &str, runs: usize, micro: usize) -> Result<()> {
    let dev = Device::new_cuda(0)?; let meta: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(work.join("meta.json")).unwrap()).unwrap();
    let (steps, b) = (meta["steps"].as_u64().unwrap() as usize, meta["batch"].as_u64().unwrap() as usize);
    let all: Vec<u32> = read(&work.join("batches.u32")); let mask = causal(&dev)?; let mut res = Vec::new();
    for run in 0..runs {
        let init = candle_core::safetensors::load(work.join("init.safetensors"), &dev)?;
        let mut names: Vec<&String> = init.keys().collect(); names.sort();
        let vars: Vec<(String, Var)> = names.iter().map(|k| ((*k).clone(), Var::from_tensor(&init[*k]).unwrap())).collect();
        let p: HashMap<String, Tensor> = vars.iter().map(|(k, v)| (k.clone(), v.as_tensor().clone())).collect();
        let lm = Lm::new(&p, false);
        let mut opt = candle_nn::AdamW::new(vars.iter().map(|x| x.1.clone()).collect(), candle_nn::ParamsAdamW { lr: 6e-4, beta1: 0.9, beta2: 0.999, eps: 1e-8, weight_decay: 0.01 })?;
        let (lr, warm) = (6e-4f64, 30usize); let (mut losses, mut times, mut norms) = (vec![], vec![], vec![]);
        for k in 0..steps {
            let f = if k < warm { ((k + 1) as f64 / warm as f64).min(1.0) } else { 0.05 + 0.95 * 0.5 * (1.0 + (std::f64::consts::PI * (k - warm) as f64 / (steps - warm) as f64).cos()) };
            opt.set_learning_rate(lr * f);
            dev.synchronize()?; let t0 = Instant::now();
            // micro-batches of `micro` windows (GPU memory); mean of their mean losses = the loss of the whole batch
            let chunk = &all[k * b * (CTX + 1)..(k + 1) * b * (CTX + 1)];
            let xy = Tensor::from_slice(chunk, (b, CTX + 1), &dev)?; let parts = b / micro;
            let mut grads: Option<candle_core::backprop::GradStore> = None; let mut loss_sum = 0f64;
            for q in 0..parts {
                let xyq = xy.narrow(0, q * micro, micro)?;
                let (x, y) = (xyq.narrow(1, 0, CTX)?.contiguous()?, xyq.narrow(1, 1, CTX)?.contiguous()?);
                let logits = lm.forward(&x, &mask)?;
                let loss = (candle_nn::loss::cross_entropy(&logits.reshape((micro * CTX, ()))?, &y.reshape(micro * CTX)?)? / parts as f64)?;
                loss_sum += loss.to_scalar::<f32>()? as f64;
                let g = loss.backward()?;
                grads = Some(match grads { None => g, Some(mut acc) => {
                    for (_, v) in &vars { if let (Some(a), Some(n)) = (acc.remove(v.as_tensor()), g.get(v.as_tensor())) { acc.insert(v.as_tensor(), (a + n)?); } }
                    acc } });
            }
            let mut grads = grads.unwrap();
            let mut sq = Tensor::zeros((), DType::F32, &dev)?;
            for (_, v) in &vars { if let Some(g) = grads.get(v.as_tensor()) { sq = (sq + g.sqr()?.sum_all()?)?; } }
            let norm = sq.sqrt()?.to_scalar::<f32>()? as f64; let coef = (1.0 / (norm + 1e-6)).min(1.0);
            if coef < 1.0 { for (_, v) in &vars { if let Some(g) = grads.remove(v.as_tensor()) { grads.insert(v.as_tensor(), (g * coef)?); } } }
            opt.step(&grads)?;
            losses.push(loss_sum); norms.push(norm);
            dev.synchronize()?; times.push(t0.elapsed().as_secs_f64());
        }
        // hash of all parameters in sorted-name order
        let mut bytes: Vec<u8> = Vec::new();
        for (_, v) in &vars { for x in v.as_tensor().flatten_all()?.to_vec1::<f32>()? { bytes.extend_from_slice(&x.to_le_bytes()) } }
        let h = fnv(&bytes);
        let mut t = times[10..].to_vec(); t.sort_by(|a, b| a.partial_cmp(b).unwrap());
        eprintln!("run {run}: loss {:.4} -> {:.4}, median step {:.4}s, hash {h:016x}", losses[0], losses[steps - 1], t[t.len() / 2]);
        res.push(json!({"loss": losses, "grad_norm": norms, "step_seconds": times, "median_step": t[t.len() / 2], "params_fnv64": format!("{h:016x}")}));
    }
    let same = res.windows(2).all(|w| w[0]["loss"] == w[1]["loss"] && w[0]["params_fnv64"] == w[1]["params_fnv64"]);
    std::fs::write(out, serde_json::to_string(&json!({"runs": res, "identical_runs": same, "micro_batch": micro})).unwrap()).unwrap();
    Ok(())
}

fn fnv(b: &[u8]) -> u64 { let mut h = 0xcbf29ce484222325u64; for &x in b { h ^= x as u64; h = h.wrapping_mul(0x100000001b3); } h }

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect(); let work = std::path::Path::new(&a[2]);
    match a[1].as_str() {
        "eval" => eval(work, &a[3], a.get(4).map(|x| x.parse().unwrap()).unwrap_or(16)),
        "train" => train(work, &a[3], a.get(4).map(|x| x.parse().unwrap()).unwrap_or(2), a.get(5).map(|x| x.parse().unwrap()).unwrap_or(4)),
        _ => panic!("eval | train"),
    }
}
