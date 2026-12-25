//! rsbench <kernel> <dir> <reps> <threads> [args]: reads inputs written by scripts/rs_bench.py from <dir>, runs the kernel <reps> times,
//! writes the result of the last run into <dir>/out_*.bin and prints {"times": [seconds...]} on stdout. Reading and writing are not timed.
use kernels::*;
use rayon::prelude::*;
use std::{fs, path::Path, time::Instant};

fn raw<T: Copy>(p: &Path) -> Vec<T> {
    let b = fs::read(p).unwrap_or_else(|e| panic!("{p:?}: {e}")); let n = b.len() / std::mem::size_of::<T>();
    let mut v = Vec::<T>::with_capacity(n);
    unsafe { std::ptr::copy_nonoverlapping(b.as_ptr(), v.as_mut_ptr() as *mut u8, n * std::mem::size_of::<T>()); v.set_len(n) }
    v
}
fn put<T: Copy>(p: &Path, v: &[T]) { let b = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }; fs::write(p, b).unwrap() }
fn ragged<T: Copy>(d: &Path, name: &str) -> Vec<Vec<T>> {
    let off: Vec<i64> = raw(&d.join(format!("{name}.off"))); let dat: Vec<T> = raw(&d.join(format!("{name}.dat")));
    off.windows(2).map(|w| dat[w[0] as usize..w[1] as usize].to_vec()).collect()
}
fn put_ragged<T: Copy>(d: &Path, name: &str, v: &[Vec<T>]) {
    let mut off = vec![0i64]; let mut dat = Vec::new(); for x in v { dat.extend_from_slice(x); off.push(dat.len() as i64) }
    put(&d.join(format!("{name}.off")), &off); put(&d.join(format!("{name}.dat")), &dat);
}
fn texts(d: &Path, name: &str) -> Vec<String> { ragged::<u8>(d, name).into_iter().map(|b| String::from_utf8(b).unwrap()).collect() }

fn timed<R>(reps: usize, mut f: impl FnMut() -> R) -> (R, Vec<f64>) {
    let mut times = Vec::new(); let mut last = None;
    for _ in 0..reps { let t = Instant::now(); let r = f(); times.push(t.elapsed().as_secs_f64()); last = Some(r) }
    (last.unwrap(), times)
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (kernel, dir, reps, threads) = (a[1].as_str(), Path::new(&a[2]), a[3].parse::<usize>().unwrap(), a[4].parse::<usize>().unwrap());
    rayon::ThreadPoolBuilder::new().num_threads(threads).build_global().unwrap();
    let par = threads > 1;
    let times = match kernel {
        "flat" | "flat_nolut" => {
            let t = texts(dir, "texts"); let lut = kernel == "flat";
            let run = |s: &String| { let (mut o, mut p) = (Vec::new(), Vec::new()); if lut { flat(s, &mut o, &mut p) } else { flat_nolut(s, &mut o, &mut p) } (o, p) };
            let (r, times) = timed(reps, || if par { t.par_iter().map(run).collect::<Vec<_>>() } else { t.iter().map(run).collect() });
            put_ragged(dir, "out_flat", &r.iter().map(|x| x.0.clone()).collect::<Vec<_>>()); put_ragged(dir, "out_places", &r.iter().map(|x| x.1.clone()).collect::<Vec<_>>()); times
        }
        "ngram" => {
            let t = texts(dir, "texts"); let (lo, hi, min_df, max_df) = (a[5].parse().unwrap(), a[6].parse().unwrap(), a[7].parse().unwrap(), a[8].parse::<f64>().unwrap());
            let (r, times) = timed(reps, || { let per: Vec<_> = if par { t.par_iter().map(|s| doc_ngrams(s, lo, hi)).collect() } else { t.iter().map(|s| doc_ngrams(s, lo, hi)).collect() }; count_matrix(&per, min_df, max_df) });
            let vocab: Vec<Vec<u8>> = r.0.iter().map(|&k| unpack(k).into_bytes()).collect(); put_ragged(dir, "out_vocab", &vocab);
            put(&dir.join("out_indptr.bin"), &r.1); put(&dir.join("out_indices.bin"), &r.2); put(&dir.join("out_data.bin"), &r.3); times
        }
        "ngram64" => {
            let t = texts(dir, "texts"); let (lo, hi, min_df, max_df) = (a[5].parse().unwrap(), a[6].parse().unwrap(), a[7].parse().unwrap(), a[8].parse::<f64>().unwrap());
            let (r, times) = timed(reps, || { let per: Vec<_> = if par { t.par_iter().map(|s| doc_ngrams64(s, lo, hi)).collect() } else { t.iter().map(|s| doc_ngrams64(s, lo, hi)).collect() }; count_matrix64(&per, min_df, max_df, par) });
            let vocab: Vec<Vec<u8>> = r.0.iter().map(|&k| unpack64(k).into_bytes()).collect(); put_ragged(dir, "out_vocab", &vocab);
            put(&dir.join("out_indptr.bin"), &r.1); put(&dir.join("out_indices.bin"), &r.2); put(&dir.join("out_data.bin"), &r.3); times
        }
        "gotoh" => {   // pairs of texts (u16 syllable codes): score of each pair
            let x: Vec<Vec<u16>> = ragged(dir, "S"); let pairs: Vec<i64> = raw(&dir.join("pairs.bin"));
            let pr: Vec<(usize, usize)> = pairs.chunks(2).map(|p| (p[0] as usize, p[1] as usize)).collect();
            let (r, times) = timed(reps, || if par { pr.par_iter().map(|&(i, j)| gotoh(&x[i], &x[j]) as i64).collect::<Vec<_>>() } else { pr.iter().map(|&(i, j)| gotoh(&x[i], &x[j]) as i64).collect() });
            put(&dir.join("out_gotoh.bin"), &r); times
        }
        "detect" => {
            let x: Vec<Vec<i64>> = ragged(dir, "X"); let banned: Vec<i64> = raw(&dir.join("banned.bin")); let pairs: Vec<i64> = raw(&dir.join("pairs.bin"));
            let pr: Vec<(usize, usize)> = pairs.chunks(2).map(|p| (p[0] as usize, p[1] as usize)).collect();
            let run = |&(i, j): &(usize, usize)| detect(&x[i], &x[j], &banned);
            let (r, times) = timed(reps, || if par { pr.par_iter().map(run).collect::<Vec<_>>() } else { pr.iter().map(run).collect() });
            let flat: Vec<Vec<f64>> = r.iter().map(|bl| bl.iter().flat_map(|b| [b.0 as f64, b.1 as f64, b.2 as f64, b.3 as f64, b.4]).collect()).collect(); put_ragged(dir, "out_blocks", &flat); times
        }
        "seeds" => {   // the seed index of br_reuse main: unique seeds of every book (sorting dominates)
            let x: Vec<Vec<i64>> = ragged(dir, "X");
            let run = |v: &Vec<i64>| { let mut h = seeds(v); h.sort_unstable(); h.dedup(); h };
            let (r, times) = timed(reps, || if par { x.par_iter().map(run).collect::<Vec<_>>() } else { x.iter().map(run).collect() });
            put_ragged(dir, "out_seeds", &r); times
        }
        "fitch_direct" | "fitch_weighted" => {
            let meta: Vec<i64> = raw(&dir.join("meta.bin")); let (n, s) = (meta[0] as usize, meta[1] as usize); let m: Vec<u32> = raw(&dir.join("m.bin"));
            let tr: Vec<Vec<i64>> = ragged(dir, "trees"); let trees: Vec<Tree> = tr.iter().map(|e| prepare_tree(&e.chunks(2).map(|p| (p[0] as usize, p[1] as usize)).collect::<Vec<_>>(), n)).collect();
            let boot: Vec<u32> = raw(&dir.join("boot.bin")); let reps_b: Vec<&[u32]> = boot.chunks(s).collect();
            let weighted = kernel == "fitch_weighted";
            let (r, times) = timed(reps, || {
                let real = best_tree(&trees, &m, n, s);
                let tops: Vec<usize> = if weighted { let tab = cost_table(&trees, &m, n, s); if par { reps_b.par_iter().map(|c| boot_weighted(&tab, trees.len(), s, c)).collect() } else { reps_b.iter().map(|c| boot_weighted(&tab, trees.len(), s, c)).collect() } }
                    else if par { reps_b.par_iter().map(|c| boot_direct(&trees, &m, n, s, c)).collect() } else { reps_b.iter().map(|c| boot_direct(&trees, &m, n, s, c)).collect() };
                (real, tops)
            });
            let mut o = vec![r.0.0 as i64, r.0.1, r.0.2 as i64]; o.extend(r.1.iter().map(|&t| t as i64)); put(&dir.join("out_fitch.bin"), &o); times
        }
        "gboot" => {
            let members: Vec<Vec<u32>> = ragged(dir, "members3"); let scene: Vec<u8> = raw(&dir.join("scene.bin")); let new: Vec<u8> = raw(&dir.join("new.bin")); let picks3: Vec<Vec<u32>> = ragged(dir, "picks3");
            let members6: Vec<Vec<u32>> = ragged(dir, "members6"); let x: Vec<f64> = raw(&dir.join("x.bin")); let late: Vec<u8> = raw(&dir.join("late.bin")); let picks6: Vec<Vec<u32>> = ragged(dir, "picks6");
            let (r, times) = timed(reps, || {
                let a: Vec<f64> = if par { picks3.par_iter().map(|p| stat_share_diff(p, &members, &scene, &new)).collect() } else { picks3.iter().map(|p| stat_share_diff(p, &members, &scene, &new)).collect() };
                let b: Vec<f64> = if par { picks6.par_iter().map(|p| stat_sd_ratio(p, &members6, &x, &late)).collect() } else { picks6.iter().map(|p| stat_sd_ratio(p, &members6, &x, &late)).collect() };
                (a, b)
            });
            put(&dir.join("out_g3.bin"), &r.0); put(&dir.join("out_g6.bin"), &r.1); times
        }
        "logreg" => {
            let meta: Vec<i64> = raw(&dir.join("meta.bin")); let indptr: Vec<i64> = raw(&dir.join("indptr.bin")); let indices: Vec<i32> = raw(&dir.join("indices.bin")); let data: Vec<f64> = raw(&dir.join("data.bin"));
            let y: Vec<u8> = raw(&dir.join("y.bin")); let train: Vec<Vec<i64>> = ragged(dir, "train"); let test: Vec<Vec<i64>> = ragged(dir, "test");
            let (c, tol) = (a[5].parse::<f64>().unwrap(), a[6].parse::<f64>().unwrap());
            let x = Csr { indptr: &indptr, indices: &indices, data: &data, cols: meta[1] as usize };
            let fold = |k: usize| { let rows: Vec<usize> = train[k].iter().map(|&r| r as usize).collect(); let yy: Vec<u8> = rows.iter().map(|&r| y[r]).collect(); let (th, it) = logreg(&x, &rows, &yy, c, tol, 20000); (test[k].iter().map(|&r| decision(&x, &th, r as usize)).collect::<Vec<f64>>(), it) };
            let (r, times) = timed(reps, || if par { (0..train.len()).into_par_iter().map(fold).collect::<Vec<_>>() } else { (0..train.len()).map(fold).collect() });
            let mut out = vec![0.0; nrows(&x)]; let mut its = Vec::new();
            for (k, (d, it)) in r.iter().enumerate() { for (q, &row) in test[k].iter().enumerate() { out[row as usize] = d[q] } its.push(*it as i64) }
            put(&dir.join("out_decision.bin"), &out); put(&dir.join("out_iters.bin"), &its); times
        }
        _ => panic!("unknown kernel {kernel}"),
    };
    println!("{{\"times\": {:?}}}", times);
}
