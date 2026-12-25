//! Rust ports of the hot CPU kernels of the analyses (RESULTS_RUST.md). Each function follows one Python function line by line;
//! the Python original is named in the doc comment. Outputs are compared with Python by scripts/rs_bench.py.

// ---------------------------------------------------------------- K1 flat: genre_reuse.flat

const fn map_syllable(o: u32) -> u32 {
    let (mut a, mut b, mut t) = (o / 588, o % 588 / 28, o % 28);
    let iot = matches!(b, 2 | 3 | 6 | 7 | 12 | 17 | 20);
    if iot && (a == 3 || a == 4) { a = 12 }
    if iot && a == 16 { a = 14 }
    a = match a { 1 => 0, 4 => 3, 8 => 7, 10 => 9, 13 => 12, x => x };
    b = match b { 2 => 0, 3 => 1, 6 => 4, 7 => 5, 12 => 8, 17 => 13, x => x };
    b = match b { 5 => 1, 10 => 11, 15 => 11, 18 => 13, 19 => 20, x => x };
    if (a == 2 || a == 5) && (iot || b == 20) { a = 11 }
    if a == 5 { a = 2 }
    t = match t { 2 | 3 => 1, 9 => 8, 5 | 6 => 4, 7 => 19, 18 => 17, 20 | 22 | 23 | 25 => 19, x => x };
    a * 588 + b * 28 + t
}

/// The whole mapping as a table, built at compile time (11172 entries).
pub static FLAT_LUT: [u16; 11172] = {
    let mut t = [0u16; 11172];
    let mut i = 0;
    while i < 11172 { t[i] = map_syllable(i as u32) as u16; i += 1; }
    t
};

/// genre_reuse.flat(text, places=True, ready=True): flattened syllables (as offsets from U+AC00) and the char index of each.
#[inline(never)]
pub fn flat(text: &str, out: &mut Vec<u16>, places: &mut Vec<u32>) {
    out.clear(); places.clear();
    for (k, c) in text.chars().enumerate() {
        let o = (c as u32).wrapping_sub(0xAC00);
        if o < 11172 { out.push(FLAT_LUT[o as usize]); places.push(k as u32); }
    }
}

/// Same, but computing the mapping per character as Python does (no table), to separate "language" from "algorithm".
#[inline(never)]
pub fn flat_nolut(text: &str, out: &mut Vec<u16>, places: &mut Vec<u32>) {
    out.clear(); places.clear();
    for (k, c) in text.chars().enumerate() {
        let o = (c as u32).wrapping_sub(0xAC00);
        if o < 11172 { out.push(map_syllable(o) as u16); places.push(k as u32); }
    }
}

// ---------------------------------------------------------------- K2 char n-gram counts: sklearn CountVectorizer(analyzer="char", ngram_range=(lo, hi), min_df, max_df)

/// n-grams packed so that integer order = string (code point) order: chars + 1 in 21-bit fields, absent = 0.
#[inline]
fn pack(cs: &[u32], i: usize, n: usize) -> u128 {
    let mut k: u128 = 0;
    for j in 0..4 { k = (k << 21) | if j < n { (cs[i + j] + 1) as u128 } else { 0 }; }
    k
}

pub fn unpack(k: u128) -> String {
    (0..4).rev().filter_map(|j| { let c = ((k >> (21 * j)) & 0x1F_FFFF) as u32; if c == 0 { None } else { char::from_u32(c - 1) } }).collect()
}

/// (code, count) of one document, sorted by code.
#[inline(never)]
pub fn doc_ngrams(text: &str, lo: usize, hi: usize) -> Vec<(u128, u32)> {
    let cs: Vec<u32> = text.chars().map(|c| c as u32).collect();
    let mut all: Vec<u128> = Vec::with_capacity(cs.len() * (hi - lo + 1));
    for n in lo..=hi.min(cs.len()) { for i in 0..=cs.len() - n { all.push(pack(&cs, i, n)); } }
    all.sort_unstable();
    let mut out: Vec<(u128, u32)> = Vec::new();
    for k in all { match out.last_mut() { Some(l) if l.0 == k => l.1 += 1, _ => out.push((k, 1)) } }
    out
}

/// Vocabulary (sorted) and CSR (indptr, indices, counts) with sklearn's min_df (count) / max_df (share) rule.
pub fn count_matrix(per_doc: &[Vec<(u128, u32)>], min_df: usize, max_df: f64) -> (Vec<u128>, Vec<i64>, Vec<i32>, Vec<i64>) {
    let mut all: Vec<u128> = per_doc.iter().flat_map(|d| d.iter().map(|x| x.0)).collect();
    all.sort_unstable();
    let max_count = max_df * per_doc.len() as f64;
    let mut vocab = Vec::new();
    let mut i = 0;
    while i < all.len() { let mut j = i; while j < all.len() && all[j] == all[i] { j += 1 } let df = j - i; if df >= min_df && (df as f64) <= max_count { vocab.push(all[i]) } i = j; }
    let (mut indptr, mut idx, mut val) = (vec![0i64], Vec::new(), Vec::new());
    for d in per_doc {
        for &(k, c) in d { if let Ok(p) = vocab.binary_search(&k) { idx.push(p as i32); val.push(c as i64); } }
        indptr.push(idx.len() as i64);
    }
    (vocab, indptr, idx, val)
}

// ---------------------------------------------------------------- K3 text reuse: br_reuse.seeds / detect / chain / likeness / edits

pub const SEED: usize = 8; const GAP: i64 = 60; const DRIFT: i64 = 30; const LEAST: i64 = 50; const SAME: f64 = 0.5;

/// br_reuse.seeds: rolling 8-syllable keys (u64 wrap-around arithmetic as numpy), viewed as i64.
#[inline(never)]
pub fn seeds(x: &[i64]) -> Vec<i64> {
    if x.len() < SEED { return vec![] }
    let n = x.len() - SEED + 1;
    (0..n).map(|i| { let mut h: u64 = 0; for k in 0..SEED { h = h.wrapping_mul(1099511628211).wrapping_add((x[i + k] + 1) as u64) } h as i64 }).collect()
}

/// br_reuse.edits (numba): longest common subsequence length, one row of the table.
#[inline(never)]
pub fn edits(a: &[i64], b: &[i64]) -> i32 {
    let mut p = vec![0i32; b.len() + 1];
    for &ai in a {
        let mut d = 0i32;
        for j in 0..b.len() {
            #[cfg(not(feature = "unchecked"))]
            { let t = p[j + 1]; p[j + 1] = if ai == b[j] { d + 1 } else { p[j].max(t) }; d = t; }
            #[cfg(feature = "unchecked")]
            unsafe { let t = *p.get_unchecked(j + 1); *p.get_unchecked_mut(j + 1) = if ai == *b.get_unchecked(j) { d + 1 } else { (*p.get_unchecked(j)).max(t) }; d = t; }
        }
    }
    p[b.len()]
}

pub fn likeness(a: &[i64], b: &[i64]) -> f64 {
    let n = (a.len() / 400).max(1);
    let e: i64 = (0..n).map(|k| edits(&a[a.len() * k / n..a.len() * (k + 1) / n], &b[b.len() * k / n..b.len() * (k + 1) / n]) as i64).sum();
    e as f64 / a.len().max(b.len()) as f64
}

/// Python round(q, 3) for the values that occur here (q in [0, 1], ties are not exact in binary): nearest.
fn round3(q: f64) -> f64 { (q * 1000.0).round() / 1000.0 }

pub type Block = (i64, i64, i64, i64, f64);

#[inline(never)]
pub fn chain(pa: &[i64], pb: &[i64], a: &[i64], b: &[i64]) -> Vec<Block> {
    // pa is ascending already (argsort stable of a sorted array is the identity), as detect builds it
    let mut open: Vec<[i64; 5]> = Vec::new(); let mut done: Vec<[i64; 5]> = Vec::new();
    for (&i, &j) in pa.iter().zip(pb) {
        let mut best: Option<(i64, usize)> = None; let mut still: Vec<[i64; 5]> = Vec::with_capacity(open.len());
        for c in open.drain(..) {
            if i - c[1] > GAP { done.push(c); continue }
            still.push(c); let dj = j - c[3]; let dd = ((i - c[1]) - dj).abs();
            if 0 < dj + 1 && dj <= GAP && dd <= DRIFT && best.is_none_or(|(bd, _)| dd < bd) { best = Some((dd, still.len() - 1)) }
        }
        open = still;
        if let Some((_, k)) = best { let c = &mut open[k]; c[1] = i; c[3] = j; c[4] += 1 }
        else if open.len() < 60 { open.push([i, i, j, j, 1]) }
    }
    let mut out: Vec<[i64; 4]> = done.iter().chain(open.iter()).map(|c| [c[0], c[1] + SEED as i64, c[2], c[3] + SEED as i64]).filter(|c| (c[1] - c[0]).min(c[3] - c[2]) >= LEAST).collect();
    out.sort_by_key(|c| c[0] - c[1]);   // stable, as Python's sort
    let mut kept: Vec<Block> = Vec::new();
    for c in out {
        let free = kept.iter().all(|k| ((c[1].min(k.1) - c[0].max(k.0)) as f64) < 0.5 * (c[1] - c[0]) as f64 || ((c[3].min(k.3) - c[2].max(k.2)) as f64) < 0.5 * (c[3] - c[2]) as f64);
        if free {
            let q = likeness(&a[c[0] as usize..c[1] as usize], &b[c[2] as usize..c[3] as usize]);
            if q >= SAME { kept.push((c[0], c[1], c[2], c[3], round3(q))) }
        }
    }
    kept.sort_by(|x, y| x.partial_cmp(y).unwrap());
    kept
}

/// br_reuse.detect(a, b, banned); banned sorted ascending.
#[inline(never)]
pub fn detect(a: &[i64], b: &[i64], banned: &[i64]) -> Vec<Block> {
    let (ha, hb) = (seeds(a), seeds(b));
    let ok = |h: &i64| banned.binary_search(h).is_err();
    let mut o: Vec<(i64, u32)> = hb.iter().enumerate().filter(|(_, h)| ok(h)).map(|(k, &h)| (h, k as u32)).collect();
    o.sort_unstable();                  // (hash, index): the same order as numpy's stable argsort by hash
    let (mut pa, mut pb) = (Vec::new(), Vec::new());
    for (i, h) in ha.iter().enumerate() {
        if !ok(h) { continue }
        let lo = o.partition_point(|x| x.0 < *h);
        let mut k = lo; while k < o.len() && o[k].0 == *h && k - lo < 8 { pa.push(i as i64); pb.push(o[k].1 as i64); k += 1 }
    }
    if pa.is_empty() { return vec![] }
    chain(&pa, &pb, a, b)
}

// ---------------------------------------------------------------- K4 parsimony: br_stemma.fitch / best_tree, and the weighted-site form

/// Edges over leaves 0..n-1 and inner nodes >= n, rooted at node n as in br_stemma.fitch.
pub struct Tree { pub order: Vec<(usize, Vec<usize>)> }   // inner nodes in post-order with their children

pub fn prepare_tree(edges: &[(usize, usize)], n: usize) -> Tree {
    let nodes = edges.iter().map(|e| e.0.max(e.1)).max().unwrap() + 1;
    let mut adj = vec![Vec::new(); nodes];
    for &(a, b) in edges { adj[a].push(b); adj[b].push(a); }
    let mut order = Vec::new();
    fn walk(v: usize, up: usize, n: usize, adj: &[Vec<usize>], order: &mut Vec<(usize, Vec<usize>)>) {
        if v < n { return }
        let ch: Vec<usize> = adj[v].iter().copied().filter(|&c| c != up).collect();
        for &c in &ch { walk(c, v, n, adj, order) }
        order.push((v, ch));
    }
    walk(n, usize::MAX, n, &adj, &mut order);
    Tree { order }
}

/// Fitch length of each site. m: witness-major (n x s) masks, 0 = missing. cost: per site (added to).
#[inline(never)]
pub fn fitch(t: &Tree, m: &[u32], n: usize, s: usize, cost: &mut [i32], scratch: &mut Vec<Vec<u32>>) {
    let nodes = t.order.iter().map(|x| x.0).max().unwrap() + 1;
    if scratch.len() < nodes { scratch.resize(nodes, Vec::new()) }
    for v in 0..n { let row = &m[v * s..(v + 1) * s]; let d = &mut scratch[v]; d.clear(); d.extend(row.iter().map(|&x| if x == 0 { 0xFFFF } else { x })); }
    for (v, ch) in &t.order {
        let mut x = std::mem::take(&mut scratch[*v]); x.clear(); x.extend_from_slice(&scratch[ch[0]]);
        for &c in &ch[1..] {
            let y = &scratch[c];
            #[cfg(not(feature = "unchecked"))]
            for k in 0..s { let both = x[k] & y[k]; cost[k] += (both == 0) as i32; x[k] = if both == 0 { x[k] | y[k] } else { both }; }
            #[cfg(feature = "unchecked")]
            unsafe { for k in 0..s { let (xk, yk) = (*x.get_unchecked(k), *y.get_unchecked(k)); let both = xk & yk; *cost.get_unchecked_mut(k) += (both == 0) as i32; *x.get_unchecked_mut(k) = if both == 0 { xk | yk } else { both }; } }
        }
        scratch[*v] = x;
    }
}

/// br_stemma.best_tree on a matrix: (index of the first shortest tree, its length, number of ties).
pub fn best_tree(trees: &[Tree], m: &[u32], n: usize, s: usize) -> (usize, i64, usize) {
    let mut scratch = Vec::new(); let mut cost = vec![0i32; s]; let mut lens = Vec::with_capacity(trees.len());
    for t in trees { cost.iter_mut().for_each(|c| *c = 0); fitch(t, m, n, s, &mut cost, &mut scratch); lens.push(cost.iter().map(|&c| c as i64).sum::<i64>()) }
    let best = *lens.iter().min().unwrap(); let k = lens.iter().position(|&l| l == best).unwrap();
    (k, best, lens.iter().filter(|&&l| l == best).count())
}

/// The direct port: every bootstrap matrix is built and searched again (what br_stemma does).
pub fn boot_direct(trees: &[Tree], m: &[u32], n: usize, s: usize, cols: &[u32]) -> usize {
    let mut r = vec![0u32; n * s];
    for v in 0..n { for k in 0..s { r[v * s + k] = m[v * s + cols[k] as usize] } }
    best_tree(trees, &r, n, s).0
}

/// Site costs of every tree once (trees x s); a bootstrap replicate is then a weighted sum.
pub fn cost_table(trees: &[Tree], m: &[u32], n: usize, s: usize) -> Vec<i32> {
    let mut out = vec![0i32; trees.len() * s]; let mut scratch = Vec::new();
    for (i, t) in trees.iter().enumerate() { fitch(t, m, n, s, &mut out[i * s..(i + 1) * s], &mut scratch) }
    out
}

pub fn boot_weighted(table: &[i32], ntrees: usize, s: usize, cols: &[u32]) -> usize {
    let mut w = vec![0i32; s]; for &c in cols { w[c as usize] += 1 }
    let mut best = (i64::MAX, 0);
    for t in 0..ntrees { let l: i64 = table[t * s..(t + 1) * s].iter().zip(&w).map(|(&a, &b)| (a * b) as i64).sum(); if l < best.0 { best = (l, t) } }
    best.1
}

// ---------------------------------------------------------------- K5 group bootstrap: nv_claims.gboot with the claim-3 and claim-6 statistics

/// claim 3: share of scene openings among 신 minus among 고대, books of the picked groups (with repeats).
pub fn stat_share_diff(pick_groups: &[u32], members: &[Vec<u32>], scene: &[u8], new: &[u8]) -> f64 {
    let (mut sn, mut nn, mut so, mut no) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for &g in pick_groups { for &i in &members[g as usize] { let i = i as usize; if new[i] == 1 { sn += scene[i] as f64; nn += 1.0 } else { so += scene[i] as f64; no += 1.0 } } }
    sn / nn - so / no
}

/// claim 6: population sd of late books over sd of early books (two-pass, as numpy).
pub fn stat_sd_ratio(pick_groups: &[u32], members: &[Vec<u32>], x: &[f64], late: &[u8]) -> f64 {
    let (mut a, mut b) = (Vec::new(), Vec::new());
    for &g in pick_groups { for &i in &members[g as usize] { let i = i as usize; if late[i] == 1 { a.push(x[i]) } else { b.push(x[i]) } } }
    fn sd(v: &[f64]) -> f64 { let m = v.iter().sum::<f64>() / v.len() as f64; (v.iter().map(|q| (q - m) * (q - m)).sum::<f64>() / v.len() as f64).sqrt() }
    sd(&a) / sd(&b)
}

// ---------------------------------------------------------------- K6 L2 logistic regression with sample weights (sklearn LogisticRegression(C, class_weight="balanced"), lbfgs)

pub struct Csr<'a> { pub indptr: &'a [i64], pub indices: &'a [i32], pub data: &'a [f64], pub cols: usize }

impl Csr<'_> {
    fn rows(&self) -> usize { self.indptr.len() - 1 }
    fn dot_row(&self, r: usize, w: &[f64]) -> f64 { let (a, b) = (self.indptr[r] as usize, self.indptr[r + 1] as usize); let mut s = 0.0; for k in a..b { s += self.data[k] * w[self.indices[k] as usize] } s }
    fn add_row(&self, r: usize, f: f64, g: &mut [f64]) { let (a, b) = (self.indptr[r] as usize, self.indptr[r + 1] as usize); for k in a..b { g[self.indices[k] as usize] += f * self.data[k] } }
}

/// Loss and gradient of sum_i s_i log(1 + exp(-y_i (x_i w + b))) + |w|^2 / (2C); theta = [w, b].
fn loss_grad(x: &Csr, rows: &[usize], y: &[f64], sw: &[f64], c: f64, th: &[f64], g: &mut [f64]) -> f64 {
    let d = x.cols; let (w, b) = (&th[..d], th[d]);
    g.iter_mut().for_each(|v| *v = 0.0); let mut f = 0.0;
    for (k, &r) in rows.iter().enumerate() {
        let z = y[k] * (x.dot_row(r, w) + b);
        let l = if z > 0.0 { (-z).exp().ln_1p() } else { -z + z.exp().ln_1p() };
        f += sw[k] * l; let s = -sw[k] * y[k] / (1.0 + z.exp());   // d loss / d (x w + b)
        x.add_row(r, s, &mut g[..d]); g[d] += s;
    }
    for j in 0..d { f += 0.5 * w[j] * w[j] / c; g[j] += w[j] / c }
    f
}

/// L-BFGS (memory 10, backtracking Armijo line search). Stops when max |gradient| < tol * max(1, |f|)... or after max_iter.
pub fn logreg(x: &Csr, rows: &[usize], y01: &[u8], c: f64, tol: f64, max_iter: usize) -> (Vec<f64>, usize) {
    let n = rows.len(); let n1 = y01.iter().filter(|&&v| v == 1).count() as f64; let n0 = n as f64 - n1;
    let y: Vec<f64> = y01.iter().map(|&v| if v == 1 { 1.0 } else { -1.0 }).collect();
    let sw: Vec<f64> = y01.iter().map(|&v| if v == 1 { n as f64 / (2.0 * n1) } else { n as f64 / (2.0 * n0) }).collect();
    let d = x.cols + 1; let mut th = vec![0.0; d]; let mut g = vec![0.0; d]; let mut f = loss_grad(x, rows, &y, &sw, c, &th, &mut g);
    let (mut ss, mut ys): (Vec<Vec<f64>>, Vec<Vec<f64>>) = (vec![], vec![]); let m = 10; let mut it = 0;
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(p, q)| p * q).sum::<f64>();
    let mut g2 = vec![0.0; d]; let mut t2 = vec![0.0; d];
    while it < max_iter {
        if g.iter().fold(0.0f64, |a, &v| a.max(v.abs())) < tol { break }
        // two-loop recursion
        let mut q = g.clone(); let k = ss.len(); let mut al = vec![0.0; k];
        for i in (0..k).rev() { let rho = 1.0 / dot(&ys[i], &ss[i]); al[i] = rho * dot(&ss[i], &q); for j in 0..d { q[j] -= al[i] * ys[i][j] } }
        let gamma = if k > 0 { dot(&ss[k - 1], &ys[k - 1]) / dot(&ys[k - 1], &ys[k - 1]) } else { 1.0 / g.iter().map(|v| v.abs()).fold(0.0, f64::max).max(1.0) };
        q.iter_mut().for_each(|v| *v *= gamma);
        for i in 0..k { let rho = 1.0 / dot(&ys[i], &ss[i]); let be = rho * dot(&ys[i], &q); for j in 0..d { q[j] += ss[i][j] * (al[i] - be) } }
        let slope = -dot(&g, &q); let mut step = 1.0; let f2;
        if slope >= 0.0 { ss.clear(); ys.clear(); continue }   // not a descent direction: restart from the gradient
        loop {
            for j in 0..d { t2[j] = th[j] - step * q[j] }
            let fv = loss_grad(x, rows, &y, &sw, c, &t2, &mut g2);
            if fv <= f + 1e-4 * step * slope || step < 1e-12 { f2 = fv; break }
            step *= 0.5;
        }
        if step < 1e-12 || f - f2 <= 1e-15 * f.abs() { th.copy_from_slice(&t2); it += 1; break }   // no more progress at double precision
        let s: Vec<f64> = (0..d).map(|j| t2[j] - th[j]).collect(); let yv: Vec<f64> = (0..d).map(|j| g2[j] - g[j]).collect();
        if dot(&s, &yv) > 1e-12 { ss.push(s); ys.push(yv); if ss.len() > m { ss.remove(0); ys.remove(0); } }
        th.copy_from_slice(&t2); g.copy_from_slice(&g2); f = f2; it += 1;
    }
    let _ = f; (th, it)
}

pub fn decision(x: &Csr, th: &[f64], r: usize) -> f64 { x.dot_row(r, &th[..x.cols]) + th[x.cols] }

pub fn nrows(x: &Csr) -> usize { x.rows() }

// ---------------------------------------------------------------- K2b tuned: u64 keys (Hangul syllables only, base 11173 as the numpy version), parallel sort

#[inline(never)]
pub fn doc_ngrams64(text: &str, lo: usize, hi: usize) -> Vec<(u64, u32)> {
    let cs: Vec<u64> = text.chars().map(|c| (c as u64).wrapping_sub(0xAC00) + 1).collect();
    let mut all: Vec<u64> = Vec::with_capacity(cs.len() * (hi - lo + 1));
    for n in lo..=hi.min(cs.len()) { for i in 0..=cs.len() - n { let mut k = 0u64; for j in 0..4 { k = k * 11173 + if j < n { cs[i + j] } else { 0 } } all.push(k) } }
    all.sort_unstable();
    let mut out: Vec<(u64, u32)> = Vec::with_capacity(all.len() / 2);
    for k in all { match out.last_mut() { Some(l) if l.0 == k => l.1 += 1, _ => out.push((k, 1)) } }
    out
}

pub fn count_matrix64(per_doc: &[Vec<(u64, u32)>], min_df: usize, max_df: f64, par: bool) -> (Vec<u64>, Vec<i64>, Vec<i32>, Vec<i64>) {
    use rayon::prelude::*;
    let mut all: Vec<u64> = per_doc.iter().flat_map(|d| d.iter().map(|x| x.0)).collect();
    if par { all.par_sort_unstable() } else { all.sort_unstable() }
    let max_count = max_df * per_doc.len() as f64; let mut vocab = Vec::new(); let mut i = 0;
    while i < all.len() { let mut j = i; while j < all.len() && all[j] == all[i] { j += 1 } let df = j - i; if df >= min_df && (df as f64) <= max_count { vocab.push(all[i]) } i = j; }
    let rows: Vec<(Vec<i32>, Vec<i64>)> = if par { per_doc.par_iter().map(|d| row64(d, &vocab)).collect() } else { per_doc.iter().map(|d| row64(d, &vocab)).collect() };
    let (mut indptr, mut idx, mut val) = (vec![0i64], Vec::new(), Vec::new());
    for (a, b) in rows { idx.extend(a); val.extend(b); indptr.push(idx.len() as i64) }
    (vocab, indptr, idx, val)
}

fn row64(d: &[(u64, u32)], vocab: &[u64]) -> (Vec<i32>, Vec<i64>) {
    // both sorted: a merge instead of a binary search per n-gram
    let (mut a, mut b) = (Vec::new(), Vec::new()); let mut p = 0;
    for &(k, c) in d { while p < vocab.len() && vocab[p] < k { p += 1 } if p < vocab.len() && vocab[p] == k { a.push(p as i32); b.push(c as i64) } }
    (a, b)
}

pub fn unpack64(k: u64) -> String { (0..4).rev().filter_map(|j| { let c = (k / 11173u64.pow(j)) % 11173; if c == 0 { None } else { char::from_u32(0xAC00 + c as u32 - 1) } }).collect() }

// ---------------------------------------------------------------- P1 prototype: exact global alignment with affine gaps (Gotoh), score only, linear memory

/// match +2, mismatch -1, gap open -3, gap extend -1 (gap of length k costs 3 + (k-1)).
#[inline(never)]
pub fn gotoh(a: &[u16], b: &[u16]) -> i32 {
    const M: i32 = 2; const X: i32 = -1; const O: i32 = -3; const E: i32 = -1; const NEG: i32 = i32::MIN / 4;
    let n = b.len();
    let mut h = vec![0i32; n + 1]; let mut f = vec![NEG; n + 1];     // h: best ending here; f: ending with a gap in a (vertical)
    for j in 1..=n { h[j] = O + (j as i32 - 1) * E }
    for (i, &ai) in a.iter().enumerate() {
        let mut diag = h[0]; h[0] = O + i as i32 * E; let mut e = NEG;   // e: gap in b (horizontal)
        #[cfg(not(feature = "unchecked"))]
        for j in 1..=n {
            e = (e + E).max(h[j - 1] + O);
            f[j] = (f[j] + E).max(h[j] + O);
            let s = diag + if ai == b[j - 1] { M } else { X };
            diag = h[j]; h[j] = s.max(e).max(f[j]);
        }
        #[cfg(feature = "unchecked")]
        unsafe { for j in 1..=n {
            e = (e + E).max(*h.get_unchecked(j - 1) + O);
            let fj = (*f.get_unchecked(j) + E).max(*h.get_unchecked(j) + O); *f.get_unchecked_mut(j) = fj;
            let s = diag + if ai == *b.get_unchecked(j - 1) { M } else { X };
            diag = *h.get_unchecked(j); *h.get_unchecked_mut(j) = s.max(e).max(fj);
        } }
    }
    h[n]
}
