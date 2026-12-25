//! R4 of the Rust study (RESULTS_RUST_METHODS.md): methods that were cut or kept small in Python for cost.
//! Each part names the Python function it follows. Outputs are checked against Python by scripts/rs_m_*.py.

// ---------------------------------------------------------------- random numbers: xoshiro256++ seeded by splitmix64

pub struct Rng { s: [u64; 4] }

fn splitmix(x: &mut u64) -> u64 {
    *x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *x;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

impl Rng {
    pub fn new(seed: u64) -> Self { let mut x = seed; Rng { s: [splitmix(&mut x), splitmix(&mut x), splitmix(&mut x), splitmix(&mut x)] } }
    /// Seed for stream (a, b, c) of a run: same numbers whatever the thread count.
    pub fn stream(seed: u64, a: u64, b: u64) -> Self { let mut x = seed ^ a.wrapping_mul(0xD1B5_4A32_D192_ED03) ^ b.wrapping_mul(0x8CB9_2BA7_2F3D_8DD7); Rng::new(splitmix(&mut x)) }
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let r = (self.s[0].wrapping_add(self.s[3])).rotate_left(23).wrapping_add(self.s[0]);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0]; self.s[3] ^= self.s[1]; self.s[1] ^= self.s[2]; self.s[0] ^= self.s[3];
        self.s[2] ^= t; self.s[3] = self.s[3].rotate_left(45);
        r
    }
    /// Uniform integer in 0..n (Lemire's multiply-shift with rejection: no modulo bias).
    #[inline]
    pub fn below(&mut self, n: u64) -> u64 {
        let mut m = (self.next_u64() as u128) * (n as u128);
        if (m as u64) < n {
            let t = n.wrapping_neg() % n;
            while (m as u64) < t { m = (self.next_u64() as u128) * (n as u128); }
        }
        (m >> 64) as u64
    }
    #[inline]
    pub fn unit(&mut self) -> f64 { (self.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64) }
}

// ---------------------------------------------------------------- R4-b group bootstrap difference: ch_people.gdiff

/// One side of a test: per leakage group, the sum of the book values and the number of books.
pub struct Side { pub s: Vec<f64>, pub n: Vec<f64> }

impl Side {
    /// sum(s[k]) / sum(n[k]) for the resampled groups k.
    #[inline]
    pub fn ratio(&self, pick: impl Iterator<Item = usize>) -> f64 {
        let (mut a, mut b) = (0.0, 0.0);
        for k in pick { a += self.s[k]; b += self.n[k]; }
        a / b
    }
    pub fn mean(&self) -> f64 { self.s.iter().sum::<f64>() / self.n.iter().sum::<f64>() }
}

/// One bootstrap replicate of mean(b) - mean(a), groups resampled within each side, numbers drawn from rng.
#[inline]
pub fn gdiff_rep(a: &Side, b: &Side, rng: &mut Rng) -> f64 {
    let (la, lb) = (a.s.len() as u64, b.s.len() as u64);
    // the order of draws follows Python: all of a, then all of b
    let ra = { let (mut x, mut y) = (0.0, 0.0); for _ in 0..la { let k = rng.below(la) as usize; x += a.s[k]; y += a.n[k]; } x / y };
    let rb = { let (mut x, mut y) = (0.0, 0.0); for _ in 0..lb { let k = rng.below(lb) as usize; x += b.s[k]; y += b.n[k]; } x / y };
    rb - ra
}

/// numpy.percentile(v, q) with the default linear interpolation; v is sorted in place.
pub fn percentile(v: &mut [f64], qs: &[f64]) -> Vec<f64> {
    v.sort_by(|x, y| x.partial_cmp(y).unwrap());
    let n = v.len();
    qs.iter().map(|q| {
        let h = (n - 1) as f64 * q / 100.0; let lo = h.floor() as usize; let hi = (lo + 1).min(n - 1);
        v[lo] + (h - lo as f64) * (v[hi] - v[lo])
    }).collect()
}

/// ch_people.holm without rounding: step-down adjusted p in the input order.
pub fn holm(p: &[f64]) -> Vec<f64> {
    let mut order: Vec<usize> = (0..p.len()).collect();
    order.sort_by(|&i, &j| p[i].partial_cmp(&p[j]).unwrap().then(i.cmp(&j)));
    let (mut run, mut out, m) = (0.0f64, vec![0.0; p.len()], p.len());
    for (r, &i) in order.iter().enumerate() { run = run.max((p[i] * (m - r) as f64).min(1.0)); out[i] = run; }
    out
}

// ---------------------------------------------------------------- R4-a alignment: affine-gap global alignment (Gotoh) in a band around seed anchors

/// Scores (fixed before looking at any family): match +2, mismatch -1, a gap of length L costs open + extend * L.
#[derive(Clone, Copy)]
pub struct Scores { pub mat: i32, pub mis: i32, pub open: i32, pub ext: i32 }

/// Anchors: k-mers that occur exactly once in a and once in b, then the longest chain increasing in both (patience LIS).
pub fn anchors(a: &[u32], b: &[u32], k: usize) -> Vec<(usize, usize)> {
    use std::collections::HashMap;
    if a.len() < k || b.len() < k { return vec![]; }
    let key = |s: &[u32], i: usize| { let mut h: u64 = 0xcbf2_9ce4_8422_2325; for &c in &s[i..i + k] { h = (h ^ c as u64).wrapping_mul(0x100_0000_01b3); } h };
    let mut ca: HashMap<u64, (u32, usize)> = HashMap::new();
    for i in 0..=a.len() - k { let e = ca.entry(key(a, i)).or_insert((0, i)); e.0 += 1; }
    let mut cb: HashMap<u64, (u32, usize)> = HashMap::new();
    for j in 0..=b.len() - k { let e = cb.entry(key(b, j)).or_insert((0, j)); e.0 += 1; }
    let mut pairs: Vec<(usize, usize)> = ca.iter().filter(|(_, v)| v.0 == 1).filter_map(|(h, v)| cb.get(h).filter(|w| w.0 == 1).map(|w| (v.1, w.1)))
        .filter(|&(i, j)| a[i..i + k] == b[j..j + k]).collect();
    pairs.sort();
    // LIS on j
    let mut tails: Vec<usize> = vec![]; let mut prev = vec![usize::MAX; pairs.len()];
    for (x, &(_, j)) in pairs.iter().enumerate() {
        let p = tails.partition_point(|&t| pairs[t].1 < j);
        if p > 0 { prev[x] = tails[p - 1]; }
        if p == tails.len() { tails.push(x) } else { tails[p] = x }
    }
    let mut out = vec![]; let mut x = *tails.last().unwrap_or(&usize::MAX);
    while x != usize::MAX { out.push(pairs[x]); x = prev[x]; }
    out.reverse(); out
}

/// Global affine-gap alignment of a and b inside a band of half-width w around the line through the anchors.
/// Returns the columns as (Some(i), Some(j)) aligned, (Some(i), None) a deleted from b, (None, Some(j)) inserted in b; and the score.
pub fn gotoh_band(a: &[u32], b: &[u32], sc: Scores, w: usize, anc: &[(usize, usize)]) -> (Vec<(Option<usize>, Option<usize>)>, i32) {
    let (n, m) = (a.len(), b.len());
    const NEG: i32 = i32::MIN / 4;
    let ok = |v: i32| v > NEG / 2;
    // centre of the band for each row (interpolated between anchors; both ends pinned)
    let mut pts = vec![(0usize, 0usize)];
    for &(i, j) in anc { let &(pi, pj) = pts.last().unwrap(); if i > pi && j >= pj && i < n && j <= m { pts.push((i, j)) } }
    pts.push((n, m));
    let mut cen = vec![0usize; n + 1]; let mut s = 0;
    for i in 0..=n {
        while s + 2 < pts.len() && pts[s + 1].0 <= i { s += 1 }
        let ((i0, j0), (i1, j1)) = (pts[s], pts[s + 1]);
        cen[i] = if i1 == i0 { j1 } else { (j0 as f64 + (j1 as f64 - j0 as f64) * (i as f64 - i0 as f64) / (i1 - i0) as f64).round().clamp(0.0, m as f64) as usize };
    }
    let lo: Vec<usize> = (0..=n).map(|i| if i == 0 { 0 } else { cen[i].min(cen[i - 1]).saturating_sub(w) }).collect();
    let hi: Vec<usize> = (0..=n).map(|i| if i == n { m } else { (cen[i].max(cen[i + 1]) + w).min(m) }).collect();
    let (go, ge) = (sc.open, sc.ext);
    let best3 = |x: i32, y: i32, z: i32| -> (i32, u8) { if x >= y && x >= z { (x, 0) } else if y >= z { (y, 1) } else { (z, 2) } };
    // row 0
    let w0 = hi[0] - lo[0] + 1;
    let (mut pm, mut px, mut py) = (vec![NEG; w0], vec![NEG; w0], vec![NEG; w0]);
    let mut tb: Vec<Vec<u8>> = Vec::with_capacity(n + 1);
    let mut t0 = vec![0u8; w0]; pm[0] = 0;
    for j in 1..=hi[0] { py[j] = -go - ge * j as i32; t0[j] = if j == 1 { 0 } else { 2 << 4 }; }
    tb.push(t0);
    for i in 1..=n {
        let (l, h, pl, ph) = (lo[i], hi[i], lo[i - 1], hi[i - 1]);
        let get = |v: &Vec<i32>, j: usize| if j >= pl && j <= ph { v[j - pl] } else { NEG };
        let wd = h - l + 1;
        let (mut cm, mut cx, mut cy) = (vec![NEG; wd], vec![NEG; wd], vec![NEG; wd]); let mut t = vec![0u8; wd];
        for j in l..=h {
            let x = j - l; let mut code = 0u8;
            if j > 0 {
                let (v, k) = best3(get(&pm, j - 1), get(&px, j - 1), get(&py, j - 1));
                if ok(v) { cm[x] = v + if a[i - 1] == b[j - 1] { sc.mat } else { sc.mis }; code |= k; }
            }
            let (v, k) = best3(get(&pm, j) - go - ge, get(&px, j) - ge, get(&py, j) - go - ge);
            if ok(v) { cx[x] = v; code |= k << 2; }
            if x > 0 {
                let (v, k) = best3(cm[x - 1] - go - ge, cx[x - 1] - go - ge, cy[x - 1] - ge);
                if ok(v) { cy[x] = v; code |= k << 4; }
            }
            t[x] = code;
        }
        pm = cm; px = cx; py = cy; tb.push(t);
    }
    let x = m - lo[n];
    let (score, mut st) = best3(pm[x], px[x], py[x]);
    let (mut i, mut j) = (n, m); let mut cols = Vec::with_capacity(n + m);
    while i > 0 || j > 0 {
        let code = tb[i][j - lo[i]];
        match st {
            0 => { cols.push((Some(i - 1), Some(j - 1))); st = code & 3; i -= 1; j -= 1; }
            1 => { cols.push((Some(i - 1), None)); st = (code >> 2) & 3; i -= 1; }
            _ => { cols.push((None, Some(j - 1))); st = (code >> 4) & 3; j -= 1; }
        }
    }
    cols.reverse(); (cols, score)
}

/// Unbanded reference (full table) for checking the band on small inputs.
pub fn gotoh_full(a: &[u32], b: &[u32], sc: Scores) -> i32 {
    let (n, m) = (a.len(), b.len()); const NEG: i32 = i32::MIN / 4; let (go, ge) = (sc.open, sc.ext);
    let mut pm = vec![NEG; m + 1]; let mut px = vec![NEG; m + 1]; let mut py = vec![NEG; m + 1]; pm[0] = 0;
    for j in 1..=m { py[j] = -go - ge * j as i32 }
    for i in 1..=n {
        let mut cm = vec![NEG; m + 1]; let mut cx = vec![NEG; m + 1]; let mut cy = vec![NEG; m + 1];
        cx[0] = -go - ge * i as i32;
        for j in 1..=m {
            cm[j] = pm[j - 1].max(px[j - 1]).max(py[j - 1]) + if a[i - 1] == b[j - 1] { sc.mat } else { sc.mis };
            cx[j] = (pm[j] - go - ge).max(px[j] - ge).max(py[j] - go - ge);
            cy[j] = (cm[j - 1] - go - ge).max(cx[j - 1] - go - ge).max(cy[j - 1] - ge);
        }
        pm = cm; px = cx; py = cy;
    }
    pm[m].max(px[m]).max(py[m])
}
