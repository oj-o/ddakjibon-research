//! C5 of study 10: three analysis kernels of the Ddakjibon study, written so that the same code runs natively and as
//! wasm32, and gives the numbers of the Python originals bit for bit.
//!
//! - gboot: ch_people.gdiff (group bootstrap difference) and ch_people.holm, including numpy's own random stream
//!   (PCG64, Generator.integers with Lemire's bounded method and the 32-bit buffer), numpy's pairwise summation and
//!   numpy.percentile (linear, with numpy's two-sided lerp). The PCG64 state at the call is an input.
//! - fitch: br_stemma.trees / fitch / best_tree / splits, with bootstrap columns from np.random.default_rng(r)
//!   (SeedSequence -> PCG64), so only the seeds 0..B-1 are needed.
//! - flat: genre_reuse.flat(places=True, ready=True) as in study 9 (table built at compile time).
//! - fpprobe: transcendental functions, fused multiply-add and NaN bits, to compare float semantics across targets.
//!
//! All entry points take and return byte blobs of little-endian u64 words (see `run`), so the native CLI and the wasm
//! module execute exactly the same code path.

// ---------------------------------------------------------------- numpy PCG64 and Generator.integers

const PCG_MULT: u128 = 0x2360_ED05_1FC6_5DA4_4385_DF64_9FCC_F645;

pub struct Pcg64 { state: u128, inc: u128, has32: bool, u32buf: u32 }

impl Pcg64 {
    pub fn from_state(state: u128, inc: u128, has32: bool, u32buf: u32) -> Self { Pcg64 { state, inc, has32, u32buf } }
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_mul(PCG_MULT).wrapping_add(self.inc);
        let x = ((self.state >> 64) as u64) ^ (self.state as u64);
        x.rotate_right((self.state >> 122) as u32)
    }
    /// numpy's next_uint32 for PCG64: the low half first, the high half kept for the next call.
    #[inline]
    pub fn next_u32(&mut self) -> u32 {
        if self.has32 { self.has32 = false; return self.u32buf }
        let x = self.next_u64(); self.has32 = true; self.u32buf = (x >> 32) as u32; x as u32
    }
    /// Generator.integers(0, n) for 1 <= n < 2^32 (buffered_bounded_lemire_uint32).
    #[inline]
    pub fn below(&mut self, n: u32) -> u32 {
        if n == 1 { return 0 }
        let rng = n - 1;
        let mut m = self.next_u32() as u64 * n as u64; let mut left = m as u32;
        if left < n {
            let thr = (u32::MAX - rng) % n;
            while left < thr { m = self.next_u32() as u64 * n as u64; left = m as u32; }
        }
        (m >> 32) as u32
    }
    /// np.random.default_rng(seed) for a seed below 2^32: SeedSequence(seed).generate_state(4, uint64), then pcg64_set_seed.
    pub fn from_seed(seed: u32) -> Self {
        const INIT_A: u32 = 0x43b0_d7e5; const MULT_A: u32 = 0x931e_8875; const INIT_B: u32 = 0x8b51_f9dd; const MULT_B: u32 = 0x58f3_8ded;
        const MIX_L: u32 = 0xca01_f9dd; const MIX_R: u32 = 0x4973_f715;
        let mut hc = INIT_A;
        let mut hashmix = |v: u32| { let mut v = v ^ hc; hc = hc.wrapping_mul(MULT_A); v = v.wrapping_mul(hc); v ^ (v >> 16) };
        let mut mixer = [0u32; 4];
        for (i, x) in mixer.iter_mut().enumerate() { *x = hashmix(if i == 0 { seed } else { 0 }) }
        for s in 0..4 { for d in 0..4 { if s != d { let h = hashmix(mixer[s]); let r = MIX_L.wrapping_mul(mixer[d]).wrapping_sub(MIX_R.wrapping_mul(h)); mixer[d] = r ^ (r >> 16); } } }
        let mut h = INIT_B; let mut st = [0u32; 8];
        for (i, x) in st.iter_mut().enumerate() { let mut v = mixer[i % 4] ^ h; h = h.wrapping_mul(MULT_B); v = v.wrapping_mul(h); *x = v ^ (v >> 16); }
        let w = |i: usize| (st[2 * i] as u64) | ((st[2 * i + 1] as u64) << 32);
        let init = ((w(0) as u128) << 64) | w(1) as u128; let seq = ((w(2) as u128) << 64) | w(3) as u128;
        let mut p = Pcg64 { state: 0, inc: (seq << 1) | 1, has32: false, u32buf: 0 };
        p.next_u64(); p.state = p.state.wrapping_add(init); p.next_u64(); p
    }
}

// ---------------------------------------------------------------- numpy summation, mean, percentile

/// numpy's pairwise_sum for float64 (blocks of 128, eight accumulators): np.sum of a contiguous array.
pub fn np_sum(a: &[f64]) -> f64 {
    let n = a.len();
    if n < 8 { let mut r = 0.0; for &x in a { r += x } r }
    else if n <= 128 {
        let mut r = [0.0f64; 8]; r.copy_from_slice(&a[..8]); let mut i = 8;
        while i < n - n % 8 { for j in 0..8 { r[j] += a[i + j] } i += 8; }
        let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        while i < n { res += a[i]; i += 1 }
        res
    } else { let mut n2 = n / 2; n2 -= n2 % 8; np_sum(&a[..n2]) + np_sum(&a[n2..]) }
}

pub fn np_mean(a: &[f64]) -> f64 { np_sum(a) / a.len() as f64 }

/// numpy.percentile(v, q), method "linear" (numpy >= 1.22): virtual index (n-1) * (q/100), two-sided lerp.
pub fn np_percentile(sorted: &[f64], q: f64) -> f64 {
    let n = sorted.len(); let vi = (n - 1) as f64 * (q / 100.0); let lo = vi.floor(); let g = vi - lo;
    let lo = lo as usize; let hi = (lo + 1).min(n - 1); let (a, b) = (sorted[lo], sorted[hi]); let d = b - a;
    if g >= 0.5 { b - d * (1.0 - g) } else { a + d * g }
}

// ---------------------------------------------------------------- ch_people.gdiff and holm

pub struct GdiffOut { pub diff: f64, pub ci: [f64; 2], pub p: f64, pub le0: u64, pub ge0: u64 }

/// Group sums of v and group sizes, groups in ascending label order (labels are ranks 0, 1, ...), as ch_people.gdiff's prep.
fn prep(v: &[f64], g: &[u64]) -> (Vec<f64>, Vec<i64>) {
    let mut labels: Vec<u64> = g.to_vec(); labels.sort_unstable(); labels.dedup();
    let mut s = Vec::with_capacity(labels.len()); let mut n = Vec::with_capacity(labels.len()); let mut buf = Vec::new();
    for &l in &labels { buf.clear(); for (k, &x) in g.iter().enumerate() { if x == l { buf.push(v[k]) } } s.push(np_sum(&buf)); n.push(buf.len() as i64); }
    (s, n)
}

/// ch_people.gdiff with B replicates drawn from `rng` exactly as numpy does; values unrounded. `d` receives the replicates.
pub fn gdiff(va: &[f64], ga: &[u64], vb: &[f64], gb: &[u64], b: usize, rng: &mut Pcg64, d: &mut Vec<f64>) -> GdiffOut {
    let ((sa, na), (sb, nb)) = (prep(va, ga), prep(vb, gb));
    let (la, lb) = (sa.len() as u32, sb.len() as u32);
    d.clear(); let (mut xa, mut xb) = (Vec::with_capacity(la as usize), Vec::with_capacity(lb as usize));
    for _ in 0..b {
        // i = rng.integers(0, len(sa), len(sa)) first, then j for b; numpy sums the picked values pairwise, the counts exactly
        xa.clear(); let mut ca = 0i64; for _ in 0..la { let k = rng.below(la) as usize; xa.push(sa[k]); ca += na[k]; }
        xb.clear(); let mut cb = 0i64; for _ in 0..lb { let k = rng.below(lb) as usize; xb.push(sb[k]); cb += nb[k]; }
        d.push(np_sum(&xb) / cb as f64 - np_sum(&xa) / ca as f64);
    }
    let le0 = d.iter().filter(|&&x| x <= 0.0).count() as u64; let ge0 = d.iter().filter(|&&x| x >= 0.0).count() as u64;
    let bf = b as f64; let q = (le0 as f64 / bf).min(ge0 as f64 / bf);
    let p = (2.0 * q + 1.0 / bf).min(1.0);
    let diff = np_mean(vb) - np_mean(va);
    let mut s = d.clone(); s.sort_by(|x, y| x.partial_cmp(y).unwrap());
    GdiffOut { diff, ci: [np_percentile(&s, 2.5), np_percentile(&s, 97.5)], p, le0, ge0 }
}

/// Python round(x, nd) for the values used here (p and Holm p are multiples of 1/2000, so no ties and no doubt).
pub fn round_to(x: f64, nd: i32) -> f64 { let f = 10f64.powi(nd); (x * f).round() / f }

/// ch_people.holm on already rounded p values, in the given (insertion) order: stable sort by p, running max, rounded to 4.
pub fn holm(p: &[f64]) -> Vec<f64> {
    let mut o: Vec<usize> = (0..p.len()).collect(); o.sort_by(|&i, &j| p[i].partial_cmp(&p[j]).unwrap());   // stable
    let (mut run, mut out, m) = (0.0f64, vec![0.0; p.len()], p.len());
    for (r, &i) in o.iter().enumerate() { run = run.max((p[i] * (m - r) as f64).min(1.0)); out[i] = round_to(run, 4); }
    out
}

// ---------------------------------------------------------------- br_stemma: trees, fitch, best_tree, splits

/// br_stemma.trees(n): every unrooted binary tree on n leaves by stepwise addition, edges in the Python order.
pub fn trees(n: usize) -> Vec<Vec<(usize, usize)>> {
    let mut out = vec![vec![(0, n), (1, n), (2, n)]];
    for leaf in 3..n {
        let mut nxt = Vec::with_capacity(out.len() * (2 * leaf - 3));
        for t in &out {
            let inner = n + leaf - 2;
            for k in 0..t.len() { let (a, b) = t[k]; let mut e = t[..k].to_vec(); e.extend_from_slice(&t[k + 1..]); e.extend([(a, inner), (inner, b), (leaf, inner)]); nxt.push(e); }
        }
        out = nxt;
    }
    out
}

fn adjacency(t: &[(usize, usize)]) -> Vec<Vec<usize>> {
    let nodes = t.iter().map(|e| e.0.max(e.1)).max().unwrap() + 1; let mut adj = vec![Vec::new(); nodes];
    for &(a, b) in t { adj[a].push(b); adj[b].push(a); }   // same insertion order as Python's defaultdict(list)
    adj
}

/// Total Fitch length of tree t over the columns `cols` of m (n x s, witness-major), rooted at node n as br_stemma.fitch.
pub fn fitch_len(t: &[(usize, usize)], m: &[u32], n: usize, s: usize, cols: &[u32]) -> i64 {
    let adj = adjacency(t); let mut cost = 0i64; let k = cols.len();
    fn down(v: usize, up: usize, n: usize, adj: &[Vec<usize>], m: &[u32], s: usize, cols: &[u32], cost: &mut i64) -> Vec<u32> {
        if v < n { return cols.iter().map(|&c| { let x = m[v * s + c as usize]; if x == 0 { 0xFFFF } else { x } }).collect() }
        let sets: Vec<Vec<u32>> = adj[v].iter().filter(|&&c| c != up).map(|&c| down(c, v, n, adj, m, s, cols, cost)).collect();
        let mut it = sets.into_iter(); let mut x = it.next().unwrap();
        for y in it { for q in 0..x.len() { let both = x[q] & y[q]; if both == 0 { *cost += 1; x[q] |= y[q] } else { x[q] = both } } }
        x
    }
    let _ = k; down(n, usize::MAX, n, &adj, m, s, cols, &mut cost);
    cost
}

/// br_stemma.best_tree: (first shortest tree, its length, ties).
pub fn best_tree(ts: &[Vec<(usize, usize)>], m: &[u32], n: usize, s: usize, cols: &[u32]) -> (usize, i64, usize) {
    let lens: Vec<i64> = ts.iter().map(|t| fitch_len(t, m, n, s, cols)).collect();
    let best = *lens.iter().min().unwrap(); (lens.iter().position(|&l| l == best).unwrap(), best, lens.iter().filter(|&&l| l == best).count())
}

/// br_stemma.splits: inner edges as leaf sets (bit masks), each the smaller side (ties: by sorted members).
pub fn splits(t: &[(usize, usize)], n: usize) -> Vec<u32> {
    let adj = adjacency(t);
    fn below(v: usize, up: usize, n: usize, adj: &[Vec<usize>]) -> u32 { if v < n { 1 << v } else { adj[v].iter().filter(|&&c| c != up).map(|&c| below(c, v, n, adj)).fold(0, |a, b| a | b) } }
    let all = (1u32 << n) - 1; let mut out = Vec::new();
    let key = |q: u32| { let v: Vec<u32> = (0..n as u32).filter(|i| q >> i & 1 == 1).collect(); (q.count_ones(), v) };
    for &(a, b) in t { if a >= n && b >= n { let q = below(b, a, n, &adj); let c = all ^ q; out.push(if key(q) <= key(c) { q } else { c }); } }
    out.sort_unstable(); out.dedup(); out
}

// ---------------------------------------------------------------- genre_reuse.flat (study 9's port)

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

pub static FLAT_LUT: [u16; 11172] = { let mut t = [0u16; 11172]; let mut i = 0; while i < 11172 { t[i] = map_syllable(i as u32) as u16; i += 1; } t };

pub fn flat(text: &str, out: &mut Vec<u16>, places: &mut Vec<u32>) {
    for (k, c) in text.chars().enumerate() { let o = (c as u32).wrapping_sub(0xAC00); if o < 11172 { out.push(FLAT_LUT[o as usize]); places.push(k as u32); } }
}

// ---------------------------------------------------------------- blobs

fn words(b: &[u8]) -> Vec<u64> { b.chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect() }
fn bytes(w: &[u64]) -> Vec<u8> { w.iter().flat_map(|x| x.to_le_bytes()).collect() }

/// gboot blob: [ntests, B]; per test [family (u64::MAX = none), state_hi, state_lo, inc_hi, inc_lo, has32, u32buf,
/// na, va bits.., ga.., nb, vb bits.., gb..]. Out per test: [diff, ci_lo, ci_hi, p, le0, ge0, p_round4, p_holm] (f64 bits;
/// p_holm NaN when the test is in no family), then the FNV-1a hash of all replicates' bits as one word.
pub fn run_gboot(inp: &[u8]) -> Vec<u8> {
    let w = words(inp); let (nt, b) = (w[0] as usize, w[1] as usize); let mut at = 2;
    let mut res: Vec<[f64; 8]> = Vec::with_capacity(nt); let mut fam = Vec::with_capacity(nt); let mut d = Vec::new(); let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for _ in 0..nt {
        let f = w[at]; let st = ((w[at + 1] as u128) << 64) | w[at + 2] as u128; let inc = ((w[at + 3] as u128) << 64) | w[at + 4] as u128;
        let mut rng = Pcg64::from_state(st, inc, w[at + 5] != 0, w[at + 6] as u32); at += 7;
        let na = w[at] as usize; at += 1; let va: Vec<f64> = w[at..at + na].iter().map(|&x| f64::from_bits(x)).collect(); at += na; let ga = w[at..at + na].to_vec(); at += na;
        let nb = w[at] as usize; at += 1; let vb: Vec<f64> = w[at..at + nb].iter().map(|&x| f64::from_bits(x)).collect(); at += nb; let gb = w[at..at + nb].to_vec(); at += nb;
        let o = gdiff(&va, &ga, &vb, &gb, b, &mut rng, &mut d);
        for x in &d { for byte in x.to_bits().to_le_bytes() { h = (h ^ byte as u64).wrapping_mul(0x100_0000_01b3) } }
        res.push([o.diff, o.ci[0], o.ci[1], o.p, o.le0 as f64, o.ge0 as f64, round_to(o.p, 4), f64::NAN]); fam.push(f);
    }
    let mut fams: Vec<u64> = fam.iter().copied().filter(|&f| f != u64::MAX).collect(); fams.sort_unstable(); fams.dedup();
    for f in fams { let ix: Vec<usize> = (0..nt).filter(|&i| fam[i] == f).collect(); let ph = holm(&ix.iter().map(|&i| res[i][6]).collect::<Vec<_>>()); for (k, &i) in ix.iter().enumerate() { res[i][7] = ph[k] } }
    let mut out: Vec<u64> = res.iter().flat_map(|r| r.iter().map(|x| x.to_bits())).collect(); out.push(h); bytes(&out)
}

/// fitch blob: [n, s, boot, m (n*s words)]. Out: [best, length, ties, tops (boot words), nsplits, (mask, support)..].
pub fn run_fitch(inp: &[u8]) -> Vec<u8> {
    let w = words(inp); let (n, s, nb) = (w[0] as usize, w[1] as usize, w[2] as usize); let m: Vec<u32> = w[3..3 + n * s].iter().map(|&x| x as u32).collect();
    let ts = trees(n); let all: Vec<u32> = (0..s as u32).collect();
    let (k, len, ties) = best_tree(&ts, &m, n, s, &all);
    let tops: Vec<usize> = (0..nb).map(|r| { let mut g = Pcg64::from_seed(r as u32); let cols: Vec<u32> = (0..s).map(|_| g.below(s as u32)).collect(); best_tree(&ts, &m, n, s, &cols).0 }).collect();
    let real = splits(&ts[k], n);
    let mut out = vec![k as u64, len as u64, ties as u64]; out.extend(tops.iter().map(|&t| t as u64)); out.push(real.len() as u64);
    for &q in &real { out.push(q as u64); out.push(tops.iter().filter(|&&t| splits(&ts[t], n).contains(&q)).count() as u64); }
    bytes(&out)
}

/// flat blob: UTF-8 texts separated by NUL. Out: [count], u16 flat syllables (padded to 8 bytes), u32 places (per text).
pub fn run_flat(inp: &[u8]) -> Vec<u8> {
    let (mut f, mut p) = (Vec::new(), Vec::new());
    for t in inp.split(|&c| c == 0) { if t.is_empty() { continue } flat(std::str::from_utf8(t).unwrap(), &mut f, &mut p); }
    let mut out = (f.len() as u64).to_le_bytes().to_vec(); for x in &f { out.extend(x.to_le_bytes()) } while out.len() % 8 != 0 { out.push(0) }
    for x in &p { out.extend(x.to_le_bytes()) } out
}

/// fpprobe: for x on a fixed grid (blob [count] of f64 bits), exp, ln, sin, cos, tan, atan, powf(x, 1/3), ln_1p, sqrt,
/// mul_add(x, x, -1), x*x-1, and a few NaN constructions. Out: f64 bits, function-major.
pub fn run_fpprobe(inp: &[u8]) -> Vec<u8> {
    let w = words(inp); let xs: Vec<f64> = w[1..1 + w[0] as usize].iter().map(|&x| f64::from_bits(x)).collect();
    #[cfg(not(feature = "portable-math"))]
    let fs: [fn(f64) -> f64; 11] = [f64::exp, f64::ln, f64::sin, f64::cos, f64::tan, f64::atan, |x| x.powf(1.0 / 3.0), f64::ln_1p, f64::sqrt, |x| x.mul_add(x, -1.0), |x| x * x - 1.0];
    #[cfg(feature = "portable-math")]
    let fs: [fn(f64) -> f64; 11] = [libm::exp, libm::log, libm::sin, libm::cos, libm::tan, libm::atan, |x| libm::pow(x, 1.0 / 3.0), libm::log1p, libm::sqrt, |x| libm::fma(x, x, -1.0), |x| x * x - 1.0];
    let mut out: Vec<u64> = Vec::new();
    for f in fs { for &x in &xs { out.push(std::hint::black_box(f)(std::hint::black_box(x)).to_bits()) } }
    let z = std::hint::black_box(0.0f64); let nan = std::hint::black_box(f64::NAN);
    out.extend([(z / z).to_bits(), (-(z / z)).to_bits(), (nan + 1.0).to_bits(), (nan * -1.0).to_bits(), (f64::INFINITY - f64::INFINITY).to_bits(), (-nan).abs().to_bits(), (z.sqrt() * -1.0).to_bits(), nan.min(1.0).to_bits(), (z / z).max(1.0).to_bits()]);
    bytes(&out)
}

/// One entry for every target: kind 1 gboot, 2 fitch, 3 flat, 4 fpprobe.
pub fn run(kind: u32, inp: &[u8]) -> Vec<u8> {
    match kind { 1 => run_gboot(inp), 2 => run_fitch(inp), 3 => run_flat(inp), 4 => run_fpprobe(inp), _ => Vec::new() }
}

// ---------------------------------------------------------------- wasm exports (C ABI, no bindings crate)

static mut OUT: Vec<u8> = Vec::new();

/// Allocate `len` bytes for the input and return the pointer (the caller writes into the module's memory).
#[unsafe(no_mangle)]
pub extern "C" fn c5_alloc(len: usize) -> *mut u8 { let mut v = vec![0u8; len]; let p = v.as_mut_ptr(); std::mem::forget(v); p }

#[unsafe(no_mangle)]
pub unsafe extern "C" fn c5_free(p: *mut u8, len: usize) { unsafe { drop(Vec::from_raw_parts(p, len, len)) } }

/// Run kernel `kind` on the input at p..p+len; returns the output length; the output is at c5_out_ptr().
#[unsafe(no_mangle)]
pub unsafe extern "C" fn c5_run(kind: u32, p: *const u8, len: usize) -> usize {
    let inp = unsafe { std::slice::from_raw_parts(p, len) }; let o = run(kind, inp);
    unsafe { let out = &mut *std::ptr::addr_of_mut!(OUT); *out = o; out.len() }
}

#[unsafe(no_mangle)]
pub extern "C" fn c5_out_ptr() -> *const u8 { unsafe { (*std::ptr::addr_of!(OUT)).as_ptr() } }
