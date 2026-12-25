//! R4-a / R4-e: maximum parsimony (Fitch) on a site matrix, exhaustive up to `max_exh` witnesses (the same tree order as
//! br_stemma.trees, so the first best tree is the same as Python's), branch and bound above; bootstrap of sites.
//! Usage: mp IN.json OUT.json
//! IN: {"m": [[mask per site] per witness], "boot": 300, "seed": 1, "max_exh": 9, "mode": "auto"|"exh"|"bnb", "check_trees": [tree index...]}
//! Masks: bit k = reading k; 0 = missing (any reading). OUT: length, tree (edges), ties, splits with bootstrap counts, timings.
use methods::Rng;
use rayon::prelude::*;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

type Tree = Vec<(u16, u16)>;

/// Data: patterns (distinct site columns) with counts. pat[p][taxon] = mask (0 replaced by all bits).
struct Data { n: usize, pat: Vec<Vec<u32>>, w: Vec<u64> }

fn compress(m: &[Vec<u32>]) -> (Data, Vec<usize>) {
    let n = m.len(); let s = if n > 0 { m[0].len() } else { 0 };
    let mut map: HashMap<Vec<u32>, usize> = HashMap::new(); let (mut pat, mut w, mut site_pat) = (vec![], vec![], vec![0; s]);
    for k in 0..s {
        let col: Vec<u32> = (0..n).map(|t| if m[t][k] == 0 { 0xFFFF } else { m[t][k] }).collect();
        let id = *map.entry(col.clone()).or_insert_with(|| { pat.push(col); w.push(0); pat.len() - 1 });
        w[id] += 1; site_pat[k] = id;
    }
    (Data { n, pat, w }, site_pat)
}

/// Per-pattern Fitch costs of a tree over leaves present (edges over leaf ids < n and inner ids >= n), rooted at inner node n.
fn fitch_costs(t: &Tree, d: &Data, nodes: usize, out: &mut [u8]) {
    // adjacency
    let mut adj: Vec<Vec<usize>> = vec![vec![]; nodes];
    for &(a, b) in t { adj[a as usize].push(b as usize); adj[b as usize].push(a as usize); }
    // postorder from root n
    let mut order = vec![]; let mut parent = vec![usize::MAX; nodes]; let mut st = vec![d.n]; parent[d.n] = d.n;
    while let Some(v) = st.pop() { order.push(v); for &c in &adj[v] { if parent[c] == usize::MAX { parent[c] = v; st.push(c) } } }
    let np = d.pat.len(); let mut set = vec![0u32; nodes * np];
    out.iter_mut().for_each(|x| *x = 0);
    for &v in order.iter().rev() {
        if v < d.n { for p in 0..np { set[v * np + p] = d.pat[p][v] } continue; }
        let mut first = true;
        for &c in &adj[v] {
            if c == parent[v] && v != d.n { continue }
            if first { for p in 0..np { set[v * np + p] = set[c * np + p] } first = false; continue; }
            for p in 0..np {
                let (x, y) = (set[v * np + p], set[c * np + p]); let b = x & y;
                if b == 0 { out[p] += 1; set[v * np + p] = x | y } else { set[v * np + p] = b }
            }
        }
    }
}

fn weighted(c: &[u8], w: &[u64]) -> u64 { c.iter().zip(w).map(|(&a, &b)| a as u64 * b).sum() }

/// br_stemma.trees(n): every unrooted binary tree by stepwise addition, in the same order.
fn all_trees(n: usize) -> Vec<Tree> {
    let mut out: Vec<Tree> = vec![vec![(0, n as u16), (1, n as u16), (2, n as u16)]];
    for leaf in 3..n {
        let inner = (n + leaf - 2) as u16; let mut nxt = Vec::with_capacity(out.len() * (2 * leaf - 3));
        for t in &out { for k in 0..t.len() { let (a, b) = t[k]; let mut u: Tree = t[..k].to_vec(); u.extend_from_slice(&t[k + 1..]); u.extend([(a, inner), (inner, b), (leaf as u16, inner)]); nxt.push(u); } }
        out = nxt;
    }
    out
}

fn add_leaf(t: &Tree, k: usize, leaf: usize, n: usize) -> Tree {
    let inner = (n + leaf - 2) as u16; let (a, b) = t[k]; let mut u: Tree = t[..k].to_vec(); u.extend_from_slice(&t[k + 1..]); u.extend([(a, inner), (inner, b), (leaf as u16, inner)]); u
}

/// br_stemma.splits: for each inner-inner edge the smaller side (ties: the lexicographically smaller list), as a leaf bitmask.
fn splits(t: &Tree, n: usize) -> Vec<u64> {
    let nodes = 2 * n - 2; let mut adj: Vec<Vec<usize>> = vec![vec![]; nodes];
    for &(a, b) in t { adj[a as usize].push(b as usize); adj[b as usize].push(a as usize); }
    fn below(v: usize, up: usize, adj: &Vec<Vec<usize>>, n: usize) -> u64 { if v < n { 1 << v } else { adj[v].iter().filter(|&&c| c != up).map(|&c| below(c, v, adj, n)).fold(0, |a, b| a | b) } }
    let all = if n == 64 { u64::MAX } else { (1u64 << n) - 1 };
    let mut out = vec![];
    for &(a, b) in t {
        let (a, b) = (a as usize, b as usize);
        if a >= n && b >= n {
            let q = below(b, a, &adj, n); let r = all & !q;
            let key = |z: u64| (z.count_ones(), (0..n).filter(|&i| z >> i & 1 == 1).collect::<Vec<_>>());
            out.push(if key(q) <= key(r) { q } else { r });
        }
    }
    out.sort(); out.dedup(); out
}

fn name(z: u64, n: usize) -> String { (0..n).filter(|&i| z >> i & 1 == 1).map(|i| i.to_string()).collect::<Vec<_>>().join(",") }

/// Branch and bound: depth-first stepwise addition in leaf order 3..n-1; a partial tree is cut when longer than the bound
/// (strictly, so the first optimal tree in enumeration order is kept whatever the thread timing). Returns (length, path).
fn bnb(d: &Data, w: &[u64], start_bound: u64) -> (u64, Vec<usize>, u64) {
    let n = d.n; let nodes = 2 * n - 2;
    let bound = AtomicU64::new(start_bound); let best: Mutex<(u64, Vec<usize>)> = Mutex::new((u64::MAX, vec![])); let visited = AtomicU64::new(0);
    fn rec(t: &Tree, leaf: usize, path: &mut Vec<usize>, d: &Data, w: &[u64], nodes: usize, bound: &AtomicU64, best: &Mutex<(u64, Vec<usize>)>, visited: &AtomicU64, buf: &mut Vec<u8>) {
        let n = d.n;
        for k in 0..t.len() {
            let u = add_leaf(t, k, leaf, n); fitch_costs(&u, d, nodes, buf); let len = weighted(buf, w); visited.fetch_add(1, Ordering::Relaxed);
            if len > bound.load(Ordering::Relaxed) { continue }
            path.push(k);
            if leaf + 1 == n {
                let mut b = best.lock().unwrap();
                if (len, &*path) < (b.0, &b.1) { *b = (len, path.clone()); }
                bound.fetch_min(len, Ordering::Relaxed);
            } else { rec(&u, leaf + 1, path, d, w, nodes, bound, best, visited, buf); }
            path.pop();
        }
    }
    let t3: Tree = vec![(0, n as u16), (1, n as u16), (2, n as u16)];
    // parallel over the partial trees with 6 leaves (up to 105), in order
    let mut level: Vec<(Tree, Vec<usize>)> = vec![(t3, vec![])];
    let mut leaf = 3;
    while leaf < n && level.len() < 64 { level = level.iter().flat_map(|(t, p)| (0..t.len()).map(move |k| { let mut q = p.clone(); q.push(k); (add_leaf(t, k, leaf, n), q) })).collect(); leaf += 1; }
    if leaf == n {
        // small n: everything enumerated already
        let mut buf = vec![0u8; d.pat.len()];
        for (t, p) in &level { fitch_costs(t, d, nodes, &mut buf); let len = weighted(&buf, w); let mut b = best.lock().unwrap(); if (len, p) < (b.0, &b.1) { *b = (len, p.clone()) } }
    } else {
        level.par_iter().for_each(|(t, p)| {
            let mut buf = vec![0u8; d.pat.len()]; fitch_costs(t, d, nodes, &mut buf);
            if weighted(&buf, w) > bound.load(Ordering::Relaxed) { return }
            let mut path = p.clone(); rec(t, leaf, &mut path, d, w, nodes, &bound, &best, &visited, &mut buf);
        });
    }
    let b = best.into_inner().unwrap(); (b.0, b.1, visited.into_inner())
}

fn tree_of(path: &[usize], n: usize) -> Tree { let mut t: Tree = vec![(0, n as u16), (1, n as u16), (2, n as u16)]; for (x, &k) in path.iter().enumerate() { t = add_leaf(&t, k, x + 3, n) } t }

/// Greedy stepwise addition for a starting bound.
fn greedy(d: &Data, w: &[u64]) -> u64 {
    let n = d.n; let nodes = 2 * n - 2; let mut t: Tree = vec![(0, n as u16), (1, n as u16), (2, n as u16)]; let mut buf = vec![0u8; d.pat.len()];
    for leaf in 3..n {
        let mut bestk = (u64::MAX, 0);
        for k in 0..t.len() { let u = add_leaf(&t, k, leaf, n); fitch_costs(&u, d, nodes, &mut buf); let l = weighted(&buf, w); if l < bestk.0 { bestk = (l, k) } }
        t = add_leaf(&t, bestk.1, leaf, n);
    }
    fitch_costs(&t, d, nodes, &mut buf); weighted(&buf, w)
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let inp: Value = serde_json::from_str(&std::fs::read_to_string(&a[1]).unwrap()).unwrap();
    let m: Vec<Vec<u32>> = inp["m"].as_array().unwrap().iter().map(|r| r.as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect()).collect();
    let boot = inp["boot"].as_u64().unwrap_or(300) as usize; let seed = inp["seed"].as_u64().unwrap_or(1);
    let max_exh = inp["max_exh"].as_u64().unwrap_or(9) as usize; let mode = inp["mode"].as_str().unwrap_or("auto").to_string();
    let (d, site_pat) = compress(&m); let n = d.n; let sites = site_pat.len(); let nodes = 2 * n - 2;
    let t0 = std::time::Instant::now();
    let exh = mode == "exh" || (mode == "auto" && n <= max_exh);
    // bootstrap weights: resample sites with replacement (pattern counts)
    let weights: Vec<Vec<u64>> = (0..boot).map(|r| { let mut rng = Rng::stream(seed, r as u64, 0); let mut w = vec![0u64; d.pat.len()]; for _ in 0..sites { w[site_pat[rng.below(sites as u64) as usize]] += 1 } w }).collect();
    let mut out = json!({"witnesses": n, "sites": sites, "patterns": d.pat.len(), "method": if exh { "exhaustive" } else { "branch_and_bound" }});
    let (best_t, length, ties, boot_trees): (Tree, u64, Value, Vec<Tree>);
    if exh {
        let ts = all_trees(n);
        // per tree per pattern costs, once
        let cost: Vec<Vec<u8>> = ts.par_iter().map(|t| { let mut c = vec![0u8; d.pat.len()]; fitch_costs(t, &d, nodes, &mut c); c }).collect();
        let pick = |w: &[u64]| -> (usize, u64, usize) {
            let lens: Vec<u64> = cost.iter().map(|c| weighted(c, w)).collect(); let mn = *lens.iter().min().unwrap();
            (lens.iter().position(|&x| x == mn).unwrap(), mn, lens.iter().filter(|&&x| x == mn).count())
        };
        let (k, l, nt) = pick(&d.w); best_t = ts[k].clone(); length = l; ties = json!(nt); out["tree_index"] = json!(k); out["trees"] = json!(ts.len());
        if let Some(ch) = inp["check_trees"].as_array() { out["check_lengths"] = json!(ch.iter().map(|x| weighted(&cost[x.as_u64().unwrap() as usize], &d.w)).collect::<Vec<_>>()); }
        // strict consensus of all equally short trees: a split counts only if every optimal tree has it
        let strict = |w: &[u64]| -> Vec<u64> {
            let lens: Vec<u64> = cost.iter().map(|c| weighted(c, w)).collect(); let mn = *lens.iter().min().unwrap();
            let mut acc: Option<Vec<u64>> = None;
            for (t, &x) in ts.iter().zip(&lens) { if x == mn { let s = splits(t, n); acc = Some(match acc { None => s, Some(a) => a.into_iter().filter(|q| s.contains(q)).collect() }); } }
            acc.unwrap()
        };
        let cons = strict(&d.w);
        let cb: Vec<Vec<u64>> = weights.par_iter().map(|w| strict(w)).collect();
        let mut cf: HashMap<u64, usize> = HashMap::new(); for v in &cb { for &s in v { *cf.entry(s).or_default() += 1 } }
        out["strict_consensus"] = json!(cons.iter().map(|&s| (name(s, n), cf.get(&s).copied().unwrap_or(0))).collect::<Vec<_>>());
        let mut cfa: Vec<(u64, usize)> = cf.into_iter().collect(); cfa.sort_by(|x, y| y.1.cmp(&x.1).then(x.0.cmp(&y.0)));
        out["boot_strict_freq"] = json!(cfa.iter().take(40).map(|&(s, c)| (name(s, n), c)).collect::<Vec<_>>());
        boot_trees = weights.par_iter().map(|w| ts[pick(w).0].clone()).collect();
    } else {
        let g = greedy(&d, &d.w); let (l, path, vis) = bnb(&d, &d.w, g); best_t = tree_of(&path, n); length = l; ties = Value::Null;
        out["greedy_length"] = json!(g); out["visited"] = json!(vis);
        let tb = std::time::Instant::now();
        boot_trees = weights.iter().map(|w| { let g = greedy(&d, w); let (_, p, _) = bnb(&d, w, g); tree_of(&p, n) }).collect();
        out["boot_seconds"] = json!(tb.elapsed().as_secs_f64());
    }
    let real = splits(&best_t, n);
    let mut freq: HashMap<u64, usize> = HashMap::new();
    for t in &boot_trees { for s in splits(t, n) { *freq.entry(s).or_default() += 1 } }
    let mut all: Vec<(u64, usize)> = freq.iter().map(|(&k, &v)| (k, v)).collect(); all.sort_by(|x, y| y.1.cmp(&x.1).then(x.0.cmp(&y.0)));
    out["length"] = json!(length); out["ties"] = ties; out["tree"] = json!(best_t);
    out["splits"] = json!(real.iter().map(|&s| (name(s, n), freq.get(&s).copied().unwrap_or(0))).collect::<Vec<_>>());
    out["boot"] = json!(boot); out["boot_split_freq"] = json!(all.iter().take(40).map(|&(s, c)| (name(s, n), c)).collect::<Vec<_>>());
    out["seconds"] = json!(t0.elapsed().as_secs_f64());
    std::fs::write(&a[2], serde_json::to_string(&out).unwrap()).unwrap();
}
