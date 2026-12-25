// C6 route 3: Gotoh global alignment score (score only), one invocation per pair, as rust_study/kernels gotoh and
// the CUDA kernel gotoh_pairs. WGSL has no 16-bit storage type by default: syllable codes are widened to u32.
// Layout interleaved: a[i * P + p], b[j * P + p]; scratch h, f: [j * P + p] for j = 0..L.
struct Params { P: u32, L: u32 }
@group(0) @binding(0) var<uniform> prm: Params;
@group(0) @binding(1) var<storage, read> a: array<u32>;
@group(0) @binding(2) var<storage, read> b: array<u32>;
@group(0) @binding(3) var<storage, read_write> h: array<i32>;
@group(0) @binding(4) var<storage, read_write> f: array<i32>;
@group(0) @binding(5) var<storage, read_write> outv: array<i32>;

const M: i32 = 2; const X: i32 = -1; const O: i32 = -3; const E: i32 = -1; const NEG: i32 = -536870912;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let p = gid.x; let P = prm.P; let n = prm.L;
    if (p >= P) { return; }
    h[p] = 0; f[p] = NEG;
    for (var j: u32 = 1u; j <= n; j++) { h[j * P + p] = O + (i32(j) - 1) * E; f[j * P + p] = NEG; }
    for (var i: u32 = 0u; i < n; i++) {
        let ai = a[i * P + p];
        var diag = h[p]; var hprev = O + i32(i) * E; h[p] = hprev; var e = NEG;
        for (var j: u32 = 1u; j <= n; j++) {
            let q = j * P + p;
            e = max(e + E, hprev + O);
            let hj = h[q]; let fj = max(f[q] + E, hj + O); f[q] = fj;
            var s = diag + X; if (ai == b[(j - 1u) * P + p]) { s = diag + M; }
            diag = hj; hprev = max(max(s, e), fj); h[q] = hprev;
        }
    }
    outv[p] = h[n * P + p];
}
