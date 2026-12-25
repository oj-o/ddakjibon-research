// C6 route 2: hand-written CUDA kernels called from Rust (cudarc). Each kernel follows a CPU function of
// rust_study_methods (methods::Rng, gdiff_rep, signflip.rs) or rust_study/kernels (gotoh) operation by operation,
// so that the GPU result can be compared bit for bit. Compile: nvcc -cubin -arch=sm_120 (see build.rs).
#include <stdint.h>

// ---------------------------------------------------------------- xoshiro256++ seeded by splitmix64 (methods::Rng)
struct Rng { uint64_t s[4]; };
__device__ __forceinline__ uint64_t splitmix(uint64_t *x) {
    *x += 0x9E3779B97F4A7C15ull; uint64_t z = *x;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull; z = (z ^ (z >> 27)) * 0x94D049BB133111EBull; return z ^ (z >> 31);
}
__device__ __forceinline__ void rng_new(Rng *r, uint64_t seed) { uint64_t x = seed; for (int i = 0; i < 4; i++) r->s[i] = splitmix(&x); }
__device__ __forceinline__ void rng_stream(Rng *r, uint64_t seed, uint64_t a, uint64_t b) {
    uint64_t x = seed ^ (a * 0xD1B54A32D192ED03ull) ^ (b * 0x8CB92BA72F3D8DD7ull); rng_new(r, splitmix(&x));
}
__device__ __forceinline__ uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
__device__ __forceinline__ uint64_t next_u64(Rng *r) {
    uint64_t *s = r->s; uint64_t res = rotl(s[0] + s[3], 23) + s[0]; uint64_t t = s[1] << 17;
    s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3]; s[2] ^= t; s[3] = rotl(s[3], 45); return res;
}
// Lemire multiply-shift with rejection, as methods::Rng::below
__device__ __forceinline__ uint64_t below(Rng *r, uint64_t n) {
    uint64_t x = next_u64(r); uint64_t lo = x * n, hi = __umul64hi(x, n);
    if (lo < n) { uint64_t t = (0 - n) % n; while (lo < t) { x = next_u64(r); lo = x * n; hi = __umul64hi(x, n); } }
    return hi;
}
__device__ __forceinline__ double unit(Rng *r) { return (double)(next_u64(r) >> 11) * (1.0 / 9007199254740992.0); }

// ---------------------------------------------------------------- group bootstrap (methods::gdiff_rep)
// Tests are packed: side a of test t is s[ao[t] .. ao[t]+la[t]], side b likewise.
// One thread per (test, chunk): stream (seed, test, chunk), reps = min(chunk, B - c*chunk), as gboot.rs.
extern "C" __global__ void gboot_chunks(const double *s, const double *n, const int *ao, const int *la, const int *bo, const int *lb,
                                        int tests, uint64_t B, uint64_t chunk, uint64_t nch, uint64_t seed,
                                        unsigned long long *le, unsigned long long *ge, double *keep) {
    uint64_t id = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; if (id >= (uint64_t)tests * nch) return;
    int t = id / nch; uint64_t c = id % nch; Rng r; rng_stream(&r, seed, t, c);
    uint64_t reps = min(chunk, B - c * chunk); unsigned long long l = 0, g = 0;
    const double *as = s + ao[t], *an = n + ao[t], *bs = s + bo[t], *bn = n + bo[t]; uint64_t na = la[t], nb = lb[t];
    for (uint64_t k = 0; k < reps; k++) {
        double x = 0, y = 0; for (uint64_t i = 0; i < na; i++) { uint64_t q = below(&r, na); x = __dadd_rn(x, as[q]); y = __dadd_rn(y, an[q]); }
        double ra = __ddiv_rn(x, y); x = 0; y = 0;
        for (uint64_t i = 0; i < nb; i++) { uint64_t q = below(&r, nb); x = __dadd_rn(x, bs[q]); y = __dadd_rn(y, bn[q]); }
        double d = __dsub_rn(__ddiv_rn(x, y), ra);
        if (d <= 0.0) l++; if (d >= 0.0) g++;
        if (keep) keep[(uint64_t)t * B + c * chunk + k] = d;
    }
    atomicAdd(&le[t], l); atomicAdd(&ge[t], g);   // integer sums: order does not matter
}

// precomputed resample indices (the Python check): one thread per (test, rep); ia/ib rows of length la/lb
extern "C" __global__ void gboot_given(const double *s, const double *n, const int *ao, const int *la, const int *bo, const int *lb,
                                       const int *ia, const long long *iao, const int *ib, const long long *ibo, int tests, int B, double *out) {
    int id = blockIdx.x * blockDim.x + threadIdx.x; if (id >= tests * B) return; int t = id / B, k = id % B;
    const int *pa = ia + iao[t] + (long long)k * la[t], *pb = ib + ibo[t] + (long long)k * lb[t];
    double x = 0, y = 0; for (int i = 0; i < la[t]; i++) { x = __dadd_rn(x, s[ao[t] + pa[i]]); y = __dadd_rn(y, n[ao[t] + pa[i]]); }
    double ra = __ddiv_rn(x, y); x = 0; y = 0;
    for (int i = 0; i < lb[t]; i++) { x = __dadd_rn(x, s[bo[t] + pb[i]]); y = __dadd_rn(y, n[bo[t] + pb[i]]); }
    out[id] = __dsub_rn(__ddiv_rn(x, y), ra);
}

// ---------------------------------------------------------------- sign flip (rust_study_methods/src/bin/signflip.rs)
__device__ double normal(Rng *r) { double u = fmax(unit(r), 1e-300), v = unit(r); return sqrt(-2.0 * log(u)) * cos(2.0 * 3.141592653589793 * v); }
__device__ double draw(int shape, Rng *r) {
    if (shape == 0) return normal(r);
    if (shape == 1) { double z = normal(r); double c = 0; for (int i = 0; i < 3; i++) { double x = normal(r); c += x * x; } return z / sqrt(c / 3.0) / sqrt(3.0); }
    if (shape == 2) return -log(fmax(unit(r), 1e-300)) - 1.0;
    double m = exp(0.5), sd = sqrt((exp(1.0) - 1.0) * exp(1.0)); return (exp(normal(r)) - m) / sd;
}
// exact two-sided p by Gray code, the same sequence of additions as exact_p
__device__ double exact_gray(const double *x, int n) {
    double obs = 0; for (int i = 0; i < n; i++) obs += x[i]; obs = fabs(obs); double tol = 1e-12 * (1.0 + obs);
    double s = 0; for (int i = 0; i < n; i++) s += x[i]; double sign[32]; for (int i = 0; i < n; i++) sign[i] = 1.0;
    uint64_t total = 1ull << n, hit = 0;
    for (uint64_t k = 0; k < total; k++) {
        if (k > 0) { int b = __ffsll(k) - 1; s -= 2.0 * sign[b] * x[b]; sign[b] = -sign[b]; }
        if (fabs(s) >= obs - tol) hit++;
    }
    return (double)hit / (double)total;
}
__device__ double mc_p(const double *gs, int ng, double n, int B, Rng *r) {
    double m = 0; for (int i = 0; i < ng; i++) m += gs[i]; m /= n; int hit = 0;
    for (int k = 0; k < B; k++) {
        double s = 0; uint64_t bits = 0; int left = 0;
        for (int i = 0; i < ng; i++) { if (left == 0) { bits = next_u64(r); left = 64; } s += (bits & 1) ? gs[i] : -gs[i]; bits >>= 1; left--; }
        if (fabs(s / n) >= fabs(m)) hit++;
    }
    return (double)hit / B + 1.0 / B;
}
// run-level simulation: one thread per replicate k of scenario si; n <= 32
extern "C" __global__ void signflip_run(int si, uint64_t seed, int shape, int n, double delta, int reps, int B, double *pe, double *pm) {
    int k = blockIdx.x * blockDim.x + threadIdx.x; if (k >= reps) return; Rng r; rng_stream(&r, seed, si, k);
    double x[32]; for (int i = 0; i < n; i++) x[i] = draw(shape, &r) + delta;
    pe[k] = exact_gray(x, n); pm[k] = mc_p(x, n, (double)n, B, &r);
}
// exact test of one vector by brute force over 2^n patterns, split over threads (each thread: a block of 2^chunkbits
// patterns, Gray code inside the block, starting sum computed directly). hits are integers.
extern "C" __global__ void signflip_exact(const double *x, int n, int chunkbits, double obs, double tol, unsigned long long *hits) {
    uint64_t blk = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; uint64_t nblk = 1ull << (n - chunkbits); if (blk >= nblk) return;
    double sign[32]; double s = 0;
    // pattern p = blk * 2^chunkbits + j; bit i of the Gray code of p gives the sign of x[i] (bit set: minus)
    uint64_t p0 = blk << chunkbits; uint64_t g0 = p0 ^ (p0 >> 1);
    for (int i = 0; i < n; i++) { sign[i] = ((g0 >> i) & 1) ? -1.0 : 1.0; s += sign[i] * x[i]; }
    unsigned long long hit = 0; uint64_t m = 1ull << chunkbits;
    for (uint64_t j = 0; j < m; j++) {
        if (j > 0) { int b = __ffsll(p0 + j) - 1; s -= 2.0 * sign[b] * x[b]; sign[b] = -sign[b]; }
        if (fabs(s) >= obs - tol) hit++;
    }
    atomicAdd(hits, hit);
}

// ---------------------------------------------------------------- Gotoh, score only (rust_study/kernels gotoh)
// All windows have the same length L. Sequences interleaved: A[i * P + p], B[j * P + p]; scratch H, F: [(j) * P + p].
extern "C" __global__ void gotoh_pairs(const unsigned short *A, const unsigned short *Bq, int P, int L, int *H, int *F, int *out) {
    int p = blockIdx.x * blockDim.x + threadIdx.x; if (p >= P) return;
    const int M = 2, X = -1, O = -3, E = -1, NEG = (-2147483647 - 1) / 4; int n = L;
    H[p] = 0; F[p] = NEG;
    for (int j = 1; j <= n; j++) { H[(size_t)j * P + p] = O + (j - 1) * E; F[(size_t)j * P + p] = NEG; }
    for (int i = 0; i < L; i++) {
        unsigned short ai = A[(size_t)i * P + p];
        int diag = H[p]; int h_prev = O + i * E; H[p] = h_prev; int e = NEG;
        for (int j = 1; j <= n; j++) {
            size_t q = (size_t)j * P + p;
            e = max(e + E, h_prev + O);
            int hj = H[q]; int fj = max(F[q] + E, hj + O); F[q] = fj;
            int s = diag + (ai == Bq[(size_t)(j - 1) * P + p] ? M : X);
            diag = hj; h_prev = max(max(s, e), fj); H[q] = h_prev;
        }
    }
    out[p] = H[(size_t)n * P + p];
}

// One warp per pair: lane t owns columns t*32+1 .. t*32+32 (L <= 1024) and walks the rows one step behind lane t-1
// (wavefront); the left boundary (h, e) of each row comes from lane t-1 by __shfl_up_sync. Same recurrences and order of
// max() as the CPU gotoh, so the scores must be equal. A, Bq: [P][L] row-major.
extern "C" __global__ void gotoh_warp(const unsigned short *A, const unsigned short *Bq, int P, int L, int *out) {
    const int M = 2, X = -1, O = -3, E = -1, NEG = (-2147483647 - 1) / 4, WS = 32;
    int p = (blockIdx.x * blockDim.x + threadIdx.x) / 32, t = threadIdx.x % 32; if (p >= P) return;   // whole warps exit together
    const unsigned short *a = A + (size_t)p * L, *b = Bq + (size_t)p * L; int n = L, j0 = t * WS + 1;
    int hrow[WS], frow[WS]; unsigned short bc[WS];
    #pragma unroll
    for (int k = 0; k < WS; k++) { int j = j0 + k; hrow[k] = O + (j - 1) * E; frow[k] = NEG; bc[k] = j <= n ? b[j - 1] : 0; }
    int diag = (t == 0) ? 0 : O + (j0 - 2) * E;      // H[row -1][j0-1]
    int pub_h = 0, pub_e = NEG;
    for (int s = 0; s < L + 31; s++) {
        int hl = __shfl_up_sync(0xffffffff, pub_h, 1), el = __shfl_up_sync(0xffffffff, pub_e, 1);
        int i = s - t;
        if (i >= 0 && i < L) {
            if (t == 0) { hl = O + i * E; el = NEG; diag = (i == 0) ? 0 : O + (i - 1) * E; }
            int ai = a[i], e = el, left = hl, d = diag;
            #pragma unroll
            for (int k = 0; k < WS; k++) {
                if (j0 + k <= n) {
                    e = max(e + E, left + O);
                    int hj = hrow[k]; int f = max(frow[k] + E, hj + O); frow[k] = f;
                    int sc = d + (ai == bc[k] ? M : X); d = hj; left = max(max(sc, e), f); hrow[k] = left;
                }
            }
            pub_h = left; pub_e = e; diag = hl;
        }
    }
    int owner = (n - 1) / WS; if (t == owner) out[p] = hrow[(n - 1) % WS];
}
