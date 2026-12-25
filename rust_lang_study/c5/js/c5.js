// C5 of study 10: blob packing and the wasm runner, shared by the Node driver and the executable-paper HTML.
// Works as a plain script (browser: window.C5) and as a CommonJS module (Node).
(function (root) {
  const U64MAX = (1n << 64n) - 1n;
  function packWords(list) {            // list of BigInt or Number(f64) tagged: {f: x} for f64, else integer
    const buf = new ArrayBuffer(list.length * 8), dv = new DataView(buf);
    list.forEach((x, i) => { if (typeof x === "object") dv.setFloat64(i * 8, x.f, true); else dv.setBigUint64(i * 8, BigInt(x), true); });
    return new Uint8Array(buf);
  }
  // tests: [{family (int or null), state: [4 decimal strings], has_uint32, uinteger, va, ga, vb, gb}]
  function packGboot(tests, B) {
    const w = [tests.length, B];
    for (const t of tests) {
      w.push(t.family === null ? U64MAX : t.family, ...t.state.map(BigInt), t.has_uint32, t.uinteger);
      w.push(t.va.length, ...t.va.map(f => ({ f })), ...t.ga); w.push(t.vb.length, ...t.vb.map(f => ({ f })), ...t.gb);
    }
    return packWords(w);
  }
  function unpackGboot(bytes, n) {
    const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength), names = ["diff", "ci_lo", "ci_hi", "p", "le0", "ge0", "p_round4", "p_holm"], out = [];
    for (let i = 0; i < n; i++) { const r = {}; names.forEach((k, j) => r[k] = dv.getFloat64((i * 8 + j) * 8, true)); out.push(r); }
    return { results: out, replicate_hash: dv.getBigUint64(n * 64, true).toString(16) };
  }
  function packFitch(inp) { return packWords([inp.n, inp.sites, inp.boot, ...inp.m.flat()]); }
  function unpackFitch(bytes, boot) {
    const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength), g = i => Number(dv.getBigUint64(i * 8, true));
    const tops = []; for (let i = 0; i < boot; i++) tops.push(g(3 + i));
    const ns = g(3 + boot), splits = {};
    for (let k = 0; k < ns; k++) { const q = g(4 + boot + 2 * k), members = []; for (let b = 0; b < 32; b++) if (q >> b & 1) members.push(b); splits[members.join(",")] = g(5 + boot + 2 * k); }
    return { best: g(0), length: g(1), ties: g(2), tops, splits };
  }
  // wasm: instance exports c5_alloc, c5_run, c5_out_ptr, memory
  function runWasm(inst, kind, input) {
    const e = inst.exports, p = e.c5_alloc(input.length);
    new Uint8Array(e.memory.buffer, p, input.length).set(input);
    const t0 = (typeof performance !== "undefined" ? performance : require("perf_hooks").performance).now();
    const n = e.c5_run(kind, p, input.length);
    const ms = (typeof performance !== "undefined" ? performance : require("perf_hooks").performance).now() - t0;
    const out = new Uint8Array(e.memory.buffer, e.c5_out_ptr(), n).slice();
    e.c5_free(p, input.length);
    return { out, seconds: ms / 1000 };
  }
  // Holm as ch_people.holm, for a reader who wants to check it by hand in JS too (not used for the comparisons)
  const api = { packWords, packGboot, unpackGboot, packFitch, unpackFitch, runWasm, KIND: { gboot: 1, fitch: 2, flat: 3, fpprobe: 4 } };
  if (typeof module !== "undefined" && module.exports) module.exports = api; else root.C5 = api;
})(typeof window !== "undefined" ? window : globalThis);
