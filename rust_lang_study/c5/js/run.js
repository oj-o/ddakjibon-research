// Node driver: node run.js WASM SCRATCH_DIR  -> packs blobs (written for the native run too), runs the wasm kernels,
// writes SCRATCH_DIR/wasm_<kind>.out and SCRATCH_DIR/wasm_times.json. Inputs: data/rl/c5_*_input.json (cwd = repo root).
const fs = require("fs"), path = require("path"), C5 = require("./c5.js");
const [wasmPath, dir] = process.argv.slice(2), reps = 5;
const inst = new WebAssembly.Instance(new WebAssembly.Module(fs.readFileSync(wasmPath)), {});
const gi = JSON.parse(fs.readFileSync("data/rl/c5_gboot_input.json")), fams = [...new Set(gi.tests.map(t => t.family))];
const tests = gi.tests.map(t => ({ ...t, family: t.family === "rise_by_marriage" ? null : fams.indexOf(t.family) }));
const fi = JSON.parse(fs.readFileSync("data/rl/c5_fitch_input.json"));
const xs = []; for (let i = 0; i < 2000; i++) xs.push({ f: -20 + 40 * i / 1999 }); for (let i = 1; i <= 1000; i++) xs.push({ f: i * 1e-3 }, { f: i * 7.77 }, { f: Math.pow(2, i / 10 - 50) });
const blobs = { gboot: C5.packGboot(tests, gi.B), fitch: C5.packFitch(fi), flat: new Uint8Array(fs.readFileSync(path.join(dir, "flat_texts.txt"))), fpprobe: C5.packWords([xs.length, ...xs]) };
const times = {};
for (const [k, b] of Object.entries(blobs)) {
  fs.writeFileSync(path.join(dir, `in_${k}.blob`), b);
  const ts = []; let out;
  for (let r = 0; r < (k === "fpprobe" ? 1 : reps); r++) { const x = C5.runWasm(inst, C5.KIND[k], b); ts.push(x.seconds); out = x.out; }
  ts.sort((a, b) => a - b); times[k] = { median: ts[ts.length >> 1], runs: ts.length };
  fs.writeFileSync(path.join(dir, `wasm_${k}.out`), out);
}
fs.writeFileSync(path.join(dir, "wasm_times.json"), JSON.stringify({ times, families: fams, node: process.version }));
console.log(JSON.stringify(times));
