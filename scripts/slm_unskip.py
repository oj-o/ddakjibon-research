"""Remove 'skipped' rows of the given arms from data/slm/select.jsonl so that slm_select.py runs them again (a copy is kept)."""
import json, shutil, sys, time
from pathlib import Path
p = Path("data/slm/select.jsonl"); rows = [json.loads(l) for l in p.open(encoding="utf-8")]
drop = [r for r in rows if r["key"] in sys.argv[1:] and str(r.get("status", "")).startswith("skipped")]
if drop:
    shutil.copy(p, p.with_suffix(f".before_unskip_{time.strftime('%m%d%H%M')}.jsonl"))
    tmp = p.with_suffix(".tmp"); tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows if r not in drop), encoding="utf-8"); tmp.replace(p)
print("unskipped", [r["key"] for r in drop])
