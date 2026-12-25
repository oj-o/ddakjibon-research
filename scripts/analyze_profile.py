"""Item profile (14 items, masked texts, nine pairs) per company and averaged over the five; writes data/openmodels/profile.json. Exploratory."""
import json
from pathlib import Path
from statistics import mean

import open_models as om
import openai_study as s
from analyze_open_models import compare

NAMES = {"crime_centrality": "범죄의 중요도", "enigma_driven": "수수께끼의 주도", "investigation": "조사와 수사", "clue_reasoning": "단서 추론",
         "culprit_concealment": "범인과 진상의 은폐", "misdirection": "독자 오도", "disguise": "변장과 위장", "pursuit_adventure": "추격과 모험",
         "supernatural": "초자연의 개입", "coincidence": "우연한 해결", "official_justice": "관청, 경찰, 재판", "romance": "사랑과 혼인",
         "family_conflict": "가정 갈등", "war_heroics": "전쟁과 무공"}


def main():
    ok = {(r["model"], r["task"]): json.loads(r["output"]) for r in om.rows() if r["status"] == "ok"}
    good, folds = s.load_results()[0], json.loads(Path("data/transfer/manifest.json").read_text())["folds"]

    def value(company, record, item):
        if company == "openai":
            return mean(json.loads(good[f"annotate_masked/{record}/{m}"]["output"])[item]["score"] for m in (s.ASTRA, s.SOL))
        return mean(ok[company, f"score/{record}/{n}"][item]["score"] for n in (1, 2, 3))

    companies, out = ["openai", *om.WEIGHTS], {}
    for item in s.SCALES:
        pairs = {c: [tuple(mean(value(c, r, item) for r in x[k]) for k in ("mystery_ids", "control_ids")) for x in folds] for c in companies}
        total = compare([tuple(mean(pairs[c][i][k] for c in companies) for k in (0, 1)) for i in range(len(folds))])
        out[item] = {"name": NAMES[item], "all": {k: total[k] for k in ("mystery", "control", "diff", "ci", "p", "wins")},
                     "by": {c: mean(a - b for a, b in pairs[c]) for c in companies}}
    Path("data/openmodels/profile.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    for v in sorted(out.values(), key=lambda v: -v["all"]["diff"]):
        a = v["all"]
        print(f"{v['name']}\t{a['mystery']:.2f}\t{a['control']:.2f}\t{a['diff']:+.2f}\t[{a['ci'][0]:.2f},{a['ci'][1]:.2f}]\tp={a['p']:.3f}\t{a['wins']}/9\t", {c: round(x, 2) for c, x in v["by"].items()})


if __name__ == "__main__":
    main()
