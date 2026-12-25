"""Study ⑩ C1 helper: eight faulty records made from one real record (data/dh/people.jsonl, first line). Each goes through
(a) the per-book feature lines of ch_people.main() (copied below, unchanged in logic) and (b) the Rust strict types
(c1_schema diag). Shows which faults Python reports, at what point, and which pass silently. Writes data/rl/c1_faults.json."""
import copy, json, subprocess, sys
import numpy as np
sys.path.insert(0, "scripts")
import ch_people as c

TIES = ("어버이와 자식", "부부", "첩과 남편", "동기간", "정혼·연인", "친척", "주인과 하인", "군신", "상관과 부하", "스승과 제자", "벗", "도움", "해침", "전쟁 상대")


def features(o):  # the lines of ch_people.main() that turn one model's output for one book into numbers
    ppl = o.get("people", []); ties = o.get("ties", [])
    pl = [c.place(p["who"]) for p in ppl]; harm = [p for p in ppl if p["side"] == "해치는 편"]; cen = [p for p in ppl if p["side"] == "중심인물"]
    f = {f"place:{k}": pl.count(k) / len(pl) for k, _ in c.ROLE + [("그 밖", "")]}
    f.update({"women": np.mean([p["sex"] == "여" for p in ppl]), "harmers": len(harm) / len(ppl), "centres": len(cen)})
    tt = [t["tie"] for t in ties if t.get("tie")]
    if tt: f.update({f"tie:{k}": tt.count(k) / len(tt) for k in TIES})
    return {k: round(float(v), 4) for k, v in f.items()}


rec = json.loads(open("data/dh/people.jsonl", encoding="utf-8").readline()); o = rec["output"]


def mut(f):
    r = copy.deepcopy(rec); f(r["output"], r); return r


M = [("sex_out_of_enum", "성별 '남자'", mut(lambda o, r: o["people"][1].update(sex="남자"))),
     ("side_synonym", "편 '주인공'", mut(lambda o, r: o["people"][0].update(side="주인공"))),
     ("tie_out_of_enum", "관계 종류 '원수'", mut(lambda o, r: o["ties"][0].update(tie="원수"))),
     ("extra_field", "인물에 'age' 필드", mut(lambda o, r: o["people"][0].update(age=80))),
     ("missing_field", "인물에 'side' 없음", mut(lambda o, r: o["people"][2].pop("side"))),
     ("empty_name", "빈 이름", mut(lambda o, r: o["people"][3].update(name=""))),
     ("target_missing", "관계의 b가 목록에 없음", mut(lambda o, r: o["ties"][0].update(b="양옹 부인"))),
     ("untrimmed_name", "이름 끝 빈칸", mut(lambda o, r: o["people"][1].update(name="양옹 ")))]
base = features(o); out = []
with open("rust_lang_study/c1c2/fixtures/bad_records.jsonl", "w", encoding="utf-8") as fx:
    for _, _, r in M: fx.write(json.dumps(r, ensure_ascii=False) + "\n")
rust = subprocess.run(["rust_lang_study/c1c2/target/release/c1_schema", "diag", "rust_lang_study/c1c2/fixtures/bad_records.jsonl"], capture_output=True, text=True).stdout.splitlines()
for (name, what, r), rs in zip(M, rust):
    try:
        f = features(r["output"]); d = {k: (base.get(k), v) for k, v in f.items() if base.get(k) != v}
        py = dict(result="no message", changed_numbers=d)
    except Exception as e:
        py = dict(result=f"{type(e).__name__}: {e} (run time, while building features)")
    out.append(dict(name=name, what=what, python=py, rust=rs)); print(name, "|", py["result"], py.get("changed_numbers", ""), "|", rs[:160])
json.dump(out, open("data/rl/c1_faults.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
