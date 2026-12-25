"""Study ⑩ C2 helper: the same seven mistakes made in the Python rules (ch_people.ROLE, patched in memory, never on disk) and in
the rule file (rust_lang_study/c1c2/rules/bad/*.rules). For Python: does it fail, when, and how many of the 7,255 descriptions change?
For Rust: the compiler's messages (c2_rules check). Writes data/rl/c2_faults.json."""
import json, re, subprocess, sys
from pathlib import Path
sys.path.insert(0, "scripts")
import ch_people as c

GOOD = Path("rust_lang_study/c1c2/rules/ch_people.rules").read_text(encoding="utf-8"); BAD = Path("rust_lang_study/c1c2/rules/bad"); BAD.mkdir(exist_ok=True)
rows = json.load(open("data/rl/c2_python.json", encoding="utf-8"))["rows"]; ROLE0 = list(c.ROLE); base = [c.place(r["who"]) for r in rows]


def edit(i, f): R = list(ROLE0); R[i] = f(R[i]); return R


M = [  # name, what, Python ROLE, rule-file edit
    ("empty_alt", "첫 범주 끝에 '|'가 하나 더", edit(0, lambda kp: (kp[0], kp[1] + "|")), lambda s: s.replace("| 기생충\n", "| 기생충 |\n")),
    ("unclosed", "왕실의 뒤 조건 괄호를 닫지 않음", edit(1, lambda kp: (kp[0], kp[1].replace("$| )", "$| "))), lambda s: s.replace('$|" "}', '$|" "')),
    ("directive_typo", "앞 글자 조건의 철자 오류", edit(10, lambda kp: (kp[0], kp[1].replace("(?<!주)", "(?<주)"))), lambda s: s.replace("{not 주}", "{nt 주}")),
    ("space_in_word", "'학생'을 '학 생'으로", edit(0, lambda kp: (kp[0], kp[1].replace("학생|", "학 생|", 1))), lambda s: s.replace("= 학생 |", "= 학 생 |", 1)),
    ("duplicate_category", "'무장'의 이름을 '고관·벼슬'로", edit(6, lambda kp: ("고관·벼슬", kp[1])), lambda s: s.replace('"무장" =', '"고관·벼슬" =')),
    ("unknown_input", "입력 이름 철자 오류(own → owen)", None, lambda s: s.replace("set ROLE from own", "set ROLE from owen")),
    ("reorder", "'기생·화류'를 맨 앞으로", [ROLE0[3]] + ROLE0[:3] + ROLE0[4:], lambda s: s.replace(next(l for l in s.splitlines() if l.startswith('"기생·화류"')) + "\n", "").replace('"근대 직업·지식인" =', next(l for l in s.splitlines() if l.startswith('"기생·화류"')) + '\n"근대 직업·지식인" =')),
]
out = []
for name, what, role, fedit in M:
    py = {}
    if role is None:
        py = dict(result="not run: a misspelled function name (owen) would raise NameError at the first call of place()", when="run time (inferred, not run)")
    else:
        c.ROLE = role
        try:
            new = [c.place(r["who"]) for r in rows]; ch = sum(a != b for a, b in zip(base, new))
            py = dict(result="ran without any message", when="never", changed=ch, changed_examples=[(r["who"], a, b) for r, a, b in zip(rows, base, new) if a != b][:3])
        except re.error as e:
            py = dict(result=f"re.error: {e}", when="run time (first call of place(), after the data are loaded)")
        c.ROLE = ROLE0
    f = BAD / f"{name}.rules"; f.write_text(fedit(GOOD), encoding="utf-8")
    p = subprocess.run(["rust_lang_study/c1c2/target/release/c2_rules", "check", str(f)], capture_output=True, text=True)
    out.append(dict(name=name, what=what, python=py, rust=dict(exit=p.returncode, output=p.stdout)))
    print(name, py.get("result"), py.get("changed"), "| rust exit", p.returncode, p.stdout.splitlines()[0] if p.stdout else "")
json.dump(out, open("data/rl/c2_faults.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
