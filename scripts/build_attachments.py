"""Attachments of the paper from stored results: output/첨부1_모델별_비교_결과_상세.html (printed to PDF) and output/첨부2_원자료.xlsx.
Needs openpyxl. Calls no model."""
import html
import json
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

import open_models as om
import openai_study as s
from analyze_evidence import grams, locate
from analyze_open_models import compare
from analyze_openai import INDEX, letters
from analyze_profile import NAMES as ITEM

OUT = Path("output")
LABEL = {"astra": "OpenAI GPT-6.3 Astra", "sol": "OpenAI GPT-6.2 Sol", "gemma": "Google Gemma 4 31B", "qwen": "Alibaba Qwen3.8 27B",
         "exaone": "LG EXAONE 4.5 33B", "ministral": "Mistral Ministral 3 14B"}
SHORT = {"astra": "Astra", "sol": "Sol", "openai": "OpenAI", "gemma": "Gemma", "qwen": "Qwen", "exaone": "EXAONE", "ministral": "Ministral", "all": "다섯 회사 평균", "open": "공개 모델 평균"}
OPEN = ("gemma", "qwen", "exaone", "ministral")
COMPANY = ("openai", *OPEN)
ROLE = {"mystery": "추리", "control": "비추리", "replacement": "바꾼 짝", "redpond": "목록 밖"}
BOOKS = {"hongruji_upper": "홍루지 상 – 妾の罪", "hongruji_lower": "홍루지 하 – 妾の罪", "doriwon_ruiko": "도리원 – 有罪無罪",
         "control_hongruji_yuzai": "관계없는 책: 홍루지 상 – 有罪無罪", "control_doriwon_warawa": "관계없는 책: 도리원 – 妾の罪"}
SONGSA = {"wrongful_suffering": "억울한 피해", "petition": "관청에 호소", "magistrate": "관장의 심문과 판결", "confession": "자백에 의한 해결", "providence": "꿈이나 하늘의 계시", "retribution": "응보의 결말"}
minus = lambda t: t.replace("-", "−")
f1, f2 = (lambda x: "" if x is None else minus(f"{x:.1f}")), (lambda x: "" if x is None else minus(f"{x:.2f}"))
sg = lambda x: minus(f"{0.0 if abs(x) < 0.005 else x:+.2f}")
pct = lambda x: "" if x is None else f"{x:.0%}"
span = lambda c, f=sg: f"{f(c[0])} ~ {f(c[1])}"


CHECKED = [
    ["고의셩", "진상의 은폐", "1 / 1 / 3 / 4", "살인 장면이 7% 지점에 그대로 나온다. 독자는 범인을 안다", "OpenAI"],
    ["고의셩", "독자 오도", "0 / 0 / 2 / 3", "리참봉을 의심하는 것은 현감과 마을 사람들이다(27%, 60%)", "OpenAI"],
    ["우즁행인", "진상의 은폐", "0 / 0 / 3 / 2", "슉자가 물에 독약을 타는 장면이 18% 지점에 나온다", "OpenAI"],
    ["우즁행인", "독자 오도", "1 / 0 / 2 / 3", "편지의 오해(11%)와 사람을 잘못 본 일(93%)은 인물의 착각이다", "OpenAI"],
    ["행낙도", "초자연", "1 / 0 / 3 / 2", "혼령은 수사가 지어낸 계책이라고 96% 지점에서 밝힌다", "OpenAI"],
    ["미인계", "초자연", "0 / 0 / 3 / 4", "향란이 귀신인 척한 것임이 90% 지점 이후 드러난다", "OpenAI"],
    ["행낙도", "진상의 은폐", "2 / 1 / 0 / 3", "원식 부부의 음모는 공개되고, 그림에 숨긴 글만 96% 지점까지 감춰진다", "OpenAI"],
    ["셜즁매화", "진상의 은폐", "1 / 2 / 0 / 3", "안씨의 음모는 공개되고, 츈국의 생존만 96% 지점까지 감춰진다", "OpenAI"],
    ["눈물", "진상의 은폐", "2 / 2 / 0 / 3", "두 사람의 관계는 4% 지점에서, 편지의 내막은 64% 지점의 자백에서 드러난다", "OpenAI, Qwen"],
    ["지킬과 하이드", "독자 오도", "3 / 3 / 0 / 2", "변호사의 잘못된 추측을 독자도 75% 지점까지 따라간다", "OpenAI, Qwen"],
    ["구의산 하편", "조사와 수사", "3 / 4 / 1 / 3", "손자의 수소문(22%)과 법관의 진술 대조(93%)가 있다", "OpenAI, Qwen"],
    ["국의향", "변장과 위장", "1 / 1 / 0 / 3", "뱃사공과 노파의 속임수는 있으나 변장은 없다. Qwen의 인용은 무관한 장면이다", "OpenAI"],
    ["지킬과 하이드", "초자연", "4 / 3 / 0 / 1", "약으로 몸이 바뀌는 일을 초자연으로 볼지는 정의에 달려 있다", "정의에 따라 다름"],
]


def load():
    summary = json.loads((om.OUT / "summary.json").read_text())
    docs = {d["record_id"]: d for d in om.works()}
    good = s.load_results()[0]
    ok = {(r["model"], r["task"]): json.loads(r["output"]) for r in om.rows() if r["status"] == "ok"}
    runs = {}  # runs[model][record] = [output, ...]
    for m, name in (("astra", s.ASTRA), ("sol", s.SOL)):
        runs[m] = {i: [json.loads(good[k]["output"])] for i in docs if (k := f"annotate_masked/{i}/{name}") in good}
    for m in OPEN:
        runs[m] = {i: [ok[m, f"score/{i}/{n}"] for n in (1, 2, 3)] for i in docs}
    return summary, docs, good, ok, runs


def title(d):
    name = re.sub(r"^\(.*?\)", "", d["metadata"]["표제"]).strip()
    return name


def main():
    OUT.mkdir(exist_ok=True)
    summary, docs, good, ok, runs = load()
    evidence, profile = json.loads((om.OUT / "evidence.json").read_text()), json.loads((om.OUT / "profile.json").read_text())
    folds = json.loads(Path("data/transfer/manifest.json").read_text())["folds"]
    role = {i: summary["docs"][i]["role"] for i in docs}
    names = {i: title(d) for i, d in docs.items()}
    twice = [n for n in set(names.values()) if list(names.values()).count(n) > 1]
    for i, d in docs.items():
        if names[i] in twice:
            names[i] += f" ({d['metadata'].get('발행년', '') or i[-4:]})"
    for i, n in names.items():  # the two volumes have different titles in the catalogue
        names[i] = {"홍루지전": "홍루지 상권", "홍루지": "홍루지 하권"}.get(n, n)
    order = [i for x in folds for i in x["mystery_ids"]] + [i for x in folds for i in x["control_ids"]] + [i for i in docs if role[i] in ("replacement", "redpond")]
    assert sorted(order) == sorted(docs)
    score = lambda m, i, k: mean(r[k]["score"] for r in runs[m][i]) if i in runs[m] else None

    def company(c, i, k):
        if c != "openai":
            return score(c, i, k)
        got = [v for m in ("astra", "sol") if (v := score(m, i, k)) is not None]
        return mean(got) if got else None

    # ---- attachment 1
    body, numbers = [], [0]
    esc = lambda x: html.escape(str(x))

    def table(caption, head, rows, note="", text=1, cls=""):
        numbers[0] += 1
        body.append(f'<figure class="{cls}"><figcaption>표 {numbers[0]}. {esc(caption)}</figcaption><table><thead><tr>' + "".join(f"<th class='{'t' if i < text else 'n'}'>{esc(h)}</th>" for i, h in enumerate(head))
                    + "</tr></thead><tbody>" + "".join("<tr>" + "".join(f"<td class='{'t' if i < text else 'n'}'>{esc(c)}</td>" for i, c in enumerate(r)) + "</tr>" for r in rows)
                    + "</tbody></table>" + (f"<p class='note'>{esc(note)}</p>" if note else "") + "</figure>")

    h = lambda t: body.append(f"<h2>{esc(t)}</h2>")
    p = lambda t: body.append(f"<p>{esc(t)}</p>")
    found = lambda q: (q.get("exact", 0) + q.get("near", 0)) / sum(q.values())
    exact = lambda m: evidence["quotes"][m]["exact"] / sum(evidence["quotes"][m].values())
    h("1. 채점 모델")
    table("모델과 채점의 안정성", ["모델", "실행", "채점 횟수", "원문과 똑같은 인용", "위치를 찾은 인용", "여러 항목에 돌려쓴 인용", "되풀이 채점의 카파", "되풀이 때 같은 대목"],
          [[LABEL[m], {"astra": "API", "sol": "API", "ministral": "서버 GPU, 8비트"}.get(m, "서버 GPU, 4비트"), "1" if m in ("astra", "sol") else "3", pct(exact(m)), pct(found(evidence["quotes"][m])), pct(evidence["reuse"][m]),
            "0.90 (306문서)" if m == "sol" else f2(summary["self_kappa"].get(m)) or "–", pct(evidence["self"].get(m)) or "–"] for m in LABEL],
          "19문서 기준. Sol의 카파는 표지를 지우지 않은 306문서를 두 번 채점한 값이다. 원문과 똑같은 인용은 표제와 장르명을 지운 글에서 찾은 비율이라, 지우기 전 글로 23문서를 센 논문 5.4절의 값과 조금 다를 수 있다.", 2)
    h("2. 추리 지수의 비교")
    p("추리 지수는 수수께끼의 주도, 조사와 수사, 단서 추론, 범인과 진상의 은폐, 독자 오도의 평균(0~4점)이다. 장르명과 표제를 지운 글을 채점했다.")
    for key, cap, note in (("contrast", "처음 정한 아홉 쌍 (주 분석)", "신뢰구간은 작품 쌍을 20,000번 다시 뽑아 구했고, p는 부호 512가지를 모두 센 정확 검정이다."), ("replaced", "비추리 두 편을 바꾼 비교 (민감도 분석)", "도리원과 고의성을 화원호뎝과 츈외츈으로 바꾸었다. 화원호뎝은 OpenAI 모델로 채점하지 않아 OpenAI는 비교하지 못했다."), ("seven", "그 두 쌍을 뺀 일곱 쌍 (민감도 분석)", "")):
        table(cap, ["채점 모델", "추리", "비추리", "차이", "95% 신뢰구간", "p", "추리가 높은 쌍"], [[SHORT[c], f2(v["mystery"]), f2(v["control"]), sg(v["diff"]), span(v["ci"]), f"{v['p']:.3f}", f"{v['wins']}/{v['n']}"] for c, v in summary[key].items()], note)
    group = lambda c, ids: mean(mean(company(c, i, k) for k in INDEX) for i in ids)
    table("작품 쌍별 추리 지수 (추리 / 비추리)", ["추리 작품", "짝지은 작품"] + [SHORT[c] for c in COMPANY],
          [[names[x["mystery_ids"][0]].split(" (")[0], names[x["control_ids"][0]]] + [f"{f1(group(c, x['mystery_ids']))} / {f1(group(c, x['control_ids']))}" for c in COMPANY] for x in folds], "구의산은 두 문서의 평균이다.", 2)
    index = lambda c, i: (lambda v: None if None in v else mean(v))([company(c, i, k) for k in INDEX])
    table("작품별 추리 지수", ["작품", "구분"] + [SHORT[c] for c in COMPANY] + ["평균"],
          [[names[i], ROLE[role[i]]] + [f1(index(c, i)) or "–" for c in COMPANY] + [f1(mean(v for c in COMPANY if (v := index(c, i)) is not None))] for i in order], "OpenAI 값은 Astra와 Sol의 평균이다. 바꾼 짝과 목록 밖 작품 가운데는 한 모델만 채점한 것이 있다. –는 채점하지 않은 경우다.", 2)
    h("3. 항목별 비교")
    table("항목별 차이 (추리 − 비추리, 아홉 쌍)", ["항목", "다섯 회사 평균", "95% 신뢰구간", "p"] + [SHORT[c] for c in COMPANY],
          [[v["name"] + (" *" if k in INDEX else ""), sg(v["all"]["diff"]), span(v["all"]["ci"]), f"{v['all']['p']:.3f}"] + [sg(v["by"][c]) for c in COMPANY] for k, v in sorted(profile.items(), key=lambda x: -x[1]["all"]["diff"])],
          "* 추리 지수에 들어가는 항목. 탐색 분석이며 p값을 보정하지 않았다.")
    staged = [i for i in order if names[i] in ("미인계", "행낙도")]
    assert len(staged) == 2
    fix = lambda c, i: company("openai" if i in staged else c, i, "supernatural")
    rows = []
    for label, cs in [(SHORT[c], [c]) for c in COMPANY] + [("다섯 회사 평균", COMPANY)]:
        a, b = (compare([tuple(mean(mean(g(c, i) for c in cs) for i in x[k]) for k in ("mystery_ids", "control_ids")) for x in folds]) for g in (lambda c, i: company(c, i, "supernatural"), fix))
        rows.append([label, sg(a["diff"]), span(a["ci"]), sg(b["diff"]), span(b["ci"])])
    table("초자연의 개입: 꾸며 낸 혼령을 바로잡았을 때", ["채점 모델", "원래 차이", "95% 신뢰구간", "바로잡은 차이", "95% 신뢰구간"], rows,
          "미인계와 행낙도의 혼령은 작중 인물이 꾸민 것이다. 두 작품의 이 항목만 OpenAI의 점수로 바꾸어 다시 계산했다. 이 작품들만 본문으로 확인했으므로 민감도 분석으로만 본다.")
    h("4. 모델 사이의 일치")
    for key, cap in (("rank", "추리 지수의 순위 상관 (Spearman)"), ("kappa", "추리 지수 항목의 평균 카파")):
        val = lambda a, b: "–" if a == b else f2(summary[key].get(f"{a}|{b}", summary[key].get(f"{b}|{a}")))
        table(cap, [""] + [SHORT[c] for c in COMPANY], [[SHORT[a]] + [val(a, b) for b in COMPANY] for a in COMPANY], "19문서 기준." + (" OpenAI는 Sol, 공개 모델은 첫 번째 채점을 썼다." if key == "kappa" else ""))
    h("5. 근거의 비교")
    p("두 모델이 모두 근거를 댄 항목에서 인용의 위치가 300자 안이면 같은 대목으로 셌다. 우연은 인용의 위치를 무작위로 옮겼을 때의 값이다.")
    table("모델 쌍별로 같은 대목을 든 비율", ["모델 쌍", "비교한 항목", "같은 대목", "95% 신뢰구간", "우연"], [[" – ".join(SHORT[x] for x in k.split("|")), v["cells"], pct(v["same"]), span(v["ci"], pct), pct(v["random"])] for k, v in sorted(evidence["pairs"].items(), key=lambda x: -x[1]["same"])],
          "EXAONE은 비교한 항목이 적어 참고만 한다.")
    table("항목별로 같은 대목을 든 비율 (OpenAI, Gemma, Qwen을 회사끼리)", ["항목", "비교한 수", "같은 대목", "95% 신뢰구간"], [[ITEM[k], v["cells"], pct(v["same"]), span(v["ci"], pct)] for k, v in sorted(evidence["trusted"]["items"].items(), key=lambda x: -x[1]["same"])])
    tr = evidence["trusted"]
    table("조건별로 같은 대목을 든 비율", ["조건", "비교한 수", "같은 대목", "95% 신뢰구간"], [[n, v["cells"], pct(v["same"]), span(v["ci"], pct)] for n, v in (("전체", tr["all"]), ("점수가 같음", tr["by_gap"]["0"]), ("1점 차이", tr["by_gap"]["1"]), ("2점 이상 차이", tr["by_gap"]["2"]), ("추리 지수 항목, 추리 작품", tr["mystery"]), ("추리 지수 항목, 비추리 작품", tr["control"]))])
    body.append("<h3>점수가 3점 이상 벌어진 13건</h3>")
    assert len(evidence["wide"]) == 13
    rows = [[names[x["record"]], ITEM[x["item"]], SHORT[m], x["scores"][m], " / ".join(x["quotes"][m]) or ("(0점)" if x["scores"][m] == 0 else "(원문에서 찾지 못함)")] for x in evidence["wide"] for m in ("astra", "sol", "gemma", "qwen")]
    table("크게 갈린 항목의 점수와 인용", ["작품", "항목", "모델", "점수", "근거로 든 인용"], rows, "공개 모델은 첫 번째 채점이다. 본문과 견준 결과는 다음 표에 있다.", 5, "quotes")
    table("13건을 본문과 견준 결과", ["작품", "항목", "Astra / Sol / Gemma / Qwen", "본문에서 확인한 것", "본문에 맞는 점수"], CHECKED, "백분율은 장면이 작품의 어디쯤에 나오는지를 글자 수로 나타낸 것이다. Claude가 인용의 앞뒤와 진상이 드러나는 장면을 읽었고, 사람이 다시 확인하지 않았다.", 5, "quotes")
    h("6. 저본 대조")
    table("세부 40개씩의 판정", ["대조", "모델", "일치", "엄격 일치", "다름", "없음", "근거 없는 주장"], [[BOOKS[k.split("|")[0]], SHORT[k.split("|")[1]], v.get("일치", 0), v["엄격 일치"], v.get("다름", 0), v.get("없음", 0), v["unsupported"]] for k, v in summary["align"].items() if not k.endswith("majority")],
          "엄격 일치는 세부 3개 이상에 돌려쓴 인용을 뺀 수이고, 논문의 수치는 이 값이다. 근거 없는 주장은 인용이 저본에 없던 판정이다.", 2)
    h("7. 송사소설의 요소")
    table("공개 모델 네 종의 평균 (0~4점)", ["항목", "추리", "비추리", "차이", "95% 신뢰구간"], [[SONGSA[k], f2(v["mystery"]), f2(v["control"]), sg(v["diff"]), span(v["ci"])] for k, v in [*summary["songsa"]["items"].items()]] + [["평균", f2(summary["songsa"]["contrast"]["mystery"]), f2(summary["songsa"]["contrast"]["control"]), sg(summary["songsa"]["contrast"]["diff"]), span(summary["songsa"]["contrast"]["ci"])]])
    h("8. 원점수")
    p("모델마다 작품과 항목의 점수를 그대로 싣는다. 공개 모델은 세 번 채점한 점수를 빗금으로 나누어 차례로 적었다. 인용문까지 실은 전체 자료는 첨부 2에 있다.")
    for m in LABEL:
        table(LABEL[m], ["작품"] + [ITEM[k] for k in s.SCALES], [[names[i]] + ["/".join(str(r[k]["score"]) for r in runs[m][i]) for k in s.SCALES] for i in order if i in runs[m]], "", 1, "wide")
    css = """@page{size:A4;margin:16mm 14mm}@page wide{size:A4 landscape;margin:12mm}body{font:9.5pt/1.5 'Noto Sans CJK KR','Noto Sans KR',sans-serif;color:#111;margin:0}h1{font-size:16pt;margin:0 0 4pt}h2{font-size:12.5pt;margin:16pt 0 4pt;break-after:avoid}h3{font-size:10.5pt;margin:12pt 0 2pt;break-after:avoid}
p{margin:4pt 0}figure{margin:8pt 0 12pt}figcaption{font-weight:700;margin-bottom:3pt;break-after:avoid}table{border-collapse:collapse;width:100%;font-size:8.3pt;font-variant-numeric:tabular-nums}thead{display:table-header-group}tr{break-inside:avoid}th,td{border-bottom:.5pt solid #bbb;padding:2.5pt 5pt;vertical-align:top}th{border-top:1pt solid #111;border-bottom:1pt solid #111;font-weight:600}.t{text-align:left}.n{text-align:right}.note{font-size:8pt;color:#444}
.wide{page:wide;break-inside:avoid}.wide table{font-size:7.4pt}.wide .n{text-align:center}.quotes td:nth-child(-n+4){white-space:nowrap}.quotes table{font-size:8pt}"""
    intro = ("<h1>첨부 1. 모델별 비교 결과 상세</h1><p>「딱지본 추리소설의 장르성은 어디에 있는가: 문자 언어모델과 대규모 언어모델을 이용한 가능성 검토」의 첨부 자료. 검토용, 2026-12-17.</p>"
             "<p>모든 값은 저장된 채점 결과에서 프로그램으로 계산했다. 작품이 아홉 쌍뿐이므로 확정된 결론이 아니라 가능성을 검토하는 자료다.</p>")
    (OUT / "첨부1_모델별_비교_결과_상세.html").write_text(f"<!DOCTYPE html><html lang='ko'><meta charset='utf-8'><title>첨부 1. 모델별 비교 결과 상세</title><style>{css}</style><body>{intro}{''.join(body)}</body></html>", encoding="utf-8")

    # ---- attachment 2
    book = Workbook()
    book.remove(book.active)

    def sheet(name, head, rows, widths=()):
        w = book.create_sheet(name)
        w.append(head)
        for r in rows:
            w.append(r)
            for c in w[w.max_row]:
                if isinstance(c.value, str):
                    c.data_type = "s"  # text stays text even if it starts with "="
        for c in w[1]:
            c.font, c.fill, c.alignment = Font(bold=True), PatternFill("solid", fgColor="DDE7EC"), Alignment(wrap_text=True, vertical="top")
        for i in range(1, len(head) + 1):
            w.column_dimensions[get_column_letter(i)].width = widths[i - 1] if i <= len(widths) else 14
        w.freeze_panes, w.auto_filter.ref = "A2", w.dimensions
        return len(rows)

    place = {i: (t := letters(s.masked(s.readable(d["text"]), d["metadata"]["표제"])), grams(t)) for i, d in docs.items()}
    long = []
    for m in LABEL:
        for i in order:
            for n, r in enumerate(runs[m].get(i, []), 1):
                for k in s.SCALES:
                    row = [names[i], i, ROLE[role[i]], SHORT[m], n, ITEM[k], "예" if k in INDEX else "", r[k]["score"]]
                    for q in (r[k]["evidence"] + ["", ""])[:2]:
                        at, how = locate(q, *place[i]) if q else (None, "")
                        row += [q, {"exact": "똑같음", "near": "비슷함", "lost": "못 찾음", "short": "너무 짧음"}.get(how, ""), None if at is None else round(100 * at / len(place[i][0]), 1)]
                    long.append(row)
    wide = [[names[i], i, ROLE[role[i]], SHORT[m], n, *[r[k]["score"] for k in s.SCALES], round(mean(r[k]["score"] for k in INDEX), 2), r["primary_genre"], r["investigator"], r["truth_revealed_percent"], r["summary"]]
            for m in LABEL for i in order for n, r in enumerate(runs[m].get(i, []), 1)]
    first = [[d["metadata"]["표제"], d["record_id"], d["metadata"].get("발행년", ""), short, *[r[k]["score"] for k in s.SCALES], round(mean(r[k]["score"] for k in INDEX), 2), r["primary_genre"]]
             for d in s.load_docs()[0] for short, m in (("Astra", s.ASTRA), ("Sol", s.SOL)) if (key := f"annotate/{d['record_id']}/{m}") in good for r in [json.loads(good[key]["output"])]]
    court = [[names[i], i, ROLE[role[i]], SHORT[m], SONGSA[k], ok[m, f"songsa/{i}/1"][k]["score"], *(ok[m, f"songsa/{i}/1"][k]["evidence"] + ["", ""])[:2]] for m in OPEN for i in order for k in om.SONGSA]
    details = {"hongruji_upper": "hongruji_upper", "hongruji_lower": "hongruji_lower", "doriwon_ruiko": "doriwon", "control_hongruji_yuzai": "hongruji_upper", "control_doriwon_warawa": "doriwon"}
    listing = {k: json.loads(good[f"align_details/{v}/{s.ASTRA}"]["output"])["details"] for k, v in details.items()}
    source = {t[0]: letters(t[1].split("<대조본>")[1]) for t in om.build() if t[0].startswith("align")}
    align = []
    for (m, task), out in sorted((x for x in ok.items() if x[0][1].startswith("align")), key=lambda x: (x[0][1].split("/")[1], x[0][0], int(x[0][1].split("/")[2]))):
        _, name, piece = task.split("/")
        for v in out["details"]:
            if v["verdict"] != "없음" and 1 <= v["number"] <= 40:
                q = letters(v["quote"])
                align.append([BOOKS[name], SHORT[m], int(piece) + 1, v["number"], listing[name][v["number"] - 1]["detail"], v["verdict"], v["quote"], "예" if len(q) >= 4 and q in source[task] else "아니요"])
    scale = [ITEM[k] + (" *" if k in INDEX else "") for k in s.SCALES]
    counts = {}
    counts["점수와 인용"] = sheet("점수와 인용", ["작품", "문서 ID", "구분", "모델", "회차", "항목", "추리 지수 항목", "점수", "인용 1", "인용 1 대조", "인용 1 위치(%)", "인용 2", "인용 2 대조", "인용 2 위치(%)"], long, (18, 20, 9, 11, 6, 18, 9, 6, 55, 10, 9, 55, 10, 9))
    counts["작품별 점수"] = sheet("작품별 점수", ["작품", "문서 ID", "구분", "모델", "회차", *scale, "추리 지수", "모델이 적은 장르", "수사 주체", "진상이 드러나는 위치(%)", "줄거리 (모델 작성)"], wide, (18, 20, 9, 11, 6, *[9] * 15, 14, 14, 11, 80))
    counts["OpenAI 306문서"] = sheet("OpenAI 306문서", ["표제", "문서 ID", "발행년", "모델", *scale, "추리 지수", "모델이 적은 장르"], first, (28, 20, 8, 8, *[9] * 15, 14))
    counts["송사 요소"] = sheet("송사 요소", ["작품", "문서 ID", "구분", "모델", "항목", "점수", "인용 1", "인용 2"], court, (18, 20, 9, 11, 20, 6, 60, 60))
    counts["저본 대조"] = sheet("저본 대조", ["대조", "모델", "저본의 조각", "세부 번호", "세부 (한국어본)", "판정", "저본 인용", "인용이 저본에 있음"], align, (34, 11, 8, 8, 60, 8, 60, 10))
    counts["근거 쌍 비교"] = sheet("근거 쌍 비교", ["모델 1", "모델 2", "비교한 항목", "같은 대목 비율", "신뢰구간 하한", "신뢰구간 상한", "다른 항목끼리 겹친 비율", "우연 비율"],
                               [[*(SHORT[x] for x in k.split("|")), v["cells"], *(None if x is None else round(x, 3) for x in (v["same"], *v["ci"], v["other_item"], v["random"]))] for k, v in evidence["pairs"].items()])
    counts["함께 든 대목"] = sheet("함께 든 대목", ["작품", "문서 ID", "항목", "위치(%)", "Astra", "Sol", "Gemma", "Qwen", "인용"], [[names[x["record"]], x["record"], ITEM[x["item"]], round(100 * x["at"], 1), *(x["scores"][m] for m in ("astra", "sol", "gemma", "qwen")), " / ".join(f"{SHORT[m]}: {q}" for m, q in x["quotes"])] for x in evidence["shared"]], (18, 20, 18, 8, 7, 7, 7, 7, 110))
    about = {"점수와 인용": "표제와 장르명을 지운 23문서의 모든 채점. 한 줄이 작품·모델·회차·항목 하나. 대조는 인용을 원문에서 찾은 결과, 위치는 작품 전체에서의 비율.",
             "작품별 점수": "같은 채점을 작품마다 한 줄로 펼친 표. 줄거리와 장르는 모델이 적은 그대로이며 확인하지 않음.", "OpenAI 306문서": "표제와 장르명이 남아 있는 글로 한 첫 채점. 인용은 싣지 않음.",
             "송사 요소": "공개 모델 네 종이 한 번씩 채점한 송사소설 요소 6항목.", "저본 대조": "공개 모델이 '일치'나 '다름'으로 판정한 것만 조각별로 실음. 세부마다 가장 강한 판정을 고르기 전의 자료.",
             "근거 쌍 비교": "두 모델이 같은 대목을 근거로 든 비율.", "함께 든 대목": "OpenAI, Gemma, Qwen이 같은 항목에 같은 대목을 근거로 든 곳."}
    guide = book.create_sheet("읽어두기", 0)
    for row in [["첨부 2. 원자료", "", ""], ["「딱지본 추리소설의 장르성은 어디에 있는가」의 첨부 자료. 검토용, 2026-12-17.", "", ""], ["점수는 0(전혀 없음)~4(서사의 중심). * 표시는 추리 지수에 들어가는 항목. 점수와 인용은 모델의 출력 그대로이며 고치지 않음.", "", ""], [], ["시트", "줄 수", "내용"], *[[k, counts[k], about[k]] for k in about]]:
        guide.append(row)
    guide["A1"].font = Font(bold=True, size=14)
    for c in guide[5]:
        c.font = Font(bold=True)
    for col, w in zip("ABC", (20, 10, 110)):
        guide.column_dimensions[col].width = w
    book.save(OUT / "첨부2_원자료.xlsx")
    print(counts)


if __name__ == "__main__":
    main()
