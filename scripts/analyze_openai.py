#!/usr/bin/env python3
"""Analyse data/openai/results.jsonl as fixed in EXPERIMENT_OPENAI.md and write RESULTS_OPENAI.md."""
import json
import re
import unicodedata
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path
from statistics import mean, median

import openai_study as o
from analyze_genre_transfer import ci, sign_flip

INDEX = ("enigma_driven", "investigation", "clue_reasoning", "culprit_concealment", "misdirection")
KOREAN = {"crime_centrality": "범죄 중심성", "enigma_driven": "수수께끼 주도", "investigation": "조사·수사", "clue_reasoning": "단서 추론",
          "culprit_concealment": "범인·진상 은폐", "misdirection": "독자 오도", "disguise": "변장·위장", "pursuit_adventure": "추격·모험",
          "supernatural": "초자연적 해결", "coincidence": "우연한 해결", "official_justice": "공권력 해결", "romance": "애정·혼인",
          "family_conflict": "가정 갈등", "war_heroics": "전쟁·무공"}
MODELS = list(o.PRICE)


def letters(text):
    return re.sub(r"[\W_]", "", unicodedata.normalize("NFC", text))


def distance(pair):
    a, b = pair
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        diag, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            diag, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, diag + (x != y))
    return row[-1]


def kappa(a, b, levels=5):
    """Quadratic-weighted kappa; None when there is no variation."""
    n = len(a)
    expected = sum((x - y) ** 2 for x in a for y in b) / n ** 2
    return None if not expected else 1 - sum((x - y) ** 2 for x, y in zip(a, b)) / n / expected


def grouped(values):
    """{work: [values]} to one mean per work."""
    return [mean(v) for v in values.values() if v]


def ci_text(values, digits=2, scale=1):
    low, high = ci(values)
    return f"[{low * scale:+.{digits}f}, {high * scale:+.{digits}f}]"


def main():
    good, spent, failed = o.load_results()
    docs, _ = o.load_docs()
    by_id = {d["record_id"]: d for d in docs}
    work = {d["record_id"]: d["work_key"] for d in docs}
    folds = json.loads(Path("data/transfer/manifest.json").read_text())["folds"]
    out = ["# OpenAI API를 이용한 딱지본 분석 결과", "",
           "설계는 [EXPERIMENT_OPENAI.md](EXPERIMENT_OPENAI.md)에 있다. 이 파일은 자동 생성했다.", "",
           f"완료한 호출 {len(good):,}건, 실패 {len(failed):,}건, 사용액 ${spent:.2f}(응답에 기록된 토큰 수와 공시 단가로 계산).", ""]
    data = {"spent": spent, "completed": len(good), "failed": len(failed)}

    # 1. Narrative structure
    notes = defaultdict(dict)
    for key, row in good.items():
        kind, record, model = key.split("/")
        if kind == "annotate_masked":
            notes["masked " + model][record] = json.loads(row["output"])
        elif kind in ("annotate", "annotate_repeat"):
            notes["repeat" if kind == "annotate_repeat" else model][record] = json.loads(row["output"])

    def doc_score(record, item):
        values = [notes[m][record][item]["score"] for m in (o.ASTRA, o.SOL) if record in notes[m]]
        return mean(values) if len(values) == 2 else None

    def group_score(ids, items):
        values = [doc_score(i, k) for i in ids for k in items]
        return None if None in values else mean(values)

    def contrast(items):
        pairs = [(group_score(f["mystery_ids"], items), group_score(f["control_ids"], items)) for f in folds]
        return [p for p in pairs if None not in p]

    out += ["## 1. 서사 구조: 추리 작품과 짝지은 비추리 작품", ""]
    pairs = contrast(INDEX)
    diff = [a - b for a, b in pairs]
    if len(diff) == len(folds):
        data["index"] = {"pairs": pairs, "diff": mean(diff), "ci": ci(diff), "p": sign_flip(diff)}
        out += [f"**추리 지수(주요 비교):** 추리 {mean(a for a, _ in pairs):.2f}, 비추리 {mean(b for _, b in pairs):.2f}, 차이 {mean(diff):+.2f} "
                f"(95% CI {ci_text(diff)}, 정확 검정 p={sign_flip(diff):.4f}, {sum(d > 0 for d in diff)}/9쌍). 범위는 0~4다.", "",
                "| 추리 작품 | 지수 | 짝지은 비추리 작품 | 지수 |", "|---|---:|---|---:|"]
        out += [f"| {f['mystery']} | {a:.2f} | {f['control']} | {b:.2f} |" for f, (a, b) in zip(folds, pairs)]
        out += ["", "### 항목별 (탐색적, p값 보정 없음)", "", "| 항목 | 추리 | 비추리 | 차이 | 95% CI | p |", "|---|---:|---:|---:|---|---:|"]
        rows = []
        for item in o.SCALES:
            pp = contrast((item,))
            dd = [a - b for a, b in pp]
            rows.append((mean(dd), f"| {KOREAN[item]} | {mean(a for a, _ in pp):.2f} | {mean(b for _, b in pp):.2f} | {mean(dd):+.2f} | {ci_text(dd)} | {sign_flip(dd):.3f} |"))
        out += [r for _, r in sorted(rows, reverse=True)]
    else:
        out.append(f"**미완료:** 9쌍 중 {len(diff)}쌍만 채점되어 주요 비교를 계산하지 않았다.")

    def masked_score(ids):
        values = [notes["masked " + m][i][k]["score"] for m in (o.ASTRA, o.SOL) for i in ids for k in INDEX if i in notes["masked " + m]]
        return mean(values) if len(values) == 2 * len(ids) * len(INDEX) else None

    pairs = [(masked_score(f["mystery_ids"]), masked_score(f["control_ids"])) for f in folds]
    if all(None not in p for p in pairs):
        diff = [a - b for a, b in pairs]
        genres = {i: [notes["masked " + m][i]["primary_genre"] for m in (o.ASTRA, o.SOL)] for f in folds for i in f["mystery_ids"] + f["control_ids"]}
        data["masked"] = {"pairs": pairs, "diff": mean(diff), "ci": ci(diff), "p": sign_flip(diff), "genres": genres}
        out += ["", "### 장르 표지와 표제를 지운 재채점 (사후 추가)", "",
                f"추리 {mean(a for a, _ in pairs):.2f}, 비추리 {mean(b for _, b in pairs):.2f}, 차이 {mean(diff):+.2f} "
                f"(95% CI {ci_text(diff)}, 정확 검정 p={sign_flip(diff):.4f}, {sum(d > 0 for d in diff)}/9쌍).", "",
                "| 추리 작품 | 첫 채점 | 재채점 | 짝지은 비추리 작품 | 첫 채점 | 재채점 |", "|---|---:|---:|---|---:|---:|"]
        first = contrast(INDEX)
        out += [f"| {f['mystery']} | {x:.2f} | {a:.2f} | {f['control']} | {y:.2f} | {b:.2f} |" for f, (x, y), (a, b) in zip(folds, first, pairs)]

    mystery = {i for f in folds for i in f["mystery_ids"]}
    ranked = sorted(((group_score([r], INDEX), r) for r in by_id if group_score([r], INDEX) is not None), reverse=True)
    if ranked:
        series = defaultdict(list)
        for value, record in ranked:
            name = by_id[record]["metadata"].get("주제명") or ""
            group = "추리탐정(국립중앙도서관 목록)" if record in mystery else "그 밖의 신소설" if "신소설총서" in name else "고대소설" if "고대소설총서" in name else "기타"
            series[group].append(value)
        out += ["", f"### 전체 코퍼스 (탐색적, {len(ranked)}문서)", "", "| 묶음 | 문서 | 평균 추리 지수 | 중앙값 |", "|---|---:|---:|---:|"]
        out += [f"| {k} | {len(v)} | {mean(v):.2f} | {median(v):.2f} |" for k, v in sorted(series.items(), key=lambda x: -mean(x[1]))]
        out += ["", "목록 밖에서 추리 지수가 높은 작품(추리소설 후보, 사람의 확인 필요):", "", "| 순위 | 표제 | 발행년 | 지수 | Astra가 적은 장르 |", "|---:|---|---:|---:|---|"]
        shown = 0
        for rank, (value, record) in enumerate(ranked, 1):
            if record not in mystery and shown < 15:
                shown += 1
                meta = by_id[record]["metadata"]
                genre = str(notes[o.ASTRA][record]["primary_genre"]).replace("|", "/")
                out.append(f"| {rank} | {meta.get('표제')} | {meta.get('발행년')} | {value:.2f} | {genre} |")
        data["ranking"] = ranked

    # 2. Reliability
    out += ["", "## 2. 채점 신뢰도", "", "| 비교 | 문서 | 추리 지수 5항목의 평균 카파 | 14항목의 평균 카파 |", "|---|---:|---:|---:|"]
    data["kappa"] = {}
    for label, a, b in (("Astra–Sol", o.ASTRA, o.SOL), ("Astra–Terra", o.ASTRA, o.TERRA), ("Sol–Terra", o.SOL, o.TERRA), ("Sol 1차–2차", o.SOL, "repeat")):
        both = sorted(notes[a].keys() & notes[b].keys())
        if len(both) < 20:
            out.append(f"| {label} | {len(both)} | 미완료 | 미완료 |")
            continue
        ks = {k: kappa([notes[a][r][k]["score"] for r in both], [notes[b][r][k]["score"] for r in both]) for k in o.SCALES}
        data["kappa"][label] = ks
        sub, every = [ks[k] for k in INDEX if ks[k] is not None], [v for v in ks.values() if v is not None]
        out.append(f"| {label} | {len(both)} | {mean(sub):.2f} | {mean(every):.2f} |")
    sources = {r: letters(o.readable(d["text"])) for r, d in by_id.items()}
    out += ["", "인용문이 원문에 글자 그대로 있는 비율(공백·문장부호 제외):", "", "| 모델 | 인용 수 | 일치 |", "|---|---:|---:|"]
    for model in (o.ASTRA, o.SOL, o.TERRA):
        hits = [letters(q) in sources[r] for r, n in notes[model].items() for k in o.SCALES for q in n[k]["evidence"]]
        if hits:
            out.append(f"| {model} | {len(hits):,} | {100 * mean(hits):.1f}% |")

    # 3. Comprehension
    right = {"open": defaultdict(lambda: defaultdict(list)), "blind": defaultdict(lambda: defaultdict(list))}
    item_blind, item_open = defaultdict(dict), defaultdict(dict)
    quizzes = {k.split("/")[1]: json.loads(r["output"])["questions"] for k, r in good.items() if k.startswith("quiz_make/")}
    for record, quiz in quizzes.items():
        for model in (o.SOL, o.TERRA, o.LUNA):
            row = good.get(f"quiz_open/{record}/{model}")
            answers = json.loads(row["output"])["answers"] if row else []
            for i, q in enumerate(quiz):
                if len(answers) == len(quiz):
                    item_open[record, i][model] = answers[i] == q["answer"]
                    right["open"][model][work[record]].append(answers[i] == q["answer"])
                row = good.get(f"quiz_blind/{record}#{i}/{model}")
                if row:
                    item_blind[record, i][model] = json.loads(row["output"])["answers"][:1] == [q["answer"]]
                    right["blind"][model][work[record]].append(item_blind[record, i][model])
    evidence = [letters(q["evidence"]) in sources[r] for r, quiz in quizzes.items() for q in quiz]
    hard = [k for k, v in item_blind.items() if len(v) == 3 and not any(v.values())]
    out += ["", "## 3. 독해", "", f"문서 {len(quizzes)}개, 문항 {len(evidence)}개. 근거 인용이 원문과 일치한 문항 {100 * mean(evidence or [0]):.1f}%. "
            f"본문 없이 세 모델이 모두 틀린 문항은 {len(hard)}개다.", "",
            "| 모델 | 본문 제공 | 본문 없음 | 차이(%p) | 95% CI | 모두 틀린 문항의 본문 제공 정답률 |", "|---|---:|---:|---:|---|---:|"]
    data["quiz"] = {"items": len(evidence), "hard": len(hard)}
    for model in (o.SOL, o.TERRA, o.LUNA):
        works = sorted(right["open"][model].keys() & right["blind"][model].keys())
        if not works:
            out.append(f"| {model} | 미완료 | | | | |")
            continue
        a, b = [mean(right["open"][model][w]) for w in works], [mean(right["blind"][model][w]) for w in works]
        d = [x - y for x, y in zip(a, b)]
        h = [item_open[k][model] for k in hard if model in item_open[k]]
        data["quiz"][model] = {"open": mean(a), "blind": mean(b), "ci": ci(d), "hard_open": mean(h) if h else None}
        out.append(f"| {model} | {100 * mean(a):.1f}% | {100 * mean(b):.1f}% | {100 * mean(d):+.1f} | {ci_text(d, 1, 100)} | "
                   + (f"{100 * mean(h):.1f}% ({len(h)}문항) |" if h else "– |"))

    # 4. Page reading
    sample = o.page_sample(docs)
    reference = {(r, p): letters(o.jamo(t)) for r, p, t in sample}
    base = {(r, p) for r, p, _ in sample[:612]}
    jobs, keys = [], []
    for key, row in good.items():
        if key.startswith("read/"):
            _, place, model = key.split("/")
            record, page = place.rsplit(":", 1)
            keys.append((model, record, int(page)))
            jobs.append((letters(o.jamo(row["output"])), reference[record, int(page)]))
    with Pool() as pool:
        errors = pool.map(distance, jobs, chunksize=20)
    table = {k: (e, len(j[1])) for k, e, j in zip(keys, errors, jobs)}
    common = [p for p in base if all((m, *p) in table for m in MODELS)]
    out += ["", "## 4. 옛한글 쪽 판독", "", f"네 모델이 모두 읽은 {len(common)}쪽. 기존 TXT와의 문자 불일치율(CER)이며 공백과 문장부호는 뺐다. 낮을수록 좋다.", "",
            "| 모델 | 작품 평균 CER | 95% CI | 쪽 중앙값 | CER 50% 넘는 쪽 |", "|---|---:|---|---:|---:|"]
    data["cer"] = {}

    def summarise(model, places):
        per_work, pages = defaultdict(list), []
        for p in places:
            e, n = table[(model, *p)]
            per_work[work[p[0]]].append((e, n))
            pages.append(e / n)
        values = [sum(e for e, _ in v) / sum(n for _, n in v) for v in per_work.values()]
        return values, pages

    for model in MODELS:
        if len(common) >= 20:
            values, pages = summarise(model, common)
            low, high = ci(values, iterations=4000)
            data["cer"][model] = {"mean": mean(values), "ci": (low, high), "median_page": median(pages)}
            out.append(f"| {model} | {100 * mean(values):.1f}% | [{100 * low:.1f}, {100 * high:.1f}] | {100 * median(pages):.1f}% | {100 * mean(p > 0.5 for p in pages):.1f}% |")
    every = [(r, p) for m, r, p in table if m == o.ASTRA]
    if len(every) > len(common):
        values, pages = summarise(o.ASTRA, every)
        low, high = ci(values, iterations=4000)
        data["cer"]["astra_all"] = {"pages": len(every), "mean": mean(values), "ci": (low, high), "median_page": median(pages)}
        out += ["", f"Astra가 읽은 전체 {len(every):,}쪽: 작품 평균 {100 * mean(values):.1f}% [{100 * low:.1f}, {100 * high:.1f}], 쪽 중앙값 {100 * median(pages):.1f}%."]
    out += ["", "## 5. 한계", "", "- 서사 채점과 독해 문항은 사람이 검수하지 않았다. 모델끼리의 일치는 정확성의 증거가 아니다.",
            "- 모델이 일부 작품이나 해설을 이미 학습했을 수 있고, 본문에 남은 제목과 자칭 장르가 채점에 영향을 줄 수 있다.",
            "- 문항을 만든 Astra와 푼 모델은 같은 회사의 모델이라 오류를 공유할 수 있다.",
            "- 기준 TXT에도 오류와 누락이 있으므로 CER은 실제 판독 오류율과 다를 수 있다.",
            "- 추리 작품은 9개이고, 비추리 짝은 앞선 실험에서 쓴 작품과 같다.", ""]
    Path("RESULTS_OPENAI.md").write_text("\n".join(out), encoding="utf-8")
    Path("data/openai/analysis.json").write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
