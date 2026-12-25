"""Keeps data/monitor/research.json (the research panel of the monitoring page) current until stopped.
The notes are written by hand in data/monitor/notes.json; the tables come from the result files."""
import json
import re
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

NOTES, OUT = Path("data/monitor/notes.json"), Path("data/monitor/research.json")
SUMMARY, RESULTS, GPU = Path("data/openmodels/summary.json"), Path("data/openmodels/results.jsonl"), Path("RESULTS_FOLLOWUP_GPU.md")
PROFILE, EVIDENCE = Path("data/openmodels/profile.json"), Path("data/openmodels/evidence.json")
SHORT = {"astra": "Astra", "sol": "Sol", "gemma": "Gemma", "qwen": "Qwen", "exaone": "EXAONE", "ministral": "Ministral"}
NAMES = {"openai": "OpenAI Astra·Sol", "ministral": "Mistral Ministral 14B", "gemma": "Google Gemma 31B", "exaone": "LG EXAONE 33B", "qwen": "Alibaba Qwen 27B",
         "all": "다섯 회사 평균", "open": "공개 모델 평균"}
BOOKS = {"hongruji_upper": "홍루지 상 – 妾の罪", "hongruji_lower": "홍루지 하 – 妾の罪", "doriwon_ruiko": "도리원 – 有罪無罪",
         "control_hongruji_yuzai": "관계없는 책: 홍루지 상 – 有罪無罪", "control_doriwon_warawa": "관계없는 책: 도리원 – 妾の罪"}
KINDS = {"score": "추리 요소 채점", "songsa": "송사 요소 채점", "align": "저본 대조"}


def contrast(block):
    return [[NAMES[c], f"{v['mystery']:.2f}", f"{v['control']:.2f}", f"{v['diff']:+.2f}".replace("-", "−"), f"{v['ci'][0]:.2f}~{v['ci'][1]:.2f}".replace("-", "−"), f"{v['p']:.3f}", f"{v['wins']}/{v['n']}"]
            for c, v in block.items()]


def evidence(titles, items):
    """Entries of the evidence comparison (scripts/analyze_evidence.py)."""
    e = json.loads(EVIDENCE.read_text(encoding="utf-8"))
    pct = lambda x: "" if x is None else f"{x:.0%}"
    span = lambda v: f"{v['ci'][0]:.0%}~{v['ci'][1]:.0%}"
    clean = lambda x: re.sub(r"\(.*?\)", "", x)
    role = {"mystery": "추리", "control": "비추리"}
    best = e["trusted"]
    found = lambda q: (q.get("exact", 0) + q.get("near", 0)) / sum(q.values())
    return [
        {"title": "모델끼리 같은 대목을 들었나", "brief": "회사가 다른 모델은 절반쯤 같은 대목을 들었습니다. 우연히 겹칠 비율은 4~5%입니다.",
         "text": f"두 모델이 모두 근거를 댄 항목에서, 인용 위치가 {e['near']}자 안에 있으면 같은 대목으로 셌습니다. 우연은 인용 위치를 무작위로 옮겼을 때의 값입니다. EXAONE은 비교한 수가 적어 참고만 합니다.",
         "head": ["모델 쌍", "비교한 항목", "같은 대목", "95% 신뢰구간", "우연"],
         "rows": [[" – ".join(SHORT[x] for x in k.split("|")), str(v["cells"]), pct(v["same"]), span(v), pct(v["random"])] for k, v in sorted(e["pairs"].items(), key=lambda x: -x[1]["same"])]},
        {"title": "항목별 근거의 일치", "brief": "관청·재판, 사랑, 단서 추론은 같은 대목을 들고, 진상의 은폐와 가정 갈등은 흩어집니다.",
         "text": "OpenAI, Gemma, Qwen을 회사끼리 맞춘 값입니다.", "head": ["항목", "비교한 수", "같은 대목", "95% 신뢰구간"],
         "rows": [[items.get(k, k), str(v["cells"]), pct(v["same"]), span(v)] for k, v in sorted(best["items"].items(), key=lambda x: -x[1]["same"])]},
        {"title": "점수 차이와 근거", "brief": "점수가 같아도 절반은 다른 대목을 근거로 들었습니다.",
         "text": "둘 다 1점 이상이고 인용을 원문에서 찾은 경우입니다. 인용은 항목마다 2개까지라서, 대목이 다르다고 근거가 틀린 것은 아닙니다.", "head": ["점수 차이", "비교한 수", "같은 대목", "95% 신뢰구간"],
         "rows": [[{"0": "같은 점수", "1": "1점 차", "2": "2점 이상 차"}[k], str(v["cells"]), pct(v["same"]), span(v)] for k, v in best["by_gap"].items()]},
        {"title": "추리 작품과 비추리 작품", "brief": "추리 항목의 근거는 추리 작품에서 더 잘 모였습니다(47% 대 32%).",
         "text": "작품 쌍으로 보면 차이는 {:+.0%}p(95% 신뢰구간 {:.0%}~{:.0%}, p={:.3f}, {}쌍)입니다. 결과를 보며 정한 탐색 분석이므로 확인할 가설로 둡니다.".format(e["rate_pairs"]["diff"], *e["rate_pairs"]["ci"], e["rate_pairs"]["p"], e["rate_pairs"]["n"]).replace("%p", "%포인트"),
         "head": ["작품", "비교한 수", "같은 대목", "95% 신뢰구간"], "rows": [[role[r], str(best[r]["cells"]), pct(best[r]["same"]), span(best[r])] for r in role]},
        {"title": "모델별 인용의 질", "brief": "EXAONE과 Ministral은 한 인용을 여러 항목에 돌려썼습니다.",
         "text": "원문에서 찾음은 글자가 조금 달라도 위치를 찾은 비율입니다. 되풀이는 같은 모델이 다시 채점할 때 같은 대목을 든 비율이며, OpenAI는 한 번만 채점해 값이 없습니다.", "head": ["모델", "원문에서 찾음", "여러 항목에 돌려씀", "되풀이할 때 같은 대목"],
         "rows": [[SHORT[m], pct(found(e["quotes"][m])), pct(e["reuse"][m]), pct(e["self"].get(m))] for m in SHORT]},
        {"title": "점수가 크게 갈린 항목", "brief": f"{len(e['wide'])}건입니다. 진상의 은폐가 {sum(x['item'] == 'culprit_concealment' for x in e['wide'])}건으로 가장 많습니다.", "text": "네 모델의 최고점과 최저점이 3점 이상 벌어진 경우입니다.",
         "head": ["작품", "구분", "항목", "Astra", "Sol", "Gemma", "Qwen"], "rows": [[clean(x["title"]), role[x["role"]], items.get(x["item"], x["item"])] + [str(x["scores"].get(m, "")) for m in ("astra", "sol", "gemma", "qwen")] for x in e["wide"]]},
        {"title": "세 회사가 함께 든 대목", "brief": f"{len(e['shared'])}곳입니다. 사람이 먼저 읽어 볼 자리입니다.", "text": "OpenAI, Gemma, Qwen이 같은 항목에 같은 대목을 든 곳입니다. 위치는 작품 전체에서의 비율입니다.", "head": ["작품", "항목", "위치", "본문"],
         "rows": [[clean(x["title"]), items.get(x["item"], x["item"]), pct(x["at"]), x["quotes"][0][1]] for x in e["shared"]]}]


def build():
    """One JSON file: a short summary, then groups (buttons on the page) of entries that open on request."""
    notes, data = json.loads(NOTES.read_text(encoding="utf-8")), json.loads(SUMMARY.read_text(encoding="utf-8")) if SUMMARY.exists() else {}
    rows = [json.loads(line) for line in RESULTS.open(encoding="utf-8")] if RESULTS.exists() else []
    head = ["채점 모델", "추리 9종", "비추리 9종", "차이", "95% 신뢰구간", "p", "추리가 높은 쌍"]
    titles = {k: re.sub(r"\(.*?\)", "", v["title"]) for k, v in data.get("docs", {}).items()}
    companies = data.get("companies", [])
    signed = lambda x: f"{x:+.2f}".replace("-", "−")
    scores, sources, models = [], [], []
    if data.get("contrast"):
        scores.append({"title": "모델별 추리 지수", "brief": "OpenAI, Gemma, Qwen은 비슷한 차이를 냈고 EXAONE과 Ministral은 구별하지 못했습니다.",
                       "text": "0~4점입니다. 신뢰구간이 0을 포함하면 차이를 확정할 수 없다는 뜻입니다.", "head": head, "rows": contrast(data["contrast"])})
    if data.get("replaced"):
        scores.append({"title": "짝 두 편을 바꾼 비교", "brief": "비교군에 섞인 추리물을 바꾸면 Gemma와 Qwen의 차이가 커집니다.",
                       "text": "도리원과 고의성을 화원호뎝과 츈외츈으로 바꾸었습니다. 화원호뎝은 OpenAI 모델로 채점하지 않아 공개 모델만 비교했습니다.", "head": head, "rows": contrast(data["replaced"])})
    if PROFILE.exists():
        profile = sorted(json.loads(PROFILE.read_text(encoding="utf-8")).values(), key=lambda v: -v["all"]["diff"])
        scores.append({"title": "14개 항목별 차이", "brief": "추리 작품에서 조사와 추론은 높고, 가정 갈등은 낮습니다. 초자연의 차이는 오독이 섞여 믿기 어렵습니다.",
                       "text": "추리 작품에서 비추리 작품을 뺀 값입니다. 신뢰구간이 0을 벗어난 항목은 둘입니다. 그 가운데 초자연의 개입은 꾸며 낸 혼령 두 건을 바로잡으면 −0.51(−1.67~0.70)로 0을 포함합니다.",
                       "head": ["항목", "다섯 회사 평균", "95% 신뢰구간"] + [NAMES[c].split()[0] for c in profile[0]["by"]],
                       "rows": [[v["name"], signed(v["all"]["diff"]), "~".join(signed(x) for x in v["all"]["ci"])] + [signed(x) for x in v["by"].values()] for v in profile]})
    if len(companies) > 1:
        scores.append({"title": "작품별 추리 지수", "brief": f"{len(titles)}문서의 점수를 높은 순서로 봅니다.", "head": ["작품", "구분"] + [NAMES[c].split()[0] for c in companies],
                       "rows": [[titles[i], {"mystery": "추리", "control": "비추리", "replacement": "바꾼 짝", "redpond": "목록 밖"}[v["role"]]] + [f"{v[c]:.1f}" if v[c] is not None else "" for c in companies]
                                for i, v in sorted(data["docs"].items(), key=lambda x: -sum(x[1][c] or 0 for c in companies))]})
    if data.get("songsa", {}).get("contrast"):
        scores.append({"title": "송사소설의 요소", "brief": "송사소설계와 정탐소설계를 가려내지 못했습니다. 항목을 다시 설계해야 합니다.", "text": "공개 모델 평균입니다.", "head": head, "rows": contrast({"open": data["songsa"]["contrast"]})})
    if data.get("quotes"):
        models.append({"title": "인용과 되풀이 채점", "brief": "구별에 실패한 두 모델은 인용도 부정확하고 점수도 흔들렸습니다.", "text": "원문과 글자까지 같은 인용의 비율입니다. 카파는 1에 가까울수록 세 번의 채점이 같습니다.",
                       "head": ["모델", "인용 수", "원문과 같음", "되풀이 채점의 카파"],
                       "rows": [[NAMES[m], f"{n:,}", f"{share:.0%}", f"{data['self_kappa'][m]:.2f}" if m in data.get("self_kappa", {}) else ""] for m, (n, share) in data["quotes"].items()]})
    if len(companies) > 1:
        models.append({"title": "모델끼리의 일치", "brief": "Gemma와 Qwen은 작품의 순위를 거의 같게 매겼습니다(상관 0.93).", "text": "19문서 기준이며 1에 가까울수록 일치합니다.", "head": ["모델 쌍", "순위 상관", "카파"],
                       "rows": [[" – ".join(NAMES[x].split()[0] for x in k.split("|")), f"{v:.2f}", f"{data['kappa'][k]:.2f}"] for k, v in data["rank"].items()]})
    if data.get("align"):
        sources.append({"title": "홍루지와 도리원의 저본 대조", "brief": "홍루지는 일본어본에 가깝고 도리원은 멉니다. Gemma와 Qwen의 판정만 믿을 만합니다.",
                        "text": "세부 40개마다의 판정입니다. 관계없는 책에서 일치가 나오면 그 모델의 판정을 믿기 어렵다는 뜻입니다. 엄격 일치는 세부 3개 이상에 돌려쓴 인용을 뺀 수입니다.",
                        "head": ["대조", "모델", "일치", "엄격 일치", "다름", "없음", "근거 없는 주장"],
                        "rows": [[BOOKS[k.split("|")[0]], NAMES[k.split("|")[1]].split()[0], str(v.get("일치", 0)), str(v["엄격 일치"]), str(v.get("다름", 0)), str(v.get("없음", 0)), str(v["unsupported"])]
                                 for k, v in data["align"].items() if not k.endswith("majority")]})
    if GPU.exists():
        table = [[c.strip() for c in line.strip("|\n ").split("|")] for line in GPU.read_text(encoding="utf-8").splitlines() if line.startswith("|")]
        sources.append({"title": "문자 모델: 문맥과 외부 자료", "brief": "예측은 좋아졌지만 장르 특이성은 여섯 조건 모두 0과 구별되지 않았습니다.", "text": "글자당 비트 수이며 낮을수록 좋습니다.", "head": table[0], "rows": table[2:]})
    log = [{"title": "문제점과 보완 상황", "brief": " · ".join(f"{s} {n}건" for s, n in Counter(x[1] for x in notes["issues"]).items()), "head": ["문제", "상태", "내용"], "rows": notes["issues"]}]
    if rows:
        log.append({"title": "최근 처리한 작업", "brief": f"공개 모델의 채점과 대조 {len({(r['model'], r['task']) for r in rows if r['status'] == 'ok'})}건 완료", "head": ["모델", "작업", "대상", "걸린 시간", "결과"],
                    "rows": [[NAMES[r["model"]].split(" ", 1)[1], KINDS[r["task"].split("/")[0]], BOOKS.get(r["task"].split("/")[1]) or titles.get(r["task"].split("/")[1], ""), f"{r['seconds']:.0f}초",
                              "완료" if r["status"] == "ok" else "다시 시도"] for r in rows[:-9:-1]]})
    proof = evidence(titles, {k: v["name"] for k, v in json.loads(PROFILE.read_text(encoding="utf-8")).items()}) if EVIDENCE.exists() and PROFILE.exists() else []
    groups = [{"title": "요약", "entries": [{"title": a, "brief": b} for a, b in notes["brief"]]},
              {"title": "시사점", "entries": notes["implications"]},
              {"title": "연구 방법", "entries": [{"title": "연구 질문", "brief": "세 가지를 물었습니다.", "items": notes["question"]}, *notes["methods"]]},
              {"title": "채점 결과", "entries": scores}, {"title": "근거 비교", "entries": notes.get("evidence", []) + proof}, {"title": "모델 점검", "entries": models},
              {"title": "저본·글자", "entries": sources}, {"title": "문제점·기록", "entries": log}]
    OUT.write_text(json.dumps({"updated": time.strftime("%m-%d %H:%M"), "now": notes["now"], "groups": [g for g in groups if g["entries"]]}, ensure_ascii=False), encoding="utf-8")


def main():
    seen = None
    while True:
        stamp = tuple(p.stat().st_mtime if p.exists() else 0 for p in (RESULTS, NOTES, GPU, EVIDENCE))
        if stamp != seen:
            subprocess.run([sys.executable, "scripts/analyze_open_models.py"], stdout=subprocess.DEVNULL, check=False)
            try:
                build()
                seen = stamp
            except (OSError, ValueError, KeyError) as error:
                print(time.strftime("%H:%M:%S"), repr(error), flush=True)
        time.sleep(30)


if __name__ == "__main__":
    main()
