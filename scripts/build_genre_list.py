"""output/딱지본_306문서_분류목록.xlsx: typology, full list with traits, related books. Adds the open models' answers when they exist."""
import collections, json, statistics as st, sys
from pathlib import Path
sys.path.insert(0, 'scripts')
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
import openai_study as s
from genre_catalog import load
from genre_types import FAMILY, FOREIGN, KIN, TYPE, TYPES

KO = {"crime_centrality": "범죄", "enigma_driven": "수수께끼", "investigation": "조사", "clue_reasoning": "단서 추론", "culprit_concealment": "진상 은폐", "misdirection": "독자 오도", "disguise": "변장", "pursuit_adventure": "추격·모험",
      "supernatural": "초자연", "coincidence": "우연", "official_justice": "관청·재판", "romance": "사랑·혼인", "family_conflict": "가정 갈등", "war_heroics": "전쟁·무공"}
TRAIT = {  # what marks the type; the method that fits it
    "H": ("주인공의 일대기. 천상 내력, 이산, 도사 수학, 출전과 승리가 되풀이됨", "화소 순서 비교: 작품마다 화소의 유무와 위치를 적고 순서가 얼마나 같은지 잰다"),
    "W": ("실존 인물과 왕조의 사건. 삼국지와 초한 이야기가 절반 이상", "원천 대조: 원작의 어느 구간을 옮기고 무엇을 새로 썼는지 구간별로 가린다"),
    "P": ("같은 이야기의 이본이 많고 한자 병기와 운문이 섞임. '-더라'가 드묾", "이본 계통: 내용 단락을 부호화하고 구간별 원천과 거리를 잰다"),
    "L": ("정혼, 이별, 재회. 시와 신물이 오감", "장애와 해결의 부호화: 무엇이 막고 누가 짝을 정하는지 본다"),
    "F": ("계모, 처첩, 형제 갈등과 효행. 선악의 응보가 뚜렷함", "가해 관계 분석: 누가 누구를 왜 어떻게 해치고 누가 푸는지 부호화한다"),
    "S": ("꿈, 저승, 천상, 변신. 초자연 점수가 가장 높음", "세계 경계 분석: 입몽과 각몽 등 경계를 넘는 자리의 위치를 잰다"),
    "E": ("여러 편을 엮은 책. 책 한 권의 점수는 뜻이 없음", "이야기 단위 분절: 편마다 나누어 갈래와 출처를 적는다"),
    "N": ("며느리와 전실 자식의 수난. 편지, 학교, 경찰, 지방 도시가 등장", "가해 관계 분석을 고전 가정소설과 나란히 놓고, 해결자가 바뀌는지 본다"),
    "M": ("혼사 장애와 재회. 편지와 서울이 자주 나옴", "장애와 해결의 부호화를 고전 애정, 1920년대 소설과 나란히 놓는다"),
    "C": ("신교육, 나라, 종교, 부패를 내세움. 돈과 근대 제도 어휘가 많음", "의제 분석: 무엇을 주장하고 누구의 입으로 말하는지 본다"),
    "R": ("자유연애와 좌절. '-ㄴ다'체와 '사랑'이 두드러짐. 번역 다수", "문체와 어휘의 시기 비교, 번역은 원작 대조"),
    "D": ("범죄, 수사, 복수, 모험. 앞 논문의 대상", "추리 지수, 근거 인용, 저본 대조(앞 논문)"),
    "X": ("금강산·조선 유람 기록, 열하 전쟁 기록", "소설 분석에서 제외. 정보의 구성과 출처를 본다")}
READING = {  # checked against the text of both books by Claude
    ("19037", "18149"): "1921년 책의 하권이 1917년 「쟝백젼」 전체와 같음. 상권은 새 글", ("19000", "18228"): "「대셩용문젼」 상편이 소대성전, 하편이 용문전. 합본", ("18203", "18966"): "같은 편집자(박건회). 1915년 책과 1918년 책의 본문이 거의 같음. 먼저 나온 원판은 확인 필요",
    ("18624", "18802"): "인물 이름(채란→옥련, 봉조→석영)과 문장을 조금씩 바꾼 개작", ("18613", "18522"): "본문이 아니라 책 끝의 같은 광고가 겹침. 파생 관계 아님", ("18405", "18238"): "춘향전의 노래와 탄식 대목을 나누어 씀",
    ("18583", "18464"): "줄거리와 일부 문장이 같고 뒤로 갈수록 달라짐", ("18888", "18952"): "앞부분은 문장이 겹치고 뒤는 다르게 전개"}
BLUE = PatternFill("solid", fgColor="DCE6F1")


def sheet(book, name, head, rows, widths):
    w = book.create_sheet(name); w.append(head)
    for r in rows: w.append(r)
    for c in w[1]: c.font, c.fill, c.alignment = Font(bold=True), BLUE, Alignment(wrap_text=True, vertical="top")
    for i, x in enumerate(widths, 1): w.column_dimensions[get_column_letter(i)].width = x
    for row in w.iter_rows(min_row=2):
        for c in row: c.alignment = Alignment(wrap_text=True, vertical="top")
    w.freeze_panes = "B2"; w.auto_filter.ref = w.dimensions
    return w


def main():
    rows = load(); feats = json.load(open('data/genres/features.json')); reuse = json.load(open('data/genres/reuse.json'))
    by = {t['id']: t for t in feats['table']}; name = {r['id'][-5:]: r['title'] for r in rows}; year = {r['id'][-5:]: r['year'][:4] for r in rows}
    score = {r['id']: [round(st.mean(a[k]['score'] for a in r['notes'].values()), 1) if r['notes'] else None for k in s.SCALES] for r in rows}
    base = collections.defaultdict(dict)
    p = Path('data/genres/results.jsonl')
    for line in p.open(encoding='utf-8') if p.exists() else []:
        r = json.loads(line)
        if r['status'] == 'ok' and r['module'] == 'base': base[r['doc']][r['model']] = r['output']
    complete = len(base) == len(rows) and all(len(v) == 2 for v in base.values())
    order = list(TYPES); rows.sort(key=lambda r: (order.index(TYPE[r['id'][-5:]]), KIN.get(r['id'][-5:], '힣'), r['title']))
    book = Workbook(); w = book.active; w.title = "읽어두기"
    for line in ("딱지본 306문서 분류 목록. 검토용, 2026-12-18.", "자료: 국립중앙도서관 한글 딱지본 소설 텍스트 데이터 306문서. 한 작품이 여러 권이거나 여러 이본으로 들어 있다.",
                 "유형: Claude가 표제, 총서명, 줄거리, 모델의 장르 답을 보고 나눈 1차 분류. 연구자가 확인하지 않았다. 한 작품이 두 유형에 걸칠 수 있다.",
                 "작품군: 같은 작품의 이본, 다른 권, 제목을 바꾼 개작을 묶은 이름. 비어 있으면 한 문서뿐이다.",
                 "외국 원천: '본문·서지'는 서지나 인물·지명에서 드러나는 것, '확인 필요'는 Claude가 선행지식으로 적은 것.",
                 "저작자: 도서관 서지를 그대로 옮겼다. 실제 지은이가 아니라 편집자나 발행인인 경우가 많다.",
                 "항목 점수(0~4)와 줄거리: 2026-12-16에 받은 GPT-6.3 Astra와 GPT-6.2 Sol의 채점 평균과 Sol의 줄거리. 사람이 확인하지 않았다.",
                 "글자 특성: 모델 없이 센 값. 만 자당 횟수다. 낱말 목록은 짧아서 절대값보다 유형 사이의 차이를 보는 데 쓴다.",
                 "겹침: 철자를 납작하게 만든 뒤, 짧은 책의 여덟 글자 조각 가운데 긴 책에도 있는 비율. 2% 이상인 짝만 실었다. 광고나 상투어가 겹친 것일 수 있다."):
        w.append([line])
    w.column_dimensions['A'].width = 130
    for c in w['A']: c.alignment = Alignment(wrap_text=True)
    cols = ['상투어(화설·각설·차설)', '군담', '천상·도술', '근대 제도', '편지', '연애·사랑', '-더라(만 자당)', '-ㄴ다·-다.(만 자당)', '띄어쓰기(100자당)', '한자 비율(%)']
    sheet(book, "유형 요약", ["유형", "문서", "작품군", "특성", "맞는 연구방법", "글자 수(중앙값)"] + cols,
          [[TYPES[c], feats['summary'][TYPES[c]]['문서'], feats['summary'][TYPES[c]]['작품군'], *TRAIT[c], round(feats['summary'][TYPES[c]]['글자 수'])] + [feats['summary'][TYPES[c]][x] for x in cols] for c in TYPES], [24, 7, 8, 48, 56, 12] + [12] * 10)
    head = ["표제", "유형", "작품군", "발행년", "발행처", "저작자(서지)", "총서", "외국 원천", "원천의 근거", "Sol의 장르", "Astra의 장르"] + (["Qwen 분류", "Gemma 분류"] if complete else []) + ["글자 수"] + cols + [KO[k] for k in s.SCALES] + ["줄거리 (모델 작성)", "문서 ID"]
    out = []
    for r in rows:
        i = r['id'][-5:]; f = FOREIGN.get(i, ("", "")); t = by[r['id']]
        out.append([r['title'], TYPES[TYPE[i]], KIN.get(i, ""), r['year'][:4], r['publisher'], r['author'], {"고대": "조선고대소설총서", "신": "조선신소설총서"}.get(r['series'], r['series']), f[0], {"B": "본문·서지", "K": "확인 필요"}.get(f[1], ""),
                    r['notes'].get('sol', {}).get('primary_genre'), r['notes'].get('astra', {}).get('primary_genre')] + ([base[r['id']][m]['main_type'] for m in ('qwen', 'gemma')] if complete else [])
                   + [t['글자 수']] + [t[c] for c in cols] + score[r['id']] + [r['notes'].get('sol', {}).get('summary', ''), r['id']])
    sheet(book, "작품 목록", head, out, [30, 20, 18, 8, 14, 14, 14, 22, 11, 12, 12] + ([14, 14] if complete else []) + [9] + [9] * 24 + [90, 20])
    sheet(book, "겹치는 책", ["짧은 책", "발행년", "긴 책", "발행년", "겹침", "같은 작품군", "본문 대조에서 본 것"],
          [[x['small_title'], year[x['small'][-5:]], x['big_title'], year[x['big'][-5:]], x['share'], KIN.get(x['small'][-5:], 0) == KIN.get(x['big'][-5:], 1) and KIN[x['small'][-5:]] or "", READING.get((x['small'][-5:], x['big'][-5:]), "")] for x in reuse['pairs']], [30, 8, 30, 8, 8, 20, 70])
    for c in book["겹치는 책"]["E"][1:]: c.number_format = "0%"
    prof = sorted(feats['profile'].items(), key=lambda x: (x[1]['family'], -x[1]['copied']))
    sheet(book, "구간별 원천", ["작품군", "책", "발행년", "구간 수(200자)", "다른 책과 절반 이상 같은 구간", "원천별 구간 수", "구간 지도 (# 절반 이상, + 20% 이상, . 새 글)"],
          [[p['family'], p['title'], year[i], p['blocks'], p['copied'], ", ".join(f"{' '.join(k.split()[:-1]) or k} {v}" for k, v in list(p['sources'].items())[:5]), p['map']] for i, p in prof], [22, 28, 8, 12, 14, 60, 120])
    for c in book["구간별 원천"]["E"][1:]: c.number_format = "0%"
    book.save('output/딱지본_306문서_분류목록.xlsx')
    print(book.sheetnames, len(out), 'models' if complete else 'without model answers')


if __name__ == '__main__':
    main()
