"""Study ⑩ C1: the reading of the 50 sampled failures (data/rl/c1_sample.json, seed 10). Read by Claude, not by a person.
Rules fixed before reading:
- model: the output breaks an instruction and a right answer could be written within the schema (spacing, a quote that is not
  in the text, everyone marked central, the same fact twice, a wrong sex).
- narrow: the reading is reasonable but the schema or the checker cannot hold it (a real person left out by the 12-person cap,
  a group, two directed acts of one undirected kind, a verbatim hanja quote the Hangul key cannot see, a story with no 1-2 centre).
- ambiguous: the text itself leaves the answer open (here: old-orthography syllables lost in the digital text).
Writes data/rl/c1_sample_labels.json."""
import collections, json

L = {1: ("narrow", "cap", "셔갑은 쳘구의 아버지로 본문에 있으나 12명 목록 밖"), 2: ("model", "repeat", "같은 부부 관계를 관계없는 인용으로 한 번 더"),
     3: ("narrow", "direction", "한노인이 돕고 둑겁도 돕는 서로 다른 두 행위. 방향 없는 같은 종류로는 겹침"), 4: ("model", "spacing", "끝 빈칸('요 ')"),
     5: ("model", "spacing", "끝 빈칸('요 ')"), 6: ("model", "spacing", "끝 빈칸"), 7: ("model", "sex", "자기 설명은 '심소년'인데 성별을 여로 적음"),
     8: ("narrow", "direction", "'믿는다'는 다른 행위를 정혼·연인으로 한 번 더. 감정을 담을 범주가 없음"), 9: ("model", "spacing", "끝 빈칸"),
     10: ("narrow", "checker", "인용은 본문에 그대로 있음. 한문 위주라 한글 열쇠가 6자 미만"), 11: ("narrow", "cap", "항백은 실제 인물. 12명 목록 밖"),
     12: ("narrow", "group", "'박씨의 친부모'는 두 사람 묶음. 인물 형에는 묶음이 없음"), 13: ("model", "spacing", "끝 빈칸"), 14: ("model", "spacing", "끝 빈칸"),
     15: ("model", "spacing", "끝 빈칸"), 16: ("narrow", "cap", "진무(陳武)는 본문의 다른 인물. 목록 밖"), 17: ("model", "spacing", "끝 빈칸"),
     18: ("model", "spacing", "끝 빈칸"), 19: ("model", "quote", "본문에 없는 문장(모델이 지은 설명)"), 20: ("model", "quote", "떨어진 두 구절을 붙임"),
     21: ("model", "quote", "'...'로 이어 붙인 인용"), 22: ("model", "quote", "반복 붕괴('l l l')"), 23: ("model", "quote", "주어를 바꿔 다시 씀"),
     24: ("model", "quote", "'...'로 이어 붙인 인용"), 25: ("model", "repeat", "둘째 인용은 '서로 모른다'는 대목"), 26: ("model", "spacing", "끝 빈칸"),
     27: ("model", "quote", "'...'로 이어 붙인 인용"), 28: ("narrow", "checker", "인물 소개 줄이 본문에 그대로 있음. 한자 위주"),
     29: ("model", "centre", "춘향전에서 7명을 중심인물로"), 30: ("narrow", "checker", "인용은 본문에 그대로 있음. 한문 위주"),
     31: ("model", "centre", "7명을 중심인물로"), 32: ("model", "repeat", "같은 장면을 방향만 바꿔 두 번"),
     33: ("narrow", "direction", "아첨과 신임, 방향이 다른 두 행위를 같은 '상관과 부하'로"), 34: ("model", "centre", "10명을 중심인물로"),
     35: ("ambiguous", "orthography", "본문 디지털 텍스트에서 아래아 음절('ᄂᆞᆫ')이 빠짐. 모델이 '난'을 되살림"), 36: ("model", "centre", "초한 이야기의 중심은 항우·유방인데 12명 모두"),
     37: ("model", "quote", "본문에 없는 구절"), 38: ("model", "centre", "10명을 중심인물로"), 39: ("model", "centre", "편집자·서문 필자까지 넣고 5명을 중심으로"),
     40: ("model", "centre", "6명을 중심인물로"), 41: ("narrow", "cap", "최옥(최션생)은 본문 인물. 목록 밖"),
     42: ("narrow", "centre_genre", "진시황실긔는 일화마다 주인공이 바뀌는 연대기. 한두 명 가정이 맞지 않음"), 43: ("model", "repeat", "같은 인용으로 방향만 바꿔 두 번"),
     44: ("narrow", "centre_genre", "두 쌍의 연인이 나란히 가는 이중 줄거리"), 45: ("model", "quote", "현대 맞춤법으로 지은 구절"), 46: ("model", "quote", "현대 맞춤법(춘식)으로 다시 씀"),
     47: ("model", "quote", "다른 인물의 구절을 바꿔 씀"), 48: ("model", "quote", "주어를 덧붙인 재구성"), 49: ("model", "quote", "인물 이름을 바꿔 씀"),
     50: ("model", "quote", "떨어진 구절을 이어 붙임. what도 'a는 b의…' 틀 그대로")}
S = json.load(open("data/rl/c1_sample.json", encoding="utf-8")); rows = []
for s in S:
    lab, sub, why = L[s["sample_no"]]; rows.append(dict(no=s["sample_no"], model=s["model"], doc=s["doc"], kind=s["kind"], label=lab, sub=sub, why=why))
c = collections.Counter(r["label"] for r in rows); ck = collections.Counter((r["kind"], r["label"]) for r in rows); cs = collections.Counter((r["label"], r["sub"]) for r in rows)
cm = collections.Counter((r["model"], r["label"]) for r in rows)
json.dump(dict(reader="Claude (not a person)", counts=dict(c), by_kind={f"{k}|{l}": n for (k, l), n in sorted(ck.items())}, by_sub={f"{l}|{s}": n for (l, s), n in sorted(cs.items())},
               by_model={f"{m}|{l}": n for (m, l), n in sorted(cm.items())}, rows=rows), open("data/rl/c1_sample_labels.json", "w"), ensure_ascii=False, indent=1)
print(c, ck, cs, cm, sep="\n")
