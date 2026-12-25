"""Countable traits of every document, and block-by-block sources inside the families of related books. No model is used."""
import collections, json, random, re, statistics as st, sys
sys.path.insert(0, 'scripts')
import openai_study as s
from genre_catalog import load
from genre_reuse import flat
from genre_types import FAMILY, KIN, TYPE, TYPES

K = lambda *w: [flat(x, ready=True) for x in w]
WORDS = {
    "상투어(화설·각설·차설)": K("화설", "각설", "차설", "재설", "션시에", "차시에"),
    "천상·도술": K("옥황", "상제", "선관", "선녀", "도사", "룡왕", "신령", "도술", "텬상"),
    "군담": K("원수", "대장군", "적진", "적장", "군사", "창검", "진문", "장졸"),
    "근대 제도": K("학교", "정거장", "재판소", "경찰", "순사", "신문", "전보", "긔차", "병원", "회사", "은행", "학도", "유학"),
    "연애·사랑": K("사랑", "애인", "자유결혼", "키쓰"),
    "편지": K("편지", "봉서", "서간", "답장"),
    "눈물": K("눈물", "통곡", "울며", "락루", "류체"),
    "돈": K("원짜리", "지전", "천원", "만원", "백원", "월급", "빗쟁이", "돈을")}
PLACES = {"중국": K("장안", "락양", "항주", "남경", "북경", "형주", "황성"), "일본": K("일본", "동경", "대판", "횡빈", "신호"), "서양": K("미국", "영국", "법국", "구라파", "상항", "독일", "아라사"),
          "서울": K("경성", "서울", "남대문", "종로", "한양"), "지방": K("평양", "개성", "송도", "인천", "부산", "원산", "진주", "전주", "남원", "수원", "강릉", "춘천")}


def traits(r):
    text = s.readable(r['text']); key = flat(text, ready=True); n = len(key)
    per = lambda ws: round(sum(key.count(w) for w in ws) / n * 10000, 2)
    ends = {k: len(re.findall(p, text)) for k, p in {"더라": r"더라", "이라": r"[이니]라(?=[\s.。,」)]|$)", "다": r"[가-힣]다(?=[\s]*[.。])"}.items()}
    hanja = len(re.findall(r"[一-鿿]", text)); raw = s.jamo(r['text'])
    out = {"글자 수": n, "한자 비율(%)": round(100 * hanja / (hanja + n), 1), "띄어쓰기(100자당)": round(100 * len(re.findall(r"[가-힣] +(?=[가-힣])", text)) / n, 1),
           "옛글자 비율(%)": round(100 * len(re.findall(r"[ᆞᆢㆍ]|[ᄀ-ᅟ][ᅠ-ᆧ]", raw)) / n, 1), "-더라(만 자당)": round(ends["더라"] / n * 10000, 1), "-ㄴ다·-다.(만 자당)": round(ends["다"] / n * 10000, 1)}
    out.update({k: per(v) for k, v in WORDS.items()}); out.update({"지명 " + k: per(v) for k, v in PLACES.items()})
    return out


def blocks(a, others, size=200, n=8):
    """For each 200-syllable block of `a`: the share of its 8-syllable strings found in each other text."""
    sets = {k: {t[i:i + n] for i in range(len(t) - n + 1)} for k, t in others.items()}
    out = []
    for i in range(0, len(a) - size // 2, size):
        g = {a[j:j + n] for j in range(i, min(i + size, len(a) - n + 1))}
        out.append({k: round(len(g & v) / max(1, len(g)), 2) for k, v in sets.items()})
    return out


def main():
    rows = load(); table = []
    for r in rows:
        i = r['id'][-5:]
        table.append(dict(id=r['id'], title=r['title'], year=r['year'][:4], type=TYPES[TYPE[i]], family=KIN.get(i, ''), **traits(r)))
    names = list(traits(rows[0]))
    summary = {}
    for code, label in TYPES.items():                 # one vote per family inside a type
        groups = collections.defaultdict(list)
        for t in table:
            if t['type'] == label: groups[t['family'] or t['id']].append(t)
        summary[label] = dict(문서=sum(len(g) for g in groups.values()), 작품군=len(groups), **{n: round(st.median(st.mean(t[n] for t in g) for g in groups.values()), 2) for n in names})
    keys = {r['id'][-5:]: flat(r['text']) for r in rows}
    title = {r['id'][-5:]: r['title'] for r in rows}
    profile = {}
    for fam, ids in FAMILY.items():
        ids = ids.split()
        for i in ids:
            b = blocks(keys[i], {j: keys[j] for j in ids if j != i})
            top = collections.Counter(max(x, key=x.get) if max(x.values()) >= .5 else '새 글' for x in b)
            profile[i] = dict(family=fam, title=title[i], blocks=len(b), copied=round(1 - top['새 글'] / len(b), 3), sources={title[k] + ' ' + k if k in title else k: v for k, v in top.most_common()}, map=''.join('#' if max(x.values()) >= .5 else '+' if max(x.values()) >= .2 else '.' for x in b))
    json.dump(dict(table=table, summary=summary, profile=profile), open('data/genres/features.json', 'w'), ensure_ascii=False, indent=1)
    for k, v in summary.items(): print(k, v)
    for i, p in sorted(profile.items(), key=lambda x: -x[1]['copied']):
        if p['copied'] >= .02: print(i, p['family'], p['title'], p['blocks'], p['copied'], dict(list(p['sources'].items())[:4]))
        if p['copied'] >= .1: print('    ', p['map'][:400])


if __name__ == '__main__':
    main()
