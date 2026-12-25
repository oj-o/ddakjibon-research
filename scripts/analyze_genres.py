"""Type-specific results from the two open models (EXPERIMENT_GENRES.md, section 4). Runs on partial data too."""
import collections, itertools, json, random, statistics as st, sys
sys.path.insert(0, 'scripts')
import openai_study as s
import genre_models as g
from genre_catalog import load
from genre_reuse import find, flat
from genre_types import KIN, TYPE, TYPES

C = collections
M = ("qwen", "gemma")


def kappa(pairs, weight=False):
    cats = sorted({x for p in pairs for x in p}); n = len(pairs)
    if n == 0 or len(cats) < 2: return None
    a, b = C.Counter(x for x, _ in pairs), C.Counter(y for _, y in pairs)
    w = (lambda x, y: (x - y) ** 2) if weight else (lambda x, y: float(x != y))
    seen = sum(w(x, y) for x, y in pairs) / n; chance = sum(a[x] * b[y] * w(x, y) for x in cats for y in cats) / n ** 2
    return round(1 - seen / chance, 2) if chance else None


def fam(i): return KIN.get(i, i)


def shares(rows, field):
    """Share of each answer with one vote per family; rows = [(short id, answer)]."""
    groups = C.defaultdict(list)
    for i, v in rows: groups[fam(i)].append(v)
    out = C.Counter()
    for vs in groups.values():
        for v in vs: out[v] += 1 / len(vs)
    return {k: round(v / len(groups), 3) for k, v in out.most_common()}, len(groups)


def main():
    rows = load(); title = {r['id']: r['title'] for r in rows}; short = lambda d: d[-5:]
    masked = {r['id']: s.masked(s.readable(r['text']), r['title']) for r in rows}; key = {i: flat(t, ready=True) for i, t in masked.items()}
    out, check = C.defaultdict(dict), {}
    for r in g.rows():
        if r['status'] != 'ok': continue
        if r['module'].startswith('check-'):
            check[r['of'], r['doc'], r['module'][6:]] = r['output']
        else: out[r['module'], r['doc']][r['model']] = r['output']
    R = {}
    both = lambda m: {d: v for (mod, d), v in out.items() if mod == m and len(v) == 2}

    # 1. classification
    b = both('base'); mine = lambda d: TYPE[short(d)]
    code = {d: [g.DEF_CODE[v[m]['main_type']] for m in M] for d, v in b.items()}
    R['분류'] = dict(문서=len(b), 두_모델_카파=kappa([tuple(c) for c in code.values()]), **{f'{m}_와_1차분류': kappa([(mine(d), c[i]) for d, c in code.items()]) for i, m in enumerate(M)},
                   셋_일치=sum(mine(d) == c[0] == c[1] for d, c in code.items()), 두_모델이_함께_다르게=sorted((TYPES[mine(d)], TYPES[c[0]], title[d]) for d, c in code.items() if c[0] == c[1] != mine(d)))
    for f in ('setting', 'hero', 'ending'):
        R[f] = dict(카파=kappa([(v[M[0]][f], v[M[1]][f]) for v in b.values()]), 유형별={TYPES[t]: {m: shares([(short(d), v[m][f]) for d, v in b.items() if mine(d) == t], f)[0] for m in M} for t in TYPES if any(mine(d) == t for d in b)})

    # 2. checklists: located quote, then the other model's judgement of the passage
    def checklist(module, keys):
        b, table = both(module), {}
        stat = {m: C.Counter() for m in M}
        for d, v in b.items():
            table[d] = {}
            for k in keys:
                where = {}
                for m in M:
                    if v[m][k]['present']:
                        stat[m]['있음'] += 1; hit = find(v[m][k]['quote'], key[d])
                        if hit:
                            stat[m]['인용 찾음'] += 1
                            judged = [a for a in check.get((m, d, module), []) if a['key'] == k and a['claim'] == k]
                            ok = judged[0]['shown'] if judged else None
                            if ok is not None: stat[m]['판정 받음'] += 1; stat[m]['판정 통과'] += bool(ok)
                            where[m] = (round(hit[0] / len(key[d]), 4), ok)
                table[d][k] = where
        for (m, d, mod), answers in check.items():
            if mod == module:
                for a in answers:
                    if a['key'] != a['claim'] and a['shown'] is not None: stat[m]['틀린 짝'] += 1; stat[m]['틀린 짝 통과'] += a['shown']
        judged = any(w[1] is not None for t in table.values() for x in t.values() for w in x.values())
        good = {d: {k: round(st.mean(w[0] for w in x.values() if w[1] or not judged), 4) for k, x in t.items() if len(x) == 2 and all(w[1] or not judged for w in x.values())} for d, t in table.items()}
        any_ = {d: {k for k, x in t.items() if any(w[1] or not judged for w in x.values())} for d, t in table.items()}
        return b, good, any_, {m: dict(c) for m, c in stat.items()}, kappa([(v[M[0]][k]['present'], v[M[1]][k]['present']) for v in b.values() for k in keys])

    b, good, any_, stat, kap = checklist('motif', g.MOTIFS)
    R['화소'] = dict(작품=len(b), 카파=kap, 근거=stat)
    for t in 'HWLFS':
        docs = [d for d in good if mine(d) == t]
        if docs:
            R['화소'][TYPES[t]] = dict(문서=len(docs), 비율={g.MOTIFS[k]: (shares([(short(d), k in good[d]) for d in docs], k)[0].get(True, 0), shares([(short(d), k in any_[d]) for d in docs], k)[0].get(True, 0)) for k in g.MOTIFS}, 평균_개수=round(st.mean(st.mean(len(good[d]) for d in grp) for grp in [[d for d in docs if fam(short(d)) == f] for f in {fam(short(d)) for d in docs}]), 1))
    hero = [d for d in good if mine(d) == 'H']
    if hero:  # median position, then how often two motifs stand in the order of their medians
        pos = {k: [good[d][k] for d in hero if k in good[d]] for k in g.MOTIFS}; order = sorted((k for k in pos if len(pos[k]) >= 5), key=lambda k: st.median(pos[k]))
        rate = lambda seqs: sum(x[a] < x[b] for x in seqs for a, b in itertools.combinations([k for k in order if k in x], 2)) / max(1, sum(1 for x in seqs for _ in itertools.combinations([k for k in order if k in x], 2)))
        rng = random.Random(1); null = []
        for _ in range(500):
            mix = []
            for d in hero:
                ks = list(good[d]); vs = list(good[d].values()); rng.shuffle(vs); mix.append(dict(zip(ks, vs)))
            null.append(rate(mix))
        R['영웅 순서'] = dict(순서=[(g.MOTIFS[k], round(st.median(pos[k]), 2), len(pos[k])) for k in order], 순서대로인_비율=round(rate([good[d] for d in hero]), 3), 섞었을_때=(round(st.mean(null), 3), round(max(null), 3)),
                          작품별=sorted(((round(rate([good[d]]), 2), len(good[d]), title[d]) for d in hero), reverse=True))
    for name in ('samguk', 'chohan'):
        b, good, any_, stat, kap = checklist(name, g.LISTS[name])
        if b: R[name] = dict(카파=kap, 근거=stat, 작품={title[d] + ' ' + short(d): [g.LISTS[name][k] for k in g.LISTS[name] if k in good[d]] for d in good}, 한쪽만={title[d] + ' ' + short(d): [g.LISTS[name][k] for k in any_[d] if k not in good[d]] for d in good})

    # 3. coded fields
    def coded(module, fields, types, flag):
        b = both(module); res = dict(작품=len(b), 카파={f: kappa([(v[M[0]][f], v[M[1]][f]) for v in b.values()]) for f in fields})
        for t in types:
            docs = {d: v for d, v in b.items() if mine(d) == t and all(v[m][flag] for m in M)}
            if docs: res[TYPES[t]] = dict(문서=len(docs), **{f: {m: shares([(short(d), v[m][f]) for d, v in docs.items()], f)[0] for m in M} | {'둘 다': shares([(short(d), v['qwen'][f] if v['qwen'][f] == v['gemma'][f] else '(갈림)') for d, v in docs.items()], f)[0]} for f in fields})
        return res
    R['가해'] = coded('harm', ('perpetrator', 'victim', 'motive', 'means', 'helper', 'solver', 'fate'), 'FNLMRCDP', 'has_conflict')
    R['사랑'] = coded('love', ('meeting', 'obstacle', 'chooser', 'medium', 'outcome'), 'LMRFNHP', 'has_love')
    b = both('love')
    R['사랑']['여성의 결정'] = dict(카파=kappa([(v[M[0]]['agency'], v[M[1]]['agency']) for v in b.values()], True), **{TYPES[t]: round(st.mean(st.mean(x) for x in [[st.mean(v[m]['agency'] for m in M) for d, v in b.items() if mine(d) == t and fam(short(d)) == f] for f in {fam(short(d)) for d in b if mine(d) == t}]), 2) for t in 'LMRFNHP' if any(mine(d) == t for d in b)})
    b = both('world')
    R['세계'] = {title[d] + ' ' + short(d): {m: [v[m]['frame']] + [(c['kind'], round(h[0] / len(key[d]), 2)) for c in v[m]['crossings'] if (h := find(c['quote'], key[d]))] for m in M} for d, v in b.items()}
    b = both('tales')
    R['이야기'] = {title[d] + ' ' + short(d): {m: dict(편수=len(v[m]['stories']), 시작_확인=sum(bool(find(x['first_words'], key[d])) for x in v[m]['stories']), 갈래=dict(C.Counter(x['kind'] for x in v[m]['stories']))) for m in M} for d, v in b.items()}
    b = both('topic')
    R['의제'] = dict(카파={g.TOPICS[k]: kappa([(v[M[0]][k]['score'], v[M[1]][k]['score']) for v in b.values()], True) for k in g.TOPICS}, 발화_카파=kappa([(v[M[0]]['voice'], v[M[1]]['voice']) for v in b.values()]),
                  **{TYPES[t]: dict(작품=len([d for d in b if mine(d) == t]), 평균={g.TOPICS[k]: round(st.mean(st.mean(v[m][k]['score'] for m in M) for d, v in b.items() if mine(d) == t), 2) for k in g.TOPICS}, 발화={m: shares([(short(d), v[m]['voice']) for d, v in b.items() if mine(d) == t], '')[0] for m in M}) for t in 'CNMR' if any(mine(d) == t for d in b)},
                  높은_작품={g.TOPICS[k]: [title[d] for d, v in b.items() if min(v[m][k]['score'] for m in M) >= 3] for k in g.TOPICS})
    json.dump(R, open('data/genres/analysis.json', 'w'), ensure_ascii=False, indent=1)
    for k, v in R.items(): print('##', k, '\n', json.dumps(v, ensure_ascii=False)[:6000], '\n')


if __name__ == '__main__':
    main()
