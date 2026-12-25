"""Sensitivity: three misread scores (staged ghosts in 미인계 and 행낙도, the known culprit in 고의셩) replaced by OpenAI's. Exploratory; prints only."""
import json
from statistics import mean
from pathlib import Path
import open_models as om, openai_study as s
from analyze_open_models import compare
from analyze_openai import INDEX
folds=json.loads(Path('data/transfer/manifest.json').read_text())['folds']
docs={d['record_id']:d['metadata']['표제'] for d in om.works()}
good=s.load_results()[0]
ok={(r['model'],r['task']):json.loads(r['output']) for r in om.rows() if r['status']=='ok' and r['task'].startswith('score')}
core=[i for x in folds for i in x['mystery_ids']+x['control_ids']]
def sc(c,i,k):
    if c=='openai':
        v=[json.loads(good[f'annotate_masked/{i}/{m}']['output'])[k]['score'] for m in (s.ASTRA,s.SOL)]; return mean(v)
    return mean(ok[c,f'score/{i}/{n}'][k]['score'] for n in (1,2,3))
C=['openai','gemma','qwen','exaone','ministral']
T={(c,i,k):sc(c,i,k) for c in C for i in core for k in s.SCALES}
def run(T,k,cs): return compare([(mean(mean(T[c,i,k] for c in cs) for i in x['mystery_ids']),mean(mean(T[c,i,k] for c in cs) for i in x['control_ids'])) for x in folds])
def sh(v): return f"{v['diff']:+.2f} ({v['ci'][0]:.2f}~{v['ci'][1]:.2f}) p={v['p']:.3f} wins {v['wins']}/{v['n']}"
fix=[i for i in core if any(t in docs[i] for t in('행낙도','미인계'))]
go=[i for i in core if '고의셩' in docs[i]]
print([docs[i] for i in fix+go])
for i in fix: print(docs[i],{c:T[c,i,'supernatural'] for c in C})
print('고의셩',{c:(T[c,go[0],'culprit_concealment'],round(mean(T[c,go[0],k] for k in INDEX),2)) for c in C}, {c:[T[c,go[0],k] for k in INDEX] for c in C})
U=dict(T)
for i in fix:
    for c in C[1:]: U[c,i,'supernatural']=T['openai',i,'supernatural']
for c in C: print('초자연',c,sh(run(T,'supernatural',[c])),'| 고친 뒤',sh(run(U,'supernatural',[c])))
print('초자연 all',sh(run(T,'supernatural',C)),'|',sh(run(U,'supernatural',C)))
print('가정 all',sh(run(T,'family_conflict',C)))
# 고의셩 은폐를 OpenAI 값으로
V=dict(T)
for c in C[1:]: V[c,go[0],'culprit_concealment']=T['openai',go[0],'culprit_concealment']
def idx(T,c): return compare([(mean(mean(T[c,i,k] for k in INDEX) for i in x['mystery_ids']),mean(mean(T[c,i,k] for k in INDEX) for i in x['control_ids'])) for x in folds])
for c in C: print('지수',c,sh(idx(T,c)),'|',sh(idx(V,c)), '고의셩 순위',1+sum(mean(V[c,j,k] for k in INDEX)>mean(V[c,go[0],k] for k in INDEX) for j in core))
print('-----')
alld=list(docs)
for c in ('gemma','qwen'):
    f=lambda i,k:(1 if (i==go[0] and k=='culprit_concealment' and fl) else mean(ok[c,f'score/{i}/{n}'][k]['score'] for n in (1,2,3)))
    for fl in (False,True):
        v={i:mean(f(i,k) for k in INDEX) for i in alld}; print(c,fl,round(v[go[0]],2),'rank',1+sum(x>v[go[0]] for x in v.values()),'of',len(v))
a=run(U,'supernatural',C); print('after', a['mystery'],a['control'])
print('===== 본문을 읽은 13건 가운데 추리 지수에 드는 9건을 OpenAI 평균으로 바꿀 때')
READ=[('고의셩','culprit_concealment'),('고의셩','misdirection'),('우즁행인','culprit_concealment'),('우즁행인','misdirection'),('행낙도','culprit_concealment'),('눈물','culprit_concealment'),('셜즁매화','culprit_concealment'),('지킬','misdirection'),('구의산','investigation')]
W=dict(T); ids=[]
for t,k in READ:
    hit=[i for i in core if t in docs[i] and (t!='구의산' or i=='CNTS-00047818672')]
    assert len(hit)==1,(t,hit); ids.append((hit[0],k))
    for c in C[1:]: W[c,hit[0],k]=T['openai',hit[0],k]
for c in ('openai','gemma','qwen'): print('지수',c,sh(idx(T,c)),'|',sh(idx(W,c)))
for i,k in ids: print(docs[i],k,'추리' if any(i in x['mystery_ids'] for x in folds) else '비추리',{c:round(T[c,i,k],2) for c in C})
for c in ('gemma','qwen'):
    f=lambda i,k:(T['openai',i,k] if i==go[0] and k in('culprit_concealment','misdirection') else mean(ok[c,f'score/{i}/{n}'][k]['score'] for n in (1,2,3)))
    v={i:mean(f(i,k) for k in INDEX) for i in alld}; print('고의셩 두 항목을 바꿀 때',c,round(v[go[0]],2),'rank',1+sum(x>v[go[0]] for x in v.values()),'of',len(v))
