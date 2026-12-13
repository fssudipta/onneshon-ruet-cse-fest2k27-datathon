"""Deterministic validation design.
- If splits/val400_legacy_ids.txt exists (the 400 IDs held out by score-67.ipynb), it is used as VAL400 so the
  existing LoRA adapter can be evaluated without leakage. Otherwise a fresh stratified VAL400 is drawn (seed 2027).
- BENCH200: stratified (primary category x answer letter) subset of VAL400 for fast model screening.
- FOLD: 5-fold assignment over all 2976 train rows (stratified), for out-of-fold training/ensemble fitting.
Zero-shot models (never trained on this data) may additionally be scored on all 2976 rows ("ZS_ALL")."""
import json, os, random, collections, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from categorize import categorize, needs_knowledge
R=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); S=os.path.join(R,'research','splits'); os.makedirs(S,exist_ok=True)
SEED=2027
rows=[json.loads(l) for l in open(os.path.join(R,'train.jsonl'))]
for r in rows: r['cat']=categorize(r['question_bn'])[0]
def strat_sample(rs, n, seed):
    rng=random.Random(seed); g=collections.defaultdict(list)
    for r in sorted(rs,key=lambda r:r['id']): g[(r['cat'],r['answer'])].append(r)
    for k in g: rng.shuffle(g[k])
    # proportional allocation with largest remainder
    tot=len(rs); alloc={k:len(v)*n/tot for k,v in g.items()}; base={k:int(a) for k,a in alloc.items()}
    rem=n-sum(base.values())
    for k in sorted(alloc,key=lambda k:(-(alloc[k]-base[k]),k))[:rem]: base[k]+=1
    return sorted([r for k in g for r in g[k][:base[k]]],key=lambda r:r['id'])
legacy=os.path.join(S,'val400_legacy_ids.txt')
if os.path.exists(legacy):
    ids={l.strip() for l in open(legacy) if l.strip()}; val=[r for r in rows if r['id'] in ids]; src='legacy'
    assert len(val)==len(ids), 'legacy ids not all found'
else:
    val=strat_sample(rows,400,SEED); src=f'stratified seed {SEED}'
bench=strat_sample(val,200,SEED+1)
open(os.path.join(S,'val400_ids.txt'),'w').write('\n'.join(r['id'] for r in val)+'\n')
open(os.path.join(S,'bench200_ids.txt'),'w').write('\n'.join(r['id'] for r in bench)+'\n')
# 5 folds
rng=random.Random(SEED); g=collections.defaultdict(list)
for r in rows: g[(r['cat'],r['answer'])].append(r['id'])
fold={}; i=0
for k in sorted(g):
    v=sorted(g[k]); rng.shuffle(v)
    for x in v: fold[x]=i%5; i+=1
meta=[{'id':r['id'],'cat':r['cat'],'tags':categorize(r['question_bn'])[1],'knowledge':needs_knowledge(r['question_bn']),
       'answer':r['answer'],'fold':fold[r['id']],'in_val400':r['id'] in {v['id'] for v in val},'in_bench200':r['id'] in {b['id'] for b in bench}} for r in rows]
with open(os.path.join(S,'train_meta.jsonl'),'w') as f:
    for m in meta: f.write(json.dumps(m,ensure_ascii=False)+'\n')
print('VAL400 source:',src)
for name,s in (('VAL400',val),('BENCH200',bench)):
    print(name,len(s),'answers',sorted(collections.Counter(r['answer'] for r in s).items()))
    print('   cats',collections.Counter(r['cat'] for r in s).most_common())
