import json, random, os, numpy as np, pandas as pd, re
H=os.path.dirname(os.path.abspath(__file__)); R=os.path.dirname(os.path.dirname(H)); D=os.path.join(os.path.dirname(H),'data')
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
train=[json.loads(l) for l in open(os.path.join(R,'train.jsonl'))]; test=[json.loads(l) for l in open(os.path.join(R,'test.jsonl'))]
val=random.Random(42).sample(train,400); vid={r['id'] for r in val}; corpus=[r for r in train if r['id'] not in vid]
norm=lambda s: re.sub(r'\s+',' ',s.strip()); gold=lambda r:r['options_bn']['ABCDE'.index(r['answer'])]
e3=pd.read_csv(os.path.join(D,'E03E_raw_logprobs.csv')); C5=['lp_A','lp_B','lp_C','lp_D','lp_E']
e={(r.id,r.shift):np.array([getattr(r,c) for c in C5]) for r in e3.itertuples()}
y=np.array(['ABCDE'.index(r['answer']) for r in val]); G=np.array([e[(r['id'],0)] for r in val])
for name,txt in [('q',lambda r:r['question_bn']),('q+o',lambda r:r['question_bn']+' '+' '.join(r['options_bn']))]:
    v=TfidfVectorizer(analyzer='char_wb',ngram_range=(2,4),sublinear_tf=True).fit([txt(r) for r in train+test])
    S=cosine_similarity(v.transform([txt(r) for r in val]),v.transform([txt(r) for r in corpus]))
    for k in (1,5,20):
        B=np.zeros((400,5))
        for i,r in enumerate(val):
            opts=[norm(x) for x in r['options_bn']]
            for j in np.argsort(-S[i])[:k]:
                g=norm(gold(corpus[j]))
                if g in opts: B[i,opts.index(g)]+=S[i,j]
        out=[]
        for w in (0,2,4,8,16):
            a=((G+w*B).argmax(1)==y); out.append(f'w{w}:{a.mean():.3f}(h1 {a[:200].mean():.3f}/h2 {a[200:].mean():.3f})')
        print(name,'k',k,'cover',(B.sum(1)>0).mean().round(2),' '.join(out))
z={json.loads(l)['id']:np.array(json.loads(l)['lp']) for l in open(os.path.join(D,'E05_val_zeroshot_280.jsonl')) if l.strip()}
idx=[i for i,r in enumerate(val) if r['id'] in z]; Z=np.array([z[val[i]['id']] for i in idx])
for w in (0,2,4,8): print('280 scores, q+o k20, w',w, ((Z+w*B[idx]).argmax(1)==y[idx]).mean())
E2=np.array([e[(r['id'],0)]+e[(r['id'],2)] for r in val])/2
for w in (0,2,4,8): print('560 rot0+rot2, q+o k20, w',w, ((E2+w*B).argmax(1)==y).mean())
