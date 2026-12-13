import json, os, collections, numpy as np
from PIL import Image
from concurrent.futures import ProcessPoolExecutor
R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
def load(p): return [json.loads(l) for l in open(os.path.join(R,p), encoding='utf-8')]
tr, te = load('train.jsonl'), load('test.jsonl')
def dhash(p, n=16):
    im = Image.open(os.path.join(R,p)).convert('L').resize((n+1,n), Image.BILINEAR)
    a = np.asarray(im, dtype=np.int16); return (a[:,1:]>a[:,:-1]).flatten()
if __name__=='__main__':
    with ProcessPoolExecutor(4) as ex:
        Htr = np.array(list(ex.map(dhash,[r['image'] for r in tr], chunksize=64)))
        Hte = np.array(list(ex.map(dhash,[r['image'] for r in te], chunksize=64)))
    np.save(os.path.join(R,'research','analysis','dhash_train.npy'),Htr); np.save(os.path.join(R,'research','analysis','dhash_test.npy'),Hte)
    def pairs(A,B,same):
        D = (A[:,None,:]!=B[None,:,:]).sum(-1)
        if same: D[np.triu_indices(len(A),0)] = 999
        return D
    for thr in (10,20,30):
        Dtt = pairs(Htr,Htr,True); i,j = np.where(Dtt<=thr)
        Dte = pairs(Hte,Htr,False); k,l = np.where(Dte<=thr)
        print(f'thr {thr}/256: train-train near-dup pairs {len(i)}, test imgs near-dup to train {len(set(k))}')
    Dtt = pairs(Htr,Htr,True); i,j = np.where(Dtt<=10)
    for a,b in list(zip(i,j))[:12]:
        print(tr[a]['id'], tr[b]['id'], '|', tr[a]['question_bn'][:50], '||', tr[b]['question_bn'][:50], '| same ans text:', tr[a]['options_bn']['ABCDE'.index(tr[a]['answer'])]==tr[b]['options_bn']['ABCDE'.index(tr[b]['answer'])])
    json.dump([[tr[a]['id'],tr[b]['id']] for a,b in zip(i,j)], open(os.path.join(R,'research','analysis','train_neardup_pairs_thr10.json'),'w'))
