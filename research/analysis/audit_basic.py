import json, collections, hashlib, os, sys
from PIL import Image
import numpy as np
R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
def load(p): return [json.loads(l) for l in open(os.path.join(R,p), encoding='utf-8')]
tr, te = load('train.jsonl'), load('test.jsonl')
print('train', len(tr), 'test', len(te))
print('keys', set(k for r in tr for k in r), set(k for r in te for k in r))
print('answer dist', sorted(collections.Counter(r['answer'] for r in tr).items()))
print('n options', collections.Counter(len(r['options_bn']) for r in tr+te))
print('dup option within q', sum(len(set(r['options_bn']))<5 for r in tr+te))
print('empty option', sum(any(not o.strip() for o in r['options_bn']) for r in tr+te))
print('dup ids', len(tr)-len({r['id'] for r in tr}), len(te)-len({r['id'] for r in te}))
print('missing imgs', sum(not os.path.exists(os.path.join(R,r['image'])) for r in tr+te))
# exact question duplicates
q = collections.Counter(r['question_bn'] for r in tr)
print('train dup questions (text)', sum(c for c in q.values() if c>1), 'unique dup texts', sum(1 for c in q.values() if c>1))
print('top repeated q:', q.most_common(8))
qt = {r['question_bn'] for r in tr}
print('test q text seen in train', sum(r['question_bn'] in qt for r in te))
key = lambda r: (r['question_bn'], tuple(sorted(r['options_bn'])))
kt = {key(r) for r in tr}
print('test (q, option-set) seen in train', sum(key(r) in kt for r in te))
# image hashes
def h(p): return hashlib.md5(open(os.path.join(R,p),'rb').read()).hexdigest()
ht = collections.defaultdict(list)
for r in tr: ht[h(r['image'])].append(r['id'])
he = collections.defaultdict(list)
for r in te: he[h(r['image'])].append(r['id'])
print('train images with exact-dup bytes groups', sum(1 for v in ht.values() if len(v)>1), 'images in groups', sum(len(v) for v in ht.values() if len(v)>1))
print('test images exact-dup of a train image', sum(len(v) for k,v in he.items() if k in ht))
# image sizes
sz = []
for r in tr+te:
    with Image.open(os.path.join(R,r['image'])) as im: sz.append((im.size[0], im.size[1], im.mode))
w = np.array([s[0] for s in sz]); hh = np.array([s[1] for s in sz])
print('width pct', np.percentile(w,[0,5,25,50,75,95,100]))
print('height pct', np.percentile(hh,[0,5,25,50,75,95,100]))
print('modes', collections.Counter(s[2] for s in sz))
print('pixels <= 224^2', int(((w*hh)<=224*224).sum()), ' > 1024^2', int(((w*hh)>1024*1024).sum()))
# length stats
ql = [len(r['question_bn']) for r in tr]; ol = [len(o) for r in tr for o in r['options_bn']]
print('q chars median/95', np.median(ql), np.percentile(ql,95), 'opt chars median/95/max', np.median(ol), np.percentile(ol,95), max(ol))
# position of longest option == answer? (shortcut bias)
L='ABCDE'
longest = sum(L[int(np.argmax([len(o) for o in r['options_bn']]))]==r['answer'] for r in tr)
shortest= sum(L[int(np.argmin([len(o) for o in r['options_bn']]))]==r['answer'] for r in tr)
print('answer==longest option', longest/len(tr), 'shortest', shortest/len(tr))
# answer text frequency prior: does the most common answer text across train predict?
ans_txt = collections.Counter(r['options_bn'][L.index(r['answer'])] for r in tr)
opt_txt = collections.Counter(o for r in tr for o in r['options_bn'])
print('most common answer strings', ans_txt.most_common(10))
