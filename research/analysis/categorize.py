"""Rule-based (Bangla keyword) question categorizer. Deterministic; used for stratification and per-category error analysis.
Primary category = first matching rule in priority order. Tags = all matching rules."""
import re, json, os, collections
RULES = [  # (category, regex) in priority order
 ('ocr_text',   r'লেখা|ব্যানার|প্ল্যাকার্ড|সাইনবোর্ড|পোস্টার|শিরোনাম|হরফ|অক্ষর|উল্লিখিত|লোগো|ফেস্টুন|বিলবোর্ড|প্রকাশনী|নামফলক|সংক্ষিপ্ত রূপ'),
 ('counting',   r'কয়টি|কয়জন|কতটি|কতজন|কয়টা|কতগুলো|সংখ্যা কত'),
 ('color',      r'রঙ|রং'),
 ('kn_date',    r'সাল|সালে|প্রতিষ্ঠিত|নির্মিত হয়|কবে|শতাব্দী|খ্রিস্টাব্দ'),
 ('kn_person',  r'স্থপতি|কে\?|কার |কার\?|কারা|রাষ্ট্রপ্রধান|প্রতিষ্ঠাতা|উদ্যোগে|রচয়িতা|লেখক|শিল্পী'),
 ('geography',  r'জেলা|উপজেলা|বিভাগ|কোথায়|অবস্থিত|এলাকা|কোন দেশ|নদী|অঞ্চল|শহর'),
 ('kn_science', r'বৈজ্ঞানিক নাম|প্রজাতি|পরিবার|বৈশিষ্ট্য'),
 ('culture_religion', r'উৎসব|পূজা|ঈদ|পূর্ণিমা|ধর্মীয়|নামাজ|পার্বণ|সংক্রান্তি|বৈশাখ|মেলা|আচার|রীতি'),
 ('spatial_pose', r'ডান|বাঁ|বাম|মাঝের|সামনের|পেছনের|পিছনের|ওপরে|উপরে|নিচে|পাশে|অবস্থান|ভঙ্গি|ভঙ্গিতে|অবস্থায়'),
 ('action',     r'করছেন|করছে|করছিল|হচ্ছে|দেখা যাচ্ছে|কীভাবে'),
 ('purpose_reason', r'উদ্দেশ্য|কারণ|কেন|তাৎপর্য|প্রভাব|পরিচায়ক|প্রতীক|বোঝায়|নির্দেশ করে'),
 ('recognition', r'কী\?|কী |কোনটি|কোন |নাম কী|কী নামে|কিসের|কীসের|ধরনের'),
]
KNOWLEDGE = {'kn_date','kn_person','geography','kn_science','culture_religion'}
def categorize(q):
    tags = [c for c,rx in RULES if re.search(rx,q)]
    return (tags[0] if tags else 'other'), tags
def needs_knowledge(q):
    _,tags = categorize(q); return bool(set(tags)&KNOWLEDGE) and not ({'ocr_text','counting','color'}&set(tags))
if __name__=='__main__':
    R=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    for split in ('train','test'):
        rows=[json.loads(l) for l in open(os.path.join(R,f'{split}.jsonl'))]
        c=collections.Counter(categorize(r['question_bn'])[0] for r in rows)
        k=sum(needs_knowledge(r['question_bn']) for r in rows)
        print(split, len(rows), 'knowledge-heavy %.3f'%(k/len(rows)))
        for cat,n in c.most_common(): print(f'  {cat:18s} {n:5d} {n/len(rows):.3f}')
    rows=[json.loads(l) for l in open(os.path.join(R,'train.jsonl'))]
    for cat in ['other']:
        ex=[r['question_bn'] for r in rows if categorize(r['question_bn'])[0]==cat][:15]; print(cat, ex)
