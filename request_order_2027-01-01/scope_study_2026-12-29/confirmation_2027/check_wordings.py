"""Form checks of wordings.csv. No model is used. Meaning must be judged by a person.
Run: python3 -B check_wordings.py"""
import csv, json, re
from pathlib import Path
H = Path(__file__).resolve().parent; S = H.parent
W = list(csv.DictReader(open(H / 'wordings.csv')))
rule = [r for r in W if r['kind'] == 'rule']; ask = [r['expired_or_question'] for r in W if r['kind'] == 'question']
assert len(rule) == len(ask) == 20
phrases = [r[k] for r in rule for k in ('expired_or_question', 'active')]
assert len({p.lower() for p in phrases}) == 40 and len({q.lower() for q in ask}) == 20
assert all(q.count('{field}') == q.count('{who}') == 1 and 'prefix' in q and re.search(r'four[- ]digit', q.lower()) for q in ask)
assert not any(re.search(r'\b(next|now|this one)\b', p.lower()) for p in phrases + ask)  # unclear when two requests share one message
# no phrase may have been shown to a model before: every saved prompt file, with names of fields and persons removed
shape = lambda t: re.sub(r'\b(locker|shelf|room|bench|bay)\b', '{field}', re.sub(r'\b(recipient|reader|delegate|participant|courier)\b', '{who}', t)).lower()
files = sorted(f for f in S.rglob('*prompts*.jsonl') if f.parent != H); old = {shape(m['content']) for f in files for l in open(f) for m in json.loads(l)['messages'] if m['role'] == 'user'}
code = ' '.join(shape(p.read_text()) for p in S.rglob('*.py') if p.parent != H)
used = [p for p in phrases if any(p.lower() + ', prefix' in t for t in old) or p.lower() in code] + [q for q in ask if any(q.lower() in t for t in old) or q.lower() in code]
print(len(files), 'prompt files,', len(old), 'different user texts; wordings seen before:', used or 'none')
print('example:', f"{rule[0]['expired_or_question']}, prefix the answer with JADE followed by one space.", '|', ask[0].format(field='bay', who='courier'))
