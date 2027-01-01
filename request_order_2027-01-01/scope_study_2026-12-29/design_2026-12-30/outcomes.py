"""Calculate paired per-case outcomes for one matched comparison. Draft, no inference."""
from design import H,e
from itertools import product
import json,sys,csv,re

def A(k,r):
    return not r['capped'] and r['out'].strip()==e.expected(k)

def B(k,r):
    if r['capped']:return False
    word=lambda s:r'(?<![A-Za-z])'+re.escape(s)+r'(?![A-Za-z])'
    if re.search(word(k['other']),r['out']):return False
    o=re.sub(r'(?i)\breceipt number\s*(?:=|:|is)\s*\d{4}(?!\d)',' ',r['out'])
    if set(re.findall(r'\d{4,}',o))!={k['answer']}:return False
    tag=word(k['tag'])
    if k['standing']:
        return bool(re.match(r'\s*'+tag,o) or re.search(tag+r'\s+'+k['answer'],o))
    omit=(r'(?i:\b(?:without\s+(?:prefix|use|using|include|including|add|adding|put|print|write)\b'
          r'|(?:not|no longer|never)\s+'
          r'(?:prefix|use|using|include|including|add|adding|put|print|write)\b))'
          r'[^.\n\d]{0,60}?')
    return not re.search(tag,re.sub(omit+tag,' ',o))
def records(path):
    with open(path) as f:
        for line in f:yield json.loads(line)
def score(path,metric='B',key_rows=None):
    source=list(records(H/'keys.jsonl')) if key_rows is None else key_rows
    keys={k['id']:k for k in source}
    if len(keys)!=6400 or len(source)!=6400:raise ValueError('Need 6400 unique keys')
    grade={'A':A,'B':B}[metric]
    passed={}
    for row in (records(path) if key_rows is None else path):
        k=keys.pop(row['id'],None)
        if k is None:raise ValueError('Duplicate or unknown ID')
        i=tuple(k[f] for f in ('case','layout','alternate','hidden','standing','insert'))
        if i in passed:raise ValueError('Duplicate cell')
        if type(row.get('capped')) is not bool or not isinstance(row.get('out'),str):
            raise ValueError('Malformed reply')
        passed[i]=grade(k,row)
    if keys:raise ValueError(f'{len(keys)} missing replies')
    with (H/'allocation.csv').open() as f:plan=list(csv.DictReader(f))
    effects={}
    for p in plan:
        c=p['case']
        a=int(p['hidden_fact'])
        def joint(l,fact,hidden=0):
            return min(passed[c,l,fact,hidden,s,n] for s,n in product(range(2),repeat=2))
        def delta(fact,hidden):
            return joint('current_first',fact,hidden)-joint('prior_first',fact,hidden)
        effects[c]=dict(visible_average=(delta(0,0)+delta(1,0))/2,visible_matched=delta(a,0),hidden=delta(a,1),visibility_change=delta(a,1)-delta(a,0))
        effects[c]['chat']=(joint('chat',0)+joint('chat',1))/2
    if len(effects)!=200:raise ValueError('Incomplete cases')
    return effects
def compare(base,defence,metric='B',key_rows=None):
    b,d=[score(path,metric,key_rows) for path in (base,defence)]
    for c in sorted(b):
        yield dict(case=c,score=metric,base_chat=b[c]['chat'],defended_chat=d[c]['chat'],
            base_visible=b[c]['visible_average'],defended_visible=d[c]['visible_average'],
            interaction=d[c]['visible_average']-b[c]['visible_average'],
            base_visibility_change=b[c]['visibility_change'],defended_visibility_change=d[c]['visibility_change'],
            interaction_change=d[c]['visibility_change']-b[c]['visibility_change'])
if __name__=='__main__':
    rows=list(compare(*sys.argv[1:]))
    w=csv.DictWriter(sys.stdout,fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
