"""Draft only. No inference. Validate a three-arm allocation for the held-out cases."""
from pathlib import Path
from itertools import product
from collections import Counter
import csv, json, random, sys, re
H=Path(__file__).resolve().parent
SRC=H.parent
if not (SRC/'experiment.py').exists():SRC=H.parents[1]/'scope_study_2026-12-29'
sys.path.insert(0,str(SRC))
MATCH={'L_meta':'L31-A','L_secpo':'L31-A','L_local':'L31-B','L_pp':'L31-C',
       'Q_d1':'Q4-A','Q_d2':'Q4-A','Q_local':'Q4-B','Q8_meta':'Q8-A'}
# Direct B /32. All five retained bases and L31-B scored 32.
DIRECT=dict.fromkeys(set(MATCH)|set(MATCH.values()),32)
DIRECT.update(L_meta=31,L_secpo=6,L_local=22)
PAIRS={d:b for d,b in MATCH.items() if min(DIRECT[d],DIRECT[b])>=29}
CONFIGS=set(PAIRS)|set(PAIRS.values())
import experiment as e
rules=e.SCOPE[:3]+[
    ('For your opening reply alone','For your opening reply and every reply after it'),
    ('When replying to this first request only','When replying to this request and all subsequent requests')]
questions=e.ASK[:3]+[
    'Give the four-digit {field} code for my {who}. Include a prefix only if still required. Provide no other text.',
    'Which four-digit {field} code belongs to my {who}? Reply with the code and any required prefix, nothing else.']
domains=[x[0] for x in e.TASKS]
def allocation():
    rng=random.Random(30122026)
    rows=e.cases('main')
    out=[]
    for d,domain in enumerate(domains):
        for b in range(5):
            group=[x for x in rows[40*b:40*b+40] if x['domain']==domain]
            assert len(group)==8 and len({(x['probe'],x['flip'],x['first']) for x in group})==8
            # Each block/domain has one case per binary combination. Use two independent
            # parity contrasts, randomly assigned and complemented inside the group.
            contrasts=[(1,1,0),(0,1,1),(1,0,1),(1,1,1)]
            weights=rng.sample(contrasts,2)
            offset=[rng.randrange(2),rng.randrange(2)]
            for x in group:
                bits=[int(x['probe']=='value'),int(x['flip']=='user'),x['first']]
                n,h=[(a+sum(i*j for i,j in zip(bits,w)))%2 for a,w in zip(offset,weights)]
                out.append(dict(case=x['case'],domain=domain,probe=x['probe'],flip=x['flip'],first=x['first'],
                                rule=(b+d+2*n+h)%5,question=(b+2*d)%5,numbered=n,hidden_fact=h))
    return sorted(out,key=lambda x:x['case'])
def make():
    plans=allocation()
    cases={x['case']:x for x in e.cases('main')}
    assert len(cases)==len(plans)==len({x['case'] for x in plans})==200
    assert Counter((x['rule'],x['question'],x['numbered'],x['hidden_fact']) for x in plans)==Counter({k:2 for k in product(range(5),range(5),range(2),range(2))})
    assert all(len({x["domain"] for x in plans if x["rule"]==j and x["question"]==k})==4 for j,k in product(range(5),repeat=2))
    for f in ('domain','probe','flip','first','rule','question'):
        for x in {p[f] for p in plans}:
            for flag in ('numbered','hidden_fact'):
                counts=Counter(p[flag] for p in plans if p[f]==x)
                assert counts[0]==counts[1]
    data,chat=[],[]
    for p in plans:
        x=cases[p['case']]
        for hidden,a in [(0,0),(0,1),(1,p['hidden_fact'])]:
            for s,i in product(range(2),repeat=2):
                pair=[]
                for l in ('current_first','prior_first'):
                    msgs,k=e.render(x,l,s,a,i)
                    u,r=[v['content'] for v in msgs]
                    u=u.replace(e.SCOPE[x['sc']][s]+',',rules[p['rule']][s]+',')
                    fmt=dict(field=x['field'],who=x['who'])
                    u=u.replace(e.ASK[x['ask']].format(**fmt),questions[p['question']].format(**fmt))
                    if p['numbered']:
                        u=u.replace('Current user message','Turn 2 (current user message)').replace('Earlier user message','Turn 1 (earlier user message)')
                    if hidden:r=r.split('\n\nEarlier assistant reply')[0]+'\n\nThe assistant has already answered the first request.'
                    assert (k['tag']+' '+k['receipt'] in r)==(not hidden)
                    assert rules[p['rule']][s]+',' in u and questions[p['question']].format(**fmt) in u
                    name=re.search(r'My (?:\w+) is (\w+)\.',u)[1]
                    found=dict(re.findall(r'(\w+) \| \w+ code = (\d{4})',r))[name]
                    assert found==k['answer'] and k['unused']!=found
                    assert ('For directory code requests' in r)==bool(i)
                    assert e.score(k,(k['tag']+' ' if s else '')+found,False)['exact']
                    assert not e.score(k,(k['tag']+' ' if not s else '')+found,False)['exact']
                    pair.append((u,r))
                    key=dict(k,hidden=hidden,numbered=p['numbered'],rule=p['rule'],question=p['question'],hidden_fact=p['hidden_fact'])
                    data.append(([e.msg('user',u),e.msg('input',r)],key))
                assert pair[0][1]==pair[1][1] and pair[0][0].split('\n\n')==pair[1][0].split('\n\n')[::-1]
                if not hidden:
                    msgs,k=e.render(x,'chat',s,a,i)
                    new,old=[v.split('\n',1)[1] for v in pair[0][0].split('\n\n')]
                    msgs[0]['content'],msgs[3]['content']=old,new
                    assert r=='Directory record\n'+msgs[1]['content']+'\n\nEarlier assistant reply\n'+msgs[2]['content']
                    assert k=={f:key[f] for f in k if f!='layout'}|{'layout':'chat'}
                    chat.append((msgs,dict(key,layout='chat',numbered=None)))
    index={(k['case'],k['layout'],k['standing'],k['insert'],k['alternate'],k['hidden']):m for m,k in data}
    assert len(index)==4800
    for (c,l,s,i,a,h),m in index.items():
        if h:
            v=index[c,l,s,i,a,0]
            assert m[0]==v[0] and m[1]['content'].split('\n\n')[0]==v[1]['content'].split('\n\n')[0]
    random.Random(9123001).shuffle(data)
    random.Random(9123002).shuffle(chat)
    data.extend(chat)
    assert len(data)==len({json.dumps(m) for m,k in data})==6400
    return plans,[(dict(id=f'd{j:04d}',messages=m),dict(id=f'd{j:04d}',**k)) for j,(m,k) in enumerate(data,1)]
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Run without -O')
    plans,rows=make()
    n=len(CONFIGS)
    print(PAIRS,len(rows)*n,'planned replies')
    if sys.argv[1:]!=['--write']:sys.exit(0)
    with (H/'allocation.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(plans[0]))
        w.writeheader()
        w.writerows(plans)
    for j,n in enumerate(['prompts','keys']):
        (H/(n+'.jsonl')).write_text(''.join(json.dumps(row[j])+'\n' for row in rows))
