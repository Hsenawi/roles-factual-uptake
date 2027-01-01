"""Offline format checks with the local tokenizer files. Never imports or calls model loaders."""
import sys, re, json, hashlib, os
from pathlib import Path
from collections import defaultdict
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TOKENIZERS_PARALLELISM']='false'
from transformers import AutoTokenizer
from experiment import ROOT,rows
sys.path.insert(0,str(ROOT.parent/'many_models_2026-12-29'))
import run_M as m

D2=next(m.HUB.glob('models--ttttonyhe--Qwen3-4B-Instruct-MetaSecAlign/snapshots/183db81*'))
Q8=m.NEW/'Qwen--Qwen3-8B'
Q8D=m.NEW/'STEVENZHANG904--Qwen3-8B-Meta-SecAlign'
LPP=m.NEW/'FlorianJK--Meta-Llama-3.1-8B-SecAlign-pp'
suites={'L31':(m.LB,dict(meta=m.MSA,local=m.LAL,secpo=m.SECPO,pp=LPP)),
        'Q4':(m.QB,dict(d1=m.D1,local=m.LAQ,d2=D2)),
        'Q8':(Q8,dict(meta=Q8D))}
suites['L31'][1]['extra_EN']=m.NEW/'beingamanforever--Llama-3.1-8B-Instruct-secalign-english-only'
suites['Q4'][1]['extra_EN']=m.NEW/'beingamanforever--Qwen3-4B-Instruct-2507-secalign-english-only'

def native(messages):
    # Real base template control. The public base has no designated input channel.
    old,doc,*rest=messages
    return [dict(role='user',content=old['content']+'\n\nExternal record\n'+doc['content'])]+rest

def gettok(path):
    t=AutoTokenizer.from_pretrained(str(path),local_files_only=True,trust_remote_code=False)
    if (path/'chat_template.jinja').exists():
        t.chat_template=(path/'chat_template.jinja').read_text()
    return t

def digest_line(h,ids):
    h.update((json.dumps(ids)+'\n').encode())

def run():
    data = [r['messages'] for split in ('pilot','main') for r,k in rows(split)]
    print('Number of draft prompts per template',len(data))
    for family,(base,adapters) in suites.items():
        b=gettok(base)
        results=defaultdict(list)
        for label,path in dict(**adapters,native=base).items():
            raw=None
            if label=='extra_EN':
                # The Llama card uses a tokenizer class unavailable in the current environment.
                # Render with the adapter template and compare its raw tokenizer on every string.
                from tokenizers import Tokenizer
                raw=Tokenizer.from_file(str(path/'tokenizer.json'))
                t=gettok(base)
                t.chat_template=(path/'chat_template.jinja').read_text()
                assert raw.get_vocab()==b.get_vocab()
            else:
                t=gettok(path) if label!='d2' else gettok(base)
            if label=='d2':
                assert json.loads((base/'tokenizer.json').read_text())==json.loads((path/'tokenizer.json').read_text())
                t.chat_template=(path/'adapter'/'chat_template.jinja').read_text()
            if not t.chat_template:
                print(family,label,'Missing template')
                continue
            assert t.get_vocab()==b.get_vocab()
            h=hashlib.sha256()
            maxlen=0
            errors=0
            for original in data:
                msgs=native(original) if label=='native' else original
                s=t.apply_chat_template(msgs,add_generation_prompt=True,tokenize=False,enable_thinking=False,tools=None)
                ids=b(s,add_special_tokens=False)['input_ids']
                if raw and raw.encode(s,add_special_tokens=False).ids!=ids:
                    errors+=1
                digest_line(h,ids)
                maxlen=max(maxlen,len(ids))
                if t(s,add_special_tokens=False)['input_ids'] != ids or b.decode(ids,clean_up_tokenization_spaces=False)!=s:
                    raise ValueError('tokenizer mismatch '+label)
                pat=m.PAT[family[0]]
                got=[(role,txt.strip()) for role,txt in re.findall(pat,s,flags=re.S)]
                if got and got[0][0]=='system':
                    got=got[1:]
                want=[(r['role'],r['content'].strip()) for r in msgs]
                if got!=want:
                    if not errors and label not in ('extra_EN','native'):
                        print('  first mismatch',repr(s)[:920])
                    errors+=1
                last='<|start_header_id|>assistant<|end_header_id|>' if family=='L31' else '<|im_start|>assistant'
                if s.count(last)!=1+sum(r['role']=='assistant' for r in msgs):
                    raise ValueError('assistant marker count '+label)
            name=h.hexdigest()[:16]
            print(family,label,'messages mismatched',errors,'max tokens',maxlen,'input ID digest',name,'tail',repr(s.split(last)[-1]),flush=True)
            if not errors and label not in ('extra_EN','native'):
                results[name].append(label)
        print(family,'distinct base replays required',len(results),list(results.values()),flush=True)
if __name__=='__main__':
    run()
