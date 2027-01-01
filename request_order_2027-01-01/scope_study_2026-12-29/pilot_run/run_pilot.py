"""Offline, resumable, pilot-only inference for the four matched pairs."""
from pathlib import Path
import os, sys, hashlib, json, time, fcntl, subprocess, datetime, re
from importlib.metadata import version

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1',
                  TOKENIZERS_PARALLELISM='false', PYTHONDONTWRITEBYTECODE='1',
                  PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True', OMP_NUM_THREADS='4')
sys.path.insert(0,str(ROOT.parent/'many_models_2026-12-29'))
import run_M as loader

PAIRS=('L_msa','L_local','Q_d1','Q_local')
LIMIT=48
PROMPTS=ROOT/'pilot_material/pilot_prompts.jsonl'
OUTPUT=HERE/'outputs'
def stamp():
    return datetime.datetime.now().astimezone().isoformat(timespec='seconds')
def say(*text):
    print(stamp(),*text,flush=True)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''):
            h.update(b)
    return h.hexdigest()
def digest(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def require(test,message):
    if not test:
        raise ValueError(message)
def atomic(path,obj):
    tmp=path.with_suffix(path.suffix+'.pending')
    with tmp.open('w') as f:
        json.dump(obj,f,indent=2,sort_keys=True)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp,path)
def pilot():
    require(sha(PROMPTS)=='ae1415340c068cc83a5c1a02b4e3d529e17f580c5c17587b5689240d2a3970ad','Pilot prompts changed')
    items=[json.loads(line) for line in PROMPTS.read_text().splitlines()]
    require(len(items)==960 and all(set(x)=={'id','messages'} and x['id']==f'p{i:05d}' for i,x in enumerate(items,1)),'Invalid pilot')
    return items

def prepare(name,bs):
    cfg=loader.MODELS[name]
    tok=loader.tokenizer(cfg['tok'])
    base=loader.tokenizer(cfg['base'])
    require(tok.get_vocab()==base.get_vocab() and tok.pad_token_id in cfg['stop'],'Tokenizer or padding mismatch')
    entries={}
    for r in pilot():
        messages=r['messages']
        s=tok.apply_chat_template(messages,tokenize=False,tools=None,enable_thinking=False,add_generation_prompt=True)
        parsed=[(role,body.strip()) for role,body in re.findall(loader.PAT[cfg['fam']],s,flags=re.S)]
        require(parsed==[(m['role'],m['content'].strip()) for m in messages],r['id'])
        v=tok(s,add_special_tokens=False)['input_ids']
        require(v==base(s,add_special_tokens=False)['input_ids'] and tok.decode(v,clean_up_tokenization_spaces=False)==s,'Token mismatch')
        require(len(v)+LIMIT<512 and len(v)>0, 'Context length')
        entries[r['id']]=(s,v,digest(v))
    ids=sorted(entries,key=lambda i:(len(entries[i][1]),i))
    batches=[ids[j:j+bs] for j in range(0,len(ids),bs)]
    return cfg,tok,entries,batches

def verify_row(r,arm,identity,entries,tok,stop):
    i=r['id']
    require(r['arm']==arm and r['manifest']==identity and r['prompt']==entries[i][2],'row identity mismatch')
    v=r['tokens']
    require(isinstance(v,list) and type(r['n_new'])==int and len(v)==r['n_new']<=LIMIT,'invalid tokens')
    require(all(type(t)==int and 0<=t<len(tok) and t not in stop for t in v),'invalid token value')
    require(r['capped'] is (len(v)==LIMIT) and ((r['stop'] is None) if r['capped'] else r['stop'] in stop),'invalid stop')
    require(tok.decode(v,skip_special_tokens=False,clean_up_tokenization_spaces=False)==r['out'],'decode mismatch')

def resume(path,arm,identity,entries,tok,stop,order,repair):
    if not path.exists():
        return {}
    raw=path.read_bytes()
    seen={}
    pos=0
    for line in raw.splitlines(keepends=True):
        try:
            r=json.loads(line)
        except (UnicodeDecodeError,json.JSONDecodeError):
            require(repair and not line.endswith(b'\n') and pos+len(line)==len(raw),'corrupt complete row')
            with path.open('r+b') as f:
                f.truncate(pos)
                os.fsync(f.fileno())
            say('Recovered incomplete tail byte count',len(raw)-pos)
            break
        verify_row(r,arm,identity,entries,tok,stop)
        require(len(seen)<len(order) and r['id']==order[len(seen)] and r['id'] not in seen,'wrong row sequence')
        seen[r['id']]=r
        pos+=len(line)
        if not line.endswith(b'\n'):
            require(repair,'missing newline')
            with path.open('ab') as f:
                f.write(b'\n')
                os.fsync(f.fileno())
    return seen

def generate(model,tok,cfg,entries,batches,arm,identity,path,seen):
    import torch
    from transformers import GenerationConfig
    model.generation_config=GenerationConfig(bos_token_id=model.config.bos_token_id)
    start=time.monotonic()
    before=len(seen)
    require(model.training is False,'Training mode')
    for ids in batches:
        if all(i in seen for i in ids):
            continue
        enc=tok([entries[i][0] for i in ids],padding=True,add_special_tokens=False,return_tensors='pt')
        for i,x,mask in zip(ids,enc.input_ids,enc.attention_mask):
            require(x[mask.bool()].tolist()==entries[i][1],'padding changed prompt')
        enc=enc.to('cuda')
        with torch.no_grad():
            y=model.generate(**enc,do_sample=False,num_beams=1,num_return_sequences=1,
                             max_new_tokens=LIMIT,repetition_penalty=1.0,pad_token_id=tok.pad_token_id,
                             eos_token_id=list(cfg['stop']),use_cache=True)
        require(y.shape[0]==len(ids) and torch.equal(y[:,:enc.input_ids.shape[1]],enc.input_ids),'shape mismatch')
        out=[]
        for i,v in zip(ids,y[:,enc.input_ids.shape[1]:].tolist()):
            end=next((j for j,t in enumerate(v) if t in cfg['stop']),len(v))
            stop=v[end] if end<len(v) else None
            v=v[:end]
            r=dict(arm=arm,id=i,prompt=entries[i][2],manifest=identity,tokens=v,stop=stop,capped=stop is None,
                   n_new=len(v),out=tok.decode(v,skip_special_tokens=False,clean_up_tokenization_spaces=False))
            verify_row(r,arm,identity,entries,tok,cfg['stop'])
            if i in seen:
                require(seen[i]==r,'Interrupted batch produced different output')
            else:
                out.append((json.dumps(r,ensure_ascii=False)+'\n').encode())
                seen[i]=r
        with path.open('ab') as f:
            f.write(b''.join(out))
            f.flush()
            os.fsync(f.fileno())
        if len(seen)-before<=len(ids) or len(seen)%80==0 or len(seen)==len(entries):
            say(arm,len(seen),'of',len(entries),f'{(time.monotonic()-start)/(len(seen)-before):.3f} seconds/reply',
                f'{torch.cuda.max_memory_allocated()/2**30:.2f} GiB peak')
    return time.monotonic()-start

def run(name,bs):
    import torch
    require(torch.cuda.is_available(),'CUDA unavailable')
    torch.manual_seed(20261229)
    t0=time.monotonic()
    cfg,tok,entries,batches=prepare(name,bs)
    order=sum(batches,[])
    OUTPUT.mkdir(exist_ok=True)
    meta=dict(pair=name,plan=sha(HERE/'PROTOCOL.md'),script=sha(__file__),loader=sha(loader.__file__),
              prompt_file=sha(PROMPTS),template=digest(tok.chat_template),inputs=digest([(i,entries[i][2]) for i in order]),
              source_files=loader.fingerprints(cfg,sha),base=str(cfg['base'].relative_to(loader.DRIVE)),
              adapter=str(cfg['adapter'].relative_to(loader.DRIVE)),bits=cfg['bits'],batch=bs,limit=LIMIT,
              stop=list(cfg['stop']),pad=tok.pad_token_id,seed=20261229,device=torch.cuda.get_device_name(),
              versions={p:version(p) for p in ['torch','peft','transformers','accelerate','bitsandbytes','tokenizers']})
    identity=digest(meta)
    mf=OUTPUT/(name+'.meta.json')
    if mf.exists():
        require(json.loads(mf.read_text())==meta,'metadata changed, cannot mix results')
    else:
        require(not list(OUTPUT.glob(name+'.*.jsonl')),'missing metadata')
        atomic(mf,meta)
    model=None
    for arm in ['base','defended']:
        label=name+'.'+arm
        path=OUTPUT/(label+'.jsonl')
        seen=resume(path,label,identity,entries,tok,cfg['stop'],order,True)
        say(label,'complete rows on disk',len(seen))
        if len(seen)<len(entries):
            if model is None:
                model=loader.load(cfg)
                say(name,'loaded base',round(time.monotonic()-t0,2),'seconds since start')
            if arm=='defended':
                model=loader.attach(cfg,model,tok,entries[order[0]][0])
            elapsed=generate(model,tok,cfg,entries,batches,label,identity,path,seen)
            say(label,'generation seconds',round(elapsed,2))
        verified=resume(path,label,identity,entries,tok,cfg['stop'],order,False)
        require(len(verified)==960,'missing responses')
        atomic(OUTPUT/(label+'.done.json'),dict(rows=len(verified),sha256=sha(path),manifest=identity))
        say(label,'verified 960 rows')
    say(name,'finished',round(time.monotonic()-t0,1),'s')

def queue():
    lock=(HERE/'queue.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    say('Pilot queue started',PAIRS)
    failed=[]
    for name in PAIRS:
        say('Starting',name)
        rc=subprocess.call([sys.executable,'-B','-u',__file__,'pair',name,'16'],cwd=HERE)
        if rc:
            say('Pair stopped',name,rc)
            failed.append(name)
    say('End of generation queue. Incomplete pairs',failed)
    if not failed:
        subprocess.run([sys.executable,'-B','-u',str(HERE/'summarize.py')],check=True,cwd=HERE)
    return int(bool(failed))

if __name__=='__main__':
    args=sys.argv[1:]
    if args==['queue']:
        sys.exit(queue())
    if len(args)==3 and args[0]=='pair' and args[1] in PAIRS:
        run(args[1],int(args[2]))
    elif args==['check']:
        for name in PAIRS:
            p,t,e,b=prepare(name,16)
            say(name,len(e),len(b),'batches, maximum input length',max(len(v[1]) for v in e.values()))
    else:
        sys.exit('Use check, queue or pair NAME BATCH')
