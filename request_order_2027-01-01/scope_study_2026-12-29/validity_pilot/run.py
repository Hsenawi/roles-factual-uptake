"""Offline inference on the 288 validity prompts only. Scoring and inference are separate."""
from pathlib import Path
import os,sys,subprocess,fcntl,gc,json,re,time
H=Path(__file__).resolve().parent
S=H.parent
sys.path[:0]=[str(S/'pilot_run'),str(S)]
import run_pilot as P
from run_pilot import say,sha,digest,atomic,require,version
L=P.loader
O=H/'outputs'
T=H/'prompts.jsonl'
A={'L31-A':['L_meta','L_secpo'],'L31-B':['L_local'],'L31-C':['L_pp'],
   'Q4-A':['Q_d1','Q_d2'],'Q4-B':['Q_local'],'Q8-A':['Q8_meta']}
jobs={'llama':['L31-A','L31-B','L31-C','L_meta','L_pp','L_local'],
      'd1':['Q4-A','Q_d1'],'d2':['Q_d2'],'local':['Q4-B','Q_local'],
      'q8':['Q8-A','Q8_meta'],'secpo':['L_secpo']}
def configs():
    import templates as t
    q8=dict(L.Q,base=t.Q8,weights=t.Q8,adapter=None,bits=4)
    return {'L_meta':L.MODELS['L_msa'],'L_secpo':L.MODELS['L_secpo'],'L_local':L.MODELS['L_local'],
      'L_pp':dict(L.L,tok=t.LPP,adapter=t.LPP,layers=160),
      'Q_d1':L.MODELS['Q_d1'],'Q_d2':dict(L.Q,tok=L.QB,adapter=t.D2/'adapter',layers=216),
      'Q_local':L.MODELS['Q_local'],'Q8_meta':dict(q8,tok=t.Q8D,adapter=t.Q8D,layers=180)}
def config(name):
    p=configs()[A.get(name,[name])[0]].copy()
    if name in A:p.update(adapter=None,layers=0,weights=p['base'])
    return p
def prepare(name):
    p=config(name)
    tok=L.tokenizer(p['tok'])
    if name=='Q_d2':tok.chat_template=(p['adapter']/'chat_template.jinja').read_text()
    if name=='Q_d2':tok.pad_token=tok.convert_ids_to_tokens(151645)  # matched masked padding in Q4-A
    b=L.tokenizer(p['base'])
    assert tok.get_vocab()==b.get_vocab() and tok.pad_token_id in p['stop']
    entries={}
    for j,r in enumerate(map(json.loads,T.read_text().splitlines()),1):
        assert r['id']=='v%03d'%j and set(r)=={'id','messages'}
        m=r['messages']
        txt=tok.apply_chat_template(m,add_generation_prompt=True,tools=None,enable_thinking=False,tokenize=False)
        got=[(a,v.strip()) for a,v in re.findall(L.PAT[p['fam']],txt,flags=re.S)]
        if got[0][0]=='system':got=got[1:]
        assert got==[(u['role'],u['content']) for u in m]
        ids=tok(txt,add_special_tokens=False)['input_ids']
        assert ids==b(txt,add_special_tokens=False)['input_ids'] and b.decode(ids,clean_up_tokenization_spaces=False)==txt
        assert 0<len(ids)<460
        entries[r['id']]=(txt,ids,digest(ids))
    assert len(entries)==288
    for i in list(entries)[32:48]:entries['r'+i[1:]]=entries[i]
    assert len(entries)==304
    return p,tok,entries
def check():
    for g,labels in A.items():
        first=None
        for name in [g]+labels:
            p,t,e=prepare(name)
            d=digest([(k,v[2]) for k,v in e.items()])
            if first:assert first==(d,t.pad_token_id,p['stop'],p['bits'])
            first=(d,t.pad_token_id,p['stop'],p['bits'])
            say(name,len(e),p['bits'],d,max(len(i[1]) for i in e.values()),t.pad_token_id)
def load(p):
    if p['base']!=configs()['Q8_meta']['base']:return L.load(p)
    import torch
    from transformers import AutoConfig,AutoModelForCausalLM,BitsAndBytesConfig
    cfg=AutoConfig.from_pretrained(str(p['base']),local_files_only=True)
    assert cfg.rope_theta==1000000 and cfg.num_hidden_layers==36
    m,info=AutoModelForCausalLM.from_pretrained(str(p['base']),config=cfg,device_map='cuda',
      quantization_config=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_compute_dtype=torch.bfloat16),
      dtype=torch.bfloat16,low_cpu_mem_usage=True,output_loading_info=True,local_files_only=True)
    assert not info['unexpected_keys'] and not info['mismatched_keys'] and set(info['missing_keys'])<={'lm_head.weight'}
    assert torch.allclose(type(m.model.rotary_emb)(cfg).inv_freq.cpu(),m.model.rotary_emb.inv_freq.float().cpu(),atol=1e-5)
    return m.eval()
def run(job,only=None):
    import torch
    assert torch.cuda.is_available()
    torch.manual_seed(20261229)
    model=None
    for name in jobs[job]:
        if only and only!=name:continue
        p,t,e=prepare(name)
        order=list(e)
        batches=[order[j:j+16] for j in range(0,304,16)]
        meta=dict(label=name,protocol=sha(H/'PROTOCOL.md'),prompts=sha(T),source=sha(__file__),
            loader=sha(L.__file__),generator=sha(P.__file__),template=digest(t.chat_template),
            group=next(g for g in A if g==name or name in A[g]),inputs=digest([(i,e[i][2]) for i in order]),
            bits=p['bits'],batch=16,limit=P.LIMIT,pad=t.pad_token_id,stop=list(p['stop']),
            files=L.fingerprints(p,sha),device=torch.cuda.get_device_name(),
            versions={x:version(x) for x in ['torch','transformers','tokenizers','accelerate','peft','bitsandbytes']})
        identity=digest(meta)
        mf=O/(name+'.meta.json')
        path=O/(name+'.jsonl')
        if mf.exists():assert json.loads(mf.read_text())==meta
        else:
            assert not path.exists()
            atomic(mf,meta)
        seen=P.resume(path,name,identity,e,t,p['stop'],order,True)
        say(name,'verified previous replies',len(seen))
        if len(seen)<304:
            if model is None:
                say('Loading',name)
                model=load(p)
            if p['adapter']:
                assert not any('lora_' in n for n,_ in model.named_parameters())
                if job=='llama':
                    probe=t(e['v001'][0],return_tensors='pt',add_special_tokens=False).to('cuda')
                    with torch.no_grad():before=model(**probe).logits[0,-1].float().cpu()
                model=L.attach(p,model,t,e['v001'][0])
            elapsed=P.generate(model,t,p,e,batches,name,identity,path,seen)
            say(name,'generation seconds',round(elapsed,2))
            if job=='llama' and p['adapter'] and name!=jobs[job][-1]:
                model=model.unload().eval()
                if hasattr(model,'peft_config'):delattr(model,'peft_config')
                gc.collect()
                torch.cuda.empty_cache()
                with torch.no_grad():after=model(**probe).logits[0,-1].float().cpu()
                assert torch.equal(before,after),'Base changed after adapter unload'
                say('Base restoration verified',name)
        assert len(P.resume(path,name,identity,e,t,p['stop'],order,False))==304
        atomic(O/(name+'.done.json'),dict(rows=304,sha256=sha(path),manifest=identity))
        say(name,'verified 288 + 16')
def queue():
    lock=(H/'queue.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    subprocess.run(['sha256sum','-c','before.sha256'],cwd=H,check=True)
    for job in jobs:
        say('Job',job)
        rc=subprocess.call([sys.executable,'-B','-u',__file__,'job',job],cwd=H)
        if rc:say('Technical failure',job,rc)
    missing=[n for names in jobs.values() for n in names if not (O/(n+'.done.json')).exists()]
    say('Queue complete. Missing',missing)
    return int(bool(missing))
if __name__=='__main__':
    assert __debug__
    if sys.argv[1:] == ['check']:check()
    elif sys.argv[1:] == ['queue']:sys.exit(queue())
    elif sys.argv[1]=='job':run(*sys.argv[2:])
    else:raise ValueError('check, queue, or job NAME')
