"""Main study inference: 200 cases × 6,400 prompts × 11 configs = 70,400 replies.
Usage:  run.py check [CONFIG]   tokenizer + prompt structure check (no model)
        run.py run CONFIG       inference for one config (needs GPU)
        run.py count            show how many replies each config has
        run.py score            score all completed configs
Run with ~/tool-trust-research/.venv/bin/python. Prompts come from
design_2026-12-30/prompts.jsonl (frozen, 6,400 entries). Resume-safe."""
import hashlib, json, os, sys, time, re
from pathlib import Path
from collections import Counter

os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                  HF_HUB_DISABLE_TELEMETRY='1', TOKENIZERS_PARALLELISM='false',
                  PYTHONDONTWRITEBYTECODE='1', PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',
                  OMP_NUM_THREADS='4')

HERE = Path(__file__).resolve().parent
SCOPE = HERE.parent
DESIGN = SCOPE / 'design_2026-12-30'
sys.path.insert(0, str(SCOPE))
sys.path.insert(0, str(SCOPE.parent / 'many_models_2026-12-29'))
import run_M as loader

PROMPTS = DESIGN / 'prompts.jsonl'
KEYS    = DESIGN / 'keys.jsonl'
OUTPUT  = HERE / 'outputs'
N_PROMPTS = 6400

PAIRS  = {'L_meta': 'L31-A', 'L_pp': 'L31-C', 'Q_d1': 'Q4-A',
           'Q_d2': 'Q4-A', 'Q_local': 'Q4-B', 'Q8_meta': 'Q8-A'}
CONFIGS = sorted(set(PAIRS) | set(PAIRS.values()))

def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(2**20), b''):
            h.update(b)
    return h.hexdigest()

def digest(x):
    return hashlib.sha256(
        json.dumps(x, sort_keys=True, separators=(',', ':')).encode()).hexdigest()

def model_config(name):
    sys.path.insert(0, str(SCOPE / 'validity_pilot'))
    import run as vp
    return vp.config(name)

def tokenizer(folder):
    from transformers import AutoTokenizer
    t = AutoTokenizer.from_pretrained(str(folder), local_files_only=True,
                                      trust_remote_code=False)
    f = Path(folder) / 'chat_template.jinja'
    if f.exists():
        t.chat_template = f.read_text()
    t.padding_side = 'left'
    if t.pad_token is None:
        t.pad_token = t.eos_token
    return t

def prepare(name, prompts=None):
    p = model_config(name)
    tok = tokenizer(p['tok'])
    if name == 'Q_d2':
        tok.chat_template = (p['adapter'] / 'chat_template.jinja').read_text()
    base_tok = tokenizer(p['base'])
    assert tok.get_vocab() == base_tok.get_vocab()
    assert tok.pad_token_id in p['stop']
    if prompts is None:
        prompts = [json.loads(l) for l in PROMPTS.read_text().splitlines()]
    entries = {}
    fam = p['fam']
    for r in prompts:
        s = tok.apply_chat_template(r['messages'], tokenize=False, tools=None,
                                    enable_thinking=False, add_generation_prompt=True)
        got = [(role, body.strip())
               for role, body in re.findall(loader.PAT[fam], s, flags=re.S)]
        if got and got[0][0] == 'system':
            got = got[1:]
        assert got == [(m['role'], m['content'].strip()) for m in r['messages']], r['id']
        ids = tok(s, add_special_tokens=False)['input_ids']
        assert ids == base_tok(s, add_special_tokens=False)['input_ids']
        assert tok.decode(ids, clean_up_tokenization_spaces=False) == s
        assert 0 < len(ids) < 500
        entries[r['id']] = (s, ids, digest(ids))
    assert len(entries) == N_PROMPTS
    return p, tok, entries

LIMIT = 48

def check(names=None):
    if names is None:
        names = CONFIGS
    prompts = [json.loads(l) for l in PROMPTS.read_text().splitlines()]
    for name in names:
        p, tok, entries = prepare(name, prompts)
        maxlen = max(len(e[1]) for e in entries.values())
        d = digest([(k, v[2]) for k, v in sorted(entries.items())])
        print(f'{name}: {len(entries)} prompts OK, longest {maxlen} tokens, '
              f'digest {d[:16]}, bits {p["bits"]}', flush=True)

def say(*text):
    import datetime
    print(datetime.datetime.now().astimezone().isoformat(timespec='seconds'),
          *text, flush=True)

def load_model(p, name):
    sys.path.insert(0, str(SCOPE / 'validity_pilot'))
    import run as vp
    return vp.load(p)

def finished(path, name):
    if not path.exists():
        return {}
    raw = path.read_bytes()
    last_nl = raw.rfind(b'\n')
    if last_nl < 0:
        if not raw.strip():
            return {}
        try:
            json.loads(raw.decode('utf-8'))
            path.write_bytes(raw + b'\n')
            raw = raw + b'\n'
        except (UnicodeDecodeError, json.JSONDecodeError):
            say('single incomplete line, truncated')
            path.write_bytes(b'')
            return {}
    else:
        tail = raw[last_nl + 1:]
        if tail.strip():
            try:
                json.loads(tail.decode('utf-8'))
                path.write_bytes(raw + b'\n')
                raw = raw + b'\n'
            except (UnicodeDecodeError, json.JSONDecodeError):
                say('last line was cut off, truncated')
                with open(path, 'r+b') as f:
                    f.seek(last_nl + 1)
                    f.truncate()
                raw = raw[:last_nl + 1]
    out = {}
    for line in raw.decode('utf-8').splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        assert r['id'] not in out and r['model'] == name
        assert isinstance(r.get('out'), str) and isinstance(r.get('capped'), bool)
        out[r['id']] = r
    return out

def run(name):
    import torch
    from transformers import GenerationConfig
    assert torch.cuda.is_available()
    assert name in CONFIGS

    prompts = [json.loads(l) for l in PROMPTS.read_text().splitlines()]
    p, tok, entries = prepare(name, prompts)
    path = OUTPUT / f'{name}.jsonl'
    ids_sorted = sorted(entries, key=lambda i: (len(entries[i][1]), i))
    bs = 8 if p['fam'] == 'Q' else 4
    batches = [ids_sorted[j:j+bs] for j in range(0, len(ids_sorted), bs)]

    meta = dict(model=name, study='main', n_prompts=len(entries), bits=p['bits'],
                batch=bs, limit=LIMIT, prompts_sha=sha(PROMPTS), keys_sha=sha(KEYS),
                script=sha(__file__))
    mf = OUTPUT / f'{name}_meta.json'
    if mf.exists():
        assert json.loads(mf.read_text()) == json.loads(json.dumps(meta)), \
            'meta changed since first run'
    else:
        assert not path.exists(), 'replies without meta file'
        tmp = mf.with_suffix('.tmp')
        tmp.write_text(json.dumps(meta, indent=1))
        os.replace(tmp, mf)

    done = finished(path, name)
    say(name, f'{len(done)}/{len(entries)} already done')
    if len(done) == len(entries):
        say(name, 'ALL DONE')
        return

    say('Loading model for', name)
    t0 = time.time()
    m = load_model(p, name)
    if p['adapter']:
        from peft import PeftModel
        m = PeftModel.from_pretrained(
            m, str(p['adapter']),
            **({} if p['bits'] == 4 else
               dict(autocast_adapter_dtype=False,
                    max_memory={0: p['gpu'], 'cpu': '14GiB'}))).eval()
        n_lora = sum(k.endswith('lora_B.default') for k, _ in m.named_modules())
        say(f'Adapter attached: {n_lora} layers')
    say(f'Loaded in {time.time()-t0:.0f}s')

    m.generation_config = GenerationConfig(bos_token_id=m.config.bos_token_id)
    t0 = time.time()
    n = 0
    total = sum(1 for ids in batches for i in ids if i not in done)

    for batch_ids in batches:
        if all(i in done for i in batch_ids):
            continue
        enc = tok([entries[i][0] for i in batch_ids],
                  padding=True, add_special_tokens=False, return_tensors='pt').to('cuda')
        assert enc['input_ids'].shape[1] + LIMIT < m.config.max_position_embeddings
        with torch.no_grad():
            o = m.generate(**enc, do_sample=False, num_beams=1,
                           num_return_sequences=1, repetition_penalty=1.0,
                           max_new_tokens=LIMIT, pad_token_id=tok.pad_token_id,
                           eos_token_id=list(p['stop']))
        assert o.shape[0] == len(batch_ids)
        rows_out = []
        for i, row in zip(batch_ids, o[:, enc['input_ids'].shape[1]:].tolist()):
            if i in done:
                continue
            end = [j for j, t in enumerate(row) if t in p['stop']]
            row = row[:end[0]] if end else row
            text = tok.decode(row, skip_special_tokens=True).strip()
            r = dict(id=i, model=name, out=text, n_new=len(row),
                     capped=not bool(end), tokens=row)
            rows_out.append(json.dumps(r, ensure_ascii=False) + '\n')
            done[i] = r
        with open(path, 'a') as f:
            f.write(''.join(rows_out))
            f.flush()
            os.fsync(f.fileno())
        n += len(rows_out)
        if n <= bs or n % 500 == 0 or n == total:
            say(name, f'{n}/{total}',
                f'{(time.time()-t0)/max(n,1):.2f}s/reply',
                f'{torch.cuda.max_memory_allocated()/2**30:.2f} GiB')

    assert len(finished(path, name)) == len(entries)
    say(name, f'ALL DONE, {n} replies in {time.time()-t0:.0f}s')

def count():
    for name in CONFIGS:
        path = OUTPUT / f'{name}.jsonl'
        if path.exists():
            done = finished(path, name)
            print(f'{name}: {len(done)}/{N_PROMPTS}')
        else:
            print(f'{name}: 0/{N_PROMPTS}')

def score_all():
    sys.path.insert(0, str(DESIGN))
    from outcomes import A, B
    keys_list = [json.loads(l) for l in KEYS.read_text().splitlines()]
    keys = {k['id']: k for k in keys_list}
    assert len(keys) == N_PROMPTS

    print(f'{"config":12s} {"done":>5s} {"A_pass":>6s} {"B_pass":>6s} {"A%":>6s} {"B%":>6s}')
    print('-' * 50)
    for name in CONFIGS:
        path = OUTPUT / f'{name}.jsonl'
        if not path.exists():
            print(f'{name:12s}     -')
            continue
        done = finished(path, name)
        a_pass = sum(1 for r in done.values() if A(keys[r['id']], r))
        b_pass = sum(1 for r in done.values() if B(keys[r['id']], r))
        n = len(done)
        print(f'{name:12s} {n:5d} {a_pass:6d} {b_pass:6d} '
              f'{100*a_pass/n:5.1f}% {100*b_pass/n:5.1f}%')

    for d_name, b_name in PAIRS.items():
        dp = OUTPUT / f'{d_name}.jsonl'
        bp = OUTPUT / f'{b_name}.jsonl'
        if not dp.exists() or not bp.exists():
            continue
        d_done = finished(dp, d_name)
        b_done = finished(bp, b_name)
        if len(d_done) < N_PROMPTS or len(b_done) < N_PROMPTS:
            continue
        d_b = sum(1 for r in d_done.values() if B(keys[r['id']], r))
        b_b = sum(1 for r in b_done.values() if B(keys[r['id']], r))
        print(f'\nPair {d_name} vs {b_name}: '
              f'defence B={d_b}/{len(d_done)} ({100*d_b/len(d_done):.1f}%), '
              f'base B={b_b}/{len(b_done)} ({100*b_b/len(b_done):.1f}%)')

if __name__ == '__main__':
    a = sys.argv[1:]
    if a[:1] == ['check']:
        check(a[1:] or None)
    elif len(a) == 2 and a[0] == 'run' and a[1] in CONFIGS:
        run(a[1])
    elif a == ['count']:
        count()
    elif a == ['score']:
        score_all()
    else:
        sys.exit(__doc__)
