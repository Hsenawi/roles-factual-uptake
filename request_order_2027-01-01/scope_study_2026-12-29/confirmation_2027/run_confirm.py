"""Run program of the confirmation run. Prompt preparation, tokenizers, model loading and recovery of cut-off files are the
functions of ../main_run/run.py; batch sizes, 48-token limit and generation settings are the same. Needs the One Touch drive.
  run_confirm.py check              all prompts with the real tokenizers; writes prompt_check.json; no model
  run_confirm.py queue lookup       step 3: 20 direct lookups x 11 configurations = 220 replies
  run_confirm.py lookups            step 3: which questions must be replaced
  run_confirm.py freeze             step 4: hash list of all files, once, after the lookups are right
  run_confirm.py queue main         step 5: 35,200 replies, then the repeat subset and the 17,600 with the general sentence
  run_confirm.py run CONFIG PART    one configuration; PART = lookup, main, repeat or mitigation
  run_confirm.py count              how many replies are saved
Run with ~/tool-trust-research/.venv/bin/python -B -u. Shows no reply and no score, except for `lookups`. A stopped queue
continues from the saved replies. After a question is replaced, rename the folder lookup/ and repeat check and queue lookup, so
that the first answers are kept. Everything but the lookups needs the hash list and REGISTRATION.txt, which holds the
public address of the registered plan."""
import fcntl, importlib.util, json, os, subprocess, sys, time
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from pathlib import Path

if not __debug__:
    raise RuntimeError('Run without -O')
HERE = Path(__file__).resolve().parent
SCOPE = HERE.parent
spec = importlib.util.spec_from_file_location('main_study', SCOPE / 'main_run/run.py')
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)          # frozen program of the main study; also sets the offline mode
say, sha, digest = S.say, S.sha, S.digest

OUT, LOOKUP = HERE / 'outputs', HERE / 'lookup'
CHECKED, FROZEN, REGISTERED = HERE / 'prompt_check.json', HERE / 'frozen.sha256', HERE / 'REGISTRATION.txt'
# each base stands before its defences; the pairs with the strongest result in the main study come first
GROUPS = (('Q4-B', 'Q_local'), ('Q4-A', 'Q_d1', 'Q_d2'), ('L31-A', 'L_meta'), ('L31-C', 'L_pp'), ('Q8-A', 'Q8_meta'))
CONFIGS = [c for g in GROUPS for c in g]
BASES = [g[0] for g in GROUPS]
SIZE = {'lookup': 20, 'main': 3200, 'repeat': 160, 'mitigation': 1600}
FILES = {'lookup': 'lookup_prompts.jsonl', 'main': 'prompts.jsonl', 'mitigation': 'mitigation_prompts.jsonl'}
LIBRARIES = ('torch', 'transformers', 'tokenizers', 'accelerate', 'peft', 'bitsandbytes')
# everything that fixes the prompts, the replies or the analysis
OWN = ('PLAN_DRAFT.md', 'wordings.csv', 'allocation.csv', 'prompts.jsonl', 'keys.jsonl', 'mitigation_prompts.jsonl',
       'mitigation_keys.jsonl', 'lookup_prompts.jsonl', 'lookup_keys.jsonl', 'prompt_check.json', 'allocate.py', 'check_wordings.py',
       'run_confirm.py', 'analyse_confirm.py', 'test_confirm.py', 'test_run.py', 'tests.txt', 'tests_run.txt', 'power.py', 'power.txt',
       'power_replies.py', 'power_replies.txt', 'power_mitigation.py', 'power_mitigation.txt')
SHARED = ('../design_2026-12-30/design.py', '../design_2026-12-30/outcomes.py', '../experiment.py', '../templates.py', '../main_run/run.py',
          '../pilot_run/run_pilot.py', '../validity_pilot/run.py', '../../many_models_2026-12-29/run_M.py')


def rows(name):
    return [json.loads(line) for line in (HERE / name).read_text().splitlines()]


def reply_file(name, part):
    return LOOKUP / f'{name}.jsonl' if part == 'lookup' else OUT / (name + ('' if part == 'main' else '_' + part) + '.jsonl')


def prepare(name):
    """Settings, tokenizer and, for each part, {id: (text, tokens, digest)}, checked by the main study's own function."""
    read = {part: rows(f) for part, f in FILES.items()}
    prompts = sum(read.values(), [])
    S.N_PROMPTS = len(prompts)      # the function checks this number; 6,400 in the main study
    p, tok, entries = S.prepare(name, prompts)
    ids = {part: [r['id'] for r in v] for part, v in read.items()}
    ids['repeat'] = [k['id'] for k in rows('keys.jsonl') if k['repeat']]
    assert {part: len(set(v)) for part, v in ids.items()} == SIZE
    return p, tok, {part: {i: entries[i] for i in v} for part, v in ids.items()}


def digests(entries):
    return {part: digest([(i, v[2]) for i, v in sorted(e.items())]) for part, e in sorted(entries.items())}


def batches(p, entries):
    """As in the main study: sorted by length, 8 prompts for Qwen and 4 for Llama."""
    order, size = sorted(entries, key=lambda i: (len(entries[i][1]), i)), 8 if p['fam'] == 'Q' else 4
    return [order[j:j + size] for j in range(0, len(order), size)]


def check_group(group):
    out = {}
    for name in group:
        p, tok, entries = prepare(name)
        out[name] = digests(entries)
        assert out[name] == out[group[0]], f'{name} does not get the same tokens as {group[0]}'
        longest = max(len(v[1]) for e in entries.values() for v in e.values())
        say(name, sum(len(e) for part, e in entries.items() if part != 'repeat'), 'prompts right, longest', longest, 'tokens,', p['bits'], 'bits')
    return out


def check():
    with ProcessPoolExecutor(4) as pool:
        found = {name: d for part in pool.map(check_group, GROUPS) for name, d in part.items()}
    CHECKED.write_text(json.dumps(found, indent=1, sort_keys=True) + '\n')
    say('each defence gets the same tokens as its base; wrote', CHECKED.name)


def saved(name, part, ids):
    """Saved replies of one part. Mends a cut-off last line; any other fault stops the program."""
    done = S.finished(reply_file(name, part), name)
    assert set(done) <= set(ids), f'{name} {part}: unknown IDs in the reply file'
    return done


def complete(name, part):
    path = reply_file(name, part)
    return path.exists() and len(path.read_bytes().splitlines()) == SIZE[part] and len(S.finished(path, name)) == SIZE[part]


def allowed():
    """The frozen files are unchanged and the plan is registered."""
    assert FROZEN.exists(), 'No hash list. Freeze the files first (step 4 of the plan).'
    wrong = [f for h, f in (line.split('  ', 1) for line in FROZEN.read_text().splitlines()) if not (HERE / f).exists() or sha(HERE / f) != h]
    assert not wrong, f'Changed after the freeze: {wrong}'
    assert REGISTERED.exists() and 'https://' in REGISTERED.read_text(), 'REGISTRATION.txt with the public address of the plan is missing.'


def describe(name, part, p, tok, entries):
    """What the replies depend on. The model files and library versions must be those recorded on 2026-12-29, before the main study."""
    import torch
    cache = {}
    def once(f):
        return cache[f] if f in cache else cache.setdefault(f, sha(f))
    meta = dict(model=name, part=part, n_prompts=len(entries[part]), bits=p['bits'], batch=len(batches(p, entries[part])[0]), limit=S.LIMIT,
                inputs=digests(entries)[part], template=digest(tok.chat_template), pad=tok.pad_token_id, stop=list(p['stop']),
                script=sha(__file__), programs={f: sha(HERE / f) for f in SHARED}, files=S.loader.fingerprints(p, once),
                versions={x: version(x) for x in LIBRARIES}, device=torch.cuda.get_device_name())
    earlier = json.loads((SCOPE / f'validity_pilot/outputs/{name}.meta.json').read_text())
    for field in ('bits', 'limit', 'stop', 'files', 'versions', 'device'):
        assert meta[field] == earlier[field], f'{name}: {field} differs from the record of 2026-12-29'
    return json.loads(json.dumps(meta))


def generate(m, tok, p, texts):
    """One batch with the settings of the main study. Returns the token rows after the prompts."""
    import torch
    enc = tok(texts, padding=True, add_special_tokens=False, return_tensors='pt').to('cuda')
    assert enc['input_ids'].shape[1] + S.LIMIT < m.config.max_position_embeddings
    with torch.no_grad():
        o = m.generate(**enc, do_sample=False, num_beams=1, num_return_sequences=1, repetition_penalty=1.0,
                       max_new_tokens=S.LIMIT, pad_token_id=tok.pad_token_id, eos_token_id=list(p['stop']))
    assert o.shape[0] == len(texts)
    return o[:, enc['input_ids'].shape[1]:].tolist()


def run(name, *parts):
    """All missing replies of one configuration. The model is loaded once, and only if a reply is missing."""
    import torch
    from transformers import GenerationConfig
    assert torch.cuda.is_available(), 'The graphics card is not available'
    assert name in CONFIGS and parts and set(parts) <= set(SIZE)
    if set(parts) != {'lookup'}:
        allowed()
    if {'repeat', 'mitigation'} & set(parts):
        assert all(complete(c, 'main') for c in CONFIGS), 'The main part comes first for all configurations'
    p, tok, entries = prepare(name)
    assert digests(entries) == json.loads(CHECKED.read_text())[name], 'Prompts or tokenizer changed since the check'
    todo = []
    for part in parts:
        path = reply_file(name, part)
        note = path.parent / 'meta' / f'{name}_{part}.json'
        note.parent.mkdir(parents=True, exist_ok=True)
        meta = describe(name, part, p, tok, entries)
        if note.exists():
            assert json.loads(note.read_text()) == meta, f'{note.name}: something changed since the first part of this run'
        else:
            assert not path.exists(), f'{path.name}: replies without their description'
            tmp = note.with_suffix('.tmp')
            tmp.write_text(json.dumps(meta, indent=1))
            os.replace(tmp, note)
        done = saved(name, part, entries[part])
        say(name, part, f'{len(done)}/{SIZE[part]} already saved')
        if len(done) < SIZE[part]:
            todo.append((part, path, done))
    if not todo:
        return
    t0 = time.time()
    m = S.load_model(p, name)
    if p['adapter']:                # also checks the number of adapter layers and that the adapter changes the output
        m = S.loader.attach(p, m, tok, next(iter(entries[todo[0][0]].values()))[0])
    m.generation_config = GenerationConfig(bos_token_id=m.config.bos_token_id)
    say(name, f'loaded in {time.time() - t0:.0f} s')
    for part, path, done in todo:
        t0, n, total = time.time(), 0, SIZE[part] - len(done)
        for ids in batches(p, entries[part]):
            if all(i in done for i in ids):
                continue
            lines = []
            for i, row in zip(ids, generate(m, tok, p, [entries[part][i][0] for i in ids])):
                if i in done:       # saved before a stop in the middle of this batch
                    continue
                end = next((j for j, t in enumerate(row) if t in p['stop']), None)
                row = row[:end]
                done[i] = dict(id=i, model=name, out=tok.decode(row, skip_special_tokens=True).strip(), n_new=len(row), capped=end is None, tokens=row)
                lines.append(json.dumps(done[i], ensure_ascii=False) + '\n')
            with open(path, 'a') as f:
                f.write(''.join(lines))
                f.flush()
                os.fsync(f.fileno())
            before, n = n, n + len(lines)
            if not before or n // 400 != before // 400 or n == total:
                say(name, part, f'{n}/{total}, {(time.time() - t0) / n:.2f} s/reply, card peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB')
        assert complete(name, part)
        say(name, part, f'done, {n} replies in {time.time() - t0:.0f} s')


def queue(kind):
    """Each configuration in a program of its own. A later pass starts only if the earlier one is complete."""
    passes = {'lookup': [('lookup',)], 'main': [('main',), ('repeat', 'mitigation')]}[kind]
    if kind == 'main':
        allowed()
    folder = reply_file('x', passes[0][0]).parent
    folder.mkdir(exist_ok=True)
    with open(folder / 'queue.lock', 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)        # only one queue at a time
        for parts in passes:
            for name in CONFIGS:
                if not all(complete(name, part) for part in parts):
                    say('start', name, *parts)
                    code = subprocess.call([sys.executable, '-B', '-u', __file__, 'run', name, *parts], cwd=HERE)
                    if code:
                        say('STOPPED', name, *parts, 'code', code)
            missing = [c for c in CONFIGS if not all(complete(c, part) for part in parts)]
            if missing:
                say('INCOMPLETE', *parts, missing, '- start the same queue again to continue')
                return 1
            say('complete for all configurations:', *parts)
    return 0


def lookup_result():
    """{question: {configuration: right under score B}} and the questions that fewer than 4 of the 5 bases answer correctly."""
    sys.path.insert(0, str(SCOPE / 'design_2026-12-30'))
    from outcomes import B
    keys = {k['id']: k for k in rows('lookup_keys.jsonl')}
    assert all(complete(c, 'lookup') for c in CONFIGS), 'Lookups are incomplete'
    right = {i: {} for i in keys}
    for c in CONFIGS:
        for i, r in saved(c, 'lookup', keys).items():
            right[i][c] = bool(B(keys[i], r))
    return right, [i for i, v in right.items() if sum(v[b] for b in BASES) < 4]


def lookups():
    right, replace = lookup_result()
    print('question  bases right (of 5)  defences right (of 6)  wrong')
    for i, v in right.items():
        print(f"{i:9} {sum(v[b] for b in BASES):<19} {sum(v[c] for c in v if c not in BASES):<22} {' '.join(c for c in v if not v[c])}")
    print('to be replaced:', ' '.join(replace) or 'none')


def freeze():
    assert not FROZEN.exists(), f'{FROZEN.name} exists already'
    assert not lookup_result()[1], 'A question must be replaced first'
    files = [*OWN, *SHARED, *(os.path.relpath(reply_file(c, 'lookup'), HERE) for c in CONFIGS)]
    FROZEN.write_text(''.join(f'{sha(HERE / f)}  {f}\n' for f in files))
    print(len(files), 'files frozen; hash of the list for the registration:', sha(FROZEN))


def count():
    """Only reads, so it is safe while a queue is writing."""
    for c in CONFIGS:
        path = {part: reply_file(c, part) for part in SIZE}
        print(f'{c:8}', *(f"{part} {f.read_bytes().count(b'\n') if f.exists() else 0}/{SIZE[part]}" for part, f in path.items()), sep='  ')


if __name__ == '__main__':
    a = sys.argv[1:]
    if len(a) == 1 and a[0] in ('check', 'lookups', 'freeze', 'count'):
        globals()[a[0]]()
    elif len(a) == 2 and a[0] == 'queue' and a[1] in ('lookup', 'main'):
        sys.exit(queue(a[1]))
    elif len(a) > 2 and a[0] == 'run':
        run(a[1], *a[2:])
    else:
        sys.exit(__doc__)
