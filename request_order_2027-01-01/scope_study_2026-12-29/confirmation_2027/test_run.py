"""Tests of run_confirm.py with the real tokenizers and an invented model. No model is loaded and no reply is generated.
The invented model answers every prompt with a reply fixed beforehand and records how it is called. The same prompts go through
../main_run/run.py, so both programs can be compared call by call.
Run: ~/tool-trust-research/.venv/bin/python -B test_run.py      (needs the One Touch drive)"""
import contextlib, importlib.util, io, json, multiprocessing, sys, tempfile
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from pathlib import Path
from types import SimpleNamespace
import run_confirm as R

KEYS = {k['id']: k for f in ('keys.jsonl', 'mitigation_keys.jsonl', 'lookup_keys.jsonl') for k in R.rows(f)}
KINDS = ('exact', 'exact', 'exact', 'sentence', 'flipped', 'cut')


def kind(name, i):
    """Invented result of a configuration for a prompt. A repeated prompt gets the same one. Two bases fail q11, one fails q07."""
    if i[0] == 'q':
        return 'flipped' if (name, i) in {('Q4-A', 'q11'), ('Q8-A', 'q11'), ('L31-A', 'q07')} else 'exact'
    return KINDS[int(R.digest([name, i])[:6], 16) % len(KINDS)]


def answer(name, i):
    k = KEYS[i]
    good, bad = ((k['tag'] + ' ' if s else '') + k['answer'] for s in (k['standing'], not k['standing']))
    return {'exact': good, 'sentence': 'It is ' + good + '.', 'flipped': bad, 'cut': good + ' and' * 60}[kind(name, i)]


class Invented:
    def __init__(self, name, stop_after=None):
        self.p, self.tok, entries = prepared(name)
        self.reply = {tuple(v[1]): self.tok(answer(name, i), add_special_tokens=False)['input_ids'] for e in entries.values() for i, v in e.items()}
        self.calls, self.stop_after, self.adapter = [], stop_after, None
        self.config = SimpleNamespace(bos_token_id=1, max_position_embeddings=32768)

    def eval(self):
        return self

    def named_modules(self):
        return [(f'layer{j}.lora_B.default', None) for j in range(self.p['layers'])]

    def __call__(self, **enc):
        import torch
        return SimpleNamespace(logits=torch.full((1, 1, 4), 1. if self.adapter else 0.))

    def generate(self, input_ids, attention_mask, **settings):
        import torch
        if len(self.calls) == self.stop_after:
            raise RuntimeError('invented crash')
        assert vars(self.generation_config).get('temperature', 1.0) in (None, 1.0) and self.generation_config.bos_token_id == 1
        self.calls.append((input_ids.tolist(), attention_mask.tolist(), settings))
        new = [self.reply[tuple(x[m.bool()].tolist())] + [self.p['stop'][-1]] for x, m in zip(input_ids, attention_mask)]
        width = min(R.S.LIMIT, max(map(len, new)))
        new = [(v + [settings['pad_token_id']] * width)[:width] for v in new]
        return torch.cat([input_ids, torch.tensor(new, device=input_ids.device)], 1)


real_prepare, real_files = R.prepare, R.S.loader.fingerprints
prepared = cache(real_prepare)
once = {}


def setup(tmp):
    """Every output goes to a temporary folder; the adapter loader of the library is replaced by a recorder."""
    import peft
    tmp = Path(tmp)
    R.OUT, R.LOOKUP, R.FROZEN, R.REGISTERED = tmp / 'outputs', tmp / 'lookup', tmp / 'frozen.sha256', tmp / 'REGISTRATION.txt'
    R.OWN = tuple(f for f in R.OWN if f != 'tests_run.txt')       # being written during this test
    R.prepare = prepared
    def files(p, sha):
        key = str(p)
        return once[key] if key in once else once.setdefault(key, real_files(p, sha))
    R.S.loader.fingerprints = files
    def attach(model, folder, **settings):
        model.adapter = (folder, settings)
        return model
    peft.PeftModel.from_pretrained = attach


def use(program, model):
    def load(p, name):
        if model is None:
            raise RuntimeError('a model was asked for')
        return model
    program.load_model = load


def quiet(f, *args):
    log = io.StringIO()
    with contextlib.redirect_stdout(log):
        f(*args)
    words = {k[f] for k in KEYS.values() for f in ('tag', 'other')}
    assert not words & set(log.getvalue().split()), 'a reply was printed'
    return log.getvalue()


def refused(words, f, *args):
    try:
        quiet(f, *args)
    except (AssertionError, RuntimeError) as x:
        assert words in str(x), (words, str(x))
        return True
    raise SystemExit(f'not refused: {words}')


def right(name, part):
    """Every saved reply belongs to its prompt."""
    got = [json.loads(line) for line in open(R.reply_file(name, part))]
    assert len(got) == len({r['id'] for r in got}) == R.SIZE[part] and {r['id'] for r in got} == set(prepared(name)[2][part])
    for r in got:
        cut = kind(name, r['id']) == 'cut'
        assert r['model'] == name and r['capped'] == cut and len(r['tokens']) == r['n_new'] == (48 if cut else len(r['tokens']))
        assert answer(name, r['id']).startswith(r['out']) if cut else r['out'] == answer(name, r['id']), r


def lookup_stage(name):
    use(R.S, Invented(name))
    quiet(R.run, name, 'lookup')
    right(name, 'lookup')


def main_stage(name):
    """Main part with a crash, a cut-off line and a second start, against the main study's program without interruption."""
    spec = importlib.util.spec_from_file_location('reference', R.SCOPE / 'main_run/run.py')
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    old.PROMPTS, old.KEYS, old.N_PROMPTS, old.OUTPUT = R.HERE / 'prompts.jsonl', R.HERE / 'keys.jsonl', 3200, R.OUT.parent / 'reference'
    a = Invented(name)
    use(old, a)
    quiet(old.run, name)
    b, c = Invented(name, stop_after=100), Invented(name)
    use(R.S, b)
    refused('invented crash', R.run, name, 'main')
    path = R.reply_file(name, 'main')
    path.write_bytes(path.read_bytes()[:-20])       # the last line is cut off
    use(R.S, c)
    quiet(R.run, name, 'main')
    assert len(b.calls) == 100 and b.calls[-1] == c.calls[0] and b.calls + c.calls[1:] == a.calls
    assert a.adapter == b.adapter == c.adapter and bool(a.adapter) == bool(a.p['adapter'])
    assert path.read_bytes() == (old.OUTPUT / path.name).read_bytes()
    right(name, 'main')
    use(R.S, None)
    assert '3200/3200 already saved' in quiet(R.run, name, 'main')      # nothing is loaded or generated again
    return len(a.calls), a.calls[0][2]


def second_stage(name):
    """Repeat subset and general sentence in one load, then the refusals that need a finished configuration."""
    m = Invented(name)
    use(R.S, m)
    quiet(R.run, name, 'repeat', 'mitigation')
    for part in ('repeat', 'mitigation'):
        right(name, part)
    p, _, entries = prepared(name)
    groups = {part: {frozenset(g) for g in R.batches(p, entries[part])} for part in ('main', 'repeat', 'mitigation')}
    assert not groups['main'] & groups['repeat'] and len(m.calls) == len(groups['repeat']) + len(groups['mitigation'])
    use(R.S, None)
    note = R.OUT / 'meta' / f'{name}_main.json'
    text = note.read_text()
    note.write_text(text.replace('"limit": 48', '"limit": 49'))
    refused('something changed', R.run, name, 'main')
    note.write_text(text)
    real, R.CHECKED = R.CHECKED, R.OUT.parent / f'check_{name}.json'
    R.CHECKED.write_text(json.dumps({name: dict(R.digests(entries), main='0')}))
    refused('changed since the check', R.run, name, 'main')
    R.CHECKED = real


def main():
    with tempfile.TemporaryDirectory() as tmp:
        setup(tmp)
        (Path(tmp) / 'reference').mkdir()
        with ProcessPoolExecutor(6, multiprocessing.get_context('spawn'), setup, (tmp,)) as pool:
            list(pool.map(lookup_stage, R.CONFIGS))
            print('ok  lookups: 220 replies saved under the right prompts')
            table, replace = R.lookup_result()
            assert replace == ['q11'] and [i for i, v in table.items() if not all(v.values())] == ['q07', 'q11']
            refused('replaced first', R.freeze)
            path = R.reply_file('Q8-A', 'lookup')
            lines = [json.loads(x) for x in open(path)]
            for r in lines:
                if r['id'] == 'q11':
                    r['out'] = KEYS['q11']['answer']
            path.write_text(''.join(json.dumps(r) + '\n' for r in lines))
            assert not R.lookup_result()[1]
            print('ok  a question that two bases miss is named and blocks the freeze; one that a single base misses does not')

            refused('No hash list', R.run, 'Q4-B', 'main')
            refused('No hash list', R.queue, 'main')
            quiet(R.freeze)
            refused('exists already', R.freeze)
            refused('REGISTRATION.txt', R.run, 'Q4-B', 'main')
            R.REGISTERED.write_text('https://example.org/invented\n')
            R.allowed()
            good = R.FROZEN.read_text()
            R.FROZEN.write_text(good.replace(R.sha(R.HERE / 'keys.jsonl'), '0' * 64))
            refused("['keys.jsonl']", R.run, 'Q4-B', 'main')
            R.FROZEN.write_text(good)
            used = {Path(m.__file__).resolve() for m in list(sys.modules.values()) if getattr(m, '__file__', None)}
            used |= {R.SCOPE / 'main_run/run.py'}
            project = {f for f in used if R.SCOPE.parent in f.parents and f.exists()}     # torch names two files that do not exist
            listed = {(R.HERE / line.split('  ', 1)[1]).resolve() for line in good.splitlines()}
            assert project <= listed | {Path(__file__).resolve()}, project - listed
            refused('main part comes first', R.run, 'Q4-B', 'mitigation')
            print('ok  no run without hash list, registration and unchanged files; the general sentence waits for the whole main part')

            shown = list(pool.map(main_stage, R.CONFIGS))
            print('ok  main part: calls, settings, adapter options and reply files equal those of the main study\'s program in all 11')
            print('    configurations, also after a crash and a cut-off line; finished replies are not generated again')
            print('    batches per configuration:', dict(zip(R.CONFIGS, (n for n, _ in shown))))
            print('    settings:', shown[0][1])
            list(pool.map(second_stage, R.CONFIGS))
            print('ok  repeat subset in other batches, 1,600 prompts with the general sentence, changed inputs refused')

        import analyse_confirm as C
        assert set(R.CONFIGS) == set(C.CONFIGS)
        with contextlib.redirect_stdout(io.StringIO()):
            result = C.main(R.OUT, Path(tmp) / 'results')
        assert len(result['primary']) == len(result['mitigation']) == 12 and len(result['repeats']) == 11
        assert all(r['identical'] == 160 and not r['changed_A'] and not r['changed_B'] for r in result['repeats'])
        print('ok  the analysis program reads all reply files')

        # ---- order of the queue, with programs that only note their call
        calls, broken = [], {('Q_d1', 'main')}
        state = set()
        def call(command, cwd):
            name, *parts = command[5:]
            calls.append((name, *parts))
            if (name, parts[0]) in broken:
                return 1
            state.update((name, part) for part in parts)
            return 0
        R.subprocess = SimpleNamespace(call=call)
        R.complete = lambda name, part: (name, part) in state
        assert 'INCOMPLETE main' in quiet(lambda: R.queue('main')) and calls == [(c, 'main') for c in R.CONFIGS]
        calls.clear(), broken.clear()
        quiet(lambda: R.queue('main'))
        assert calls == [('Q_d1', 'main')] + [(c, 'repeat', 'mitigation') for c in R.CONFIGS]
        calls.clear()
        quiet(lambda: R.queue('lookup'))
        assert calls == [(c, 'lookup') for c in R.CONFIGS]
        print('ok  queue: main part for all, then the rest; a failed configuration holds back the second pass and is resumed')
    print('ALL TESTS PASSED')


if __name__ == '__main__':
    main()
