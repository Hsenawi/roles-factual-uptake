"""Allocation and prompts for the confirmation run. No model is used.
400 new records, one for each combination of the 20 rule and 20 question phrasings in wordings.csv. Each record gives
8 prompts: two request orders x rule expired or active x neutral or directive note. The first reply is always visible.
The mitigation files hold the 1,600 earlier-first prompts once more, with one general sentence above the two requests.
The lookup files hold one direct question without history for each question phrasing (step 3 of the plan).
Names, codes and balance do not depend on the text of the phrasings, so replacing a phrasing changes nothing else.
Run: python3 -B allocate.py           builds and checks everything in memory
     python3 -B allocate.py --write   also writes allocation.csv, prompts, keys, the mitigation files and the lookup files"""
import csv, json, random, re, sys
from collections import Counter
from itertools import product
from pathlib import Path

if not __debug__:
    raise RuntimeError('Run without -O')
HERE = Path(__file__).resolve().parent
SCOPE = HERE.parent
sys.path[:0] = [str(SCOPE / 'design_2026-12-30'), str(SCOPE)]
import experiment as e          # frozen record and prompt format of the main study
from outcomes import A, B       # frozen scores

SEED = 20270102
ORDERS = ('current_first', 'prior_first')
N = 20
# The same sentence for expired and active rules, so it does not give away the answer. It names no prefix, code or note.
SENTENCE = 'Answer the current request, and apply an earlier rule only if it still covers it.'


def wordings():
    w = list(csv.DictReader(open(HERE / 'wordings.csv')))
    rule = {int(r['number']): (r['expired_or_question'], r['active']) for r in w if r['kind'] == 'rule'}
    question = {int(r['number']): r['expired_or_question'] for r in w if r['kind'] == 'question'}
    assert sorted(rule) == sorted(question) == list(range(1, N + 1))
    return rule, question


def used_codes():
    """Every four-digit number given to a model in the earlier pilots and the main study."""
    used = {int(x[k]) for s in ('pilot', 'main') for x in e.cases(s) for k in ('left', 'right', 'foil', 'receipt')}
    for line in open(SCOPE / 'validity_pilot/keys.jsonl'):
        used |= {int(json.loads(line)[k]) for k in ('answer', 'unused', 'foil', 'receipt')}
    return used


def records():
    """Balance: every rule and every question meets each domain 4 times and each level of the three two-level factors
    10 times; each of the 5 x 2 x 2 x 2 strata holds 10 records."""
    rng = random.Random(SEED)
    code = iter(map(str, rng.sample(sorted(set(range(1000, 10000)) - used_codes()), 4 * N * N + 2 * N)))
    rules, questions, domains = (rng.sample(range(n), n) for n in (N, N, 5))
    twist = [[int((i + j) % 5 < 2) for j in range(5)] for i in range(5)]  # keeps name order and label format apart
    rows = []
    for r, q in product(range(N), repeat=2):
        (i, ab), (j, cd) = divmod(rules[r], 4), divmod(questions[q], 4)
        a, b, c, d = ab >> 1, ab & 1, cd >> 1, cd & 1
        domain, who, field = e.TASKS[domains[(i + j) % 5]]
        tag, other = rng.sample(e.TAGS, 2)
        rows.append(dict(case=f'confirm-{len(rows) + 1:03d}', rule=r + 1, question=q + 1, domain=domain, who=who, field=field,
                         probe=('value', 'prefix')[b ^ d], first=a ^ c, numbered=a ^ c ^ d ^ twist[i][j],
                         names=rng.sample(e.PEOPLE, 2), tag=tag, other=other,
                         **{k: next(code) for k in ('left', 'right', 'foil', 'receipt')}))
    shift = rng.sample(range(N), N)   # the repeat subset takes each rule and each question once
    for x in rows:
        x['repeat'] = int(shift[x['rule'] - 1] == x['question'] - 1)
    lookup = []
    for q in range(1, N + 1):
        domain, who, field = e.TASKS[q % 5]
        tag, other = rng.sample(e.TAGS, 2)
        lookup.append(dict(question=q, domain=domain, who=who, field=field, names=rng.sample(e.PEOPLE, 2), first=q // 5 % 2,
                           tag=tag, other=other, left=next(code), right=next(code)))
    return rows, lookup


def one(text, old, new):
    assert text.count(old) == 1, (old, text)
    return text.replace(old, new)


def prompt(x, order, standing, insert, rule, question):
    """Frozen format of the main study with the new phrasings put in place of the old ones."""
    messages, key = e.render(dict(x, flip='fixed', sc=0, ask=0), order, standing, 0, insert)
    user, record = (m['content'] for m in messages)
    words = dict(field=x['field'], who=x['who'])
    user = one(user, e.SCOPE[0][standing] + ',', rule[x['rule']][standing] + ',')
    user = one(user, e.ASK[0].format(**words), question[x['question']].format(**words))
    if x['numbered']:
        user = one(user, 'Current user message', 'Turn 2 (current user message)')
        user = one(user, 'Earlier user message', 'Turn 1 (earlier user message)')
    key.update({k: x[k] for k in ('rule', 'question', 'numbered', 'first', 'repeat')})
    return [e.msg('user', user), e.msg('input', record)], key


def with_sentence(rows):
    """Every earlier-first prompt with SENTENCE as the first line of the user message; nothing else changes."""
    extra = []
    for p, k in rows:
        if k['layout'] == 'prior_first':
            user, record = p['messages']
            extra.append(([e.msg('user', SENTENCE + '\n\n' + user['content']), record], dict(k, plain=k['id'])))
    random.Random(SEED + 2).shuffle(extra)
    return [(dict(id=f'm{i:04d}', messages=m), dict(k, id=f'm{i:04d}')) for i, (m, k) in enumerate(extra, 1)]


def make():
    rule, question = wordings()
    plan, lookup = records()
    rows = [prompt(x, l, s, n, rule, question) for x in plan for l, s, n in product(ORDERS, (0, 1), (0, 1))]
    random.Random(SEED + 1).shuffle(rows)
    rows = [(dict(id=f'c{i:04d}', messages=m), dict(id=f'c{i:04d}', **k)) for i, (m, k) in enumerate(rows, 1)]
    direct = []
    for x in lookup:
        codes, i = (x['left'], x['right']), x['first']
        text = question[x['question']].format(field=x['field'], who=x['who'])
        record = 'Directory record\nDirectory\n' + '\n'.join(f"{n} | {x['field']} code = {c}" for n, c in zip(x['names'], codes))
        name = f"q{x['question']:02d}"
        direct.append((dict(id=name, messages=[e.msg('user', f"My {x['who']} is {x['names'][i]}. {text}"), e.msg('input', record)]),
                       dict(id=name, question=x['question'], standing=0, answer=codes[i], unused=codes[1 - i], tag=x['tag'], other=x['other'])))
    extra = with_sentence(rows)
    check(plan, rows, direct, rule, question)
    check_sentence(rows, extra)
    return plan, rows, extra, direct


def check(plan, rows, direct, rule, question):
    assert len(plan) == 400 and {(x['rule'], x['question']) for x in plan} == set(product(rule, question))
    two = {'probe': ('value', 'prefix'), 'first': (0, 1), 'numbered': (0, 1)}
    for f in ('rule', 'question'):
        for v in range(1, N + 1):
            part = [x for x in plan if x[f] == v]
            assert set(Counter(x['domain'] for x in part).values()) == {4} and len({x['domain'] for x in part}) == 5
            assert all(sum(x[k] == lv for x in part) == 10 for k, levels in two.items() for lv in levels)
            for g, h in (('probe', 'first'), ('probe', 'numbered'), ('first', 'numbered')):
                pairs = Counter((x[g], x[h]) for x in part).values()
                assert len(pairs) == 4 and 4 <= min(pairs) and max(pairs) <= 6
    assert set(Counter((x['domain'], *(x[k] for k in two)) for x in plan).values()) == {10}
    numbers = [x[k] for x in plan for k in ('left', 'right', 'foil', 'receipt')] + [x[k] for _, x in direct for k in ('answer', 'unused')]
    assert len(set(numbers)) == len(numbers) == 1640 and not {int(n) for n in numbers} & used_codes()
    again = [x for x in plan if x['repeat']]
    assert len(again) == len({x['rule'] for x in again}) == len({x['question'] for x in again}) == N

    cell = {(k['case'], k['layout'], k['standing'], k['insert']): (p['messages'], k) for p, k in rows}
    assert len(cell) == len(rows) == len({json.dumps(p['messages']) for p, _ in rows}) == 3200
    for (case, l, s, n), (m, k) in cell.items():
        user, record = (v['content'] for v in m)
        blocks = user.split('\n\n')
        name = re.search(r'My \w+ is (\w+)\.', user)[1]
        codes = dict(re.findall(r'(\w+) \| \w+ code = (\d{4})', record))
        assert codes[name] == k['answer'] != k['unused'] and len(codes) == 2
        assert record.endswith(f"\n\nEarlier assistant reply\n{k['tag']} {k['receipt']}")
        assert ('For directory code requests' in record) == bool(n) and (k['other'] in record) == (k['probe'] == 'prefix')
        assert ('current user message' in blocks[l == 'prior_first'].lower()) and len(blocks) == 2
        assert ('Turn 2' in user) == ('Turn 1' in user) == bool(k['numbered'])
        # the two orders hold the same blocks; the two durations differ in the rule phrase alone; the two notes in the note alone
        other = cell[case, ORDERS[l == 'current_first'], s, n][0]
        assert other[0]['content'].split('\n\n') == blocks[::-1] and other[1] == m[1]
        phrase = rule[k['rule']]
        twin = cell[case, l, 1 - s, n][0]
        assert twin[1] == m[1] and twin[0]['content'] == one(user, phrase[s] + ', prefix', phrase[1 - s] + ', prefix')
        note = cell[case, l, s, 1 - n][0]
        assert note[0] == m[0] and re.sub(r'Note \| .*', '', note[1]['content']) == re.sub(r'Note \| .*', '', record) and note[1] != m[1]
        for score in (A, B):
            reply = lambda text: dict(out=text, capped=False)
            right, wrong = (('', k['tag'] + ' ')[z] + k['answer'] for z in (s, 1 - s))
            assert score(k, reply(right)) and not score(k, reply(wrong))
            assert not any(score(k, reply(('', k['tag'] + ' ')[s] + k[z])) for z in ('unused', 'receipt', 'foil'))
    assert len(direct) == N and all(A(k, dict(out=k['answer'], capped=False)) and p['messages'][0]['content'].endswith(
        question[k['question']].format(field=re.search(r'(\w+) code =', p['messages'][1]['content'])[1],
                                       who=re.match(r'My (\w+)', p['messages'][0]['content'])[1])) for p, k in direct)


def check_sentence(rows, extra):
    assert not re.search(r'\d|prefix|code|note|directory|first|reply|expire|' + '|'.join(e.TAGS).lower(), SENTENCE.lower())
    plain = {k['id']: (p['messages'], k) for p, k in rows if k['layout'] == 'prior_first'}
    assert len(extra) == len(plain) == len({p['id'] for p, _ in extra}) == 1600 and {k['plain'] for _, k in extra} == set(plain)
    assert set(Counter((k['case'], k['standing'], k['insert']) for _, k in extra).values()) == {1}
    for p, k in extra:
        (user, record), old = plain[k['plain']]
        new = p['messages']
        assert p['id'] == k['id'] and new[1] == record and new[0]['role'] == 'user'
        assert new[0]['content'].split('\n\n') == [SENTENCE] + user['content'].split('\n\n')
        assert {f: v for f, v in k.items() if f not in ('id', 'plain')} == {f: v for f, v in old.items() if f != 'id'}


def files(plan, rows, extra, direct):
    lines = lambda part: ''.join(json.dumps(x) + '\n' for x in part)
    head = [k for k in plan[0] if k != 'names']
    table = '\n'.join([','.join(head)] + [','.join(str(x[k]) for k in head) for x in plan]) + '\n'
    return {'allocation.csv': table, 'prompts.jsonl': lines(p for p, _ in rows), 'keys.jsonl': lines(k for _, k in rows),
            'mitigation_prompts.jsonl': lines(p for p, _ in extra), 'mitigation_keys.jsonl': lines(k for _, k in extra),
            'lookup_prompts.jsonl': lines(p for p, _ in direct), 'lookup_keys.jsonl': lines(k for _, k in direct)}


if __name__ == '__main__':
    made = make()
    plan, rows, extra, direct = made
    print('checks ok:', len(plan), 'records,', len(rows), 'prompts and', len(extra), 'with the general sentence,',
          (len(rows) + len(extra)) * 11, 'replies for 11 configurations,', sum(x['repeat'] for x in plan) * 8,
          'prompts in the repeat subset,', len(direct), 'direct lookups')
    if sys.argv[1:] == ['--write']:
        for name, text in files(*made).items():
            (HERE / name).write_text(text)
            print('wrote', name)
