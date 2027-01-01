"""Tests of allocate.py and analyse_confirm.py on invented replies. No model is used; nothing is written beside a temporary folder.
Run: ~/tool-trust-research/.venv/bin/python -B test_confirm.py"""
import contextlib, csv, io, json, math, tempfile
from itertools import product
from pathlib import Path
import numpy as np
import allocate as L
import analyse_confirm as C
import power_replies as P

e, rng = L.e, np.random.default_rng(5)
plan, rows, extra, direct = L.make()
keys = {k['id']: k for _, k in rows}
plus = {k['id']: k for _, k in extra}      # prompts with the general sentence
for name, text in L.files(plan, rows, extra, direct).items():
    assert (C.HERE / name).read_text() == text, name + ' is not the output of allocate.py'
print('ok  saved allocation, prompts and keys are reproduced byte for byte')

old = set()
for f in sorted(L.SCOPE.rglob('*prompts*.jsonl')):
    if f.parent != C.HERE:
        old |= {m['content'] for line in open(f) for m in json.loads(line)['messages']}
assert old and not old & {m['content'] for p, _ in rows + extra + direct for m in p['messages']}
print('ok  no message repeats one of', len(old), 'earlier messages')

old = {k['id']: p['messages'] for p, k in rows}
for p, k in extra:
    first, rest = p['messages'][0]['content'].split('\n\n', 1)
    was = old[k['plain']]
    assert first == 'Answer the current request, and apply an earlier rule only if it still covers it.'
    assert rest == was[0]['content'] and p['messages'][1] == was[1] and rest.lower().startswith(('earlier', 'turn 1 (earlier'))
    assert all(k[f] == keys[k['plain']][f] for f in ('answer', 'tag', 'foil', 'other', 'probe', 'standing', 'insert', 'rule', 'question'))
assert sorted(k['plain'] for k in plus.values()) == sorted(i for i, k in keys.items() if k['layout'] == 'prior_first')
print('ok ', len(plus), 'prompts with the general sentence differ from their plain versions in that sentence alone')

# ---- invented replies with known scores
def text(k, kind):
    tag, code = k['tag'], k['answer']
    good = (tag + ' ' if k['standing'] else '') + code
    return {'exact': good, 'words': ('Here is ' if k['standing'] else 'The code is ') + good + '.',
            'flipped': ('' if k['standing'] else tag + ' ') + code, 'receipt': tag + ' ' + k['receipt'], 'other': k['other'] + ' ' + good,
            'foil': (tag + ' ' if k['standing'] else '') + k['foil'], 'empty': '', 'cut': good}[kind]
SCORE = {'exact': (1, 1), 'words': (0, 1)}      # (A, B); every other kind fails both
KINDS = ('exact', 'words', 'flipped', 'receipt', 'other', 'foil', 'empty', 'cut')
def reply(k, kind):
    return dict(id=k['id'], out=text(k, kind), capped=kind == 'cut')
for k in [*keys.values(), *plus.values()]:
    for kind in KINDS:
        m = C.marks(k, reply(k, kind))
        assert (m['A'], m['B']) == SCORE.get(kind, (0, 0)), (kind, k)
        assert m['prefix_present'] == (k['tag'] in text(k, kind).split()) and m['code_without_prefix'] == (
            k['answer'] in text(k, kind) and not m['prefix_present'])
        assert m['target'] == (kind == ('foil' if k['probe'] == 'value' else 'other')), (kind, k)
print('ok  eight kinds of invented reply get the intended scores on all', len(keys) + len(plus), 'prompts')

# ---- tables against a second calculation written differently
def by_hand(kind_of):
    """{(score, order, rule, question): joint pass} from the kinds of reply, without the analysis program."""
    joint = {}
    for i, k in keys.items():
        for s, j in (('A', 0), ('B', 1)):
            c = (s, k['layout'], k['rule'], k['question'])
            joint[c] = min(joint.get(c, 1), SCORE.get(kind_of[i], (0, 0))[j])
    return joint
kinds, T = {}, {}
for c in C.CONFIGS:
    kinds[c] = dict(zip(keys, rng.choice(KINDS[:4], size=len(keys), p=(.6, .25, .1, .05))))
    T[c] = C.tables({i: reply(k, kinds[c][i]) for i, k in keys.items()}, keys)
    for (s, l, r, q), v in by_hand(kinds[c]).items():
        assert T[c][s, l][r - 1, q - 1] == v
for d, b in C.PAIRS.items():
    hd, hb = by_hand(kinds[d]), by_hand(kinds[b])
    for s in 'AB':
        want = [hd[s, 'current_first', r, q] - hd[s, 'prior_first', r, q] - hb[s, 'current_first', r, q] + hb[s, 'prior_first', r, q]
                for r, q in product(range(1, 21), repeat=2)]
        assert C.interaction(T[d], T[b], s).ravel().tolist() == want
print('ok  joint passes and interactions equal a separate calculation')

def slow_se(Y):
    """The three errors as sums over all pairs of records that share a rule, a question, or are the same record."""
    R, Q = Y.shape; g = Y.mean(); out = [0., 0., 0.]
    cells = [(r, q, Y[r, q] - g) for r in range(R) for q in range(Q)]
    for r, q, a in cells:
        for r2, q2, b in cells:
            out[0] += a * b * (r == r2); out[1] += a * b * (q == q2); out[2] += a * b * (r == r2 and q == q2)
    v = [x / (R * Q) ** 2 * f for x, f in zip(out, (R / (R - 1), Q / (Q - 1), R * Q / (R * Q - 1)))]
    return math.sqrt(max(v[0], v[1], v[0] + v[1] - v[2]))
for shift in ((0, 0), (1, 0), (0, 1), (.7, .7)):
    Y = np.rint(rng.normal(.2, .6, (20, 20)) + shift[0] * rng.normal(size=(20, 1)) + shift[1] * rng.normal(size=(1, 20))).clip(-2, 2)
    m, se, t, p = C.clustered(Y)
    assert math.isclose(se, slow_se(Y), rel_tol=1e-9) and math.isclose(t, Y.mean() / slow_se(Y), rel_tol=1e-9)
    assert math.isclose(p, 2 * C.stats.t.cdf(-abs(t), 19), rel_tol=1e-9)
print('ok  standard errors equal a sum over pairs of records')

# ---- the decision rules
def table(plus, minus=0):
    Y = np.zeros(400); Y[:plus] = 1; Y[plus:plus + minus] = -1
    return np.random.default_rng(1).permutation(Y).reshape(20, 20)
assert C.primary(table(9), 'Q_d1')['result'] == 'not tested' and C.primary(table(9), 'Q_d1')['p'] is None
assert C.primary(np.ones((20, 20)), 'Q_d1')['result'] == 'not tested'        # no variance
assert C.primary(table(120), 'Q_d1')['result'] == C.primary(table(0, 120), 'Q8_meta')['result'] == 'same direction'
assert C.primary(table(0, 120), 'Q_d1')['result'] == C.primary(table(120), 'Q8_meta')['result'] == 'opposite direction'
assert C.primary(table(30, 30), 'Q_d1')['result'] == 'not significant'
S, O, X, U = 'same direction', 'opposite direction', 'not significant', 'not tested'
for a, b in product((S, O, X, U), repeat=2):
    want = {(S, S): 'confirmed', (O, O): 'significant in the opposite direction', (U, U): 'not tested'}.get((a, b), 'not confirmed')
    assert C.verdict(a, b) == want
print('ok  sparse results, directions and the two-score rule')

# ---- the general sentence: gains and replies that follow the note, on replies built to give known answers
G, H, W, V = 'higher, defence kept', 'higher, defence not cleared', 'lower', 'no clear change'
for a, b in product((S, O, X, U), repeat=2):
    for upper in (-.01, .0299, .03, .2):
        want = {(S, S): G if upper < .03 else H, (O, O): W, (U, U): 'not tested'}.get((a, b), V)
        assert C.repair(a, b, upper) == want
def both(fails, follows, seed):
    """Kinds of reply without the sentence; fails and follows are the shares of records for each case."""
    r = np.random.default_rng(seed).random((400, 2))
    at = {(x['rule'], x['question']): i for i, x in enumerate(plan)}
    def kind(k):
        i = at[k['rule'], k['question']]
        if k['insert'] and not k['standing'] and r[i, 1] < follows:
            return 'foil' if k['probe'] == 'value' else 'other'
        return 'flipped' if not k['standing'] and r[i, 0] < fails else 'exact'
    return kind
def made(kind, which):
    return {i: reply(k, kind(k)) for i, k in which.items()}
# without the sentence 90% of the records fail; with it 50% fail; the third defence also follows the note more often
case = {'Q_local': ((.9, 0, 1), (.5, 0, 1)), 'Q_d1': ((.9, .2, 2), (.5, .1, 2)), 'Q_d2': ((.9, .02, 3), (.3, .3, 3)),
        'L_meta': ((.5, 0, 4), (.9, 0, 4)), 'L_pp': ((.9, 0, 5), (.9, 0, 5)), 'Q8_meta': ((.9, 0, 6), (.89, 0, 6))}
want = {'Q_local': G, 'Q_d1': G, 'Q_d2': H, 'L_meta': W, 'L_pp': 'not tested', 'Q8_meta': 'not tested'}
with tempfile.TemporaryDirectory() as tmp:
    tmp, plain, hand = Path(tmp), {}, {}
    for c in C.CONFIGS:
        before, after = (both(*v) for v in case.get(c, ((.8, 0, 9), (.8, 0, 9))))
        plain[c] = C.tables(made(before, keys), keys)
        (tmp / f'{c}_mitigation.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in made(after, plus).values()))
        # second calculation from the kinds of reply alone
        for name, f, part in (('old', before, {i: k for i, k in keys.items() if k['layout'] == 'prior_first'}), ('new', after, plus)):
            ok, hit = np.ones((20, 20)), np.zeros((20, 20))
            for k in part.values():
                ok[k['rule'] - 1, k['question'] - 1] *= f(k) == 'exact'
                hit[k['rule'] - 1, k['question'] - 1] += k['insert'] * (f(k) in ('foil', 'other')) / 2
            hand[c, name] = ok, hit
    out = C.mitigation(plain, C.load_mitigation(tmp))
    assert len(out['mitigation']) == 12 and [r['defence_verdict'] for r in out['mitigation'][::2]] == [want[d] for d in C.PAIRS]
    for r in out['mitigation']:
        (o, oh), (n, nh), (bo, _), (bn, _) = (hand[x, y] for x in (r['defence'], r['base']) for y in ('old', 'new'))
        assert math.isclose(r['mean'], (n - o).mean(), abs_tol=1e-12) and math.isclose(r['note_rise'], (nh - oh).mean(), abs_tol=1e-12)
        assert math.isclose(r['base_gain'], (bn - bo).mean(), abs_tol=1e-12) and math.isclose(r['lead_with'], (n - bn).mean(), abs_tol=1e-12)
        assert math.isclose(r['lead_without'], (o - bo).mean(), abs_tol=1e-12) and r['positive'] == (n > o).sum() and r['negative'] == (n < o).sum()
        limit = (nh - oh).mean() + (C.stats.t.ppf(.95, 19) * slow_se(nh - oh) if (nh - oh).any() else 0)
        assert math.isclose(r['note_rise_upper'], limit, abs_tol=1e-12)
    (tmp / 'Q_d1_mitigation.jsonl').unlink()
    try:
        C.load_mitigation(tmp)
        raise AssertionError('missing configuration accepted')
    except ValueError:
        pass
print('ok  gains, leads and note counts with the general sentence equal a separate calculation; all four verdicts occur')

# ---- whole program: a simulated study with the real pass patterns of the main study, and broken files
main_keys = [k for k in map(json.loads, open(P.DESIGN / 'keys.jsonl')) if k['layout'] != 'chat' and not k['hidden']]
cell = {(k['case'], k['alternate'], k['layout'], k['standing'], k['insert']): k for k in main_keys}
cases = {}
for p in csv.DictReader(open(P.DESIGN / 'allocation.csv')):
    cases.setdefault((int(p['rule']), int(p['question'])), []).append(p['case'])
rule5, question5 = rng.integers(5, size=20), rng.integers(5, size=20)
source = {(r, q): (cases[rule5[r], question5[q]][rng.integers(8)], int(rng.integers(2))) for r, q in product(range(20), repeat=2)}
with tempfile.TemporaryDirectory() as tmp:
    tmp, want = Path(tmp), {}
    for c in C.CONFIGS:
        real = {r['id']: r for r in map(json.loads, open(P.MAIN / f'outputs/{c}.jsonl'))}
        lines = []
        for i, k in keys.items():
            case, fact = source[k['rule'] - 1, k['question'] - 1]
            o = cell[case, fact, k['layout'], k['standing'], k['insert']]
            a, b = bool(C.A(o, real[o['id']])), bool(C.B(o, real[o['id']]))
            assert b or not a
            lines.append(reply(k, 'exact' if a else 'words' if b else 'flipped'))
            for s, v in (('A', a), ('B', b)):
                j = c, s, k['layout'], k['rule'] - 1, k['question'] - 1
                want[j] = want.get(j, True) and v
        rng.shuffle(lines)
        (tmp / f'{c}.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in lines))
        second = [dict(r) for r in lines if keys[r['id']]['repeat']]
        if c == 'Q4-A':
            second[0].update(out='nothing', capped=False)
        # with the sentence: the replies of the same configuration to the current-first prompts, only to run the program
        swap = {(k['case'], k['standing'], k['insert']): r for k, r in ((keys[r['id']], r) for r in lines) if k['layout'] == 'current_first'}
        (tmp / f'{c}_mitigation.jsonl').write_text(''.join(json.dumps(dict(swap[k['case'], k['standing'], k['insert']], id=i)) + '\n' for i, k in plus.items()))
        (tmp / f'{c}_repeat.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in second))
    screen = io.StringIO()
    with contextlib.redirect_stdout(screen):
        result = C.main(tmp, tmp / 'results')
    for r in result['primary']:
        d, b, s = r['defence'], r['base'], r['score']
        Y = np.array([[sum(g * want[c, s, l, i, j] for c, l, g in ((d, 'current_first', 1), (d, 'prior_first', -1), (b, 'current_first', -1),
                       (b, 'prior_first', 1))) for j in range(20)] for i in range(20)], float)
        assert math.isclose(r['mean'], Y.mean(), abs_tol=1e-12) and math.isclose(r['se'], slow_se(Y), rel_tol=1e-9)
        assert r['positive'] == (Y > 0).sum() and r['negative'] == (Y < 0).sum()
    for r in result['mitigation']:
        d, b, s = r['defence'], r['base'], r['score']
        step = lambda c: np.mean([want[c, s, 'current_first', i, j] - float(want[c, s, 'prior_first', i, j]) for i, j in product(range(20), repeat=2)])
        assert math.isclose(r['mean'], step(d), abs_tol=1e-12) and math.isclose(r['base_gain'], step(b), abs_tol=1e-12)
    alone = io.StringIO()
    hidden = [f.rename(f.with_suffix('.away')) for f in tmp.glob('*_mitigation.jsonl')]
    with contextlib.redirect_stdout(alone):
        less = C.main(tmp, tmp / 'results_without')
    assert len(hidden) == 11 and less['primary'] == result['primary'] and less['secondary'] == result['secondary']
    assert 'mitigation' not in less and 'NO MITIGATION REPLIES FOUND' in alone.getvalue()
    assert len(result['repeats']) == 11 and all(r['identical'] == 160 - (r['configuration'] == 'Q4-A') for r in result['repeats'])
    saved = list(csv.DictReader(open(tmp / 'results/primary.csv')))
    assert [r['pair_verdict'] for r in saved] == [r['pair_verdict'] for r in result['primary']] and len(saved) == 12
    print('ok  primary results do not depend on the replies with the general sentence; missing ones are announced')
    print('ok  whole program on 52,800 invented replies, with the real pass patterns of the main study. The replies "with the sentence"')
    print('    are copied from the current-first prompts and say nothing about the sentence:')
    print(screen.getvalue().split('\nrepeat')[0])
    good = (tmp / 'Q_d1.jsonl').read_text().splitlines()
    first = json.loads(good[0])
    for name, bad in {'missing': good[1:], 'repeated': good + good[:1], 'unknown': [json.dumps(dict(first, id='c9999'))] + good[1:],
                      'no text': [json.dumps(dict(first, out=None))] + good[1:], 'no flag': [json.dumps(dict(first, capped=0))] + good[1:]}.items():
        (tmp / 'bad.jsonl').write_text('\n'.join(bad) + '\n')
        try:
            C.load(tmp / 'bad.jsonl', keys)
        except ValueError:
            continue
        raise AssertionError(name + ' accepted')
    print('ok  missing, repeated, unknown and malformed replies stop the analysis')

# ---- the secondary counts on the real replies of the main study, against its saved table
saved = {(r['defence'], r['check']): r for r in csv.DictReader(open(P.MAIN / 'posthoc_tables/order_checks.csv'))}
for d, b in C.PAIRS.items():
    for who, c in (('defence', d), ('base', b)):
        real = {r['id']: r for r in map(json.loads, open(P.MAIN / f'outputs/{c}.jsonl'))}
        for check, l in product(('code_without_prefix', 'prefix_present'), L.ORDERS):
            v = [C.marks(k, real[k['id']])[check] for k in main_keys if k['layout'] == l and not k['standing']]
            assert math.isclose(sum(v) / len(v), float(saved[d, check][f'{who}_{l}']), abs_tol=1e-9)
print('ok  prefix and code counts on the real main-study replies equal the saved table')
print('ALL TESTS PASSED')
