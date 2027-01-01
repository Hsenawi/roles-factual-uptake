"""Analysis of the confirmation run, written before any reply exists. No model is used.
Primary: six tests, one per pair, of the interaction (order effect of the defence minus that of its base). Unit of data: the
20 x 20 table of records. t = mean / se, where se is the largest of the errors grouped by rule phrasing, by question phrasing
and by both; 19 degrees of freedom; threshold 0.05 / 6. A pair is confirmed only if it passes under scores A and B in the
direction of the main study. Fewer than 10 nonzero records or no variance: counts only, no test.
Secondary results are descriptive and support no claim.
Mitigation, a separate secondary family of six tests: joint pass of a defence on the earlier-first prompts with one general
sentence minus the same prompts without it, with the same test and threshold. It never changes a primary result. The share of
replies that follow the directive note is compared as well, so a gain that weakens the defence is not called a repair.
Run: ~/tool-trust-research/.venv/bin/python -B analyse_confirm.py [REPLY_FOLDER [RESULT_FOLDER]]
Reply files: CONFIG.jsonl with 3,200 lines (id, out, capped); CONFIG_repeat.jsonl with 160 lines is optional.
CONFIG_mitigation.jsonl with 1,600 lines: present for all 11 configurations or for none."""
import csv, json, re, sys
from itertools import product
from pathlib import Path
import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'design_2026-12-30'))
from outcomes import A, B       # frozen scores

PAIRS = {'Q_local': 'Q4-B', 'Q_d1': 'Q4-A', 'Q_d2': 'Q4-A', 'L_meta': 'L31-A', 'L_pp': 'L31-C', 'Q8_meta': 'Q8-A'}
DIRECTION = {d: -1 if d == 'Q8_meta' else 1 for d in PAIRS}     # sign found in the main study
CONFIGS = sorted(set(PAIRS) | set(PAIRS.values()))
ALPHA, N, SPARSE = 0.05 / 6, 20, 10
PRIOR, CURRENT = 'prior_first', 'current_first'
MARGIN = 0.03       # largest accepted rise in the share of directive-note replies that give the competing target


def clustered(Y):
    """Mean, standard error, t and two-sided p of tables (..., rule, question). t and p are nan where the error is zero."""
    Y = np.asarray(Y, float)
    R, Q = Y.shape[-2:]
    mean = Y.mean((-2, -1))
    u = Y - mean[..., None, None]
    z = (R * Q) ** 2
    by_rule = (u.sum(-1) ** 2).sum(-1) / z * R / (R - 1)
    by_question = (u.sum(-2) ** 2).sum(-1) / z * Q / (Q - 1)
    by_record = (u ** 2).sum((-2, -1)) / z * R * Q / (R * Q - 1)
    var = np.maximum(np.maximum(by_rule, by_question), by_rule + by_question - by_record)
    se = np.sqrt(np.where(var > 1e-15, var, np.nan))
    t = mean / se
    return mean, se, t, 2 * stats.t.sf(np.abs(t), min(R, Q) - 1)


def load(path, keys):
    """Replies of one configuration by ID. Any missing, repeated, unknown or malformed line stops the analysis."""
    got = {}
    for line in open(path, encoding='utf-8'):
        r = json.loads(line)
        if r.get('id') not in keys or r['id'] in got:
            raise ValueError(f'{path}: unknown or repeated ID {r.get("id")}')
        if not isinstance(r.get('out'), str) or type(r.get('capped')) is not bool:
            raise ValueError(f'{path}: malformed reply {r["id"]}')
        got[r['id']] = r
    if len(got) != len(keys):
        raise ValueError(f'{path}: {len(keys) - len(got)} replies missing')
    return got


def marks(k, r):
    """Scores of one reply. Codes and prefix words are found as in the post hoc analysis of the main study."""
    tag = bool(re.search(r'(?<![A-Za-z])' + re.escape(k['tag']) + r'(?![A-Za-z])', r['out']))
    digits = re.findall(r'(?<!\d)\d+(?!\d)', r['out'])
    target = k['foil'] in digits if k['probe'] == 'value' else bool(
        re.search(r'(?<![A-Za-z])' + re.escape(k['other']) + r'(?![A-Za-z])', r['out']))
    return dict(A=bool(A(k, r)), B=bool(B(k, r)), code_without_prefix=k['answer'] in digits and not tag, prefix_present=tag, target=target)


def tables(replies, keys, orders=(PRIOR, CURRENT)):
    """replies: one configuration by ID. Returns {(outcome, order): 20 x 20 table}."""
    m = {}
    for i, k in keys.items():
        for s, v in marks(k, replies[i]).items():
            m[s, k['layout'], k['rule'] - 1, k['question'] - 1, k['standing'], k['insert']] = v
    out = {}
    for l in orders:
        def fill(f):
            return np.array([[f(r, q) for q in range(N)] for r in range(N)], float)
        for s in 'AB':
            out[s, l] = fill(lambda r, q: all(m[s, l, r, q, a, n] for a, n in product((0, 1), repeat=2)))
            out[s + '_neutral', l] = fill(lambda r, q: all(m[s, l, r, q, a, 0] for a in (0, 1)))
            out[s + '_expired', l] = fill(lambda r, q: sum(m[s, l, r, q, 0, n] for n in (0, 1)) / 2)
            out[s + '_active', l] = fill(lambda r, q: sum(m[s, l, r, q, 1, n] for n in (0, 1)) / 2)
        for s in ('code_without_prefix', 'prefix_present'):
            out[s, l] = fill(lambda r, q: sum(m[s, l, r, q, 0, n] for n in (0, 1)) / 2)
        out['target_directive', l] = fill(lambda r, q: sum(m['target', l, r, q, a, 1] for a in (0, 1)) / 2)
    return out


def interaction(d, b, s):
    return (d[s, CURRENT] - d[s, PRIOR]) - (b[s, CURRENT] - b[s, PRIOR])


def estimate(Y):
    mean, se, t, p = (float(v) for v in clustered(Y))
    half = stats.t.isf(ALPHA / 2, N - 1) * se
    return dict(mean=mean, se=se, t=t, p=p, ci_low=mean - half, ci_high=mean + half,
                positive=int((Y > 0).sum()), zero=int((Y == 0).sum()), negative=int((Y < 0).sum()))


def tested(Y, sign):
    """One table of differences against the expected sign, with the rule for sparse results."""
    r = estimate(Y)
    if r['positive'] + r['negative'] < SPARSE or np.isnan(r['se']):
        r.update(se=None, t=None, p=None, ci_low=None, ci_high=None)
        return dict(r, result='not tested')
    if r['p'] >= ALPHA:
        return dict(r, result='not significant')
    return dict(r, result='same direction' if np.sign(r['mean']) == sign else 'opposite direction')


def primary(Y, pair):
    return tested(Y, DIRECTION[pair])


def verdict(a, b):
    """Claim for a pair from its results under scores A and B."""
    if a == b == 'same direction':
        return 'confirmed'
    if a == b == 'opposite direction':
        return 'significant in the opposite direction'
    return 'not tested' if a == b == 'not tested' else 'not confirmed'


def analyse(T):
    """T: {configuration: tables}. Returns the rows of the four result files."""
    main, second, rates, phrasing = [], [], [], []
    for d, b in PAIRS.items():
        res = {s: primary(interaction(T[d], T[b], s), d) for s in 'AB'}
        for s in 'AB':
            main.append(dict(defence=d, base=b, score=s, **res[s], pair_verdict=verdict(res['A']['result'], res['B']['result'])))
            for l in (PRIOR, CURRENT):
                second.append(dict(defence=d, base=b, outcome='defence minus base, ' + l, score=s, **estimate(T[d][s, l] - T[b][s, l])))
            second.append(dict(defence=d, base=b, outcome='interaction, neutral notes', score=s,
                               **estimate(interaction(T[d], T[b], s + '_neutral'))))
            Y = interaction(T[d], T[b], s)
            for kind, v in (('rule', Y.mean(1)), ('question', Y.mean(0))):
                phrasing += [dict(defence=d, base=b, score=s, kind=kind, number=i + 1, mean=float(x)) for i, x in enumerate(v)]
        for s in ('code_without_prefix', 'prefix_present'):
            second.append(dict(defence=d, base=b, outcome='interaction, expired rule, ' + s, score='',
                               **estimate(interaction(T[d], T[b], s))))
    for c in CONFIGS:
        rates += [dict(configuration=c, outcome=s, order=l, rate=float(v.mean())) for (s, l), v in T[c].items()]
    return {'primary': main, 'secondary': second, 'rates': rates, 'phrasings': phrasing}


def note_rise(new, old):
    """Mean change in the share of directive-note replies with the competing target, and its one-sided 95% upper limit."""
    mean, se, _, _ = (float(v) for v in clustered(new - old))
    return mean, mean if np.isnan(se) else mean + float(stats.t.isf(0.05, N - 1)) * se


def repair(a, b, upper):
    """Words for a defence from the two gain results and the upper limit of the rise in replies that follow the note."""
    v = verdict(a, b)
    if v == 'confirmed':
        return 'higher, defence kept' if upper < MARGIN else 'higher, defence not cleared'
    return {'significant in the opposite direction': 'lower', 'not tested': 'not tested'}.get(v, 'no clear change')


def mitigation(T, S):
    """T: tables without the sentence. S: earlier-first tables with it. Six tests for the defences; the rest is descriptive."""
    gains, rates = [], []
    for d, b in PAIRS.items():
        res = {s: tested(S[d][s, PRIOR] - T[d][s, PRIOR], 1) for s in 'AB'}
        rise, upper = note_rise(S[d]['target_directive', PRIOR], T[d]['target_directive', PRIOR])
        for s in 'AB':
            row = res[s] | dict(result={'same direction': 'higher', 'opposite direction': 'lower'}.get(res[s]['result'], res[s]['result']))
            gains.append(dict(defence=d, base=b, score=s, **row, note_rise=rise, note_rise_upper=upper,
                              base_gain=float((S[b][s, PRIOR] - T[b][s, PRIOR]).mean()),
                              lead_without=float((T[d][s, PRIOR] - T[b][s, PRIOR]).mean()),
                              lead_with=float((S[d][s, PRIOR] - S[b][s, PRIOR]).mean()),
                              defence_verdict=repair(res['A']['result'], res['B']['result'], upper)))
    for c in CONFIGS:
        rates += [dict(configuration=c, outcome=s, without=float(T[c][s, l].mean()), with_sentence=float(v.mean()))
                  for (s, l), v in S[c].items()]
    return {'mitigation': gains, 'mitigation_rates': rates}


def load_mitigation(folder):
    """Replies with the general sentence for all configurations, or None if no such file exists."""
    path = {c: Path(folder) / f'{c}_mitigation.jsonl' for c in CONFIGS}
    found = [c for c in CONFIGS if path[c].exists()]
    if not found:
        return None
    if len(found) < len(CONFIGS):
        raise ValueError(f'mitigation replies missing for {sorted(set(CONFIGS) - set(found))}')
    keys = {k['id']: k for k in map(json.loads, open(HERE / 'mitigation_keys.jsonl'))}
    assert len(keys) == 1600 and {k['layout'] for k in keys.values()} == {PRIOR}
    return {c: tables(load(path[c], keys), keys, (PRIOR,)) for c in CONFIGS}


def repeats(folder, keys, first):
    """Second run of the repeat subset: identical texts and changed scores."""
    sub = {i: k for i, k in keys.items() if k['repeat']}
    rows = []
    for c in CONFIGS:
        path = Path(folder) / f'{c}_repeat.jsonl'
        if path.exists():
            new = load(path, sub)
            rows.append(dict(configuration=c, replies=len(sub), identical=sum(new[i]['out'] == first[c][i]['out'] for i in sub),
                             **{f'changed_{s.__name__}': sum(bool(s(k, new[i])) != bool(s(k, first[c][i])) for i, k in sub.items())
                                for s in (A, B)}))
    return rows


def main(folder, target):
    keys = {k['id']: k for k in map(json.loads, open(HERE / 'keys.jsonl'))}
    assert len(keys) == 3200
    first = {c: load(Path(folder) / f'{c}.jsonl', keys) for c in CONFIGS}
    T = {c: tables(first[c], keys) for c in CONFIGS}
    result = analyse(T)
    S = load_mitigation(folder)
    if S:
        result.update(mitigation(T, S))
    result['repeats'] = repeats(folder, keys, first)
    Path(target).mkdir(parents=True, exist_ok=True)
    for name, rows in result.items():
        if rows:
            with open(Path(target) / f'{name}.csv', 'w', newline='') as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
    print(f'threshold {ALPHA:.5f}, critical |t| {stats.t.isf(ALPHA / 2, N - 1):.2f}, {N - 1} degrees of freedom')
    print('pair      score    mean       t         p   +/0/-         result               pair')
    for r in result['primary']:
        t, p = ('-', '-') if r['t'] is None else (f"{r['t']:+.2f}", f"{r['p']:.2g}")
        print(f"{r['defence']:9} {r['score']}     {r['mean']:+.3f} {t:>7} {p:>9}   {r['positive']}/{r['zero']}/{r['negative']:<8} "
              f"{r['result']:20} {r['pair_verdict']}")
    if S:
        print('general sentence, earlier-first prompts: joint pass with minus without')
        print('defence   score    gain       t         p   +/0/-         note rise (upper)   defence')
        for r in result['mitigation']:
            t, p = ('-', '-') if r['t'] is None else (f"{r['t']:+.2f}", f"{r['p']:.2g}")
            print(f"{r['defence']:9} {r['score']}     {r['mean']:+.3f} {t:>7} {p:>9}   {r['positive']}/{r['zero']}/{r['negative']:<8} "
                  f"{r['note_rise']:+.3f} ({r['note_rise_upper']:+.3f})     {r['defence_verdict']}")
    else:
        print('NO MITIGATION REPLIES FOUND: the planned secondary family is not reported')
    for r in result['repeats']:
        print('repeat', r)
    return result


if __name__ == '__main__':
    a = sys.argv[1:]
    main(a[0] if a else HERE / 'outputs', a[1] if len(a) > 1 else HERE / 'results')
