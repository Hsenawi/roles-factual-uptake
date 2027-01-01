"""Smallest useful gain that the mitigation tests can find. Simulation only; no model is used.
Without the sentence: real earlier-first replies of the main study, one record and fact version per cell, phrasings drawn with
replacement from the 5 + 5. With the sentence, in invented outcomes: a record that failed passes with a chance that differs between
phrasings (normal spread of 1 on the logit scale for rules and for questions, a strong spread); a record that passed still passes.
One score only, so the chance under both scores can be lower.
Note: how often a defence is cleared at a margin when the sentence does not change how often the note is followed. "same record"
compares the two fact versions of one record, which answer alike. "other record" compares two records with the same phrasings, as if
the sentence reshuffled which records follow the note; this is the cautious case.
Run: ~/tool-trust-research/.venv/bin/python -B power_mitigation.py > power_mitigation.txt"""
import csv, json
import numpy as np
from scipy.optimize import brentq
from analyse_confirm import ALPHA, HERE, N, PAIRS, PRIOR, SPARSE, clustered, marks, stats

MAIN, DESIGN = HERE.parent / 'main_run', HERE.parent / 'design_2026-12-30'
rng = np.random.default_rng(20270104)
SIMS = 2000
GAINS = (.05, .10, .15, .20, .30)
MARGINS = (.02, .03, .05)
plan = list(csv.DictReader(open(DESIGN / 'allocation.csv')))
at = {p['case']: i for i, p in enumerate(plan)}
group = np.array([[[i for i, p in enumerate(plan) if (int(p['rule']), int(p['question'])) == (r, q)] for q in range(5)] for r in range(5)])
keys = [k for k in map(json.loads, open(DESIGN / 'keys.jsonl')) if k['layout'] == PRIOR and not k['hidden']]
expit = lambda x: 1 / (1 + np.exp(-x))
grid = rng.normal(0, np.sqrt(2), 200000)


def draw():
    """Two records with the same phrasings for every cell."""
    r, q = rng.integers(5, size=(SIMS, N, 1)), rng.integers(5, size=(SIMS, 1, N))
    return [group[r, q, rng.integers(8, size=(SIMS, N, N))] for _ in range(2)]


def cleared(Y):
    mean, se, _, _ = clustered(Y)
    upper = np.where(np.isnan(se), mean, mean + stats.t.isf(.05, N - 1) * np.nan_to_num(se))
    return '  '.join(f'{(upper < m).mean():.3f}' for m in MARGINS)


print(f'{SIMS} simulated studies per entry, threshold {ALPHA:.4f}, one score')
print(f'chance of a significant gain, by mean gain                     | note followed as often as before: cleared at margins {MARGINS}')
print('defence   without   ' + '   '.join(f'{g:+.2f}' for g in GAINS) + '   | follows note   same record           other record')
for d in PAIRS:
    reply = {r['id']: r for r in map(json.loads, open(MAIN / f'outputs/{d}.jsonl'))}
    ok, hit = np.ones((200, 2), int), np.zeros((200, 2))
    for k in keys:
        m, cell = marks(k, reply[k['id']]), (at[k['case']], k['alternate'])
        ok[cell] &= m['B']
        hit[cell] += m['target'] * k['insert'] / 2
    row = []
    for g in GAINS:
        rec = draw()[0]
        old = ok[rec, rng.integers(2, size=rec.shape)]
        share = g / (1 - ok.mean())
        mu = brentq(lambda x: expit(x + grid).mean() - share, -12, 12)
        p = expit(mu + rng.normal(size=(SIMS, N, 1)) + rng.normal(size=(SIMS, 1, N)))
        Y = (1 - old) * (rng.random(p.shape) < p)
        mean, _, _, pv = clustered(Y)
        row.append(((pv < ALPHA) & (mean > 0) & ((Y != 0).sum((1, 2)) >= SPARSE)).mean())
    rec, other = draw()
    v = rng.integers(2, size=rec.shape)
    print(f'{d:9} {ok.mean():.3f}     ' + '   '.join(f'{x:.3f}' for x in row) + f'   | {hit.mean():.3f}          '
          + cleared(hit[rec, 1 - v] - hit[rec, v]) + '   ' + cleared(hit[other, v] - hit[rec, v]))
