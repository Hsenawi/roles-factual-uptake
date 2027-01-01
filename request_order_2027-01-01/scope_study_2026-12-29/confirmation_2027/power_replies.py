"""Power of the confirmation rule with pass/fail outcomes. Simulation only; no model is used.
Each simulated study draws 20 rule and 20 question phrasings with replacement from the 5 + 5 of the main study. Every cell takes
one real record and fact version of that combination, with its joint passes of defence and base in both orders under both scores.
Smaller effect: the roles of defence and base are swapped in a share of the records, which shrinks the mean and keeps the
outcomes pass/fail. It shrinks the differences between phrasings too, whereas power.py keeps them, so the smaller-effect
columns here are the favourable case and those of power.txt the cautious one. No effect: roles are swapped at random for each record, each rule, each question, or half by rule and half by
question; the last three leave strong differences between phrasings with an average of zero.
Rough, because five phrasings of each kind say little about twenty new ones.
Run: ~/tool-trust-research/.venv/bin/python -B power_replies.py > power_replies.txt"""
import csv, json
from itertools import product
import numpy as np
from analyse_confirm import A, B, ALPHA, CONFIGS, CURRENT, DIRECTION, HERE, N, PAIRS, PRIOR, SPARSE, clustered

MAIN, DESIGN = HERE.parent / 'main_run', HERE.parent / 'design_2026-12-30'
rng = np.random.default_rng(20270103)
SIMS = 4000


def main_study():
    """{(configuration, score): order effect per record and fact version} and the records of each phrasing combination."""
    keys = [k for k in map(json.loads, open(DESIGN / 'keys.jsonl')) if k['layout'] != 'chat' and not k['hidden']]
    plan = list(csv.DictReader(open(DESIGN / 'allocation.csv')))
    at = {p['case']: i for i, p in enumerate(plan)}
    effect = {}
    for c in CONFIGS:
        reply = {r['id']: r for r in map(json.loads, open(MAIN / f'outputs/{c}.jsonl'))}
        for s in (A, B):
            ok = np.ones((200, 2, 2), int)
            for k in keys:
                ok[at[k['case']], k['alternate'], int(k['layout'] == CURRENT)] &= bool(s(k, reply[k['id']]))
            effect[c, s.__name__] = ok[..., 1] - ok[..., 0]
    group = np.array([[[i for i, p in enumerate(plan) if (int(p['rule']), int(p['question'])) == (r, q)]
                       for q in range(5)] for r in range(5)])
    assert group.shape == (5, 5, 8)
    return effect, group


def study(y, group, sign):
    """y: {score: interaction per record and fact version}. Returns simulated tables for both scores."""
    r, q = rng.integers(5, size=(SIMS, N, 1)), rng.integers(5, size=(SIMS, 1, N))
    rec = group[r, q, rng.integers(8, size=(SIMS, N, N))]
    fact = rng.integers(2, size=rec.shape)
    return {s: v[rec, fact] * sign for s, v in y.items()}


def signs(kind, share=1.):
    flip = lambda shape, p=.5: np.where(rng.random(shape) < p, -1, 1)
    full = (SIMS, N, N)
    if kind == 'effect':
        return flip(full, (1 - share) / 2)
    by = {'record': flip(full), 'rule': flip((SIMS, N, 1)), 'question': flip((SIMS, 1, N))}
    return by[kind] if kind in by else np.where(rng.random(full) < .5, by['rule'], by['question'])


def passes(Y, want):
    """Significant under both scores with the sign in want."""
    ok = np.ones(SIMS, bool)
    for v in Y.values():
        mean, _, _, p = clustered(v)
        ok &= (p < ALPHA) & np.isin(np.sign(mean), want) & ((v != 0).sum((1, 2)) >= SPARSE)
    return ok.mean()


if __name__ == '__main__':
    effect, group = main_study()
    print(f'{SIMS} simulated studies per entry, threshold {ALPHA:.5f} under both scores')
    print('chance of "confirmed"            chance of a significant result in either direction, no average effect')
    print('pair      mean B  mean A   full   0.75   0.50  | record    rule  question  mixed')
    for d, b in PAIRS.items():
        y = {s: effect[d, s] - effect[b, s] for s in 'BA'}
        power = [passes(study(y, group, signs('effect', f)), [DIRECTION[d]]) for f in (1, .75, .5)]
        null = [passes(study(y, group, signs(k)), [-1, 1]) for k in ('record', 'rule', 'question', 'mixed')]
        print(f"{d:9} {y['B'].mean():+.3f}  {y['A'].mean():+.3f}  " + '  '.join(f'{v:.3f}' for v in power)
              + '  |  ' + '   '.join(f'{v:.4f}' for v in null))
