"""Power and false-positive rate for the proposed confirmation run. Simulation only; no model is used.
Variance components come from the main study (5 rule x 5 question phrasings, 8 records each), so they are rough.
Test: t = mean / se, se = the largest of the two-way, rule-only and question-only clustered errors, df = smaller number of phrasings - 1.
Threshold 0.05 / 6. Run: ~/tool-trust-research/.venv/bin/python -B power.py > power.txt"""
import contextlib, io, sys
from pathlib import Path
import numpy as np
from scipy import stats
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'main_run'))
with contextlib.redirect_stdout(io.StringIO()):
    import posthoc_extra as X

ALPHA = 0.05 / 6
DESIGNS = (('5x5x8', 5, 5, 8), ('10x10x4', 10, 10, 4), ('20x20x1', 20, 20, 1), ('10x40x1', 10, 40, 1), ('25x25x1', 25, 25, 1))
rng = np.random.default_rng(20270101)


def single(c, x, l, s, f):
    """Joint pass of one fact version, as in the proposed run (the main study averaged two)."""
    return float(all(X.mark[c, x, l, f, a, n][s] for a in (0, 1) for n in (0, 1)))


def parts(d, b, s):
    """Mean and variance components (rule, question, combination, record), averaged over the two fact versions."""
    one = [parts_one(d, b, s, f) for f in (0, 1)]
    return sum(m for m, _ in one) / 2, [sum(v[i] for _, v in one) / 2 for i in range(4)]


def parts_one(d, b, s, f):
    Y = np.zeros((5, 5, 8)); seen = np.zeros((5, 5), int)
    ix = [{w: i for i, w in enumerate(sorted({p[j] for p in X.phr.values()}))} for j in (0, 1)]
    for x in X.cases:
        i, j = ix[0][X.phr[x][0]], ix[1][X.phr[x][1]]
        Y[i, j, seen[i, j]] = (single(d, x, X.ORD[1], s, f) - single(d, x, X.ORD[0], s, f)
                               - single(b, x, X.ORD[1], s, f) + single(b, x, X.ORD[0], s, f))
        seen[i, j] += 1
    g, r, q, c = Y.mean(), Y.mean((1, 2)), Y.mean((0, 2)), Y.mean(2)
    a = 40 * ((r - g) ** 2).sum() / 4; b_ = 40 * ((q - g) ** 2).sum() / 4
    ab = 8 * ((c - r[:, None] - q[None] + g) ** 2).sum() / 16; e = ((Y - c[:, :, None]) ** 2).sum() / 175
    return g, (max(0, (a - ab) / 40), max(0, (b_ - ab) / 40), max(0, (ab - e) / 8), e)


def rate(m, v, R, Q, n, N=4000):
    Y = (m + rng.normal(0, v[0] ** .5, (N, R, 1)) + rng.normal(0, v[1] ** .5, (N, 1, Q))
         + rng.normal(0, (v[2] + v[3] / n) ** .5, (N, R, Q)))
    g = Y.mean((1, 2)); u = Y - g[:, None, None]; z = (R * Q) ** 2
    a = (u.sum(2) ** 2).sum(1) / z * R / (R - 1); b = (u.sum(1) ** 2).sum(1) / z * Q / (Q - 1)
    ab = (u ** 2).sum((1, 2)) / z * R * Q / (R * Q - 1)
    se = np.sqrt(np.maximum(np.maximum(a, b), a + b - ab))
    return (np.abs(g / se) > stats.t.isf(ALPHA / 2, min(R, Q) - 1)).mean()


print(f'threshold {ALPHA:.5f}; designs are rule x question x records per combination')
print('pair      score  mean   size  ' + ''.join(f'{n:>9}' for n, *_ in DESIGNS))
for d, b in X.PAIRS.items():
    for s in 'BA':
        m, v = parts(d, b, s)
        for f in (1, .75, .5, 0):
            print(f'{d:9} {s}    {m:+.3f}  {f:4}  ' + ''.join(f'{rate(f * m, v, R, Q, n):9.3f}' for _, R, Q, n in DESIGNS))
