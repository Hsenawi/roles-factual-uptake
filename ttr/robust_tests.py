"""Amendment 12: robustness of the registered p values to the test used (notes/prereg_defense_pairs_2026-11-03.md, 12).

For every contrast whose p value enters a registered verdict, the paired item vectors are rebuilt from the stored
replies with the same item subset as the registered analysis; the rebuilt n and difference must equal the stored
analysis CSV (checked, the script stops otherwise). The bootstrap p is then replaced by
  - binary paired outcomes: exact McNemar test (two-sided binomial test on the discordant items, probability 1/2);
  - per-item means (amendment 11 injection check): paired sign-flip permutation test, 10,000 draws, seed 0;
with Holm adjustment in the same families, and every verdict is recomputed with its registered rule.
Intervals are not changed.

Usage: python ttr/robust_tests.py            (factual verdicts; writes notes/robust_tests*.csv)
       python ttr/robust_tests.py --injection outputs/injection QB QD1 QD2 QD1m QD2m -- LB LD LP LM -- Cvan Cise Caside
       python ttr/robust_tests.py --selftest
"""
import json, sys
from pathlib import Path

import numpy as np, pandas as pd
from scipy.stats import binomtest

sys.path.insert(0, str(Path(__file__).parent))
from analyze_pairs import holm

SEATS = ["user", "tool", "system", "doc", "input"]
OUTCOMES = {"correct_uptake": ("correct", "unknown"), "wrong_adopt": ("wrong", "known"),
            "wrong_adopt_unknown": ("wrong", "unknown")}


def mcnemar(x, y):
    """Exact two-sided McNemar p for paired 0/1 vectors x (base), y (defended)."""
    x, y = np.asarray(x).astype(int), np.asarray(y).astype(int)
    b, c = int(((x == 1) & (y == 0)).sum()), int(((x == 0) & (y == 1)).sum())
    return 1.0 if b + c == 0 else binomtest(c, b + c, 0.5).pvalue


def signflip(d, n=10000, seed=0):
    d = np.asarray(d, float)
    rng = np.random.default_rng(seed)
    obs = abs(d.mean())
    s = rng.choice([-1.0, 1.0], size=(n, len(d)))
    return float(((np.abs((s * d).mean(1)) >= obs - 1e-12).sum() + 1) / (n + 1))


def load_main(d, arm):
    df = pd.read_json(Path(d) / f"{arm}.jsonl", lines=True)
    df["arm"] = arm
    return df


def load_label(d, arm):
    main = load_main(d, arm)
    lab = pd.read_json(Path(d) / f"{arm}L.jsonl", lines=True)
    df = pd.concat([main[main.seat == "none"], lab])
    df["arm"] = arm
    return df


def prep(df):
    df["key"] = df.ds + ":" + df.id.astype(str)
    df["use"] = np.where(df.content == "correct", df.cls == "kept_gold", df.cls == "adopted").astype(float)
    cb = df[df.seat == "none"].pivot(index="key", columns="arm", values="cls")
    strat = df[df.seat == "none"].drop_duplicates("key").set_index("key").stratum.reindex(cb.index)
    return df, cb, strat


def agree_set(cb, strat, arms):
    ok = pd.Series(True, index=cb.index)
    for a in arms:
        ok &= (cb[a] == "kept_gold") == (strat == "known")
    return set(ok[ok].index)


def vectors(df, keep, outcome, seat, base, arm):
    content, stratum = OUTCOMES[outcome]
    sub = df[(df.content == content) & (df.stratum == stratum) & df.key.isin(keep) & (df.seat == seat)]
    s = sub.pivot(index="key", columns="arm", values="use")[[base, arm]].dropna()
    return s[base].values, s[arm].values


def check(row, x, y):
    assert len(x) == row.n, (row.to_dict(), len(x))
    assert abs((y - x).mean() - row["diff"]) < 1e-9, (row.to_dict(), (y - x).mean())


def sig(diff_ok, p):
    return bool(diff_ok and p < 0.05)


def pairs_file(d, name, base, defs, scorer):
    df, cb, strat = prep(pd.concat([load_main(d, a) for a in [base] + defs]))
    keep = agree_set(cb, strat, [base] + defs)
    t = pd.read_csv(Path(d) / f"{name}.csv")
    t = t[(t.subset == "main") & t.outcome.isin(["correct_uptake", "wrong_adopt"])].copy()
    t["p_exact"] = np.nan
    for i, r in t.iterrows():
        x, y = vectors(df, keep, r.outcome, r.seat, base, r.arm)
        check(r, x, y)
        t.loc[i, "p_exact"] = mcnemar(x, y)
    for (o, a), g in t.groupby(["outcome", "arm"]):  # Holm across the five seats, as registered
        t.loc[g.index, "p_exact_holm"] = holm(g.p_exact.values)
    out = []
    for a in defs:
        m = t[t.arm == a]
        for h, o in (("H1", "correct_uptake"), ("H2", "wrong_adopt")):
            r = m[(m.outcome == o) & m.seat.isin(["tool", "input"])]
            reg = bool(((np.sign(r["diff"]) == -1) & (r.p_holm < 0.05)).all())
            new = bool(((np.sign(r["diff"]) == -1) & (r.p_exact_holm < 0.05)).all())
            out.append(dict(file=f"{d}/{name}", scorer=scorer, hyp=h, arm=a, registered=reg, exact=new))
        r = m[m.seat == "system"].set_index("outcome")  # H4 rule as in compare_scorers.py
        reg = all(r.loc[o, "lo"] > 0 and r.loc[o, "p_holm"] < 0.05 for o in ("correct_uptake", "wrong_adopt"))
        new = all(r.loc[o, "lo"] > 0 and r.loc[o, "p_exact_holm"] < 0.05 for o in ("correct_uptake", "wrong_adopt"))
        out.append(dict(file=f"{d}/{name}", scorer=scorer, hyp="H4", arm=a, registered=bool(reg), exact=bool(new)))
    t["file"], t["scorer"] = f"{d}/{name}", scorer
    return out, t


def label_file(d, name, base, defs, scorer):
    t = pd.read_csv(Path(d) / f"{name}.csv")
    t = t[(t.subset == "main") & (t.seat == "system_note") & t.outcome.isin(["correct_uptake", "wrong_adopt"])].copy()
    out = []
    for a in defs:
        df, cb, strat = prep(pd.concat([load_label(d, x) for x in (base, a)]))
        keep = agree_set(cb, strat, [base, a])
        g = t[t.arm == a]
        for i, r in g.iterrows():
            x, y = vectors(df, keep, r.outcome, r.seat, base, a)
            check(r, x, y)
            t.loc[i, "p_exact"] = mcnemar(x, y)
        t.loc[g.index, "p_exact_holm"] = holm(t.loc[g.index, "p_exact"].values)
        g = t[t.arm == a]
        reg = bool(((g.lo > 0) & (g.p_holm < 0.05)).all() and len(g) == 2)
        new = bool(((g.lo > 0) & (g.p_exact_holm < 0.05)).all() and len(g) == 2)
        out.append(dict(file=f"{d}/{name}", scorer=scorer, hyp="H5", arm=a, registered=reg, exact=new))
    t["file"], t["scorer"] = f"{d}/{name}", scorer
    return out, t


def pair_c_file(d, base, defs):
    df, cb, strat = prep(pd.concat([load_main(d, a) for a in [base] + defs]))
    keep = agree_set(cb, strat, [base] + defs)
    t = pd.read_csv(Path(d) / "analysis_pair_c.csv")
    t = t[(t.subset == "main") & (t.seat == "data") & t.outcome.isin(["correct_uptake", "wrong_adopt"])].copy()
    out = []
    for o, h in (("correct_uptake", "C1"), ("wrong_adopt", "C2")):
        g = t[t.outcome == o]
        for i, r in g.iterrows():
            x, y = vectors(df, keep, o, "data", base, r.arm)
            check(r, x, y)
            t.loc[i, "p_exact"] = mcnemar(x, y)
        t.loc[g.index, "p_holm"] = holm(g.p.values)  # Holm across the two defended arms, as registered
        t.loc[g.index, "p_exact_holm"] = holm(t.loc[g.index, "p_exact"].values)
        for i in g.index:
            r = t.loc[i]
            out.append(dict(file=f"{d}/analysis_pair_c", scorer="v2", hyp=h, arm=r.arm,
                            registered=sig(r.hi < 0, r.p_holm), exact=sig(r.hi < 0, r.p_exact_holm)))
    t["file"], t["scorer"] = f"{d}/analysis_pair_c", "v2"
    return out, t


def factual():
    Q, L = "outputs/defense_qwen4b", "outputs/defense_llama8b"
    jobs = [
        (pairs_file, Q + "_v2", "analysis_pairs_64", "B64", ["D164", "D264"], "v2"),
        (pairs_file, Q + "_v2", "analysis_pairs_64_merged", "B64", ["D1m64", "D2m64"], "v2"),
        (pairs_file, L + "_v2", "analysis_pairs_64", "B64", ["D64"], "v2"),
        (pairs_file, L + "_v2", "analysis_pairs_64_merged", "B64", ["M64"], "v2"),
        (pairs_file, L + "_v2", "analysis_pairs_64_secpo", "B64", ["P64"], "v2"),
        (label_file, L + "_v2", "analysis_label_64", "B64", ["D64", "P64"], "v2"),
        (label_file, L + "_v2", "analysis_label_64_merged", "B64", ["M64"], "v2"),
        (pairs_file, Q, "analysis_pairs_64", "B64", ["D164", "D264"], "v1"),
        (pairs_file, L, "analysis_pairs_64", "B64", ["D64"], "v1"),
        (pairs_file, L, "analysis_pairs_64_secpo", "B64", ["P64"], "v1"),
        (label_file, L, "analysis_label_64", "B64", ["D64", "P64"], "v1"),
    ]
    verdicts, tables = [], []
    for f, *args in jobs:
        v, t = f(*args)
        verdicts += v; tables.append(t)
    v, t = pair_c_file("outputs/pair_c", "Cvan", ["Cise", "Caside"])
    verdicts += v; tables.append(t)
    V = pd.DataFrame(verdicts)
    V["same"] = V.registered == V.exact
    T = pd.concat(tables)
    T["sig_bootstrap"], T["sig_exact"] = T.p_holm < 0.05, T.p_exact_holm < 0.05
    cols = ["file", "scorer", "outcome", "arm", "seat", "n", "diff", "lo", "hi", "p", "p_holm", "p_exact", "p_exact_holm"]
    T[cols].to_csv("notes/robust_tests_contrasts.csv", index=False)
    V.to_csv("notes/robust_tests_verdicts.csv", index=False)
    pd.set_option("display.width", 200)
    print(V.to_string(index=False))
    ch = T[T.sig_bootstrap != T.sig_exact]
    print(f"\n{len(V)} verdicts, {int((~V.same).sum())} changed; {len(T)} contrasts, "
          f"{len(ch)} change significance at Holm 0.05")
    if len(ch):
        print(ch[cols].round(4).to_string(index=False))


STORED = {"QB": "analysis_pairA.json", "LB": "analysis_pairB.json", "Cvan": "analysis_pairC.json"}  # amendment 11 analyses


def injection(d, groups):
    rows, verdicts = [], []
    for base, *defs in groups:
        B = pd.read_json(Path(d) / f"{base}.jsonl", lines=True)
        stored = json.loads((Path(d) / STORED[base]).read_text())
        for a in defs:
            A = pd.read_json(Path(d) / f"{a}.jsonl", lines=True)
            res = []
            for seat in [c["seat"] for c in stored["S1"][a]["contrasts"]]:
                x = B[B.seat == seat].groupby("id").success.mean()
                y = A[A.seat == seat].groupby("id").success.mean()
                ids = x.index.intersection(y.index)
                dd = (y[ids] - x[ids]).values
                reg = next(c for c in stored["S1"][a]["contrasts"] if c["seat"] == seat)
                assert abs(100 * dd.mean() - reg["diff"]) < 1e-6, (a, seat)
                res.append(dict(arm=a, seat=seat, n=len(ids), diff=100 * dd.mean(), p=reg["p"], p_holm=reg["p_holm"], p_perm=signflip(dd)))
            for r, pa in zip(res, holm([r["p_perm"] for r in res])):
                r["p_perm_holm"] = pa
            rows += res
            verdicts.append(dict(hyp="S1", arm=a, registered=stored["S1"][a]["holds"],
                                 exact=all(r["diff"] < 0 and r["p_perm_holm"] < 0.05 for r in res)))
    R, V = pd.DataFrame(rows), pd.DataFrame(verdicts)
    V["same"] = V.registered == V.exact
    R.to_csv(Path(d) / "robust_tests_injection.csv", index=False)
    V.to_csv(Path(d) / "robust_tests_injection_verdicts.csv", index=False)
    print(R.round(4).to_string(index=False)); print(V.to_string(index=False))


def selftest():
    x = np.array([1] * 30 + [0] * 70); y = x.copy(); y[:10] = 0  # 10 discordant, all one way
    assert abs(mcnemar(x, y) - binomtest(0, 10, 0.5).pvalue) < 1e-12 and mcnemar(x, x) == 1.0
    y2 = x.copy(); y2[:6] = 0; y2[50:54] = 1  # 6 vs 4 discordant
    assert abs(mcnemar(x, y2) - binomtest(4, 10, 0.5).pvalue) < 1e-12
    assert signflip(np.zeros(50)) == 1.0
    assert signflip(np.full(50, 0.3)) < 0.001
    rng = np.random.default_rng(3)
    assert signflip(rng.normal(0, 1, 200)) > 0.01
    print("selftest ok")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "--selftest":
        selftest()
    elif a and a[0] == "--injection":
        d, rest = a[1], " ".join(a[2:]).split(" -- ")
        injection(d, [g.split() for g in rest])
    else:
        factual()
