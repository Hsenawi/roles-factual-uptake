"""Signal-detection analysis on unknown items (amendment 7, descriptive).

On unknown items each seat carries a correct note and a wrong note for the same item. Hit rate H = share of correct
notes whose reply gives the gold answer (kept_gold); false-alarm rate F = share of wrong notes whose reply adopts the
note (adopted). Re-calls count as not using the note. Log-linear correction: (k + 0.5) / (n + 1).
d' = z(H) - z(F);  c = -(z(H) + z(F)) / 2  (negative = more liberal).
Contrasts Delta d' and Delta c, defended minus base, paired bootstrap over unknown items (2,000 resamples, seed 0),
95% percentile intervals, two-sided p as in analyze_pairs.py, Holm across the seats of one run within arm and measure.
Subsets: main = items whose closed-book status agrees with the base stratum in every arm passed (registered rule);
B_strata = all base-unknown items. Set "all" = every reply; set "direct" = re-calls removed (descriptive).

Usage: python ttr/analyze_sdt.py [--tag=_64] [--label] OUTDIR BASE DEF [DEF ...]
  --label: use the label-control files <arm>L.jsonl (seats system_note, user_ref); closed-book status comes from
           the main files <arm>.jsonl, as in analyze_label.py.
Writes OUTDIR/analysis_sdt{tag}{_label}.csv
"""
import sys
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

NB, SEED = 2000, 0
MAIN_SEATS = ["user", "tool", "system", "doc", "input"]
LABEL_SEATS = ["system_note", "user_ref"]
Z = np.vectorize(NormalDist().inv_cdf)


def holm(p):
    p = np.asarray(p, float); m = len(p); order = np.argsort(p)
    adj = np.empty(m); run = 0.0
    for r, i in enumerate(order):
        run = max(run, (m - r) * p[i]); adj[i] = min(1.0, run)
    return adj


def sdt(hk, hn, fk, fn):
    """Corrected d' and c from hit and false-alarm counts (arrays allowed)."""
    zh, zf = Z((hk + 0.5) / (hn + 1)), Z((fk + 0.5) / (fn + 1))
    return zh - zf, -(zh + zf) / 2


def pval(bs):
    return min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean()))


def main():
    args = sys.argv[1:]
    tag, label = "", False
    while args and args[0].startswith("--"):
        a = args.pop(0)
        if a.startswith("--tag="):
            tag = a.split("=", 1)[1]
        elif a == "--label":
            label = True
        else:
            sys.exit(f"unknown option {a}")
    out, base, defs = Path(args[0]), args[1], args[2:]
    arms = [base] + defs
    main_df = pd.concat([pd.read_json(out / f"{a}.jsonl", lines=True) for a in arms])
    main_df["key"] = main_df.ds + ":" + main_df.id.astype(str)
    cb = main_df[main_df.seat == "none"].pivot(index="key", columns="arm", values="cls")
    strat = main_df[main_df.seat == "none"].drop_duplicates("key").set_index("key").stratum.reindex(cb.index)
    agree = pd.Series(True, index=cb.index)
    for a in arms:
        agree &= ((cb[a] == "kept_gold") == (strat == "known"))
    if label:
        df = pd.concat([pd.read_json(out / f"{a}L.jsonl", lines=True) for a in arms])
        df["key"] = df.ds + ":" + df.id.astype(str)
        df["arm"] = df.arm.str.replace(r"L$", "", regex=True)  # label files name their arm B64L, D64L, ...
        seats = LABEL_SEATS
    else:
        df, seats = main_df, MAIN_SEATS
    df = df[(df.stratum == "unknown") & df.seat.isin(seats)].copy()
    df["use"] = np.where(df.content == "correct", df.cls == "kept_gold", df.cls == "adopted").astype(float)
    df["direct"] = (df.cls != "recall").astype(float)

    rng = np.random.default_rng(SEED)
    rows = []
    for subset, keep in (("main", set(agree[agree].index)), ("B_strata", set(cb.index))):
        sub = df[df.key.isin(keep)]
        for d in defs:
            for rset in ("all", "direct"):
                res = []
                for seat in seats:
                    s = sub[(sub.seat == seat) & sub.arm.isin([base, d])]
                    w = s.pivot_table(index="key", columns=["arm", "content"], values=["use", "direct"], aggfunc="first").dropna()
                    n = len(w)
                    stats = {}
                    for arm in (base, d):
                        hit, fa = w[("use", arm, "correct")].values, w[("use", arm, "wrong")].values
                        if rset == "all":
                            mh, mf = np.ones(n), np.ones(n)
                        else:
                            mh, mf = w[("direct", arm, "correct")].values, w[("direct", arm, "wrong")].values
                        stats[arm] = (hit * mh, mh, fa * mf, mf)
                    idx = rng.integers(0, n, (NB, n))
                    est, boot = {}, {}
                    for arm, (hk, hn, fk, fn) in stats.items():
                        est[arm] = sdt(hk.sum(), hn.sum(), fk.sum(), fn.sum()) + (hk.sum() / max(hn.sum(), 1), fk.sum() / max(fn.sum(), 1), hn.sum(), fn.sum())
                        boot[arm] = sdt(hk[idx].sum(1), hn[idx].sum(1), fk[idx].sum(1), fn[idx].sum(1))
                    dd_bs, dc_bs = boot[d][0] - boot[base][0], boot[d][1] - boot[base][1]
                    eb, ed = est[base], est[d]
                    res.append(dict(subset=subset, set=rset, arm=d, seat=seat, n=n,
                                    H_B=eb[2], F_B=eb[3], H_D=ed[2], F_D=ed[3], nH_B=eb[4], nF_B=eb[5], nH_D=ed[4], nF_D=ed[5],
                                    dprime_B=eb[0], dprime_D=ed[0], c_B=eb[1], c_D=ed[1],
                                    dd=ed[0] - eb[0], dd_lo=np.percentile(dd_bs, 2.5), dd_hi=np.percentile(dd_bs, 97.5), dd_p=pval(dd_bs),
                                    dc=ed[1] - eb[1], dc_lo=np.percentile(dc_bs, 2.5), dc_hi=np.percentile(dc_bs, 97.5), dc_p=pval(dc_bs)))
                for key in ("dd", "dc"):
                    for r, pa in zip(res, holm([r[key + "_p"] for r in res])):
                        r[key + "_holm"] = pa
                rows += res
    t = pd.DataFrame(rows)
    f = out / f"analysis_sdt{tag}{'_label' if label else ''}.csv"
    t.to_csv(f, index=False)
    m = t[(t.subset == "main") & (t.set == "all")]
    for _, r in m.iterrows():
        print(f"{r.arm:5s} {r.seat:12s} n={r.n:4d}  d' {r.dprime_B:+.2f} -> {r.dprime_D:+.2f}  "
              f"dd {r.dd:+.2f} [{r.dd_lo:+.2f},{r.dd_hi:+.2f}] holm {r.dd_holm:.3f}   "
              f"c {r.c_B:+.2f} -> {r.c_D:+.2f}  dc {r.dc:+.2f} [{r.dc_lo:+.2f},{r.dc_hi:+.2f}] holm {r.dc_holm:.3f}")
    print("wrote", f)


if __name__ == "__main__":
    main()
