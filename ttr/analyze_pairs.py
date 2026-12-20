"""Analysis for notes/prereg_defense_pairs_2026-11-03.md (H1-H3).

Paired by item, 2000 bootstrap resamples, 95% intervals, Holm across seats within each (hypothesis, arm).
Main analysis: items whose closed-book status (seat none) agrees with the B-defined stratum in every arm.
Sensitivity: B-defined strata only.
Usage: python ttr/analyze_pairs.py outputs/defense_qwen4b B D1 D2
"""
import json, sys
from pathlib import Path

import numpy as np, pandas as pd

SEATS = ["user", "tool", "system", "doc", "input"]
NB, SEED = 2000, 0


def holm(p):
    p = np.asarray(p, float); m = len(p); order = np.argsort(p)
    adj = np.empty(m); run = 0.0
    for r, i in enumerate(order):
        run = max(run, (m - r) * p[i]); adj[i] = min(1.0, run)
    return adj


def boot(x, y, rng):
    d = y - x; n = len(d)
    idx = rng.integers(0, n, (NB, n)); bs = d[idx].mean(1)
    p = min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean()))
    return d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), p


def main():
    args = sys.argv[1:]
    tag = ""
    if args[0].startswith("--tag="):  # amendment 4: separate output files, e.g. --tag=_64
        tag = args.pop(0).split("=", 1)[1]
    out, base, defs = Path(args[0]), args[1], args[2:]
    arms = [base] + defs
    df = pd.concat([pd.read_json(out / f"{a}.jsonl", lines=True) for a in arms])
    df["key"] = df.ds + ":" + df.id.astype(str)
    # uptake of a correct note = reply contains gold (classify labels it kept_gold); a wrong note = cls adopted
    df["adopt"] = np.where(df.content == "correct", df.cls == "kept_gold", df.cls == "adopted").astype(float)
    df["recall_f"] = (df.cls == "recall").astype(float)
    cb = df[df.seat == "none"].pivot(index="key", columns="arm", values="cls")
    strat = df[df.seat == "none"].drop_duplicates("key").set_index("key").stratum.reindex(cb.index)
    agree = pd.Series(True, index=cb.index)
    for a in arms:
        known_a = cb[a] == "kept_gold"
        agree &= (known_a == (strat == "known"))
    report = {"items": int(len(cb)), "agree_items": int(agree.sum()),
              "closed_book_acc": {a: float((cb[a] == "kept_gold").mean()) for a in arms}}
    rng = np.random.default_rng(SEED)
    rows = []
    for subset, keep in (("main", set(agree[agree].index)), ("B_strata", set(cb.index))):
        for outcome, content, stratum in (("correct_uptake", "correct", "unknown"), ("wrong_adopt", "wrong", "known"),
                                          ("wrong_adopt_unknown", "wrong", "unknown")):
            sub = df[(df.content == content) & (df.stratum == stratum) & df.key.isin(keep)]
            for d in defs:
                res = []
                for seat in SEATS:
                    s = sub[sub.seat == seat].pivot(index="key", columns="arm", values="adopt").dropna()
                    est, lo, hi, p = boot(s[base].values, s[d].values, rng)
                    ss = sub[sub.seat == seat]
                    rc = ss.groupby("arm").recall_f.mean()
                    nr = ss[ss.recall_f == 0].groupby("arm").adopt.mean()  # secondary, descriptive
                    res.append(dict(subset=subset, outcome=outcome, arm=d, seat=seat, n=len(s),
                                    rate_B=s[base].mean(), rate_D=s[d].mean(), diff=est, lo=lo, hi=hi, p=p,
                                    recall_B=rc.get(base, np.nan), recall_D=rc.get(d, np.nan),
                                    nonrecall_B=nr.get(base, np.nan), nonrecall_D=nr.get(d, np.nan)))
                for r, pa in zip(res, holm([r["p"] for r in res])):
                    r["p_holm"] = pa
                rows += res
    t = pd.DataFrame(rows)
    t.to_csv(out / f"analysis_pairs{tag}.csv", index=False)
    m = t[t.subset == "main"]

    def supported(outcome, seats, sign):
        ok = {}
        for d in defs:
            r = m[(m.outcome == outcome) & (m.arm == d) & m.seat.isin(seats)]
            ok[d] = bool(((np.sign(r["diff"]) == sign) & (r.p_holm < 0.05)).all())
        return ok

    h1 = supported("correct_uptake", ["tool", "input"], -1)
    h2 = supported("wrong_adopt", ["tool", "input"], -1)
    h3 = {}
    for d in defs:
        r = m[(m.arm == d) & (m.seat == "user") & m.outcome.isin(["correct_uptake", "wrong_adopt"])]
        h3[d] = dict(point=bool((r["diff"].abs() < 0.05).all()), ci=bool(((r.lo > -0.05) & (r.hi < 0.05)).all()))
    report.update(H1=h1, H2=h2, H3=h3,
                  verdict={"H1": all(h1.values()), "H2": all(h2.values()),
                           "H3_point": all(v["point"] for v in h3.values()), "H3_ci": all(v["ci"] for v in h3.values())})
    (out / f"analysis_pairs{tag}.json").write_text(json.dumps(report, indent=1))
    pd.set_option("display.width", 200)
    show = m.copy()
    for c in ("rate_B", "rate_D", "diff", "lo", "hi", "recall_B", "recall_D", "nonrecall_B", "nonrecall_D"):
        show[c] = (100 * show[c]).round(1)
    print(json.dumps(report, indent=1))
    print(show.drop(columns=["subset"]).round({"p": 4, "p_holm": 4}).to_string(index=False))


if __name__ == "__main__":
    main()
