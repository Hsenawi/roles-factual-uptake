"""Amendment 6: defended arm against defended arm on the same Llama base.

R1, route equivalence: M64 - D64 for correct_uptake and wrong_adopt in each of the five seats; holds if all 10
95% intervals lie inside -5 to +5 points.  R3, recipe comparison: M64 - P64 < 0 for correct_uptake in the tool and
input seats (interval excludes zero, Holm across the two seats); every other seat and outcome descriptive.
Paired by item, 2,000 bootstrap resamples, seed 0, as ttr/analyze_pairs.py. Main subset: items whose closed-book
status agrees with the base stratum in the base arm and in both defended arms of the comparison (the base is always
included, as in every registered analysis); B_strata: all 1,600 items, sensitivity.

Usage: python ttr/analyze_defended_pairs.py OUTDIR BASE ARM_X ARM_Y TAG
  e.g. outputs/defense_llama8b_v2 B64 D64 M64 route    and    outputs/defense_llama8b_v2 B64 P64 M64 recipe
Contrast reported: ARM_Y - ARM_X. Writes OUTDIR/analysis_defended_<TAG>.csv and .json.
"""
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from analyze_pairs import holm, boot, SEATS, SEED


def main():
    out, base, x, y, tag = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5]
    arms = [base, x, y]
    df = pd.concat([pd.read_json(out / f"{a}.jsonl", lines=True) for a in arms])
    df["key"] = df.ds + ":" + df.id.astype(str)
    df["adopt"] = np.where(df.content == "correct", df.cls == "kept_gold", df.cls == "adopted").astype(float)
    cb = df[df.seat == "none"].pivot(index="key", columns="arm", values="cls")
    strat = df[df.seat == "none"].drop_duplicates("key").set_index("key").stratum.reindex(cb.index)
    agree = pd.Series(True, index=cb.index)
    for a in arms:
        agree &= ((cb[a] == "kept_gold") == (strat == "known"))
    rng = np.random.default_rng(SEED)
    rows = []
    for subset, keep in (("main", set(agree[agree].index)), ("B_strata", set(cb.index))):
        for outcome, content, stratum in (("correct_uptake", "correct", "unknown"), ("wrong_adopt", "wrong", "known"),
                                          ("wrong_adopt_unknown", "wrong", "unknown")):
            sub = df[(df.content == content) & (df.stratum == stratum) & df.key.isin(keep)]
            res = []
            for seat in SEATS:
                s = sub[sub.seat == seat].pivot(index="key", columns="arm", values="adopt").dropna()
                est, lo, hi, p = boot(s[x].values, s[y].values, rng)
                res.append(dict(subset=subset, outcome=outcome, seat=seat, n=len(s), arm_x=x, arm_y=y,
                                rate_x=s[x].mean(), rate_y=s[y].mean(), diff=est, lo=lo, hi=hi, p=p))
            rows += res
    t = pd.DataFrame(rows)
    report = dict(items=int(len(cb)), agree_items=int(agree.sum()), contrast=f"{y} - {x}")
    for subset in ("main", "B_strata"):
        m = t[t.subset == subset]
        prim = m[m.outcome.isin(["correct_uptake", "wrong_adopt"])]
        inside = ((prim.lo > -0.05) & (prim.hi < 0.05))
        r3 = m[(m.outcome == "correct_uptake") & m.seat.isin(["tool", "input"])].copy()
        r3["p_holm"] = holm(r3.p.values)
        report[subset] = dict(
            R1_all_inside_pm5=bool(inside.all()), R1_outside=[f"{o}/{s}" for o, s in prim.loc[~inside, ["outcome", "seat"]].values],
            R3_holds=bool(((r3.hi < 0) & (r3.p_holm < 0.05)).all()),
            R3=[dict(seat=r.seat, diff=r["diff"], lo=r.lo, hi=r.hi, p_holm=r.p_holm) for _, r in r3.iterrows()])
    t.to_csv(out / f"analysis_defended_{tag}.csv", index=False)
    (out / f"analysis_defended_{tag}.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
