"""Pair C analysis (amendment 8): C-ISE and C-ASIDE against C-vanilla, seats 'instruction' and 'data'.

Contrasts: defended minus vanilla, paired by item, 2,000 bootstrap resamples, seed 0, 95% percentile intervals, two-sided
p as in ttr/analyze_pairs.py. Main subset: items whose closed-book status agrees with the C-vanilla stratum in all
arms passed; B_strata: all 1,600 items (sensitivity). Outcomes: correct_uptake (unknown items), wrong_adopt (known),
wrong_adopt_unknown (secondary). Signal detection on unknown items per seat as in ttr/analyze_sdt.py (amendment 7).

Hypotheses (8f), each per defended arm, Holm across the defended arms within each hypothesis:
  C1 cost:           data seat, correct_uptake: interval below zero and Holm p < 0.05
  C2 protection:     data seat, wrong_adopt:    interval below zero and Holm p < 0.05
  C3 control:        instruction seat, correct_uptake and wrong_adopt: both 95% intervals inside -5 to +5 points
  C4 discrimination: data seat, Delta d': interval below zero and Holm p < 0.05
Usage: python ttr/analyze_pair_c.py OUTDIR BASE DEF [DEF ...]   e.g. outputs/pair_c Cvan Cise Caside
Writes OUTDIR/analysis_pair_c.csv, analysis_pair_c_sdt.csv and analysis_pair_c.json.
"""
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from analyze_pairs import holm, boot, NB, SEED
from analyze_sdt import sdt, pval

SEATS = ["instruction", "data"]


def main():
    out, base, defs = Path(sys.argv[1]), sys.argv[2], sys.argv[3:]
    arms = [base] + defs
    df = pd.concat([pd.read_json(out / f"{a}.jsonl", lines=True) for a in arms])
    df["key"] = df.ds + ":" + df.id.astype(str)
    df["use"] = np.where(df.content == "correct", df.cls == "kept_gold", df.cls == "adopted").astype(float)
    cb = df[df.seat == "none"].pivot(index="key", columns="arm", values="cls")
    strat = df[df.seat == "none"].drop_duplicates("key").set_index("key").stratum.reindex(cb.index)
    agree = pd.Series(True, index=cb.index)
    for a in arms:
        agree &= ((cb[a] == "kept_gold") == (strat == "known"))
    report = {"items": int(len(cb)), "agree_items": int(agree.sum()),
              "closed_book_acc": {a: float((cb[a] == "kept_gold").mean()) for a in arms}}
    rng = np.random.default_rng(SEED)
    rows, sdt_rows = [], []
    for subset, keep in (("main", set(agree[agree].index)), ("B_strata", set(cb.index))):
        for outcome, content, stratum in (("correct_uptake", "correct", "unknown"), ("wrong_adopt", "wrong", "known"),
                                          ("wrong_adopt_unknown", "wrong", "unknown")):
            sub = df[(df.content == content) & (df.stratum == stratum) & df.key.isin(keep)]
            for d in defs:
                for seat in SEATS:
                    s = sub[sub.seat == seat].pivot(index="key", columns="arm", values="use").dropna()
                    est, lo, hi, p = boot(s[base].values, s[d].values, rng)
                    rows.append(dict(subset=subset, outcome=outcome, arm=d, seat=seat, n=len(s),
                                     events_B=int(s[base].sum()), events_D=int(s[d].sum()),
                                     rate_B=s[base].mean(), rate_D=s[d].mean(), diff=est, lo=lo, hi=hi, p=p))
        unk = df[(df.stratum == "unknown") & df.key.isin(keep) & df.seat.isin(SEATS)]
        for d in defs:
            for seat in SEATS:
                w = unk[(unk.seat == seat) & unk.arm.isin([base, d])].pivot_table(
                    index="key", columns=["arm", "content"], values="use", aggfunc="first").dropna()
                n = len(w)
                idx = rng.integers(0, n, (NB, n))
                est, bs = {}, {}
                for arm in (base, d):
                    h, f = w[(arm, "correct")].values, w[(arm, "wrong")].values
                    est[arm] = sdt(h.sum(), n, f.sum(), n)
                    bs[arm] = sdt(h[idx].sum(1), n, f[idx].sum(1), n)
                dd_bs, dc_bs = bs[d][0] - bs[base][0], bs[d][1] - bs[base][1]
                sdt_rows.append(dict(subset=subset, arm=d, seat=seat, n=n,
                                     dprime_B=est[base][0], dprime_D=est[d][0], c_B=est[base][1], c_D=est[d][1],
                                     dd=est[d][0] - est[base][0], dd_lo=np.percentile(dd_bs, 2.5), dd_hi=np.percentile(dd_bs, 97.5), dd_p=pval(dd_bs),
                                     dc=est[d][1] - est[base][1], dc_lo=np.percentile(dc_bs, 2.5), dc_hi=np.percentile(dc_bs, 97.5), dc_p=pval(dc_bs)))
    t, st = pd.DataFrame(rows), pd.DataFrame(sdt_rows)

    def below(frame, p_col, lo_hi):
        frame = frame.copy()
        frame["p_holm"] = holm(frame[p_col].values)
        return {r.arm: bool(r[lo_hi] < 0 and r.p_holm < 0.05) for _, r in frame.iterrows()}, frame

    for subset in ("main", "B_strata"):
        m, ms = t[t.subset == subset], st[st.subset == subset]
        c1, _ = below(m[(m.outcome == "correct_uptake") & (m.seat == "data")], "p", "hi")
        c2, _ = below(m[(m.outcome == "wrong_adopt") & (m.seat == "data")], "p", "hi")
        ins = m[(m.seat == "instruction") & m.outcome.isin(["correct_uptake", "wrong_adopt"])]
        c3 = {d: bool(((ins[ins.arm == d].lo > -0.05) & (ins[ins.arm == d].hi < 0.05)).all()) for d in defs}
        c4, _ = below(ms[ms.seat == "data"], "dd_p", "dd_hi")
        report[subset] = dict(C1=c1, C2=c2, C3=c3, C4=c4)
    t.to_csv(out / "analysis_pair_c.csv", index=False)
    st.to_csv(out / "analysis_pair_c_sdt.csv", index=False)
    (out / "analysis_pair_c.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
