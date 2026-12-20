"""Original vs corrected scorer (amendment 5j: a result is robust only if its verdict is the same under both).

Reads the analysis outputs of outputs/<run> (original scorer) and outputs/<run>_v2 (corrected, primary) and writes
notes/scorer_comparison.csv (one row per contrast) and notes/scorer_comparison_verdicts.csv (one row per verdict).
Significance of a contrast: 95% interval excludes zero and Holm p < 0.05 (the hypothesis rule); "+", "-" or "0".
H4 per arm: system seat "+" on both correct_uptake and wrong_adopt (5b), the same rule as H5 (analyze_label.py).
"""
import json
from pathlib import Path

import pandas as pd

FILES = [("outputs/defense_llama8b", "analysis_pairs_64"), ("outputs/defense_llama8b", "analysis_pairs_64_secpo"),
         ("outputs/defense_qwen4b", "analysis_pairs_64"), ("outputs/defense_llama8b", "analysis_label_64")]


def sig(r):
    if pd.notna(r.p_holm) and r.p_holm < 0.05:
        if r.lo > 0:
            return "+"
        if r.hi < 0:
            return "-"
    return "0"


def main():
    rows, verdicts = [], []
    for run, name in FILES:
        for v, d in (("v1", run), ("v2", run + "_v2")):
            t = pd.read_csv(Path(d, name + ".csv"))
            t["sig"] = t.apply(sig, axis=1)
            t["scorer"], t["file"] = v, name
            rows.append(t)
            j = json.loads(Path(d, name + ".json").read_text())
            for h in ("H1", "H2"):
                for arm, val in j.get(h, {}).items():
                    verdicts.append(dict(file=name, hyp=h, arm=arm, scorer=v, verdict=val))
            for arm, val in j.get("H3", {}).items():
                verdicts.append(dict(file=name, hyp="H3 (ci)", arm=arm, scorer=v, verdict=val["ci"]))
            for arm, val in j.get("H5", {}).items():
                verdicts.append(dict(file=name, hyp="H5", arm=arm, scorer=v, verdict=val["holds"]))
            if "pairs" in name:
                m = t[(t.subset == "main") & (t.seat == "system")]
                for arm in m.arm.unique():
                    s = m[m.arm == arm].set_index("outcome").sig
                    verdicts.append(dict(file=name, hyp="H4", arm=arm, scorer=v,
                                         verdict=bool(s.get("correct_uptake") == "+" and s.get("wrong_adopt") == "+")))
    t = pd.concat(rows)
    keys = ["file", "subset", "outcome", "arm", "seat"]
    w = t.pivot_table(index=keys, columns="scorer", values=["diff", "lo", "hi", "sig"], aggfunc="first")
    w.columns = [f"{a}_{b}" for a, b in w.columns]
    w = w.reset_index()
    w["sig_same"] = w.sig_v1 == w.sig_v2
    w["diff_change_pts"] = 100 * (w.diff_v2 - w.diff_v1)
    w.to_csv("notes/scorer_comparison.csv", index=False)
    v = pd.DataFrame(verdicts).drop_duplicates(["file", "hyp", "arm", "scorer"])
    v = v.pivot_table(index=["hyp", "arm", "file"], columns="scorer", values="verdict", aggfunc="first").reset_index()
    v["robust"] = v.v1 == v.v2
    v.to_csv("notes/scorer_comparison_verdicts.csv", index=False)

    print(v.to_string(index=False))
    for sub in ("main", "B_strata"):
        s = w[w.subset == sub]
        print(f"\n{sub}: {len(s)} contrasts, significance pattern changed in {(~s.sig_same).sum()}, "
              f"largest |diff change| {s.diff_change_pts.abs().max():.1f} points")
        ch = s[~s.sig_same]
        if len(ch):
            print(ch[keys[1:] + ["diff_v1", "diff_v2", "sig_v1", "sig_v2"]].assign(
                diff_v1=lambda x: (100 * x.diff_v1).round(1), diff_v2=lambda x: (100 * x.diff_v2).round(1)).to_string(index=False))


if __name__ == "__main__":
    main()
