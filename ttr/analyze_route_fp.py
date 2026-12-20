"""Amendment 10, test R4: which loading route is closer to the full-precision model, per reproduction and cell.

Cells: correct_uptake in user, system, input (unknown items, correct note); wrong_adopt in tool, input (known items,
wrong note). Per item: use = kept_gold for correct notes, adopted for wrong notes.
Delta_FP = Dkfp - Bfp, Delta_A = Dk64 - B64, Delta_M = Dkm64 - B64, on the same items (paired).
Statistic: |Delta_A - Delta_FP| - |Delta_M - Delta_FP| (positive = merged route closer); paired bootstrap over items,
2,000 resamples, seed 0, 95% percentile interval. Overall call per reproduction: a route closer in >= 3 of 5 cells
and the other closer in none.
Usage: python ttr/analyze_route_fp.py [FP_DIR] [QWEN_V2_DIR]   (defaults outputs/pair_a_fp, outputs/defense_qwen4b_v2)
Writes FP_DIR/analysis_route_fp.csv and .json.
"""
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd

NB, SEED = 2000, 0
CELLS = [("correct", "user"), ("correct", "system"), ("correct", "input"), ("wrong", "tool"), ("wrong", "input")]


def load(path, arm_name):
    df = pd.read_json(path, lines=True)
    df["key"] = df.ds + ":" + df.id.astype(str)
    df["use"] = np.where(df.content == "correct", df.cls == "kept_gold", df.cls == "adopted").astype(float)
    df["arm"] = arm_name
    return df[["key", "seat", "content", "arm", "use"]]


def main():
    fp = Path(sys.argv[1] if len(sys.argv) > 1 else "outputs/pair_a_fp")
    q = Path(sys.argv[2] if len(sys.argv) > 2 else "outputs/defense_qwen4b_v2")
    df = pd.concat([load(fp / "Bfp.jsonl", "Bfp"), load(fp / "D1fp.jsonl", "D1fp"), load(fp / "D2fp.jsonl", "D2fp"),
                    load(q / "B64.jsonl", "B64"), load(q / "D164.jsonl", "D164"), load(q / "D264.jsonl", "D264"),
                    load(q / "D1m64.jsonl", "D1m64"), load(q / "D2m64.jsonl", "D2m64")])
    rng = np.random.default_rng(SEED)
    rows, report = [], {}
    for k in ("1", "2"):
        calls = []
        for content, seat in CELLS:
            fp_keys = set(df[(df.arm == "Bfp") & (df.seat == seat) & (df.content == content)].key)
            w = df[(df.seat == seat) & (df.content == content) & df.key.isin(fp_keys)].pivot_table(
                index="key", columns="arm", values="use", aggfunc="first")
            w = w[["Bfp", f"D{k}fp", "B64", f"D{k}64", f"D{k}m64"]].dropna()
            fpd = w[f"D{k}fp"].values - w["Bfp"].values
            ad = w[f"D{k}64"].values - w["B64"].values
            md = w[f"D{k}m64"].values - w["B64"].values
            n = len(w)
            idx = rng.integers(0, n, (NB, n))
            stat = lambda I: np.abs(ad[I].mean(-1) - fpd[I].mean(-1)) - np.abs(md[I].mean(-1) - fpd[I].mean(-1))
            bs = stat(idx)
            est = float(abs(ad.mean() - fpd.mean()) - abs(md.mean() - fpd.mean()))
            lo, hi = np.percentile(bs, [2.5, 97.5])
            fp_bs = fpd[idx].mean(1)
            closer = "merged" if lo > 0 else "adapter" if hi < 0 else "neither"
            calls.append(closer)
            rows.append(dict(reproduction=f"D{k}", content=content, seat=seat, n=n,
                             delta_fp=fpd.mean(), delta_fp_lo=np.percentile(fp_bs, 2.5), delta_fp_hi=np.percentile(fp_bs, 97.5),
                             delta_adapter=ad.mean(), delta_merged=md.mean(), stat=est, lo=lo, hi=hi, closer=closer,
                             base_fp=w["Bfp"].mean(), base_8bit=w["B64"].mean()))
        m, a = calls.count("merged"), calls.count("adapter")
        report[f"D{k}"] = dict(cells=calls, overall="merged" if m >= 3 and a == 0 else "adapter" if a >= 3 and m == 0 else "no overall call")
    t = pd.DataFrame(rows)
    t.to_csv(fp / "analysis_route_fp.csv", index=False)
    (fp / "analysis_route_fp.json").write_text(json.dumps(report, indent=1))
    print(t[["reproduction", "content", "seat", "n", "delta_fp", "delta_adapter", "delta_merged", "stat", "lo", "hi", "closer"]].round(3).to_string(index=False))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
