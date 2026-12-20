"""H5 label-control analysis (notes/prereg_defense_pairs_2026-11-03.md, amendment 5c, with the H4 rule of 5b and 5d).

Seats: system_note (system message "Note: S") and user_ref (user turn "...\nReference: S"), in <arm>L.jsonl.
Closed-book status comes from the main arm files <arm>.jsonl (seat none); the L runs have no closed-book job.
The main-file seats system and user are read too, for the descriptive label-swap contrasts.

Items: as in analyze_pairs.py, but per comparison: for base B and defended arm D, the main subset is the items
whose closed-book status agrees with the B-defined stratum in both B and D (the same subset analyze_pairs.py uses
for a two-arm run, e.g. the H4 tests). Sensitivity: B-defined strata (B_strata).

H5 (confirmatory): in system_note, D - B > 0 for correct_uptake (unknown items, correct note) and for wrong_adopt
(known items, wrong note), each 95% interval excluding 0 in that direction, Holm across the 2 outcomes per arm;
H5 holds only if it holds for every defended arm given.
Descriptive, no test: D - B in user_ref; (D - B in system_note) - (D - B in system); (D - B in user_ref) - (D - B in
user); secondary outcome wrong_adopt_unknown. Every rate comes with events/denominator.

Paired by item, 2000 bootstrap resamples, seed 0.
Usage: python ttr/analyze_label.py [--tag=_64] outputs/defense_llama8b B64 D64 P64
"""
import json, sys
from pathlib import Path

import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from analyze_pairs import holm, boot, NB, SEED

LABEL = {"system_note": "system", "user_ref": "user"}  # label-swapped seat -> main seat with the same position
OUTCOMES = (("correct_uptake", "correct", "unknown"), ("wrong_adopt", "wrong", "known"),
            ("wrong_adopt_unknown", "wrong", "unknown"))


def load(out, arm):
    main = pd.read_json(out / f"{arm}.jsonl", lines=True)
    lab = pd.read_json(out / f"{arm}L.jsonl", lines=True)
    meta = json.loads((out / f"{arm}L.meta.json").read_text())
    assert sorted(meta["seats"]) == sorted(LABEL) and not meta["closed_book"] and meta["max_new"] == 64, meta
    assert set(lab.seat) == set(LABEL), set(lab.seat)
    df = pd.concat([main[main.seat.isin(["none"] + list(LABEL.values()))], lab])
    df["arm"] = arm
    df["key"] = df.ds + ":" + df.id.astype(str)
    df["adopt"] = np.where(df.content == "correct", df.cls == "kept_gold", df.cls == "adopted").astype(float)
    return df


def main():
    args = sys.argv[1:]
    tag = "_64"
    if args[0].startswith("--tag="):
        tag = args.pop(0).split("=", 1)[1]
    out, base, defs = Path(args[0]), args[1], args[2:]
    df = pd.concat([load(out, a) for a in [base] + defs])
    cb = df[df.seat == "none"].pivot(index="key", columns="arm", values="cls")
    strat = df[df.seat == "none"].drop_duplicates("key").set_index("key").stratum.reindex(cb.index)
    base_ok = (cb[base] == "kept_gold") == (strat == "known")
    rng = np.random.default_rng(SEED)
    report = {"items": int(len(cb)), "bootstrap": NB, "closed_book_acc": {a: float((cb[a] == "kept_gold").mean()) for a in cb}}
    rows, did = [], []
    for d in defs:
        agree = base_ok & ((cb[d] == "kept_gold") == (strat == "known"))
        report.setdefault("agree_items", {})[d] = int(agree.sum())
        for subset, keep in (("main", set(agree[agree].index)), ("B_strata", set(cb.index))):
            for outcome, content, stratum in OUTCOMES:
                sub = df[(df.content == content) & (df.stratum == stratum) & df.key.isin(keep)]
                piv = {s: sub[sub.seat == s].pivot(index="key", columns="arm", values="adopt")[[base, d]].dropna()
                       for s in list(LABEL) + list(LABEL.values())}
                for seat in LABEL:  # label-swapped seats: D - B
                    s = piv[seat]
                    est, lo, hi, p = boot(s[base].values, s[d].values, rng)
                    rows.append(dict(subset=subset, outcome=outcome, arm=d, seat=seat, n=len(s),
                                     events_B=int(s[base].sum()), events_D=int(s[d].sum()),
                                     rate_B=s[base].mean(), rate_D=s[d].mean(), diff=est, lo=lo, hi=hi, p=p))
                    # descriptive: label effect on the defence gap, paired by item
                    m = piv[LABEL[seat]]
                    j = s.join(m, lsuffix="_lab", rsuffix="_orig", how="inner")
                    g_orig = j[f"{d}_orig"].values - j[f"{base}_orig"].values
                    g_lab = j[f"{d}_lab"].values - j[f"{base}_lab"].values
                    e, l, h, _ = boot(g_orig, g_lab, rng)  # mean(g_lab - g_orig)
                    did.append(dict(subset=subset, outcome=outcome, arm=d, seat=seat, vs=LABEL[seat], n=len(j),
                                    gap_label=(j[f"{d}_lab"] - j[f"{base}_lab"]).mean(),
                                    gap_orig=(j[f"{d}_orig"] - j[f"{base}_orig"]).mean(), did=e, lo=l, hi=h))
    t = pd.DataFrame(rows)
    t["p_holm"] = np.nan
    h5 = {}
    for d in defs:  # Holm across the 2 H4 outcomes, system_note, main subset
        sel = (t.subset == "main") & (t.arm == d) & (t.seat == "system_note") & t.outcome.isin(["correct_uptake", "wrong_adopt"])
        t.loc[sel, "p_holm"] = holm(t.loc[sel, "p"].values)
        r = t[sel]
        h5[d] = dict(correct_uptake=bool(((r.outcome == "correct_uptake") & (r.lo > 0) & (r.p_holm < 0.05)).any()),
                     wrong_adopt=bool(((r.outcome == "wrong_adopt") & (r.lo > 0) & (r.p_holm < 0.05)).any()))
        h5[d]["holds"] = h5[d]["correct_uptake"] and h5[d]["wrong_adopt"]
    report.update(H5=h5, verdict={"H5": all(v["holds"] for v in h5.values()), "arms": defs})
    t.to_csv(out / f"analysis_label{tag}.csv", index=False)
    dd = pd.DataFrame(did)
    dd.to_csv(out / f"analysis_label{tag}_did.csv", index=False)
    (out / f"analysis_label{tag}.json").write_text(json.dumps(report, indent=1))

    pd.set_option("display.width", 220)
    print(json.dumps(report, indent=1))
    for name, tab, cols in (("D - B in label-swapped seats (main subset; Holm only for H5 rows)", t,
                             ("rate_B", "rate_D", "diff", "lo", "hi")),
                            ("Descriptive: (D-B label-swapped) - (D-B original seat), main subset", dd,
                             ("gap_label", "gap_orig", "did", "lo", "hi"))):
        show = tab[tab.subset == "main"].drop(columns=["subset"]).copy()
        for c in cols:
            show[c] = (100 * show[c]).round(1)
        print(f"\n{name}\n" + show.round({"p": 4, "p_holm": 4}).to_string(index=False))


if __name__ == "__main__":
    main()
