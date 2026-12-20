"""Amendment 16d: input-role familiarity control. U = base input - base user2; K = defended input - base user2;
main = defended input - base input (same items); also defended user2 - base user2. Paired by item.
Input rows from the main 64-token runs (corrected scorer) on the drawn items; user2 rows from
outputs/familiar_<pair>_v2/<ARM>_u2.jsonl.
Usage: python ttr/analyze_familiar.py PAIR     Self-test: --selftest
"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from analyze_wording import PAIRS, boot, holm, prep

OUTCOMES = (("correct_uptake", "correct", "unknown"), ("wrong_adopt", "wrong", "known"))


def analyse(inp, u2, base, defs, seed=0):
    rng = np.random.default_rng(seed)
    def vec(df, arm, content, stratum):
        s = df[(df.arm == arm) & (df.content == content) & (df.stratum == stratum)]
        return s.set_index("key").adopt
    rows, verdict = [], {}
    for outcome, content, stratum in OUTCOMES:
        bi, bu = vec(inp, base, content, stratum), vec(u2, base, content, stratum)
        j = pd.concat([bi, bu], axis=1, keys=["a", "b"]).dropna()
        est, lo, hi, p = boot(j.a.values - j.b.values, rng)
        rows.append(dict(contrast="U", arm=base, outcome=outcome, n=len(j), x=j.b.mean(), y=j.a.mean(), diff=est, lo=lo, hi=hi, p=p))
    for d in defs:
        res = []
        for outcome, content, stratum in OUTCOMES:
            di, du = vec(inp, d, content, stratum), vec(u2, d, content, stratum)
            bi, bu = vec(inp, base, content, stratum), vec(u2, base, content, stratum)
            for name, y, x in (("K", di, bu), ("main", di, bi), ("user2", du, bu)):
                j = pd.concat([y, x], axis=1, keys=["y", "x"]).dropna()
                est, lo, hi, p = boot(j.y.values - j.x.values, rng)
                res.append(dict(contrast=name, arm=d, outcome=outcome, n=len(j), x=j.x.mean(), y=j.y.mean(), diff=est, lo=lo, hi=hi, p=p))
        for name in ("K", "main", "user2"):
            grp = [r for r in res if r["contrast"] == name]
            for r, pa in zip(grp, holm(np.array([r["p"] for r in grp]))):
                r["p_holm"] = pa
        sig = lambda name, outcome: next(r for r in res if r["contrast"] == name and r["outcome"] == outcome)
        verdict[d] = {h: bool(all(sig(n, o)["diff"] < 0 and sig(n, o)["p_holm"] < 0.05 for n in ("K", "main")))
                      for h, o in (("H1_input_robust", "correct_uptake"), ("H2_input_robust", "wrong_adopt"))}
        verdict[d].update({f"main_{h}": bool(sig("main", o)["diff"] < 0 and sig("main", o)["p_holm"] < 0.05)
                           for h, o in (("H1_input", "correct_uptake"), ("H2_input", "wrong_adopt"))})
        rows += res
    return pd.DataFrame(rows), verdict


def selftest():
    rng = np.random.default_rng(2)
    def fake(seat_shift):
        r = []
        for i in range(300):
            for st, contents in (("known", ["wrong"]), ("unknown", ["wrong", "correct"])):
                for c in contents:
                    for arm in ("B", "D"):
                        p = (0.8 if c == "correct" else 0.3) + seat_shift.get((arm, c), 0)
                        r.append(dict(arm=arm, key=f"{st}{i}", content=c, stratum=st, adopt=float(rng.random() < p)))
        return pd.DataFrame(r)
    # base reads input like user2; defended loses correct uptake in input only -> robust
    t, v = analyse(fake({("D", "correct"): -0.4}), fake({}), "B", ["D"])
    assert v["D"]["H1_input_robust"] and not v["D"]["H2_input_robust"], v
    # base reads input far worse than user2 (unfamiliar) and the defended equals base in input -> main fails
    t, v = analyse(fake({("B", "correct"): -0.4, ("D", "correct"): -0.4}), fake({}), "B", ["D"])
    u = t[(t.contrast == "U") & (t.outcome == "correct_uptake")].iloc[0]
    assert u["diff"] < -0.3 and not v["D"]["H1_input_robust"] and not v["D"]["main_H1_input"], (u, v)
    print("selftest ok")


def main():
    if sys.argv[1] == "--selftest":
        return selftest()
    pair = sys.argv[1]; c = PAIRS[pair]
    sel = json.loads(Path(f"outputs/wording/selection_{pair}.json").read_text())["items"]
    keys = {f"{it['ds']}:{it['id']}" for it in sel}
    arms = [c["base"]] + c["defs"]
    inp = prep(pd.concat([pd.read_json(Path(c["main"], f"{a}.jsonl"), lines=True) for a in arms]))
    inp = inp[inp.key.isin(keys) & (inp.seat == "input")]
    u2 = prep(pd.concat([pd.read_json(Path(f"outputs/familiar_{pair}_v2", f"{a}_u2.jsonl"), lines=True).assign(arm=a) for a in arms]))
    for name, df in (("input", inp), ("user2", u2)):
        n = df.groupby("arm").size(); assert (n == 900).all(), (name, n.to_dict())
    t, v = analyse(inp, u2, c["base"], c["defs"])
    t.to_csv(f"outputs/wording/familiar_{pair}.csv", index=False)
    Path(f"outputs/wording/familiar_{pair}.json").write_text(json.dumps(v, indent=1))
    show = t.copy()
    for col in ("x", "y", "diff", "lo", "hi"):
        show[col] = (100 * show[col]).round(1)
    print(show.round({"p": 4, "p_holm": 4}).to_string(index=False)); print(json.dumps(v, indent=1))


if __name__ == "__main__":
    main()
