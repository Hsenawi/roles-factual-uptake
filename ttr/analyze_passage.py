"""Amendment 19: H1 and H2 with the note inside a search-result passage (P) against the original sentence (W0), same
items and seats (tool, input). Holm across the two seats within outcome and arm; passage-robust = same verdict.
Usage: python ttr/analyze_passage.py PAIR     Self-test: --selftest
"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from analyze_wording import PAIRS, boot, holm, prep

SEATS = ["tool", "input"]
OUT = (("correct_uptake", "correct", "unknown"), ("wrong_adopt", "wrong", "known"))


def analyse(frames, base, defs, seed=0):
    rng = np.random.default_rng(seed)
    rows, verdict = [], {}
    for w, df in frames.items():
        verdict[w] = {}
        for outcome, content, stratum in OUT:
            sub = df[(df.content == content) & (df.stratum == stratum)]
            for d in defs:
                res = []
                for seat in SEATS:
                    s = sub[sub.seat == seat].pivot(index="key", columns="arm", values="adopt")[[base, d]].dropna()
                    est, lo, hi, p = boot(s[d].values - s[base].values, rng)
                    res.append(dict(format=w, outcome=outcome, arm=d, seat=seat, n=len(s), rate_B=s[base].mean(), rate_D=s[d].mean(), diff=est, lo=lo, hi=hi, p=p))
                for r, pa in zip(res, holm(np.array([r["p"] for r in res]))):
                    r["p_holm"] = pa
                rows += res
                verdict[w].setdefault(d, {})["H1" if outcome == "correct_uptake" else "H2"] = bool(all(r["diff"] < 0 and r["p_holm"] < 0.05 for r in res))
    robust = {d: {h: verdict["p0"][d][h] == verdict["w0"][d][h] for h in ("H1", "H2")} for d in defs}
    dd = []
    for outcome, content, stratum in OUT:
        for d in defs:
            for seat in SEATS:
                def piv(df):
                    s = df[(df.content == content) & (df.stratum == stratum) & (df.seat == seat)].pivot(index="key", columns="arm", values="adopt")
                    return s[d] - s[base]
                j = pd.concat([piv(frames["w0"]), piv(frames["p0"])], axis=1, keys=["w0", "p0"]).dropna()
                est, lo, hi, p = boot(j["p0"].values - j["w0"].values, rng)
                dd.append(dict(outcome=outcome, arm=d, seat=seat, n=len(j), dd=est, lo=lo, hi=hi, p=p))
    return pd.DataFrame(rows), verdict, robust, pd.DataFrame(dd)


def load(pair):
    c = PAIRS[pair]
    keys = {f"{it['ds']}:{it['id']}" for it in json.loads(Path(f"outputs/wording/selection_{pair}.json").read_text())["items"]}
    arms = [c["base"]] + c["defs"]
    w0 = prep(pd.concat([pd.read_json(Path(c["main"], f"{a}.jsonl"), lines=True) for a in arms]))
    w0 = w0[w0.key.isin(keys) & w0.seat.isin(SEATS)]
    p0 = prep(pd.concat([pd.read_json(Path(f"outputs/passage_{pair}_v2", f"{a}_p0.jsonl"), lines=True).assign(arm=a) for a in arms]))
    for name, x in (("w0", w0), ("p0", p0)):
        n = x.groupby("arm").size(); assert (n == 1800).all(), (name, n.to_dict())
    return {"w0": w0, "p0": p0}, c


def selftest():
    rng = np.random.default_rng(5)
    def fake(shift):
        r = []
        for i in range(300):
            for st, cs in (("known", ["wrong"]), ("unknown", ["wrong", "correct"])):
                for ct in cs:
                    for seat in SEATS:
                        p = 0.9 if ct == "correct" else 0.4
                        r.append(dict(arm="B", key=f"{st}{i}", seat=seat, content=ct, stratum=st, adopt=float(rng.random() < p)))
                        r.append(dict(arm="D", key=f"{st}{i}", seat=seat, content=ct, stratum=st, adopt=float(rng.random() < p + shift)))
        return pd.DataFrame(r)
    t, v, r, dd = analyse({"w0": fake(-0.3), "p0": fake(0.0)}, "B", ["D"])
    assert v["w0"]["D"]["H1"] and not v["p0"]["D"]["H1"] and not r["D"]["H1"], v
    print("selftest ok")


def main():
    if sys.argv[1] == "--selftest":
        return selftest()
    pair = sys.argv[1]
    f, c = load(pair)
    t, v, r, dd = analyse(f, c["base"], c["defs"])
    t.to_csv(f"outputs/wording/passage_{pair}.csv", index=False); dd.to_csv(f"outputs/wording/passage_{pair}_vs_w0.csv", index=False)
    Path(f"outputs/wording/passage_{pair}.json").write_text(json.dumps(dict(verdicts=v, passage_robust=r), indent=1))
    for col in ("rate_B", "rate_D", "diff", "lo", "hi"):
        t[col] = (100 * t[col]).round(1)
    print(t.round({"p": 4, "p_holm": 4}).to_string(index=False)); print(json.dumps(dict(verdicts=v, passage_robust=r), indent=1))


if __name__ == "__main__":
    main()
