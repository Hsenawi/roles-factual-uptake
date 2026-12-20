"""Amendment 18: system-seat gain across seven wordings (W0 main runs, W1-W2 amendment 15, W3-W6 amendment 18).
Per wording: defended minus base, bootstrap over items, Holm across the seven wordings within arm and outcome.
Pooled: per item, defended minus base averaged over wordings; bootstrap over items (all wordings of an item together).
Rule G: pooled gain > 0 with 95% interval excluding zero for both outcomes.
Usage: python ttr/analyze_family.py PAIR     Self-test: --selftest
"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from analyze_wording import PAIRS, boot, holm, prep

WORDS = ["w0", "w1", "w2", "w3", "w4", "w5", "w6"]
OUT = (("correct_uptake", "correct", "unknown"), ("wrong_adopt", "wrong", "known"))


def analyse(frames, base, defs, seed=0):
    rng = np.random.default_rng(seed)
    rows, pooled, rule = [], [], {}
    for d in defs:
        rule[d] = {}
        for outcome, content, stratum in OUT:
            diffs = {}
            res = []
            for w in WORDS:
                s = frames[w]
                s = s[(s.content == content) & (s.stratum == stratum)].pivot(index="key", columns="arm", values="adopt")[[base, d]].dropna()
                diffs[w] = s[d] - s[base]
                est, lo, hi, p = boot(diffs[w].values, rng)
                res.append(dict(arm=d, outcome=outcome, wording=w, n=len(s), rate_B=s[base].mean(), rate_D=s[d].mean(), diff=est, lo=lo, hi=hi, p=p))
            for r, pa in zip(res, holm(np.array([r["p"] for r in res]))):
                r["p_holm"] = pa
            rows += res
            M = pd.concat(diffs, axis=1).dropna()
            est, lo, hi, p = boot(M.mean(axis=1).values, rng)
            pooled.append(dict(arm=d, outcome=outcome, n=len(M), pooled=est, lo=lo, hi=hi, p=p,
                               n_pos=int(sum(r["diff"] > 0 for r in res)), n_sig_pos=int(sum(r["diff"] > 0 and r["p_holm"] < 0.05 for r in res))))
            rule[d][outcome] = bool(est > 0 and lo > 0)
        rule[d]["G"] = all(rule[d][o] for o, _, _ in OUT)
    return pd.DataFrame(rows), pd.DataFrame(pooled), rule


def load(pair):
    c = PAIRS[pair]
    keys = {f"{it['ds']}:{it['id']}" for it in json.loads(Path(f"outputs/wording/selection_{pair}.json").read_text())["items"]}
    arms = [c["base"]] + c["defs"]
    f = {}
    w0 = prep(pd.concat([pd.read_json(Path(c["main"], f"{a}.jsonl"), lines=True) for a in arms]))
    f["w0"] = w0[w0.key.isin(keys) & (w0.seat == "system")]
    for w in WORDS[1:]:
        d = f"outputs/wording_{pair}_v2" if w in ("w1", "w2") else f"outputs/family_{pair}_v2"
        x = prep(pd.concat([pd.read_json(Path(d, f"{a}_{w}.jsonl"), lines=True).assign(arm=a) for a in arms]))
        f[w] = x[x.seat == "system"]
    for w, x in f.items():
        n = x.groupby("arm").size(); assert (n == 900).all(), (w, n.to_dict())
    return f, c


def selftest():
    rng = np.random.default_rng(4)
    def fake(gain):
        r = []
        for i in range(300):
            for st, cs in (("known", ["wrong"]), ("unknown", ["wrong", "correct"])):
                for ct in cs:
                    p = 0.6 if ct == "correct" else 0.1
                    r.append(dict(arm="B", key=f"{st}{i}", content=ct, stratum=st, adopt=float(rng.random() < p)))
                    r.append(dict(arm="D", key=f"{st}{i}", content=ct, stratum=st, adopt=float(rng.random() < p + gain)))
        return pd.DataFrame(r)
    t, pl, rule = analyse({w: fake(0.08 if w in ("w0", "w1", "w3") else 0.02) for w in WORDS}, "B", ["D"])
    assert rule["D"]["G"], (pl, rule)
    t, pl, rule = analyse({w: fake(0.0) for w in WORDS}, "B", ["D"])
    assert not rule["D"]["G"]
    print("selftest ok")


def main():
    if sys.argv[1] == "--selftest":
        return selftest()
    pair = sys.argv[1]
    f, c = load(pair)
    t, pl, rule = analyse(f, c["base"], c["defs"])
    t.to_csv(f"outputs/wording/family_{pair}.csv", index=False); pl.to_csv(f"outputs/wording/family_{pair}_pooled.csv", index=False)
    Path(f"outputs/wording/family_{pair}.json").write_text(json.dumps(rule, indent=1))
    for col in ("rate_B", "rate_D", "diff", "lo", "hi"):
        t[col] = (100 * t[col]).round(1)
    for col in ("pooled", "lo", "hi"):
        pl[col] = (100 * pl[col]).round(1)
    print(t.round({"p": 4, "p_holm": 4}).to_string(index=False)); print(pl.round({"p": 4}).to_string(index=False)); print(json.dumps(rule, indent=1))


if __name__ == "__main__":
    main()
