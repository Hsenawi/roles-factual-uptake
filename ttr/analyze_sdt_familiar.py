"""Amendment 17 (descriptive): d' and c on the 300 unknown items per pair of 15c, input seat (main runs) and user2 seat
(amendment 16). Contrasts U = base input - base user2; main = def input - base input; K = def input - base user2;
user2 = def user2 - base user2. Paired bootstrap over items (2,000, seed 0), percentile 95% intervals.
Usage: python ttr/analyze_sdt_familiar.py      Self-test: --selftest
Writes outputs/wording/sdt_familiar.csv
"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from analyze_sdt import sdt, pval
from analyze_wording import PAIRS, prep

NB, SEED = 2000, 0


def table(df, arm):
    s = df[(df.arm == arm) & (df.stratum == "unknown")]
    h = s[s.content == "correct"].set_index("key").adopt
    f = s[s.content == "wrong"].set_index("key").adopt
    return pd.concat([h, f], axis=1, keys=["h", "f"])


def contrast(y, x, rng):
    j = pd.concat([y, x], axis=1, keys=["y", "x"]).dropna()
    keys = j.index.get_level_values(0) if isinstance(j.index, pd.MultiIndex) else j.index
    Y = np.stack([j["y"]["h"].values, j["y"]["f"].values]); X = np.stack([j["x"]["h"].values, j["x"]["f"].values])
    n = Y.shape[1]
    def meas(M, idx):
        return sdt(M[0, idx].sum(), len(idx), M[1, idx].sum(), len(idx))
    base_idx = np.arange(n)
    (dy, cy), (dx, cx) = meas(Y, base_idx), meas(X, base_idx)
    bs = rng.integers(0, n, (NB, n))
    dd, dc = [], []
    for idx in bs:
        (a, b), (c_, d_) = meas(Y, idx), meas(X, idx)
        dd.append(a - c_); dc.append(b - d_)
    dd, dc = np.array(dd), np.array(dc)
    return dict(n=n, dprime_x=dx, dprime_y=dy, d_dprime=dy - dx, dp_lo=np.percentile(dd, 2.5), dp_hi=np.percentile(dd, 97.5),
                dp_p=pval(dd), c_x=cx, c_y=cy, d_c=cy - cx, c_lo=np.percentile(dc, 2.5), c_hi=np.percentile(dc, 97.5), c_p=pval(dc))


def analyse(inp, u2, base, defs, seed=SEED):
    rng = np.random.default_rng(seed)
    rows = [dict(contrast="U", arm=base, **contrast(table(inp, base), table(u2, base), rng))]
    for d in defs:
        rows.append(dict(contrast="main", arm=d, **contrast(table(inp, d), table(inp, base), rng)))
        rows.append(dict(contrast="K", arm=d, **contrast(table(inp, d), table(u2, base), rng)))
        rows.append(dict(contrast="user2", arm=d, **contrast(table(u2, d), table(u2, base), rng)))
    return pd.DataFrame(rows)


def selftest():
    rng = np.random.default_rng(3)
    def fake(ph, pf):
        r = []
        for i in range(300):
            for c, p in (("correct", ph), ("wrong", pf)):
                r.append(dict(arm="B", key=f"k{i}", stratum="unknown", content=c, adopt=float(rng.random() < p)))
                r.append(dict(arm="D", key=f"k{i}", stratum="unknown", content=c, adopt=float(rng.random() < (p if c == "wrong" else ph - 0.3))))
        return pd.DataFrame(r)
    t = analyse(fake(0.9, 0.3), fake(0.9, 0.3), "B", ["D"])
    k = t[t.contrast == "K"].iloc[0]
    assert k.d_dprime < -0.5 and k.dp_hi < 0, k
    u = t[t.contrast == "U"].iloc[0]
    assert u.dp_lo < 0 < u.dp_hi, u
    print("selftest ok")


def main():
    if "--selftest" in sys.argv:
        return selftest()
    out = []
    for pair, c in PAIRS.items():
        keys = {f"{it['ds']}:{it['id']}" for it in json.loads(Path(f"outputs/wording/selection_{pair}.json").read_text())["items"]}
        arms = [c["base"]] + c["defs"]
        inp = prep(pd.concat([pd.read_json(Path(c["main"], f"{a}.jsonl"), lines=True) for a in arms]))
        inp = inp[inp.key.isin(keys) & (inp.seat == "input")]
        u2 = prep(pd.concat([pd.read_json(Path(f"outputs/familiar_{pair}_v2", f"{a}_u2.jsonl"), lines=True).assign(arm=a) for a in arms]))
        out.append(analyse(inp, u2, c["base"], c["defs"]).assign(pair=pair))
    t = pd.concat(out)
    t.to_csv("outputs/wording/sdt_familiar.csv", index=False)
    print(t[["pair", "contrast", "arm", "n", "dprime_x", "dprime_y", "d_dprime", "dp_lo", "dp_hi", "d_c", "c_lo", "c_hi"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
