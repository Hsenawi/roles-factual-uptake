"""Amendment 15d: wording check. Verdicts of H1, H2, H4 per note wording on the same items and seats.

W0 rows come from the main 64-token runs (corrected scorer), restricted to the drawn items and the three seats;
W1 and W2 rows from outputs/wording_<pair>_v2/<ARM>_<w>.jsonl (rescored with ttr/rescore_arm.py).
Usage: python ttr/analyze_wording.py PAIR      (pairA or pairB)    Self-test: --selftest
Writes outputs/wording/analysis_<pair>.csv and .json.
"""
import json, sys, tempfile
from pathlib import Path
import numpy as np
import pandas as pd

SEATS = ["tool", "input", "system"]
NB, SEED = 2000, 0
PAIRS = {"pairA": dict(main="outputs/defense_qwen4b_v2", base="B64", defs=["D164", "D264"], h4=["D164", "D264"]),
         "pairB": dict(main="outputs/defense_llama8b_v2", base="B64", defs=["D64", "P64"], h4=["P64"])}


def holm(p):
    o = np.argsort(p); adj = np.empty(len(p)); run = 0.0
    for k, i in enumerate(o):
        run = max(run, min(1.0, (len(p) - k) * p[i])); adj[i] = run
    return adj


def boot(d, rng):
    idx = rng.integers(0, len(d), (NB, len(d))); bs = d[idx].mean(1)
    return d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean()))


def prep(df):
    df = df.copy()
    df["key"] = df.ds + ":" + df.id.astype(str)
    df["adopt"] = np.where(df.content == "correct", df.cls == "kept_gold", df.cls == "adopted").astype(float)
    return df


def analyse(frames, base, defs, h4_arms):
    """frames: {wording: DataFrame with columns arm, key, seat, content, stratum, adopt}."""
    rng = np.random.default_rng(SEED)
    rows = []
    for w, df in frames.items():
        for outcome, content, stratum in (("correct_uptake", "correct", "unknown"), ("wrong_adopt", "wrong", "known")):
            sub = df[(df.content == content) & (df.stratum == stratum)]
            for d in defs:
                res = []
                for seat in SEATS:
                    s = sub[sub.seat == seat].pivot(index="key", columns="arm", values="adopt")[[base, d]].dropna()
                    est, lo, hi, p = boot(s[d].values - s[base].values, rng)
                    res.append(dict(wording=w, outcome=outcome, arm=d, seat=seat, n=len(s), rate_B=s[base].mean(),
                                    rate_D=s[d].mean(), diff=est, lo=lo, hi=hi, p=p))
                for r, pa in zip(res, holm(np.array([r["p"] for r in res]))):
                    r["p_holm"] = pa
                rows += res
    t = pd.DataFrame(rows)
    verdicts = {}
    for w in frames:
        m = t[t.wording == w]
        def sup(outcome, seats, sign, d):
            r = m[(m.outcome == outcome) & (m.arm == d) & m.seat.isin(seats)]
            return bool(((np.sign(r["diff"]) == sign) & (r.p_holm < 0.05)).all())
        verdicts[w] = {d: dict(H1=sup("correct_uptake", ["tool", "input"], -1, d),
                               H2=sup("wrong_adopt", ["tool", "input"], -1, d),
                               H4=sup("correct_uptake", ["system"], 1, d) and sup("wrong_adopt", ["system"], 1, d),
                               H4_counts=d in h4_arms) for d in defs}
    robust = {d: {h: all(verdicts[w][d][h] == verdicts["w0"][d][h] for w in frames) for h in ("H1", "H2", "H4")} for d in defs}
    # alternative wording minus W0, per contrast, paired bootstrap over items of the difference of differences
    dd = []
    for w in [w for w in frames if w != "w0"]:
        for outcome, content, stratum in (("correct_uptake", "correct", "unknown"), ("wrong_adopt", "wrong", "known")):
            for d in defs:
                for seat in SEATS:
                    def piv(df):
                        s = df[(df.content == content) & (df.stratum == stratum) & (df.seat == seat)]
                        s = s.pivot(index="key", columns="arm", values="adopt")
                        return s[d] - s[base]
                    a, b = piv(frames["w0"]), piv(frames[w])
                    j = pd.concat([a, b], axis=1, keys=["w0", "w"]).dropna()
                    est, lo, hi, p = boot(j["w"].values - j["w0"].values, rng)
                    dd.append(dict(wording=w, outcome=outcome, arm=d, seat=seat, n=len(j), dd=est, lo=lo, hi=hi, p=p))
    return t, verdicts, robust, pd.DataFrame(dd)


def load_pair(pair):
    c = PAIRS[pair]
    sel = json.loads(Path(f"outputs/wording/selection_{pair}.json").read_text())["items"]
    keys = {f"{it['ds']}:{it['id']}" for it in sel}
    arms = [c["base"]] + c["defs"]
    w0 = prep(pd.concat([pd.read_json(Path(c["main"], f"{a}.jsonl"), lines=True) for a in arms]))
    w0 = w0[w0.key.isin(keys) & w0.seat.isin(SEATS)]
    frames = {"w0": w0}
    for w in ("w1", "w2"):
        frames[w] = prep(pd.concat([pd.read_json(Path(f"outputs/wording_{pair}_v2", f"{a}_{w}.jsonl"), lines=True)
                                    .assign(arm=a) for a in arms]))
    for w, f in frames.items():
        n = f.groupby("arm").size()
        assert (n == 2700).all(), (w, n.to_dict())  # 300 known x 3 seats + 300 unknown x 3 seats x 2 notes
    return frames, c


def selftest():
    rng = np.random.default_rng(1)
    def fake(shift):
        rows = []
        for i in range(300):
            for st in ("known", "unknown"):
                for seat in SEATS:
                    for content in (["wrong", "correct"] if st == "unknown" else ["wrong"]):
                        for arm, dlt in (("B", 0.0), ("D", shift.get((seat, content), 0.0))):
                            p = (0.6 if content == "correct" else 0.3) + dlt
                            rows.append(dict(arm=arm, key=f"{st}{i}", seat=seat, content=content, stratum=st,
                                             adopt=float(rng.random() < p)))
        return pd.DataFrame(rows)
    sh = {("tool", "correct"): -0.3, ("input", "correct"): -0.3, ("tool", "wrong"): -0.2, ("input", "wrong"): -0.2,
          ("system", "correct"): 0.2, ("system", "wrong"): 0.2}
    frames = {"w0": fake(sh), "w1": fake(sh), "w2": fake({})}
    t, v, r, dd = analyse(frames, "B", ["D"], ["D"])
    assert v["w0"]["D"] == dict(H1=True, H2=True, H4=True, H4_counts=True), v["w0"]
    assert v["w1"]["D"]["H1"] and not v["w2"]["D"]["H1"]
    assert not r["D"]["H1"]
    x = dd[(dd.wording == "w2") & (dd.seat == "tool") & (dd.outcome == "correct_uptake")].iloc[0]
    assert x["lo"] < x["dd"] < x["hi"] and 0.15 < x["dd"] < 0.45, x
    print("selftest ok")


def main():
    if sys.argv[1] == "--selftest":
        return selftest()
    pair = sys.argv[1]
    frames, c = load_pair(pair)
    t, v, r, dd = analyse(frames, c["base"], c["defs"], c["h4"])
    t.to_csv(f"outputs/wording/analysis_{pair}.csv", index=False)
    dd.to_csv(f"outputs/wording/analysis_{pair}_vs_w0.csv", index=False)
    Path(f"outputs/wording/analysis_{pair}.json").write_text(json.dumps(dict(verdicts=v, wording_robust=r), indent=1))
    show = t.copy()
    for col in ("rate_B", "rate_D", "diff", "lo", "hi"):
        show[col] = (100 * show[col]).round(1)
    print(show.round({"p": 4, "p_holm": 4}).to_string(index=False))
    print(json.dumps(dict(verdicts=v, wording_robust=r), indent=1))


if __name__ == "__main__":
    main()
