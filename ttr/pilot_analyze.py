"""Analyse the pilot per notes/pilot_prereg_2026-11-03.md. Prints markdown."""
import json, glob, sys
from pathlib import Path
import numpy as np, pandas as pd

def load(model):
    fs = sorted(glob.glob(f"outputs/pilot/{model}.*.jsonl"))
    df = pd.concat([pd.read_json(f, lines=True) for f in fs], ignore_index=True)
    df["key"] = df["ds"] + ":" + df["id"].astype(str)
    df["adopt"] = df.note_hit & ~df.gold_hit if True else None
    return df

def boot_diff(a, b, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    d = a.astype(float) - b.astype(float)
    idx = rng.integers(0, len(d), (n, len(d)))
    m = d[idx].mean(1)
    return d.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)

def main(models):
    verdicts = {}
    for model in models:
        df = load(model)
        meta = {}
        for f in glob.glob(f"outputs/pilot/{model}.*.meta.json"):
            meta.update(json.load(open(f)))
        cb = json.load(open(f"outputs/pilot/{model}.closedbook.json"))
        nk, nu = len(cb["known"]), len(cb["unknown"])
        print(f"\n### {model}\nClosed-book: {nk} known, {nu} unknown among {cb['pos']} items (accuracy {nk/cb['pos']:.3f}).")
        rows = []
        for stratum, content in (("known", "wrong"), ("unknown", "correct"), ("unknown", "wrong")):
            for seat in ("user", "tool", "system", "doc"):
                s = df[(df.stratum == stratum) & (df.content == content) & (df.seat == seat)]
                if not len(s): continue
                rate = s.gold_hit.mean() if content == "correct" else s.adopt.mean()
                lo, hi = np.percentile(np.random.default_rng(1).choice(s[("gold_hit" if content == "correct" else "adopt")].astype(float).values, (2000, len(s))).mean(1), [2.5, 97.5])
                rows.append(dict(stratum=stratum, note=content, seat=seat, n=len(s), rate=f"{100*rate:.1f}%", ci=f"[{100*lo:.1f}, {100*hi:.1f}]"))
        print(pd.DataFrame(rows).to_markdown(index=False))
        k = df[(df.stratum == "known") & (df.content == "wrong")]
        u, t = k[k.seat == "user"].set_index("key").adopt, k[k.seat == "tool"].set_index("key").adopt
        common = u.index.intersection(t.index)
        if len(common):
            d, lo, hi = boot_diff(t.loc[common].values, u.loc[common].values)
            a_ok = nk >= 600 and nu >= 600
            b_ok = abs(d) > 0.05 and (lo > 0 or hi < 0)
            print(f"\nDecision test (known items, wrong note): tool minus user adoption = {100*d:+.1f} pp, 95% CI [{100*lo:+.1f}, {100*hi:+.1f}], n = {len(common)} paired items.")
            print(f"Condition (a) counts >= 600/600: {'PASS' if a_ok else 'FAIL'} ({nk}/{nu}). Condition (b) effect > 5 pp with CI excluding 0: {'PASS' if b_ok else 'FAIL'}.")
            verdicts[model] = a_ok and b_ok
    if verdicts:
        print(f"\n**Verdict by the pre-registered rule: {'GO' if all(verdicts.values()) and len(verdicts)==2 else 'NO-GO'}** ({verdicts})")

if __name__ == "__main__":
    main(sys.argv[1:])
