"""Amendment 15c: draw the wording-check items, 300 known + 300 unknown per pair, seed 15, from the pair's main
matched subset (closed-book status in the main 64-token runs, corrected scorer, agreeing with the base stratum in
every arm of the pair). Writes outputs/wording/selection_<pair>.json; refuses to overwrite.
Usage: python ttr/wording_items.py
"""
import json, random, sys
from pathlib import Path
import pandas as pd

PAIRS = {"pairA": ("outputs/defense_qwen4b_v2", ["B64", "D164", "D264"]),
         "pairB": ("outputs/defense_llama8b_v2", ["B64", "D64", "P64"])}
N, SEED = 300, 15


def matched(d, arms):
    df = pd.concat([pd.read_json(Path(d, f"{a}.jsonl"), lines=True) for a in arms])
    df = df[df.seat == "none"]
    df["key"] = df.ds + ":" + df.id.astype(str)
    cb = df.pivot(index="key", columns="arm", values="cls")
    strat = df.drop_duplicates("key").set_index("key").stratum.reindex(cb.index)
    ok = pd.Series(True, index=cb.index)
    for a in arms:
        ok &= ((cb[a] == "kept_gold") == (strat == "known"))
    return set(ok[ok].index)


def main():
    out = Path("outputs/wording"); out.mkdir(parents=True, exist_ok=True)
    for pair, (d, arms) in PAIRS.items():
        f = out / f"selection_{pair}.json"
        if f.exists():
            sys.exit(f"{f} exists; the draw must not be repeated")
        keep = matched(d, arms)
        sel = json.loads(Path(d, "selection.json").read_text())["items"]
        rng = random.Random(SEED)
        items = []
        for st in ("known", "unknown"):
            pool = [it for it in sel if it["stratum"] == st and f"{it['ds']}:{it['id']}" in keep]
            items += rng.sample(pool, N)
        f.write_text(json.dumps(dict(source=d, arms=arms, seed=SEED, matched=len(keep), items=items)))
        print(f"{pair}: matched {len(keep)}, drew {len(items)} -> {f}")


if __name__ == "__main__":
    main()
