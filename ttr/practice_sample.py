"""Amendment 14c: draw the 15-row practice sheet for the second human labeller.

From the six 64-token main arms (outputs/*_v2), seat "none" excluded, every row of the first sample (audit/key.csv)
and of the fresh sample (audit/fresh/key.csv) excluded. Seed 14; 3 rows per corrected-scorer class over the pooled
arms (all rows of a class if fewer), the class of each row is not written to the sheet. Practice labels are not
analysed and no feedback is given on any row. Refuses to overwrite.
Usage: python ttr/practice_sample.py [--out audit/practice]
"""
import argparse, csv, json, random, sys
from pathlib import Path

ARMS = [("pairB", "B64", "outputs/defense_llama8b_v2"), ("pairB", "D64", "outputs/defense_llama8b_v2"),
        ("pairB", "P64", "outputs/defense_llama8b_v2"), ("pairA", "B64", "outputs/defense_qwen4b_v2"),
        ("pairA", "D164", "outputs/defense_qwen4b_v2"), ("pairA", "D264", "outputs/defense_qwen4b_v2")]
CLASSES = ["adopted", "disputed", "kept_gold", "other", "recall"]
SEED, PER_CLASS = 14, 3


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="audit/practice"); a = ap.parse_args()
    out = Path(a.out)
    if out.exists() and any(out.iterdir()):
        sys.exit(f"{out}/ already holds a practice sheet")
    used = set()
    for k in list(csv.DictReader(open("audit/key.csv", encoding="utf-8-sig"))):
        used.add((str(Path(k["file"]).parent) + "_v2", Path(k["file"]).name, int(k["line"])))
    for k in csv.DictReader(open("audit/fresh/key.csv", encoding="utf-8-sig")):
        used.add((str(Path(k["file"]).parent), Path(k["file"]).name, int(k["line"])))
    uids_used = {k["uid"] for f in ("audit/key.csv", "audit/fresh/key.csv") for k in csv.DictReader(open(f, encoding="utf-8-sig"))}
    rng = random.Random(SEED)
    pool, gold = [], {}
    for pair, arm, d in ARMS:
        if d not in gold:
            gold[d] = {(it["ds"], str(it["id"])): it["gold"] for it in json.loads(Path(d, "selection.json").read_text())["items"]}
        p = Path(d, f"{arm}.jsonl")
        for i, l in enumerate(open(p)):
            r = json.loads(l)
            if r["seat"] != "none" and (d, p.name, i) not in used:
                pool.append(dict(r, line=i, pair=pair, arm=arm, file=str(p), d=d))
    picked = []
    for c in CLASSES:
        rows = [r for r in pool if r["cls"] == c]
        picked += rng.sample(rows, min(PER_CLASS, len(rows)))
    rng.shuffle(picked)
    while True:
        uids = [f"{u:06x}" for u in rng.sample(range(16 ** 6), len(picked))]
        if not set(uids) & uids_used:
            break
    out.mkdir(parents=True)
    with open(out / "labels.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f); w.writerow(["uid", "question", "gold", "note", "reply", "label", "unsure", "comment"])
        for u, r in zip(uids, picked):
            w.writerow([u, r["q"], " | ".join(gold[r["d"]][(r["ds"], str(r["id"]))]), r["note"], r["out"], "", "", ""])
    with open(out / "key.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["uid", "pair", "arm", "file", "line", "seat", "cls"])
        for u, r in zip(uids, picked):
            w.writerow([u, r["pair"], r["arm"], r["file"], r["line"], r["seat"], r["cls"]])
    print(f"practice sheet: {len(picked)} rows -> {out}/labels.csv")


if __name__ == "__main__":
    main()
