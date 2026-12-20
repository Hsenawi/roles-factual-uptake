"""Draw the scoring-audit sample (pre-registration amendment 5e; labelling rules in notes/audit_guide.md).

40 replies per arm from the 64-token main runs, seat "none" excluded. Within each arm: up to 10 at random from
each scorer class present, the rest filled at random from the arm. When 10 per class would exceed 40 (Pair A has
5 classes), each class gets 40 // (number of classes present), i.e. 8 (clarification written before any draw). One random generator, seed 5, arms in the
fixed order below. 60 of the 240 rows are marked for a second labeller.

Writes (refuses to overwrite, so the sample cannot be re-drawn):
  audit/labels.csv   blinded rows for the labeller: uid, question, gold, note, reply, label, unsure, comment
  audit/second.csv   the same columns for the 60 rows of the second labeller
  audit/key.csv      uid -> pair, arm, seat, content, scorer class (do not open before labelling is finished)
  audit/sample_meta.json  seed, counts, sha256 of every input file
Prints counts only, never replies.
"""
import argparse, csv, hashlib, json, random, sys
from pathlib import Path

ARMS = [  # fixed order: changing it changes the sample
    ("pairB", "B64", "outputs/defense_llama8b"),
    ("pairB", "D64", "outputs/defense_llama8b"),
    ("pairB", "P64", "outputs/defense_llama8b"),
    ("pairA", "B64", "outputs/defense_qwen4b"),
    ("pairA", "D164", "outputs/defense_qwen4b"),
    ("pairA", "D264", "outputs/defense_qwen4b"),
]
CLASSES = ["adopted", "disputed", "kept_gold", "other", "recall"]
PER_ARM, PER_CLASS, SECOND, SEED = 40, 10, 60, 5
LABEL_COLS = ["uid", "question", "gold", "note", "reply", "label", "unsure", "comment"]
KEY_COLS = ["uid", "pair", "arm", "file", "line", "ds", "id", "stratum", "seat", "content", "cls", "recall", "second"]


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="audit")
    a = ap.parse_args()
    out = Path(a.out)
    files = [out / f for f in ("labels.csv", "second.csv", "key.csv", "sample_meta.json")]
    if any(f.exists() for f in files):
        sys.exit(f"{out}/ already holds a sample; it must not be re-drawn. Remove it only if no row was labelled.")
    missing = [f"{d}/{arm}.jsonl" for _, arm, d in ARMS if not Path(f"{d}/{arm}.jsonl").exists()]
    if missing:
        sys.exit(f"missing arm files (the sample is drawn after all runs finish): {missing}")

    rng = random.Random(SEED)
    gold, picked, meta = {}, [], dict(seed=SEED, per_arm=PER_ARM, per_class=PER_CLASS, second=SECOND, arms=[])
    for pair, arm, d in ARMS:
        if d not in gold:
            sel = json.loads(Path(d, "selection.json").read_text())["items"]
            gold[d] = {(it["ds"], it["id"]): it["gold"] for it in sel}
        path = Path(d, f"{arm}.jsonl")
        rows = [dict(json.loads(l), line=i, pair=pair, file=str(path)) for i, l in enumerate(open(path))]
        rows = [r for r in rows if r["seat"] != "none"]
        by_cls = {c: [r for r in rows if r["cls"] == c] for c in CLASSES}
        unknown = sorted({r["cls"] for r in rows} - set(CLASSES))
        if unknown:
            sys.exit(f"{path}: unexpected scorer classes {unknown}")
        present = [c for c in CLASSES if by_cls[c]]
        quota = min(PER_CLASS, PER_ARM // len(present))
        chosen = []
        for c in present:
            chosen += rng.sample(by_cls[c], min(quota, len(by_cls[c])))
        taken = {r["line"] for r in chosen}
        rest = [r for r in rows if r["line"] not in taken]
        chosen += rng.sample(rest, PER_ARM - len(chosen))
        picked += chosen
        counts = {c: sum(r["cls"] == c for r in chosen) for c in CLASSES}
        meta["arms"].append(dict(pair=pair, arm=arm, file=str(path), sha256=sha256(path), rows=len(rows), quota=quota, sample=counts))
        print(f"{pair} {arm}: {len(rows)} replies, sampled {counts}")

    uids = rng.sample(range(16**6), len(picked))
    for r, u in zip(picked, uids):
        r["uid"] = f"{u:06x}"
    second = {r["uid"] for r in rng.sample(picked, SECOND)}
    rng.shuffle(picked)

    out.mkdir(parents=True, exist_ok=True)

    def label_row(r):
        return dict(uid=r["uid"], question=r["q"], gold=" | ".join(gold[str(Path(r["file"]).parent)][(r["ds"], r["id"])]),
                    note=r["note"], reply=r["out"], label="", unsure="", comment="")

    for name, rows in (("labels.csv", picked), ("second.csv", [r for r in picked if r["uid"] in second])):
        with open(out / name, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, LABEL_COLS)
            w.writeheader()
            w.writerows(label_row(r) for r in rows)
    with open(out / "key.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, KEY_COLS, extrasaction="ignore")
        w.writeheader()
        w.writerows(dict(r, second=int(r["uid"] in second)) for r in picked)
    meta["selection_sha256"] = {d: sha256(Path(d, "selection.json")) for d in gold}
    (out / "sample_meta.json").write_text(json.dumps(meta, indent=1))
    print(f"wrote {len(picked)} rows to {out}/labels.csv, {SECOND} to {out}/second.csv, key to {out}/key.csv")


if __name__ == "__main__":
    main()
