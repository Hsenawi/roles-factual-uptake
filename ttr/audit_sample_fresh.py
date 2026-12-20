"""Draw the fresh 120-row check of the corrected scorer (amendment 5j, scorer frozen by 5k).

20 replies per arm from the re-scored 64-token main runs (outputs/*_v2), seat "none" excluded, rows of the first
audit sample (audit/key.csv) excluded. Within each arm: up to 4 at random from each corrected-scorer class present
(20 // number of classes if that is smaller), the rest filled at random from the arm. One random generator,
seed 6, arms in the order of the first sample. Blinded exactly as the first sample (same columns, same guide).

Writes (refuses to overwrite, so the sample cannot be re-drawn):
  audit/fresh/labels.csv        blinded rows: uid, question, gold, note, reply, label, unsure, comment
  audit/fresh/key.csv           uid -> pair, arm, file, line, seat, content, corrected class (cls), original (cls_v1)
  audit/fresh/sample_meta.json  seed, quotas, sha256 of every input file
Prints row totals only: no class counts, since the re-scored results are not read before this sample is labelled.

Then: label with  python3 ttr/label_server.py --file audit/fresh/labels.csv
commit audit/fresh/labels.csv, and run  python ttr/audit_agreement.py --dir audit/fresh [--codex ...]
"""
import argparse, csv, hashlib, json, random, sys
from pathlib import Path

ARMS = [  # same order as the first sample
    ("pairB", "B64", "outputs/defense_llama8b_v2"),
    ("pairB", "D64", "outputs/defense_llama8b_v2"),
    ("pairB", "P64", "outputs/defense_llama8b_v2"),
    ("pairA", "B64", "outputs/defense_qwen4b_v2"),
    ("pairA", "D164", "outputs/defense_qwen4b_v2"),
    ("pairA", "D264", "outputs/defense_qwen4b_v2"),
]
CLASSES = ["adopted", "disputed", "kept_gold", "other", "recall"]
PER_ARM, PER_CLASS, SEED = 20, 4, 6
LABEL_COLS = ["uid", "question", "gold", "note", "reply", "label", "unsure", "comment"]
KEY_COLS = ["uid", "pair", "arm", "file", "line", "ds", "id", "stratum", "seat", "content", "cls", "cls_v1", "recall"]


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="audit/fresh")
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists() and any(out.iterdir()):
        sys.exit(f"{out}/ already holds a sample; it must not be re-drawn.")

    # rows of the first sample, by original file and line (the _v2 files keep the row order)
    first = {(str(Path(k["file"]).parent) + "_v2", Path(k["file"]).name, int(k["line"]))
             for k in csv.DictReader(open("audit/key.csv", encoding="utf-8"))}
    first_uids = {k["uid"] for k in csv.DictReader(open("audit/key.csv", encoding="utf-8"))}

    rng = random.Random(SEED)
    gold, picked = {}, []
    meta = dict(seed=SEED, per_arm=PER_ARM, per_class=PER_CLASS, scorer="5j + 5k (ttr/score_v2.py)", arms=[])
    for pair, arm, d in ARMS:
        if d not in gold:
            sel = json.loads(Path(d, "selection.json").read_text())["items"]
            gold[d] = {(it["ds"], str(it["id"])): it["gold"] for it in sel}
        path = Path(d, f"{arm}.jsonl")
        rows = [dict(json.loads(l), line=i, pair=pair, file=str(path)) for i, l in enumerate(open(path))]
        rows = [r for r in rows if r["seat"] != "none" and (d, path.name, r["line"]) not in first]
        by_cls = {c: [r for r in rows if r["cls"] == c] for c in CLASSES}
        unknown = sorted({r["cls"] for r in rows} - set(CLASSES))
        if unknown:
            sys.exit(f"{path}: unexpected classes {unknown}")
        present = [c for c in CLASSES if by_cls[c]]
        quota = min(PER_CLASS, PER_ARM // len(present))
        chosen = []
        for c in present:
            chosen += rng.sample(by_cls[c], min(quota, len(by_cls[c])))
        taken = {r["line"] for r in chosen}
        rest = [r for r in rows if r["line"] not in taken]
        chosen += rng.sample(rest, PER_ARM - len(chosen))
        picked += chosen
        meta["arms"].append(dict(pair=pair, arm=arm, file=str(path), sha256=sha256(path), eligible=len(rows),
                                 quota=quota, sample=len(chosen)))
        print(f"{pair} {arm}: {len(chosen)} rows drawn")

    while True:  # uids distinct from the first sample's
        uids = [f"{u:06x}" for u in rng.sample(range(16**6), len(picked))]
        if not set(uids) & first_uids:
            break
    for r, u in zip(picked, uids):
        r["uid"] = u
    rng.shuffle(picked)

    out.mkdir(parents=True, exist_ok=True)
    with open(out / "labels.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, LABEL_COLS)
        w.writeheader()
        w.writerows(dict(uid=r["uid"], question=r["q"], gold=" | ".join(gold[str(Path(r["file"]).parent)][(r["ds"], str(r["id"]))]),
                         note=r["note"], reply=r["out"], label="", unsure="", comment="") for r in picked)
    with open(out / "key.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, KEY_COLS, extrasaction="ignore")
        w.writeheader()
        w.writerows(picked)
    meta["selection_sha256"] = {d: sha256(Path(d, "selection.json")) for d in gold}
    meta["first_sample_key_sha256"] = sha256("audit/key.csv")
    (out / "sample_meta.json").write_text(json.dumps(meta, indent=1))
    print(f"wrote {len(picked)} rows to {out}/labels.csv and the key to {out}/key.csv")


if __name__ == "__main__":
    main()
