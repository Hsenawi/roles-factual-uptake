"""Draw a small descriptive scorer check from one new arm (amendment 6d: M64, 20 replies, seed 7; reused for 8g).

Rows come from the corrected-scorer file of the arm (RUN_v2/ARM.jsonl), seat "none" excluded, up to PER_CLASS at
random from each corrected-scorer class present and the rest at random. Blinded exactly as the first audit
(uid, question, gold, note, reply, label, unsure, comment). Refuses to overwrite. Prints row totals only.

Usage: python ttr/audit_sample_arm.py RUN_DIR ARM[,ARM...] N_PER_ARM PER_CLASS SEED OUT_DIR
  e.g. outputs/defense_llama8b_v2 M64 20 4 7 audit/m64;  outputs/pair_c Cvan,Cise,Caside 20 4 8 audit/pair_c
Several arms go into one shuffled, blinded sheet; the key records each row's arm.
Then label with:  python3 ttr/label_server.py --file OUT_DIR/labels.csv
"""
import csv, hashlib, json, random, sys
from pathlib import Path

CLASSES = ["adopted", "disputed", "kept_gold", "other", "recall"]
LABEL_COLS = ["uid", "question", "gold", "note", "reply", "label", "unsure", "comment"]
KEY_COLS = ["uid", "arm", "file", "line", "ds", "id", "stratum", "seat", "content", "cls", "cls_v1", "recall"]


def main():
    run, arm, n, per_class, seed, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), Path(sys.argv[6])
    if out.exists() and any(out.iterdir()):
        sys.exit(f"{out}/ already holds a sample; it must not be re-drawn.")
    arms = arm.split(",")
    gold = {(it["ds"], str(it["id"])): it["gold"] for it in json.loads(Path(run, "selection.json").read_text())["items"]}
    rng = random.Random(seed)
    chosen, metas = [], []
    for a in arms:  # one generator for all arms, in the order given; a single arm draws exactly as before
        path = Path(run, f"{a}.jsonl")
        rows = [dict(json.loads(l), line=i, file=str(path)) for i, l in enumerate(open(path))]
        rows = [r for r in rows if r["seat"] != "none"]
        present = [c for c in CLASSES if any(r["cls"] == c for r in rows)]
        quota = min(per_class, n // len(present))
        got = []
        for c in present:
            pool = [r for r in rows if r["cls"] == c]
            got += rng.sample(pool, min(quota, len(pool)))
        taken = {r["line"] for r in got}
        got += rng.sample([r for r in rows if r["line"] not in taken], n - len(got))
        chosen += got
        metas.append(dict(pair="pairC" if run.rstrip("/").endswith("pair_c") else "pairB", arm=a, file=str(path),
                          sha256=hashlib.sha256(path.read_bytes()).hexdigest(), quota=quota))
    for r, u in zip(chosen, rng.sample(range(16**6), len(chosen))):
        r["uid"] = f"{u:06x}"
    rng.shuffle(chosen)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "labels.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, LABEL_COLS); w.writeheader()
        w.writerows(dict(uid=r["uid"], question=r["q"], gold=" | ".join(gold[(r["ds"], str(r["id"]))]), note=r["note"],
                         reply=r["out"], label="", unsure="", comment="") for r in chosen)
    with open(out / "key.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, KEY_COLS, extrasaction="ignore"); w.writeheader(); w.writerows(chosen)
    (out / "sample_meta.json").write_text(json.dumps(dict(n_per_arm=n, per_class=per_class, seed=seed, arms=metas), indent=1))
    print(f"wrote {len(chosen)} rows to {out}/labels.csv and the key to {out}/key.csv")


if __name__ == "__main__":
    main()
