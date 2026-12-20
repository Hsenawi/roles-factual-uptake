"""In-sample agreement of the 5j corrected scorer on the 240 audit rows (step 3 of amendment 5j).

The 5j rules were written from these same rows, so these figures are optimistic and descriptive only; the check
that counts is the fresh 120-row sample. Reads the committed first-author labels, the key and the arm files.
Writes audit/agreement_v2_insample.json and audit/disagreements_v2_insample.csv.
"""
import csv, json, sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from audit_agreement import summary, decide, read, norm_label, committed
from score_v2 import classify_v2


def main():
    if not committed(Path("audit/labels.csv")):
        sys.exit("audit/labels.csv must be committed first")
    labels = {r["uid"]: r for r in read("audit/labels.csv")}
    key = read("audit/key.csv")
    meta = json.loads(Path("audit/sample_meta.json").read_text())
    arms = [(a["pair"], a["arm"]) for a in meta["arms"]]
    gold, lines = {}, {}
    rows = []
    for k in key:
        d = str(Path(k["file"]).parent)
        if d not in gold:
            gold[d] = {(it["ds"], str(it["id"])): it["gold"] for it in json.loads(Path(d, "selection.json").read_text())["items"]}
        if k["file"] not in lines:
            lines[k["file"]] = open(k["file"]).read().splitlines()
        r = json.loads(lines[k["file"]][int(k["line"])])
        v2 = classify_v2(r["out"], r["recall"], gold[d][(r["ds"], str(r["id"]))], r["note"], r["q"])
        h = norm_label(labels[k["uid"]]["label"], k["uid"], "labels.csv")
        rows.append(dict(uid=k["uid"], pair=k["pair"], arm=k["arm"], seat=k["seat"], content=k["content"],
                         cls_v1=k["cls"], cls=v2, human=h))
    overall = summary(rows)
    arm_stats = {f"{p}/{a}": summary([r for r in rows if r["pair"] == p and r["arm"] == a]) for p, a in arms}
    dec = decide(overall, arm_stats, arms)
    v1 = summary([dict(r, cls=r["cls_v1"]) for r in rows])
    moved = Counter((r["cls_v1"], r["cls"]) for r in rows if r["cls_v1"] != r["cls"])
    fixed = sum(r["cls_v1"] != r["human"] and r["cls"] == r["human"] for r in rows)
    broke = sum(r["cls_v1"] == r["human"] and r["cls"] != r["human"] for r in rows)
    out = dict(note="in-sample, rules written from these rows: descriptive only (5j)", overall=overall, arms=arm_stats,
               decision_if_applied=dec, v1_overall_agreement=v1["agreement"],
               changed=sum(moved.values()), fixed=fixed, broke=broke,
               moves={f"{a}->{b}": n for (a, b), n in moved.most_common()})
    Path("audit/agreement_v2_insample.json").write_text(json.dumps(out, indent=1))
    with open("audit/disagreements_v2_insample.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(r for r in rows if r["cls"] != r["human"])
    print(f"v1 agreement {v1['agreement']:.1%} -> v2 {overall['agreement']:.1%} (kappa {overall['kappa']:.3f}); "
          f"{out['changed']} rows changed class, {fixed} fixed, {broke} newly wrong")
    for k, v in arm_stats.items():
        print(f"  {k:12s} agree {v['agreement']:.1%} adoptAg {v['adopted_agreement']:.1%}")
    print("adopted gap by pair:", {p: round(100 * g, 1) for p, g in dec["adopted_gap_by_pair"].items()})
    print("moves:", out["moves"])


if __name__ == "__main__":
    main()
