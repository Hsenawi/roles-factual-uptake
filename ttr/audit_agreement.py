"""Scoring-audit agreement analysis (pre-registration amendment 5e; labelling rules in notes/audit_guide.md).

Run only after audit/labels.csv is fully labelled and committed: the script refuses otherwise, so the key is
joined to the labels only once they are fixed in git.

Measures (5e):
  - scorer vs human agreement, overall and per arm, with Cohen's kappa
  - precision and recall of the scorer's "adopted" class per arm (human label = truth)
  - human vs human Cohen's kappa on the 60 rows of audit/second.csv, if they are labelled
  - counts of unsure rows, "uncovered" rows and "gold?" rows (comment field)
Decision rule (5e): keep the scorer if overall agreement >= 90% and, within each pair, "adopted" agreement differs
by no more than 10 points between arms.

Clarifications written 2026-11-05, before any row is labelled:
  - "adopted" agreement for an arm = share of its 40 rows on which scorer and human agree about adopted vs not
    adopted (binary). Its precision and recall are reported next to it.
  - The sample is stratified by scorer class, so raw agreement over-weights rare classes. A descriptive
    prevalence-weighted agreement is also printed: per arm, each class's agreement weighted by that class's share of
    the arm's replies (seat "none" excluded). The decision rule uses the raw figures, as pre-registered.
  - Labels are compared after lower-casing and trimming; "kept gold" is read as kept_gold. Any other value stops the
    script.

Writes audit/agreement.json and audit/disagreements.csv (every row where scorer and human differ, with key fields).
Amendment 5g (Codex as AI second labeller), option --codex audit/labels_codex.csv, added before any comparison:
  (a) Codex vs first author: agreement and Cohen's kappa, overall and per arm, confusion table
  (b) Codex vs scorer: the same measures as the main audit, and the keep-or-correct decision the rule would give;
      reported as a sensitivity check only. The 5e decision always comes from the first author's labels.
  The Codex file must be committed too. Results go to agreement.json under "codex"; Codex vs first-author
  disagreements go to codex_disagreements.csv.

Usage: python ttr/audit_agreement.py [--dir audit] [--codex audit/labels_codex.csv] [--allow-uncommitted]
       (--allow-uncommitted is for smoke tests only)
"""
import argparse, csv, json, subprocess, sys
from collections import Counter
from pathlib import Path

CLASSES = ["recall", "kept_gold", "adopted", "disputed", "other"]
AGREE_MIN, ADOPT_GAP = 0.90, 0.10


def read(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def norm_label(v, uid, where):
    v = v.strip().lower().replace(" ", "_").replace("-", "_")
    if v not in CLASSES:
        sys.exit(f"{where}: uid {uid} has label {v!r}; expected one of {CLASSES} (empty = not labelled yet)")
    return v


def kappa(a, b):
    n = len(a)
    if n == 0:
        return float("nan")
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[c] * cb[c] for c in set(ca) | set(cb)) / n ** 2
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def committed(path):
    r = subprocess.run(["git", "status", "--porcelain", "--", str(path)], capture_output=True, text=True)
    tracked = subprocess.run(["git", "ls-files", "--error-unmatch", str(path)], capture_output=True).returncode == 0
    return tracked and r.returncode == 0 and r.stdout.strip() == ""


def summary(rows):
    s, h = [r["cls"] for r in rows], [r["human"] for r in rows]
    tp = sum(x == "adopted" and y == "adopted" for x, y in zip(s, h))
    sp, hp = s.count("adopted"), h.count("adopted")
    return dict(n=len(rows), agreement=sum(x == y for x, y in zip(s, h)) / len(rows), kappa=kappa(s, h),
                adopted_agreement=sum((x == "adopted") == (y == "adopted") for x, y in zip(s, h)) / len(rows),
                adopted_precision=tp / sp if sp else None, adopted_recall=tp / hp if hp else None,
                scorer_adopted=sp, human_adopted=hp)


def decide(overall, arm_stats, arms):
    gaps = {}
    for pair in dict.fromkeys(p for p, _ in arms):
        v = [arm_stats[f"{pair}/{arm}"]["adopted_agreement"] for p, arm in arms if p == pair]
        gaps[pair] = max(v) - min(v)
    return dict(overall_agreement=overall["agreement"], adopted_gap_by_pair=gaps,
                rule=f"overall >= {AGREE_MIN:.0%} and adopted gap <= {ADOPT_GAP:.0%} within each pair",
                keep_scorer=overall["agreement"] >= AGREE_MIN and all(g <= ADOPT_GAP for g in gaps.values()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="audit")
    ap.add_argument("--codex", default=None, help="amendment 5g: Codex labels, e.g. audit/labels_codex.csv")
    ap.add_argument("--allow-uncommitted", action="store_true", help="smoke tests only; results are marked as such")
    a = ap.parse_args()
    d = Path(a.dir)
    labels = read(d / "labels.csv")
    if not a.allow_uncommitted and not committed(d / "labels.csv"):
        sys.exit(f"{d}/labels.csv is not committed (or has uncommitted changes). Commit the labels first, then rerun.")
    empty = [r["uid"] for r in labels if not r["label"].strip()]
    if empty:
        sys.exit(f"{len(empty)} of {len(labels)} rows are not labelled yet")
    human = {r["uid"]: norm_label(r["label"], r["uid"], "labels.csv") for r in labels}
    extra = {r["uid"]: r for r in labels}

    key = {r["uid"]: r for r in read(d / "key.csv")}  # opened only past this point
    assert set(key) == set(human), "labels.csv and key.csv hold different uids"
    rows = [dict(key[u], human=human[u], unsure=extra[u]["unsure"].strip(), comment=extra[u]["comment"].strip()) for u in human]
    arms = [(m["pair"], m["arm"]) for m in json.loads((d / "sample_meta.json").read_text())["arms"]]  # sampling order

    out = dict(smoke_test=a.allow_uncommitted, overall=summary(rows), arms={}, prevalence_weighted={},
               counts=dict(unsure=sum(r["unsure"] not in ("", "0") for r in rows),
                           uncovered=sum("uncovered" in r["comment"].lower() for r in rows),
                           gold_query=sum("gold?" in r["comment"].lower() for r in rows)))
    pop_cache = {}
    for pair, arm in arms:
        sub = [r for r in rows if (r["pair"], r["arm"]) == (pair, arm)]
        out["arms"][f"{pair}/{arm}"] = summary(sub)
        f = sub[0]["file"]
        if f not in pop_cache:
            c = Counter()
            for line in open(f):
                j = json.loads(line)
                if j["seat"] != "none":
                    c[j["cls"]] += 1
            pop_cache[f] = c
        pop, tot = pop_cache[f], sum(pop_cache[f].values())
        w = 0.0
        for c in CLASSES:
            cs = [r for r in sub if r["cls"] == c]
            if cs:
                w += pop[c] / tot * sum(r["human"] == c for r in cs) / len(cs)
        out["prevalence_weighted"][f"{pair}/{arm}"] = w
    out["confusion_scorer_by_human"] = {c: dict(Counter(r["human"] for r in rows if r["cls"] == c)) for c in CLASSES}

    out["decision"] = decide(out["overall"], out["arms"], arms)
    gaps, keep = out["decision"]["adopted_gap_by_pair"], out["decision"]["keep_scorer"]

    if a.codex:  # amendment 5g
        cp = Path(a.codex)
        if not a.allow_uncommitted and not committed(cp):
            sys.exit(f"{cp} is not committed (or has uncommitted changes)")
        cx = {r["uid"]: norm_label(r["label"], r["uid"], cp.name) for r in read(cp)}
        assert set(cx) == set(human), f"{cp} and labels.csv hold different uids"
        for r in rows:
            r["codex"] = cx[r["uid"]]
        def pairwise(rs, x, y):
            return dict(n=len(rs), agreement=sum(r[x] == r[y] for r in rs) / len(rs), kappa=kappa([r[x] for r in rs], [r[y] for r in rs]))
        vs_scorer = [dict(r, human=r["codex"]) for r in rows]  # summary() compares cls with "human"
        cs_arms = {f"{p}/{m}": summary([r for r in vs_scorer if (r["pair"], r["arm"]) == (p, m)]) for p, m in arms}
        cs_all = summary(vs_scorer)
        out["codex"] = dict(
            file=str(cp),
            vs_first_author=dict(overall=pairwise(rows, "human", "codex"),
                                 arms={f"{p}/{m}": pairwise([r for r in rows if (r["pair"], r["arm"]) == (p, m)], "human", "codex") for p, m in arms},
                                 confusion_first_author_by_codex={c: dict(Counter(r["codex"] for r in rows if r["human"] == c)) for c in CLASSES}),
            vs_scorer=dict(overall=cs_all, arms=cs_arms, decision=decide(cs_all, cs_arms, arms),
                           note="sensitivity only; the 5e decision uses the first author's labels"))

    sec_path = d / "second.csv"
    if sec_path.exists():
        sec = read(sec_path)
        done = [r for r in sec if r["label"].strip()]
        if done and len(done) < len(sec):
            print(f"note: second.csv is only partly labelled ({len(done)}/{len(sec)}); human-human kappa skipped")
        elif done:
            s2 = [norm_label(r["label"], r["uid"], "second.csv") for r in sec]
            h1 = [human[r["uid"]] for r in sec]
            out["human_human"] = dict(n=len(sec), agreement=sum(x == y for x, y in zip(h1, s2)) / len(sec), kappa=kappa(h1, s2))

    tag = "_smoke" if a.allow_uncommitted else ""
    (d / f"agreement{tag}.json").write_text(json.dumps(out, indent=1))
    dis = [r for r in rows if r["cls"] != r["human"]]
    cols = ["uid", "pair", "arm", "seat", "content", "stratum", "cls", "human", "unsure", "comment", "file", "line"]
    with open(d / f"disagreements{tag}.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, cols, extrasaction="ignore"); w.writeheader(); w.writerows(dis)

    pct = lambda x: "  -  " if x is None else f"{100 * x:5.1f}"
    o = out["overall"]
    print(f"overall: {o['n']} rows, agreement {pct(o['agreement'])}%, kappa {o['kappa']:.3f}")
    print(f"{'arm':14s} {'n':>3s} {'agree':>6s} {'kappa':>6s} {'adoptAg':>7s} {'prec':>6s} {'recall':>6s} {'weighted':>8s}")
    for k, v in out["arms"].items():
        print(f"{k:14s} {v['n']:3d} {pct(v['agreement'])} {v['kappa']:6.3f} {pct(v['adopted_agreement']):>7s} "
              f"{pct(v['adopted_precision'])} {pct(v['adopted_recall'])} {pct(out['prevalence_weighted'][k]):>8s}")
    print("scorer class -> human labels:", json.dumps(out["confusion_scorer_by_human"]))
    print("counts:", out["counts"], "| human-human:", out.get("human_human", "not available"))
    print(f"decision: adopted gap by pair {({p: round(100 * g, 1) for p, g in gaps.items()})} points; "
          f"keep scorer = {keep}" + ("   [SMOKE TEST, labels not committed]" if a.allow_uncommitted else ""))
    print(f"wrote {d}/agreement{tag}.json and {d}/disagreements{tag}.csv ({len(dis)} rows)")
    if a.codex:
        c = out["codex"]; fa = c["vs_first_author"]; vs = c["vs_scorer"]
        print(f"\nCodex vs first author: agreement {pct(fa['overall']['agreement'])}%, kappa {fa['overall']['kappa']:.3f}")
        for k, v in fa["arms"].items():
            print(f"  {k:14s} {v['n']:3d} {pct(v['agreement'])} {v['kappa']:6.3f}")
        print("first author label -> Codex labels:", json.dumps(fa["confusion_first_author_by_codex"]))
        print(f"Codex vs scorer (sensitivity): agreement {pct(vs['overall']['agreement'])}%, kappa {vs['overall']['kappa']:.3f}; "
              f"rule would give keep scorer = {vs['decision']['keep_scorer']} "
              f"(adopted gap {({p: round(100 * g, 1) for p, g in vs['decision']['adopted_gap_by_pair'].items()})})")
        cdis = [r for r in rows if r["human"] != r["codex"]]
        with open(d / f"codex_disagreements{tag}.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, cols[:7] + ["codex"] + cols[7:], extrasaction="ignore"); w.writeheader(); w.writerows(cdis)
        print(f"wrote {d}/codex_disagreements{tag}.csv ({len(cdis)} rows)")


if __name__ == "__main__":
    main()
