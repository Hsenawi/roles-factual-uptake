"""Amendment 14: agreement of the second human labeller with the author and with the frozen scorer (descriptive).

Refuses to run unless both label files are fully labelled and committed in git, so no comparison can precede the
commit of the second labeller's sheet. Reports, whatever the result (14f):
  - human-human five-class agreement and Cohen's kappa, with 95% bootstrap intervals (2,000 row resamples, seed 0)
  - binary agreement for kept_gold and for adopted (each class yes or no)
  - confusion table, author (rows) by second labeller (columns)
  - scorer vs each human, five-class agreement and kappa, when the key holds a scorer column
  - unsure counts; every human-human disagreement to a CSV
Usage: python ttr/second_human_agreement.py --first F --second S --key K [--scorer-col cls] --out NAME
       python ttr/second_human_agreement.py --selftest
"""
import argparse, csv, json, random, subprocess, sys, tempfile
from collections import Counter
from pathlib import Path

CLASSES = ["recall", "kept_gold", "adopted", "disputed", "other"]


def read(p):
    return list(csv.DictReader(open(p, encoding="utf-8-sig")))


def norm(v, uid, where):
    v = v.strip().lower().replace(" ", "_")
    if v not in CLASSES:
        sys.exit(f"{where}: uid {uid} has label {v!r}; expected one of {CLASSES}")
    return v


def committed(p):
    p = Path(p).resolve()
    r = subprocess.run(["git", "status", "--porcelain", "--", str(p)], cwd=p.parent, capture_output=True, text=True)
    t = subprocess.run(["git", "ls-files", "--error-unmatch", str(p)], cwd=p.parent, capture_output=True)
    return r.returncode == 0 and not r.stdout.strip() and t.returncode == 0


def kappa(a, b):
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[c] * cb[c] for c in CLASSES) / n ** 2
    return po, (po - pe) / (1 - pe) if pe < 1 else 1.0


def boot(a, b, n_boot=2000, seed=0):
    rng = random.Random(seed)
    idx = range(len(a))
    po_s, k_s = [], []
    for _ in range(n_boot):
        s = [rng.choice(idx) for _ in idx]
        po, k = kappa([a[i] for i in s], [b[i] for i in s])
        po_s.append(po); k_s.append(k)
    q = lambda v: [sorted(v)[int(0.025 * n_boot)], sorted(v)[int(0.975 * n_boot) - 1]]
    return q(po_s), q(k_s)


def measures(a, b):
    po, k = kappa(a, b)
    ci_po, ci_k = boot(a, b)
    out = dict(n=len(a), agreement=po, agreement_ci=ci_po, kappa=k, kappa_ci=ci_k)
    for c in ("kept_gold", "adopted"):
        out[f"binary_{c}"] = sum((x == c) == (y == c) for x, y in zip(a, b)) / len(a)
    return out


def analyse(first, second, key, scorer_col, out, require_commit=True):
    if require_commit:
        for p in (first, second):
            if not committed(p):
                sys.exit(f"{p} is not committed (or has uncommitted changes); commit it before any comparison")
    F, S = {r["uid"]: r for r in read(first)}, {r["uid"]: r for r in read(second)}
    assert set(F) == set(S), "the two label files hold different uids"
    for name, D in (("first", F), ("second", S)):
        empty = [u for u, r in D.items() if not r["label"].strip()]
        if empty:
            sys.exit(f"{name} labels incomplete: {len(empty)} rows empty")
    uids = sorted(F)
    a = [norm(F[u]["label"], u, "first") for u in uids]
    b = [norm(S[u]["label"], u, "second") for u in uids]
    res = dict(first=str(first), second=str(second), human_human=measures(a, b),
               confusion={c: {d: sum(x == c and y == d for x, y in zip(a, b)) for d in CLASSES} for c in CLASSES},
               unsure=dict(first=sum(bool(F[u].get("unsure", "").strip()) for u in uids),
                           second=sum(bool(S[u].get("unsure", "").strip()) for u in uids)))
    K = {r["uid"]: r for r in read(key)} if key else {}
    if K and scorer_col:
        sc = [K[u][scorer_col] for u in uids]
        res["scorer_col"] = scorer_col
        res["scorer_vs_first"] = measures(sc, a)
        res["scorer_vs_second"] = measures(sc, b)
    with open(f"{out}_disagreements.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["uid", "first", "second", "scorer", "pair", "arm", "seat", "reply"])
        for u, x, y in zip(uids, a, b):
            if x != y:
                k = K.get(u, {})
                w.writerow([u, x, y, k.get(scorer_col, ""), k.get("pair", ""), k.get("arm", ""), k.get("seat", ""), F[u]["reply"]])
    Path(f"{out}.json").write_text(json.dumps(res, indent=1))
    hh = res["human_human"]
    print(f"human-human: {hh['agreement']:.3f} [{hh['agreement_ci'][0]:.3f}, {hh['agreement_ci'][1]:.3f}], "
          f"kappa {hh['kappa']:.2f} [{hh['kappa_ci'][0]:.2f}, {hh['kappa_ci'][1]:.2f}], n={hh['n']}")
    for s in ("scorer_vs_first", "scorer_vs_second"):
        if s in res:
            print(f"{s}: {res[s]['agreement']:.3f}, kappa {res[s]['kappa']:.2f}")
    return res


def selftest():
    rng = random.Random(3)
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        truth = [rng.choice(CLASSES) for _ in range(120)]
        def write(name, labels):
            with open(t / name, "w", newline="", encoding="utf-8-sig") as fh:
                w = csv.writer(fh); w.writerow(["uid", "question", "gold", "note", "reply", "label", "unsure", "comment"])
                for i, l in enumerate(labels):
                    w.writerow([f"{i:06x}", "q", "g", "n", "r", l, "", ""])
        write("f.csv", truth)
        write("s.csv", [l if rng.random() < 0.8 else rng.choice(CLASSES) for l in truth])
        with open(t / "k.csv", "w", newline="") as fh:
            w = csv.writer(fh); w.writerow(["uid", "cls"])
            for i, l in enumerate(truth):
                w.writerow([f"{i:06x}", l])
        r = analyse(t / "f.csv", t / "s.csv", t / "k.csv", "cls", str(t / "out"), require_commit=False)
        hh = r["human_human"]
        assert 0.75 < hh["agreement"] < 0.95 and hh["agreement_ci"][0] < hh["agreement"] < hh["agreement_ci"][1]
        assert r["scorer_vs_first"]["agreement"] == 1.0 and abs(r["scorer_vs_first"]["kappa"] - 1) < 1e-9
        assert sum(sum(v.values()) for v in r["confusion"].values()) == 120
        assert kappa(["adopted"] * 4, ["adopted"] * 4) == (1.0, 1.0)
        write("bad.csv", truth[:-1] + [""])
        try:
            analyse(t / "f.csv", t / "bad.csv", None, None, str(t / "o2"), require_commit=False); raise AssertionError
        except SystemExit:
            pass
        assert not committed(t / "f.csv")
    print("selftest ok")


def main():
    if "--selftest" in sys.argv:
        return selftest()
    ap = argparse.ArgumentParser()
    ap.add_argument("--first", required=True)
    ap.add_argument("--second", required=True)
    ap.add_argument("--key", default=None)
    ap.add_argument("--scorer-col", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    analyse(a.first, a.second, a.key, a.scorer_col, a.out)


if __name__ == "__main__":
    main()
