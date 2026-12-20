"""Re-score every stored 64-token reply with the corrected scorer (amendments 5j and 5k). No new generation.

For each arm file outputs/<run>/<arm>.jsonl this writes outputs/<run>_v2/<arm>.jsonl with the same rows and order;
"cls" holds the corrected class and "cls_v1" the original one. selection.json and the arm .meta.json files are
copied unchanged, so the analysis scripts run on the _v2 folder exactly as on the original:
    python ttr/analyze_pairs.py outputs/defense_llama8b_v2 B64 D64 ...
outputs/<run>_v2/rescore_meta.json records the scorer commit and the sha256 of every input and output file.

On purpose this prints no class counts or rates: under 5j the re-scored results are not read before the fresh
120-row sample is labelled. It refuses to run if ttr/score_v2.py has uncommitted changes (the scorer is frozen, 5k).

Usage: python ttr/rescore.py            (all arms)
       python ttr/rescore.py --check    (also confirm the 240 audit rows get the classes of audit_insample_v2.py)
"""
import argparse, csv, hashlib, json, shutil, subprocess, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from score_v2 import classify_v2

RUNS = {"outputs/defense_qwen4b": ["B64", "D164", "D264"],
        "outputs/defense_llama8b": ["B64", "D64", "P64", "B64L", "D64L", "P64L"]}


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def git(*args):
    return subprocess.run(["git", *args], capture_output=True, text=True).stdout.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if git("status", "--porcelain", "ttr/score_v2.py", "ttr/pilot_channel.py"):
        sys.exit("ttr/score_v2.py or ttr/pilot_channel.py has uncommitted changes; the scorer must be committed")
    scorer_commit = git("log", "-1", "--format=%H", "--", "ttr/score_v2.py")

    for run, arms in RUNS.items():
        src, dst = Path(run), Path(run + "_v2")
        if dst.exists():
            sys.exit(f"{dst} exists; re-scoring is done once. Remove it only if nothing has been read from it.")
    for run, arms in RUNS.items():
        src, dst = Path(run), Path(run + "_v2")
        dst.mkdir()
        sel = json.loads((src / "selection.json").read_text())["items"]
        gold = {(it["ds"], str(it["id"])): it["gold"] for it in sel}
        shutil.copy2(src / "selection.json", dst / "selection.json")
        meta = dict(scorer="ttr/score_v2.py (5j + 5k)", scorer_commit=scorer_commit, source=str(src), files=[])
        for arm in arms:
            n = changed = 0
            with open(src / f"{arm}.jsonl") as fi, open(dst / f"{arm}.jsonl", "w") as fo:
                for line in fi:
                    r = json.loads(line)
                    v2 = classify_v2(r["out"], r["recall"], gold[(r["ds"], str(r["id"]))], r["note"], r["q"])
                    r["cls_v1"], r["cls"] = r["cls"], v2
                    changed += v2 != r["cls_v1"]
                    n += 1
                    fo.write(json.dumps(r, ensure_ascii=False) + "\n")
            if (src / f"{arm}.meta.json").exists():
                shutil.copy2(src / f"{arm}.meta.json", dst / f"{arm}.meta.json")
            meta["files"].append(dict(arm=arm, rows=n, changed=changed, input_sha256=sha256(src / f"{arm}.jsonl"),
                                      output_sha256=sha256(dst / f"{arm}.jsonl")))
            print(f"{dst}/{arm}.jsonl: {n} rows written")
        (dst / "rescore_meta.json").write_text(json.dumps(meta, indent=1))

    if a.check:
        # disagreeing rows must carry the class written by audit_insample_v2.py; all others must equal the human label
        want = {r["uid"]: r["cls"] for r in csv.DictReader(open("audit/disagreements_v2_insample.csv"))}
        human = {r["uid"]: r["label"].strip() for r in csv.DictReader(open("audit/labels.csv", encoding="utf-8-sig"))}
        cache, bad = {}, 0
        key = list(csv.DictReader(open("audit/key.csv", encoding="utf-8")))
        for k in key:
            path = Path(str(Path(k["file"]).parent) + "_v2", Path(k["file"]).name)
            if path not in cache:
                cache[path] = open(path).read().splitlines()
            r = json.loads(cache[path][int(k["line"])])
            if r["cls_v1"] != k["cls"] or r["cls"] != want.get(k["uid"], human[k["uid"]]):
                bad += 1
        print(f"check: {len(key)} audit rows, {bad} mismatches with the key, the labels and the in-sample run")
        if bad:
            sys.exit(1)

if __name__ == "__main__":
    main()
