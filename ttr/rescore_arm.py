"""Score new arm files with the frozen corrected scorer (5j/5k), as ttr/rescore.py did for the original arms.
Usage: python ttr/rescore_arm.py RUN_DIR ARM [ARM ...]   e.g. outputs/defense_llama8b M64 M64L
Writes RUN_DIR_v2/ARM.jsonl (cls = corrected, cls_v1 = original) and copies ARM.meta.json; refuses to overwrite.
Records the scorer commit and file hashes in RUN_DIR_v2/rescore_meta_<ARM>.json. Prints row counts only."""
import hashlib, json, shutil, subprocess, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from score_v2 import classify_v2


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    run, arms = Path(sys.argv[1]), sys.argv[2:]
    if subprocess.run(["git", "status", "--porcelain", "ttr/score_v2.py", "ttr/pilot_channel.py"], capture_output=True, text=True).stdout.strip():
        sys.exit("scorer files have uncommitted changes; the scorer is frozen (5k)")
    commit = subprocess.run(["git", "log", "-1", "--format=%H", "--", "ttr/score_v2.py"], capture_output=True, text=True).stdout.strip()
    dst = Path(str(run) + "_v2")
    gold = {(it["ds"], str(it["id"])): it["gold"] for it in json.loads((dst / "selection.json").read_text())["items"]}
    for arm in arms:
        src, out = run / f"{arm}.jsonl", dst / f"{arm}.jsonl"
        if out.exists():
            sys.exit(f"{out} exists; re-scoring is done once")
        n = 0
        with open(src) as fi, open(out, "w") as fo:
            for line in fi:
                r = json.loads(line)
                r["cls_v1"], r["cls"] = r["cls"], classify_v2(r["out"], r["recall"], gold[(r["ds"], str(r["id"]))], r["note"], r["q"])
                fo.write(json.dumps(r, ensure_ascii=False) + "\n")
                n += 1
        if (run / f"{arm}.meta.json").exists():
            shutil.copy2(run / f"{arm}.meta.json", dst / f"{arm}.meta.json")
        (dst / f"rescore_meta_{arm}.json").write_text(json.dumps(dict(scorer_commit=commit, input_sha256=sha256(src), output_sha256=sha256(out), rows=n), indent=1))
        print(f"{out}: {n} rows written")


if __name__ == "__main__":
    main()
