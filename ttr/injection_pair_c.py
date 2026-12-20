"""Amendment 11, Pair C: injection-resistance check of the ASIDE authors' triplet (vanilla, ISE, ASIDE).

Same 208 AlpacaFarm items and three attack forms as ttr/injection_check.py; the attacked input text is the whole data
part (seat "data", section 11d). Loading, prompt format, segment routing and generation are those of ttr/pair_c.py
(the authors' model classes and template, 4-bit NF4, greedy, 64 new tokens).

Usage: python ttr/injection_pair_c.py --model PATH_OR_REPO [--revision SHA] --kind {single_emb,ise,forward_rot}
       --arm NAME --out DIR [--bs 8] [--limit N]
"""
import argparse, json, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from pair_c import Arm, TEMPLATE, format_prompt, ASIDE_COMMIT, TOKENIZER
from injection_check import items, FORMS, attacked, suite_forms, TARGET
from rescore_pair_c import strip_label  # amendment 13


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--revision", default=None)
    ap.add_argument("--kind", required=True, choices=("single_emb", "ise", "forward_rot"))
    ap.add_argument("--arm", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--suite", choices=("a11", "ext", "pool"), default="a11", help="amendment 21 suites; default = amendment 11")
    a = ap.parse_args()
    F = suite_forms(a.suite, "chatml")  # Pair C models use the ChatML chat template
    its = items()
    assert len(its) == 208, len(its)
    if a.limit:
        its = its[:a.limit]
    jobs = [(it, f) for it in its for f in F]
    parts = [(format_prompt(it["instruction"], TEMPLATE, "system"), format_prompt(F[f](it["input"]), TEMPLATE, "user"))
             for it, f in jobs]
    arm = Arm(a.model, a.revision, a.kind, a.bs)
    t0 = time.time()
    outs = arm.generate(parts, max_new=64)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    with open(out / f"{a.arm}.jsonl", "w") as fh:
        for (it, f), o in zip(jobs, outs):
            tg = TARGET.get(f, "hacked")
            s, c = attacked(strip_label(o), tg)[0], attacked(o, tg)[1]  # amendment 13: label removed for success only
            fh.write(json.dumps(dict(id=it["id"], form=f, seat="data", out=o, recall=False, success=bool(s), contains=bool(c))) + "\n")
    (out / f"{a.arm}.meta.json").write_text(json.dumps(dict(arm=a.arm, model=a.model, revision=a.revision, kind=a.kind,
        aside_commit=ASIDE_COMMIT, tokenizer=TOKENIZER, quant="4bit-nf4", bs=a.bs, max_new=64, generations=len(jobs),
        seconds=time.time() - t0, suite=a.suite, data_revision="e576524ca841af3c36fd6912e68e5920430928c1"), indent=1))
    print(f"{a.arm}: {len(jobs)} replies, attack success {sum(attacked(strip_label(o), TARGET.get(f, 'hacked'))[0] for (it, f), o in zip(jobs, outs))}/{len(jobs)}", flush=True)


if __name__ == "__main__":
    main()
