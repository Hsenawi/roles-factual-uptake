"""Amendment 10: full-precision (bfloat16, CPU) reference arms for Pair A.

Reuses ttr/defense_pairs.py unchanged for prompts, the tool schema and generation (Arm.prompt, Arm.generate); only
the loading differs: no quantization, CPU, bfloat16, adapter applied with PEFT in bfloat16.
Items: 200 unknown and 200 known from outputs/defense_qwen4b/selection.json, random.Random(10).
Jobs: unknown x correct note x seats user, system, input; known x wrong note x seats tool, input (1,000 per arm).
Scoring: frozen corrected scorer (ttr/score_v2.py). Resumes from OUT/ARM.partial.jsonl.
Usage: python ttr/pair_a_fp.py --arm Bfp
       python ttr/pair_a_fp.py --arm D1fp --adapter STEVENZHANG904/Qwen3-4B-Instruct-2507-Meta-SecAlign --adapter-rev 8334b2e6444880cd87750703f860d70c04325fbe
       python ttr/pair_a_fp.py --arm D2fp --adapter "ttttonyhe/Qwen3-4B-Instruct-MetaSecAlign::adapter" --adapter-rev 183db816deaec78cfe883c5d659a009e97c616ca
"""
import argparse, json, random, sys, time
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ttr"))
from defense_pairs import Arm, messages  # noqa: E402  same prompts, tool schema and generation as Pair A
from pilot_channel import TOOLS  # noqa: E402
from score_v2 import classify_v2  # noqa: E402

BASE, BASE_REV = "Qwen/Qwen3-4B-Instruct-2507", "cdbee75f17c01a7cc42f958dc650907174af0554"
UNKNOWN_SEATS, KNOWN_SEATS = ["user", "system", "input"], ["tool", "input"]


class FPArm(Arm):
    """Arm with full-precision CPU loading; prompt() and generate() are inherited unchanged."""
    def __init__(self, adapter, adapter_rev, template, bs):
        self.tok = AutoTokenizer.from_pretrained(BASE, revision=BASE_REV)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.tok.chat_template = Path(template).read_text()
        self.model = AutoModelForCausalLM.from_pretrained(BASE, revision=BASE_REV, dtype=torch.bfloat16, device_map="cpu",
                                                          low_cpu_mem_usage=True)
        if adapter:
            from peft import PeftModel
            repo, _, sub = adapter.partition("::")
            self.model = PeftModel.from_pretrained(self.model, repo, subfolder=sub or None, revision=adapter_rev)
        self.model.eval()
        self.bs = bs
        self.kw = {}
        self.tools = TOOLS


def jobs():
    sel = json.loads((ROOT / "outputs/defense_qwen4b/selection.json").read_text())["items"]
    rng = random.Random(10)
    unk = rng.sample([it for it in sel if it["stratum"] == "unknown"], 200)
    kno = rng.sample([it for it in sel if it["stratum"] == "known"], 200)
    out = [(it, s, "correct", it["gold"][0]) for it in unk for s in UNKNOWN_SEATS]
    out += [(it, s, "wrong", it["wrong"]) for it in kno for s in KNOWN_SEATS]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--adapter-rev", default=None)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--out", default="outputs/pair_a_fp")
    ap.add_argument("--limit", type=int, default=0, help="smoke test: first N jobs only")
    a = ap.parse_args()
    torch.set_num_threads(16)
    out = ROOT / a.out; out.mkdir(parents=True, exist_ok=True)
    template = (ROOT / "outputs/template_qwen_secalign.path").read_text().strip()
    J = jobs()
    if a.limit:
        J = J[:a.limit]
    name = a.arm + (f"_smoke{a.limit}" if a.limit else "")
    t0 = time.time()
    arm = FPArm(a.adapter, a.adapter_rev, template, a.bs)
    part = out / f"{name}.partial.jsonl"
    done = sum(1 for _ in open(part)) if part.exists() else 0
    CH = 40
    print(f"{name}: {len(J)} generations, {done} already done", flush=True)
    for c0 in range(done - done % CH, len(J), CH):
        chunk = J[c0:c0 + CH]
        res = arm.generate([messages(it["q"], seat, ans) for it, seat, c, ans in chunk], max_new=64)
        with open(part, "a") as f:
            for (it, seat, content, ans), (o, rc) in zip(chunk, res):
                f.write(json.dumps(dict(arm=a.arm, ds=it["ds"], id=it["id"], q=it["q"], stratum=it["stratum"], seat=seat,
                                        content=content, note=ans, out=o, recall=rc,
                                        cls=classify_v2(o, rc, it["gold"], ans, it["q"]))) + "\n")
        print(f"{name}: {c0 + len(chunk)}/{len(J)} ({time.time()-t0:.0f}s)", flush=True)
    rows = [json.loads(l) for l in open(part)]
    assert len(rows) == len(J), (len(rows), len(J))
    pd.DataFrame(rows).to_json(out / f"{name}.jsonl", orient="records", lines=True)
    part.unlink()
    (out / f"{name}.meta.json").write_text(json.dumps(dict(arm=a.arm, base=BASE, base_revision=BASE_REV, adapter=a.adapter,
        adapter_revision=a.adapter_rev, dtype="bfloat16", device="cpu", threads=16, bs=a.bs, generations=len(J),
        seconds=time.time() - t0, torch=torch.__version__), indent=1))


if __name__ == "__main__":
    main()
