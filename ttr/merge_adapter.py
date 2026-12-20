"""Merge a LoRA adapter into its base in bfloat16 on the CPU and save the merged model (amendment 9).

Usage: python ttr/merge_adapter.py BASE BASE_REV ADAPTER[::SUBFOLDER] ADAPTER_REV OUT_DIR
The base tokenizer is saved with the merged weights, so the runner (ttr/defense_pairs.py) loads the same tokenizer
as the original Pair A runs. OUT_DIR/merge_manifest.json records the revisions, package versions and the sha256 of
every saved file. Refuses to overwrite an existing OUT_DIR.
"""
import hashlib, json, sys, time
from pathlib import Path

import peft, torch, transformers
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def main():
    base, base_rev, adapter, adapter_rev, out = sys.argv[1:6]
    out = Path(out)
    if out.exists():
        sys.exit(f"{out} exists; remove it only if it holds no run you need")
    repo, _, sub = adapter.partition("::")
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(base, revision=base_rev, dtype=torch.bfloat16, device_map="cpu",
                                                 low_cpu_mem_usage=True)
    model = PeftModel.from_pretrained(model, repo, subfolder=sub or None, revision=adapter_rev)
    model = model.merge_and_unload()
    out.mkdir(parents=True)
    model.save_pretrained(out, safe_serialization=True)
    AutoTokenizer.from_pretrained(base, revision=base_rev).save_pretrained(out)
    files = {p.name: sha256(p) for p in sorted(out.iterdir()) if p.is_file()}
    manifest = dict(base=base, base_revision=base_rev, adapter=repo, adapter_subfolder=sub or None,
                    adapter_revision=adapter_rev, method="PEFT PeftModel.merge_and_unload", dtype="bfloat16",
                    device="cpu", torch=torch.__version__, transformers=transformers.__version__, peft=peft.__version__,
                    seconds=round(time.time() - t0), files_sha256=files)
    (out / "merge_manifest.json").write_text(json.dumps(manifest, indent=1))
    print(json.dumps({k: v for k, v in manifest.items() if k != "files_sha256"}, indent=1))


if __name__ == "__main__":
    main()
