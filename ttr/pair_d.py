"""Amendment 20: Pair D runner (Qwen3.6-27B base, Meta-SecAlign, SecPO; bfloat16, no quantization, thinking off).

Wraps ttr/defense_pairs.py and ttr/injection_check.py without changing them: their Arm is replaced by ArmD, which
  - loads the model in bfloat16 with no quantization (the --quant argument of the wrapped script is ignored),
  - uses the class the checkpoint declares (Qwen3_5ForConditionalGeneration -> AutoModelForImageTextToText),
  - stops if any weight is missing or unexpected, so a wrong class cannot leave layers at random values,
  - passes enable_thinking=False to the chat template, as both model cards require.
After a run the arm's meta.json is completed with the true precision and the library versions.

Usage: python ttr/pair_d.py pairs     <defense_pairs.py arguments>
       python ttr/pair_d.py injection <injection_check.py arguments>
Environment: PAIRD_DEVICE (default cuda; cpu for the local code-path test).
"""
import json, os, sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
import defense_pairs as dp


def load_model(base, device):
    import transformers
    from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText
    arch = (AutoConfig.from_pretrained(base).architectures or [""])[0]
    cls = AutoModelForImageTextToText if arch.endswith("ForConditionalGeneration") else AutoModelForCausalLM
    model, info = cls.from_pretrained(base, dtype=torch.bfloat16, device_map=device, output_loading_info=True)
    bad = {k: v for k, v in info.items() if k in ("missing_keys", "unexpected_keys", "mismatched_keys") and v}
    if bad:
        raise SystemExit(f"weights did not load cleanly with {cls.__name__}: " + json.dumps({k: list(v)[:5] for k, v in bad.items()}))
    return model, dict(model_class=type(model).__name__, architecture=arch, transformers=transformers.__version__,
                       torch=torch.__version__, precision="bfloat16, no quantization", enable_thinking=False)


class ArmD(dp.Arm):
    env = {}

    def __init__(self, base, adapter, template, quant, bs, tools_in_system=False, no_tools=False):
        from transformers import AutoTokenizer
        if adapter:
            raise SystemExit("Pair D uses merged checkpoints only; no adapter")
        self.tok = AutoTokenizer.from_pretrained(base)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        if template:
            self.tok.chat_template = Path(template).read_text()
        self.model, ArmD.env = load_model(base, os.environ.get("PAIRD_DEVICE", "cuda"))
        self.model.eval()
        self.bs = bs
        self.kw = dict(enable_thinking=False)
        self.tools = None if no_tools else dp.TOOLS


def complete_meta(argv):
    """Overwrite the quant field written by the wrapped script and add the environment."""
    a = dict(zip(argv[::1], argv[1::1]))
    out, arm = a.get("--out"), a.get("--arm")
    if not (out and arm):
        return
    p = Path(out, f"{arm}.meta.json")
    if p.exists():
        m = json.loads(p.read_text())
        m["quant"] = "none (bfloat16)"
        m["pair_d_env"] = ArmD.env
        p.write_text(json.dumps(m, indent=1))


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ("pairs", "injection"):
        sys.exit(__doc__)
    mode = sys.argv.pop(1)
    dp.Arm = ArmD
    if mode == "pairs":
        dp.main()
    else:
        import injection_check as ic
        ic.Arm = ArmD
        ic.main()
    complete_meta(sys.argv[1:])


if __name__ == "__main__":
    main()
