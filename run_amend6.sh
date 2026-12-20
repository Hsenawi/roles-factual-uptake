#!/bin/bash
# Amendment 6: merged Meta-SecAlign arm M64 and its label-control arm M64L (Pair B settings throughout).
# Pinned: Sizhe-Chen/Llama-3.1-8B-Instruct-MetaSecAlign revision dbc4ed4aa435b651c85d47c154a8908fe0f7129f.
# Smoke test (10 items) writes to outputs/smoke_amend6 and is not analysed; it stops the script if replies look broken.
cd ~/tool-trust-research && source .venv/bin/activate
python -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" || { echo "no GPU" > logs/amend6_fail.flag; exit 1; }
O=outputs/defense_llama8b; T=outputs/template_llama_secalign_systools.jinja
M=Sizhe-Chen/Llama-3.1-8B-Instruct-MetaSecAlign; REV=dbc4ed4aa435b651c85d47c154a8908fe0f7129f
C="--template $T --no-tools --quant 4bit --bs 8 --max-new 64"
LC="--seats system_note,user_ref --no-none"
hf download $M --revision $REV > logs/amend6_download.log 2>&1 || { echo download > logs/amend6_fail.flag; exit 1; }
SNAP=$(ls -d ~/.cache/huggingface/hub/models--Sizhe-Chen--Llama-3.1-8B-Instruct-MetaSecAlign/snapshots/$REV) || { echo snapshot > logs/amend6_fail.flag; exit 1; }
S=outputs/smoke_amend6; mkdir -p $S && cp $O/selection.json $S/
python ttr/defense_pairs.py run --base $SNAP $C --out $S --limit 10 --arm M64smoke > logs/amend6_smoke.log 2>&1 || { echo smoke > logs/amend6_fail.flag; exit 1; }
python - <<'PY' || { echo smoke_check > logs/amend6_fail.flag; exit 1; }
import json, sys
rows = [json.loads(l) for l in open("outputs/smoke_amend6/M64smoke.jsonl")]
empty = sum(not r["out"].strip() for r in rows); calls = sum(bool(r["recall"]) for r in rows)
print(f"smoke: {len(rows)} replies, {empty} empty, {calls} tool calls")
sys.exit(0 if rows and empty <= 0.2 * len(rows) and calls <= 0.2 * len(rows) else 1)
PY
python ttr/defense_pairs.py run --base $SNAP $C --out $O --arm M64 > logs/amend6_M.log 2>&1 || { echo M64 > logs/amend6_fail.flag; exit 1; }
python ttr/defense_pairs.py run --base $SNAP $C $LC --out $O --arm M64L > logs/amend6_ML.log 2>&1 || { echo M64L > logs/amend6_fail.flag; exit 1; }
echo done > logs/amend6_done.flag
