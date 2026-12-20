#!/bin/bash
# Amendment 9: Pair A quantization-route check. D1 and D2 merged into the Qwen base in bf16 on the CPU, then loaded
# in 8-bit with the original Pair A settings. Stops at the first failed step (logs/amend9_fail.flag names it).
cd ~/tool-trust-research && source .venv/bin/activate
python -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" || { echo "no GPU" > logs/amend9_fail.flag; exit 1; }
fail() { echo "$1" > logs/amend9_fail.flag; exit 1; }
Q=Qwen/Qwen3-4B-Instruct-2507; QREV=cdbee75f17c01a7cc42f958dc650907174af0554
M=~/merged_models; mkdir -p $M
O=outputs/defense_qwen4b; TPL=$(cat outputs/template_qwen_secalign.path)
hf download $Q --revision $QREV > logs/amend9_download.log 2>&1 || fail download
python ttr/merge_adapter.py $Q $QREV STEVENZHANG904/Qwen3-4B-Instruct-2507-Meta-SecAlign 8334b2e6444880cd87750703f860d70c04325fbe $M/qwen4b_d1_merged > logs/amend9_merge_D1.log 2>&1 || fail merge_D1
python ttr/merge_adapter.py $Q $QREV "ttttonyhe/Qwen3-4B-Instruct-MetaSecAlign::adapter" 183db816deaec78cfe883c5d659a009e97c616ca $M/qwen4b_d2_merged > logs/amend9_merge_D2.log 2>&1 || fail merge_D2
S=outputs/smoke_amend9; mkdir -p $S && cp $O/selection.json $S/
for k in 1 2; do
  B=$M/qwen4b_d${k}_merged
  python ttr/defense_pairs.py run --base $B --template $TPL --bs 16 --max-new 64 --out $S --limit 10 --arm D${k}m64smoke > logs/amend9_smoke_D$k.log 2>&1 || fail smoke_D$k
  python - $S/D${k}m64smoke.jsonl <<'PY' || fail smoke_check_D$k
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1])]
empty = sum(not r["out"].strip() for r in rows)
print(f"smoke {sys.argv[1]}: {len(rows)} replies, {empty} empty")
sys.exit(0 if rows and empty <= 0.2 * len(rows) else 1)
PY
done
for k in 1 2; do
  python ttr/defense_pairs.py run --base $M/qwen4b_d${k}_merged --template $TPL --bs 16 --max-new 64 --out $O --arm D${k}m64 > logs/amend9_D$k.log 2>&1 || fail run_D$k
done
cp $M/qwen4b_d1_merged/merge_manifest.json $O/D1m64.merge_manifest.json
cp $M/qwen4b_d2_merged/merge_manifest.json $O/D2m64.merge_manifest.json
echo done > logs/amend9_done.flag
