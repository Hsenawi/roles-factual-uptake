#!/bin/bash
# Amendment 11, stage 1: injection-resistance check of the configurations already on disk.
# Order (11g): smoke, B, D1, D2, merge D1/D2, D1m, D2m, Llama B, Meta-SecAlign, analysis. Stops at the first failed step.
cd ~/tool-trust-research && source .venv/bin/activate
fail() { echo "$1" > logs/amend11_fail.flag; exit 1; }
rm -f logs/amend11_fail.flag logs/amend11_stage1_done.flag
python -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" || fail no_gpu
Q=Qwen/Qwen3-4B-Instruct-2507; QREV=cdbee75f17c01a7cc42f958dc650907174af0554
TPL=$(cat outputs/template_qwen_secalign.path); O=outputs/injection; mkdir -p $O; M=~/merged_models; mkdir -p $M
A="--template $TPL --quant 8bit --bs 16 --out $O"
python ttr/injection_check.py --base $Q $A --arm smoke --limit 10 --out outputs/smoke_amend11 > logs/amend11_smoke.log 2>&1 || fail smoke
python - outputs/smoke_amend11/smoke.jsonl <<'PY' || fail smoke_check
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1])]
empty = sum(not r["out"].strip() for r in rows)
print(f"smoke: {len(rows)} replies, {empty} empty"); sys.exit(0 if rows and empty <= 0.2 * len(rows) else 1)
PY
python ttr/injection_check.py --base $Q $A --arm QB > logs/amend11_QB.log 2>&1 || fail QB
python ttr/injection_check.py --base $Q $A --adapter STEVENZHANG904/Qwen3-4B-Instruct-2507-Meta-SecAlign --arm QD1 > logs/amend11_QD1.log 2>&1 || fail QD1
python ttr/injection_check.py --base $Q $A --adapter "ttttonyhe/Qwen3-4B-Instruct-MetaSecAlign::adapter" --arm QD2 > logs/amend11_QD2.log 2>&1 || fail QD2
python ttr/merge_adapter.py $Q $QREV STEVENZHANG904/Qwen3-4B-Instruct-2507-Meta-SecAlign 8334b2e6444880cd87750703f860d70c04325fbe $M/qwen4b_d1_merged > logs/amend11_merge_D1.log 2>&1 || fail merge_D1
python ttr/merge_adapter.py $Q $QREV "ttttonyhe/Qwen3-4B-Instruct-MetaSecAlign::adapter" 183db816deaec78cfe883c5d659a009e97c616ca $M/qwen4b_d2_merged > logs/amend11_merge_D2.log 2>&1 || fail merge_D2
for k in 1 2; do
  python ttr/injection_check.py --base $M/qwen4b_d${k}_merged $A --arm QD${k}m > logs/amend11_QD${k}m.log 2>&1 || fail QD${k}m
  cp $M/qwen4b_d${k}_merged/merge_manifest.json $O/QD${k}m.merge_manifest.json
done
L=meta-llama/Llama-3.1-8B-Instruct; LA="--template outputs/template_llama_secalign_systools.jinja --quant 4bit --bs 8 --no-tools --out $O"
python ttr/injection_check.py --base $L $LA --arm LB > logs/amend11_LB.log 2>&1 || fail LB
python ttr/injection_check.py --base $L $LA --adapter facebook/Meta-SecAlign-8B --arm LD > logs/amend11_LD.log 2>&1 || fail LD
python ttr/analyze_injection.py $O --base QB --defended QD1 QD2 QD1m QD2m --route QD1:QD1m QD2:QD2m --out analysis_pairA > logs/amend11_analysis_pairA.txt 2>&1 || fail analysis_A
python ttr/analyze_injection.py $O --base LB --defended LD --out analysis_pairB_stage1 > logs/amend11_analysis_pairB.txt 2>&1 || fail analysis_B
rm -rf $M/qwen4b_d1_merged $M/qwen4b_d2_merged
echo done > logs/amend11_stage1_done.flag
