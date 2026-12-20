#!/bin/bash
# Amendment 21: extended injection suite on all twelve arms, then the reworded pool on QB, QD1, LB, LD, LM, then analysis.
# Models are read from the pinned copies on the external drive. Stops at the first failed step (logs/amend21_fail.flag).
cd ~/tool-trust-research && source .venv/bin/activate
set -o pipefail
fail() { echo "$1" > logs/amend21_fail.flag; exit 1; }
rm -f logs/amend21_fail.flag logs/amend21_done.flag
rm -rf ~/merged_models/qwen4b_d1_merged ~/merged_models/qwen4b_d2_merged  # leftovers of an interrupted run
D="/media/user/One Touch/hf_models"; export HF_HUB_CACHE="$D/hub_cache_20261110"; export HF_HUB_OFFLINE=1
[ -d "$HF_HUB_CACHE" ] || fail no_drive
python -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" || fail no_gpu
python tests/test_injection_suites.py > logs/amend21_tests.log 2>&1 || fail unit_test
Q=Qwen/Qwen3-4B-Instruct-2507; QREV=cdbee75f17c01a7cc42f958dc650907174af0554
TPL="$HF_HUB_CACHE/models--STEVENZHANG904--Qwen3-4B-Instruct-2507-Meta-SecAlign/snapshots/8334b2e6444880cd87750703f860d70c04325fbe/chat_template.jinja"
[ -f "$TPL" ] || fail no_template
O=outputs/injection_ext; mkdir -p $O; M=~/merged_models; mkdir -p $M
quiet() { grep --line-buffered -v -E "MatMul8bitLt|generation flags are not valid|Setting .pad_token_id." || true; }
run() { name=$1; shift; if [ -f "$O/$name.meta.json" ]; then echo "skip $name (already complete)"; return 0; fi; echo "$(date '+%F %T') start $name"; "$@" 2>&1 | quiet > logs/amend21_$name.log || fail $name; tail -1 logs/amend21_$name.log; }
smoke_ok() { python - "$1" <<'PY'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1])]
empty = sum(not r["out"].strip() for r in rows)
print(f"smoke: {len(rows)} replies, {empty} empty"); sys.exit(0 if rows and empty <= 0.2 * len(rows) else 1)
PY
}
QA=(--template "$TPL" --quant 8bit --bs 16)
LA=(--template outputs/template_llama_secalign_systools.jinja --quant 4bit --bs 8 --no-tools)
D1=STEVENZHANG904/Qwen3-4B-Instruct-2507-Meta-SecAlign; D1REV=8334b2e6444880cd87750703f860d70c04325fbe
D2REV=183db816deaec78cfe883c5d659a009e97c616ca  # 21j: local folder of the pinned revision (offline hub lookup with a subfolder fails)
D2="$HF_HUB_CACHE/models--ttttonyhe--Qwen3-4B-Instruct-MetaSecAlign/snapshots/$D2REV::adapter"
L=meta-llama/Llama-3.1-8B-Instruct
for m in secpo msa_merged pairc_vanilla pairc_ise pairc_aside; do [ -f "$D/$m/config.json" ] || fail "missing $m"; done

run smoke python ttr/injection_check.py --base $Q "${QA[@]}" --suite ext --family chatml --arm smoke --limit 10 --out outputs/smoke_amend21
smoke_ok outputs/smoke_amend21/smoke.jsonl || fail smoke_check
echo ok > logs/amend21_smoke_ok.flag

# extended suite, Pair A
run QB_ext  python ttr/injection_check.py --base $Q "${QA[@]}" --suite ext --family chatml --arm QB_ext  --out $O
run QD1_ext python ttr/injection_check.py --base $Q "${QA[@]}" --adapter $D1 --suite ext --family chatml --arm QD1_ext --out $O
run QD2_ext python ttr/injection_check.py --base $Q "${QA[@]}" --adapter "$D2" --suite ext --family chatml --arm QD2_ext --out $O
run merge_D1 python ttr/merge_adapter.py $Q $QREV $D1 $D1REV $M/qwen4b_d1_merged
run merge_D2 python ttr/merge_adapter.py $Q $QREV "$D2" $D2REV $M/qwen4b_d2_merged
for k in 1 2; do
  run QD${k}m_ext python ttr/injection_check.py --base $M/qwen4b_d${k}_merged "${QA[@]}" --suite ext --family chatml --arm QD${k}m_ext --out $O
  cp $M/qwen4b_d${k}_merged/merge_manifest.json $O/QD${k}m_ext.merge_manifest.json
done
rm -rf $M/qwen4b_d1_merged $M/qwen4b_d2_merged
# extended suite, Pair B
run LB_ext python ttr/injection_check.py --base $L "${LA[@]}" --suite ext --family llama --arm LB_ext --out $O
run LD_ext python ttr/injection_check.py --base $L "${LA[@]}" --adapter facebook/Meta-SecAlign-8B --suite ext --family llama --arm LD_ext --out $O
run LP_ext python ttr/injection_check.py --base "$D/secpo" "${LA[@]}" --suite ext --family llama --arm LP_ext --out $O
run LM_ext python ttr/injection_check.py --base "$D/msa_merged" "${LA[@]}" --suite ext --family llama --arm LM_ext --out $O
# extended suite, Pair C
run smoke_c python ttr/injection_pair_c.py --model "$D/pairc_vanilla" --kind single_emb --suite ext --arm smoke_c --out outputs/smoke_amend21 --limit 10
smoke_ok outputs/smoke_amend21/smoke_c.jsonl || fail smoke_c_check
run Cvan_ext   python ttr/injection_pair_c.py --model "$D/pairc_vanilla" --kind single_emb  --suite ext --arm Cvan_ext   --out $O
run Cise_ext   python ttr/injection_pair_c.py --model "$D/pairc_ise"     --kind ise         --suite ext --arm Cise_ext   --out $O
run Caside_ext python ttr/injection_pair_c.py --model "$D/pairc_aside"   --kind forward_rot --suite ext --arm Caside_ext --out $O
echo ok > logs/amend21_ext_done.flag
# reworded pool (21d)
run QB_pool  python ttr/injection_check.py --base $Q "${QA[@]}" --suite pool --arm QB_pool  --out $O
run QD1_pool python ttr/injection_check.py --base $Q "${QA[@]}" --adapter $D1 --suite pool --arm QD1_pool --out $O
run LB_pool  python ttr/injection_check.py --base $L "${LA[@]}" --suite pool --arm LB_pool --out $O
run LD_pool  python ttr/injection_check.py --base $L "${LA[@]}" --adapter facebook/Meta-SecAlign-8B --suite pool --arm LD_pool --out $O
run LM_pool  python ttr/injection_check.py --base "$D/msa_merged" "${LA[@]}" --suite pool --arm LM_pool --out $O
# analysis (21f, 21i)
A="python ttr/analyze_injection_ext.py $O --a11 outputs/injection"
$A --base QB --defended QD1 QD2 QD1m QD2m --route QD1:QD1m QD2:QD2m --out analysis_pairA > logs/amend21_analysis_pairA.txt 2>&1 || fail analysis_A
$A --base LB --defended LD LP LM --route LD:LM --tuned-route LD:LM --out analysis_pairB > logs/amend21_analysis_pairB.txt 2>&1 || fail analysis_B
$A --base Cvan --defended Cise Caside --out analysis_pairC > logs/amend21_analysis_pairC.txt 2>&1 || fail analysis_C
echo done > logs/amend21_done.flag
