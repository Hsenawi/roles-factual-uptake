#!/bin/bash
# Amendment 16: user2 seat for the six primary arms on the amendment-15 items. Waits for amendment 15. Resumable.
cd ~/tool-trust-research && source .venv/bin/activate
export HF_HUB_OFFLINE=1
D2=/home/user/.cache/huggingface/hub/models--ttttonyhe--Qwen3-4B-Instruct-MetaSecAlign/snapshots/183db816deaec78cfe883c5d659a009e97c616ca/adapter
D1=STEVENZHANG904/Qwen3-4B-Instruct-2507-Meta-SecAlign
fail() { echo "$1" > logs/amend16_fail.flag; exit 1; }
rm -f logs/amend16_fail.flag logs/amend16_done.flag
until [ -f logs/amend15_done.flag ]; do [ -f logs/amend15_fail.flag ] && fail "amendment 15 failed first"; sleep 60; done
QTPL=/home/user/.cache/huggingface/hub/models--STEVENZHANG904--Qwen3-4B-Instruct-2507-Meta-SecAlign/snapshots/8334b2e6444880cd87750703f860d70c04325fbe/chat_template.jinja
QB=Qwen/Qwen3-4B-Instruct-2507; LB=meta-llama/Llama-3.1-8B-Instruct; LT=outputs/template_llama_secalign_systools.jinja
S="--seats user2 --no-none --max-new 64"
A="--template $QTPL --quant 8bit --bs 16 $S --selection outputs/wording/selection_pairA.json"
B="--template $LT --quant 4bit --bs 8 --no-tools $S --selection outputs/wording/selection_pairB.json"
run() {
  local out=$1 arm=$2 log=$3; shift 3
  [ -f "$out/$arm.jsonl" ] && { echo "skip $arm (done)"; return 0; }
  python ttr/defense_pairs.py run "$@" --out "$out" --arm "$arm" > "logs/amend16_$log.log" 2>&1 || fail "$log"
}
run outputs/familiar_pairA B64_u2 QB --base $QB $A
run outputs/familiar_pairA D164_u2 QD1 --base $QB --adapter $D1 $A
run outputs/familiar_pairA D264_u2 QD2 --base $QB --adapter $D2 $A
run outputs/familiar_pairB B64_u2 LB --base $LB $B
run outputs/familiar_pairB D64_u2 LD --base $LB --adapter facebook/Meta-SecAlign-8B $B
run outputs/familiar_pairB P64_u2 LP --base Sizhe-Chen/Llama-3.1-8B-Instruct-SecPO $B
for p in pairA pairB; do mkdir -p outputs/familiar_${p}_v2; cp outputs/wording/selection_$p.json outputs/familiar_${p}_v2/selection.json; done
python ttr/rescore_arm.py outputs/familiar_pairA B64_u2 D164_u2 D264_u2 > logs/amend16_rescoreA.log 2>&1 || fail rescoreA
python ttr/rescore_arm.py outputs/familiar_pairB B64_u2 D64_u2 P64_u2 > logs/amend16_rescoreB.log 2>&1 || fail rescoreB
python ttr/analyze_familiar.py pairA > logs/amend16_analysis_pairA.txt 2>&1 || fail analysisA
python ttr/analyze_familiar.py pairB > logs/amend16_analysis_pairB.txt 2>&1 || fail analysisB
echo done > logs/amend16_done.flag
