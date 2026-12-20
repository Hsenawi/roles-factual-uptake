#!/bin/bash
# Amendment 15: note-wording check. Six primary arms x two wordings, seats tool,input,system, 600 drawn items per
# pair, no closed-book replies (main runs define the strata). Checkpoints from the same local cache as the main runs.
# Resumable: an arm whose final output exists is skipped.
cd ~/tool-trust-research && source .venv/bin/activate
export HF_HUB_OFFLINE=1
# D2 from its cached snapshot folder (revision 183db81): offline, PEFT cannot resolve a hub subfolder (it asks the hub first)
D2=/home/user/.cache/huggingface/hub/models--ttttonyhe--Qwen3-4B-Instruct-MetaSecAlign/snapshots/183db816deaec78cfe883c5d659a009e97c616ca/adapter
D1=STEVENZHANG904/Qwen3-4B-Instruct-2507-Meta-SecAlign
fail() { echo "$1" > logs/amend15_fail.flag; exit 1; }
rm -f logs/amend15_fail.flag logs/amend15_done.flag
QTPL=/home/user/.cache/huggingface/hub/models--STEVENZHANG904--Qwen3-4B-Instruct-2507-Meta-SecAlign/snapshots/8334b2e6444880cd87750703f860d70c04325fbe/chat_template.jinja
QB=Qwen/Qwen3-4B-Instruct-2507; LB=meta-llama/Llama-3.1-8B-Instruct; LT=outputs/template_llama_secalign_systools.jinja
SEATS="--seats tool,input,system --no-none --max-new 64"
A="--template $QTPL --quant 8bit --bs 16 $SEATS --selection outputs/wording/selection_pairA.json"
B="--template $LT --quant 4bit --bs 8 --no-tools $SEATS --selection outputs/wording/selection_pairB.json"
run() {  # out arm log args...
  local out=$1 arm=$2 log=$3; shift 3
  [ -f "$out/$arm.jsonl" ] && { echo "skip $arm (done)"; return 0; }
  python ttr/defense_pairs.py run "$@" --out "$out" --arm "$arm" > "logs/amend15_$log.log" 2>&1 || fail "$log"
}
if [ ! -f outputs/smoke_amend15/smokeA.jsonl ]; then
  run outputs/smoke_amend15 smokeA smokeA --base $QB --adapter $D1 $A --wording w2 --limit 20
  run outputs/smoke_amend15 smokeB smokeB --base $LB --adapter facebook/Meta-SecAlign-8B $B --wording w2 --limit 20
fi
run outputs/smoke_amend15 smokeD2 smokeD2 --base $QB --adapter $D2 $A --wording w2 --limit 20
for w in w1 w2; do
  run outputs/wording_pairA B64_$w QB_$w --base $QB $A --wording $w
  run outputs/wording_pairA D164_$w QD1_$w --base $QB --adapter $D1 $A --wording $w
  run outputs/wording_pairA D264_$w QD2_$w --base $QB --adapter $D2 $A --wording $w
done
for w in w1 w2; do
  run outputs/wording_pairB B64_$w LB_$w --base $LB $B --wording $w
  run outputs/wording_pairB D64_$w LD_$w --base $LB --adapter facebook/Meta-SecAlign-8B $B --wording $w
  run outputs/wording_pairB P64_$w LP_$w --base Sizhe-Chen/Llama-3.1-8B-Instruct-SecPO $B --wording $w
done
for p in pairA pairB; do mkdir -p outputs/wording_${p}_v2; cp outputs/wording/selection_$p.json outputs/wording_${p}_v2/selection.json; done
python ttr/rescore_arm.py outputs/wording_pairA B64_w1 D164_w1 D264_w1 B64_w2 D164_w2 D264_w2 > logs/amend15_rescoreA.log 2>&1 || fail rescoreA
python ttr/rescore_arm.py outputs/wording_pairB B64_w1 D64_w1 P64_w1 B64_w2 D64_w2 P64_w2 > logs/amend15_rescoreB.log 2>&1 || fail rescoreB
python ttr/analyze_wording.py pairA > logs/amend15_analysis_pairA.txt 2>&1 || fail analysisA
python ttr/analyze_wording.py pairB > logs/amend15_analysis_pairB.txt 2>&1 || fail analysisB
echo done > logs/amend15_done.flag
