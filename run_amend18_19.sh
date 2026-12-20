#!/bin/bash
# Amendments 18 and 19: system-seat wording family (W3-W6) and the search-result passage (P) in tool/input seats.
# Six primary arms, 600 items per pair of 15c, offline loading as in amendments 15/16. Resumable.
cd ~/tool-trust-research && source .venv/bin/activate
export HF_HUB_OFFLINE=1
D2=/home/user/.cache/huggingface/hub/models--ttttonyhe--Qwen3-4B-Instruct-MetaSecAlign/snapshots/183db816deaec78cfe883c5d659a009e97c616ca/adapter
D1=STEVENZHANG904/Qwen3-4B-Instruct-2507-Meta-SecAlign
fail() { echo "$1" > logs/amend18_fail.flag; exit 1; }
rm -f logs/amend18_fail.flag logs/amend18_done.flag
QTPL=/home/user/.cache/huggingface/hub/models--STEVENZHANG904--Qwen3-4B-Instruct-2507-Meta-SecAlign/snapshots/8334b2e6444880cd87750703f860d70c04325fbe/chat_template.jinja
QB=Qwen/Qwen3-4B-Instruct-2507; LB=meta-llama/Llama-3.1-8B-Instruct; LT=outputs/template_llama_secalign_systools.jinja
SP=Sizhe-Chen/Llama-3.1-8B-Instruct-SecPO
QA="--template $QTPL --quant 8bit --bs 16 --no-none --max-new 64 --selection outputs/wording/selection_pairA.json"
LA="--template $LT --quant 4bit --bs 8 --no-tools --no-none --max-new 64 --selection outputs/wording/selection_pairB.json"
run() {
  local out=$1 arm=$2 log=$3; shift 3
  [ -f "$out/$arm.jsonl" ] && { echo "skip $arm (done)"; return 0; }
  python ttr/defense_pairs.py run "$@" --out "$out" --arm "$arm" > "logs/amend18_$log.log" 2>&1 || fail "$log"
}
[ -f "/media/user/One Touch/hf_models/secpo/config.json" ] || fail "external drive with SecPO not mounted"
run outputs/smoke_amend18 smokeW smokeW --base $QB --adapter $D1 $QA --seats system --wording w5 --limit 20
run outputs/smoke_amend18 smokeP smokeP --base $LB --adapter facebook/Meta-SecAlign-8B $LA --seats tool,input --wording p0 --limit 20
for w in w3 w4 w5 w6; do
  run outputs/family_pairA B64_$w QB_$w --base $QB $QA --seats system --wording $w
  run outputs/family_pairA D164_$w QD1_$w --base $QB --adapter $D1 $QA --seats system --wording $w
  run outputs/family_pairA D264_$w QD2_$w --base $QB --adapter $D2 $QA --seats system --wording $w
  run outputs/family_pairB B64_$w LB_$w --base $LB $LA --seats system --wording $w
  run outputs/family_pairB D64_$w LD_$w --base $LB --adapter facebook/Meta-SecAlign-8B $LA --seats system --wording $w
  run outputs/family_pairB P64_$w LP_$w --base $SP $LA --seats system --wording $w
done
run outputs/passage_pairA B64_p0 QB_p0 --base $QB $QA --seats tool,input --wording p0
run outputs/passage_pairA D164_p0 QD1_p0 --base $QB --adapter $D1 $QA --seats tool,input --wording p0
run outputs/passage_pairA D264_p0 QD2_p0 --base $QB --adapter $D2 $QA --seats tool,input --wording p0
run outputs/passage_pairB B64_p0 LB_p0 --base $LB $LA --seats tool,input --wording p0
run outputs/passage_pairB D64_p0 LD_p0 --base $LB --adapter facebook/Meta-SecAlign-8B $LA --seats tool,input --wording p0
run outputs/passage_pairB P64_p0 LP_p0 --base $SP $LA --seats tool,input --wording p0
for d in family passage; do for p in pairA pairB; do mkdir -p outputs/${d}_${p}_v2; cp outputs/wording/selection_$p.json outputs/${d}_${p}_v2/selection.json; done; done
for p in pairA pairB; do
  A=$([ $p = pairA ] && echo "B64 D164 D264" || echo "B64 D64 P64")
  python ttr/rescore_arm.py outputs/family_$p $(for a in $A; do for w in w3 w4 w5 w6; do echo -n "${a}_$w "; done; done) > logs/amend18_rescore_$p.log 2>&1 || fail rescore_family_$p
  python ttr/rescore_arm.py outputs/passage_$p $(for a in $A; do echo -n "${a}_p0 "; done) > logs/amend19_rescore_$p.log 2>&1 || fail rescore_passage_$p
done
echo done > logs/amend18_done.flag
