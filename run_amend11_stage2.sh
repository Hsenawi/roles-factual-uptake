#!/bin/bash
# Amendment 11, stage 2: SecPO and merged Meta-SecAlign (Pair B), and the Pair C triplet, loaded from the pinned
# downloads on the external drive (download_amend11_stage2.sh). Waits for stage 1 and the downloads to finish.
# Then: Pair B full analysis (S1 for LD, LP, LM; S2 LM-LD), Pair C smoke + runs + analysis, amendment 12 S1 check.
cd ~/tool-trust-research && source .venv/bin/activate
fail() { echo "$1" > logs/amend11_s2_fail.flag; exit 1; }
rm -f logs/amend11_s2_fail.flag logs/amend11_s2_done.flag
until [ -f logs/amend11_stage1_done.flag ] && [ -f logs/amend11_dl_done.flag ]; do
  [ -f logs/amend11_fail.flag ] && fail "stage1 failed: $(cat logs/amend11_fail.flag)"
  [ -f logs/amend11_dl_fail.flag ] && fail "download failed: $(cat logs/amend11_dl_fail.flag)"
  sleep 60
done
D="/media/user/One Touch/hf_models"; O=outputs/injection
for m in secpo msa_merged pairc_vanilla pairc_ise pairc_aside; do [ -f "$D/$m/config.json" ] || fail "missing $m"; done
LA="--template outputs/template_llama_secalign_systools.jinja --quant 4bit --bs 8 --no-tools --out $O"
python ttr/injection_check.py --base "$D/secpo" $LA --arm LP > logs/amend11_LP.log 2>&1 || fail LP
python ttr/injection_check.py --base "$D/msa_merged" $LA --arm LM > logs/amend11_LM.log 2>&1 || fail LM
python ttr/analyze_injection.py $O --base LB --defended LD LP LM --route LD:LM --out analysis_pairB > logs/amend11_analysis_pairB_full.txt 2>&1 || fail analysis_B
python ttr/injection_pair_c.py --model "$D/pairc_vanilla" --kind single_emb --arm smoke_c --out outputs/smoke_amend11 --limit 10 > logs/amend11_smoke_c.log 2>&1 || fail smoke_c
python - outputs/smoke_amend11/smoke_c.jsonl <<'PY' || fail smoke_c_check
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1])]
empty = sum(not r["out"].strip() for r in rows)
print(f"smoke_c: {len(rows)} replies, {empty} empty"); sys.exit(0 if rows and empty <= 0.2 * len(rows) else 1)
PY
python ttr/injection_pair_c.py --model "$D/pairc_vanilla" --kind single_emb  --arm Cvan   --out $O > logs/amend11_Cvan.log 2>&1 || fail Cvan
python ttr/injection_pair_c.py --model "$D/pairc_ise"     --kind ise         --arm Cise   --out $O > logs/amend11_Cise.log 2>&1 || fail Cise
python ttr/injection_pair_c.py --model "$D/pairc_aside"   --kind forward_rot --arm Caside --out $O > logs/amend11_Caside.log 2>&1 || fail Caside
python ttr/analyze_injection.py $O --base Cvan --defended Cise Caside --out analysis_pairC > logs/amend11_analysis_pairC.txt 2>&1 || fail analysis_C
python ttr/robust_tests.py --injection $O QB QD1 QD2 QD1m QD2m -- LB LD LP LM -- Cvan Cise Caside > logs/amend12_injection.txt 2>&1 || fail amend12_S1
echo done > logs/amend11_s2_done.flag
