#!/bin/bash
# Amendment 13: after stage 2, rescore Pair C and rerun its analysis and the amendment-12 injection check.
cd ~/tool-trust-research && source .venv/bin/activate
O=outputs/injection
rm -f logs/amend13_done.flag logs/amend13_fail.flag
until [ -f logs/amend11_s2_done.flag ] || [ -f logs/amend11_s2_fail.flag ]; do sleep 60; done
[ -f logs/amend11_s2_fail.flag ] && grep -qv "analysis_C\|amend12_S1" logs/amend11_s2_fail.flag && { echo "stage2: $(cat logs/amend11_s2_fail.flag)" > logs/amend13_fail.flag; exit 1; }
for f in analysis_pairC.csv analysis_pairC.json; do [ -f $O/$f ] && mv $O/$f $O/${f%.*}_rule11e.${f##*.}; done
for f in logs/amend11_analysis_pairC.txt logs/amend12_injection.txt; do [ -f $f ] && mv $f ${f%.txt}_rule11e.txt; done
python ttr/rescore_pair_c.py $O Cvan Cise Caside > logs/amend13_rescore.txt 2>&1 || { echo rescore > logs/amend13_fail.flag; exit 1; }
python ttr/analyze_injection.py $O --base Cvan --defended Cise Caside --out analysis_pairC > logs/amend11_analysis_pairC.txt 2>&1 || { echo analysis_C > logs/amend13_fail.flag; exit 1; }
python ttr/robust_tests.py --injection $O QB QD1 QD2 QD1m QD2m -- LB LD LP LM -- Cvan Cise Caside > logs/amend12_injection.txt 2>&1 || { echo amend12 > logs/amend13_fail.flag; exit 1; }
echo done > logs/amend13_done.flag
