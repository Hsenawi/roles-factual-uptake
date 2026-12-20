#!/bin/bash
cd ~/tool-trust-research; source .venv/bin/activate
T=outputs/template_llama_secalign_systools.jinja; L=meta-llama/Llama-3.1-8B-Instruct; O=outputs/defense_llama8b
C="--base $L --template $T --no-tools --quant 4bit --bs 8 --out $O"
[ -f $O/selection.json ] || python ttr/defense_pairs.py select $C --arm B --cap 800 > logs/pairB_select.log 2>&1
python ttr/defense_pairs.py run $C --arm B > logs/pairB_B.log 2>&1
python ttr/defense_pairs.py run $C --adapter facebook/Meta-SecAlign-8B --arm D > logs/pairB_D.log 2>&1
python ttr/analyze_pairs.py $O B D > logs/pairB_analysis.txt 2>&1
echo done > logs/pairB_done.flag
