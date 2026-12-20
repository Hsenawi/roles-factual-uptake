#!/bin/bash
# Amendment 4: same items, templates and settings as Pairs A and B, max_new_tokens 64. Arms saved as <arm>64.
cd ~/tool-trust-research && source .venv/bin/activate
python -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" || { echo "no GPU" > logs/amend4_fail.flag; exit 1; }
O=outputs/defense_llama8b; T=outputs/template_llama_secalign_systools.jinja; L=meta-llama/Llama-3.1-8B-Instruct
C="--base $L --template $T --no-tools --quant 4bit --bs 8 --max-new 64 --out $O"
python ttr/defense_pairs.py run $C --arm B64 > logs/amend4_llama_B.log 2>&1 || exit 1
python ttr/defense_pairs.py run $C --adapter facebook/Meta-SecAlign-8B --arm D64 > logs/amend4_llama_D.log 2>&1 || exit 1
python ttr/analyze_pairs.py --tag=_64 $O B64 D64 > logs/amend4_pairB_analysis.txt 2>&1
O=outputs/defense_qwen4b; TPL=$(cat outputs/template_qwen_secalign.path); Q=Qwen/Qwen3-4B-Instruct-2507
C="--base $Q --template $TPL --bs 16 --max-new 64 --out $O"
python ttr/defense_pairs.py run $C --arm B64 > logs/amend4_qwen_B.log 2>&1 || exit 1
python ttr/defense_pairs.py run $C --adapter STEVENZHANG904/Qwen3-4B-Instruct-2507-Meta-SecAlign --arm D164 > logs/amend4_qwen_D1.log 2>&1 || exit 1
python ttr/defense_pairs.py run $C --adapter "ttttonyhe/Qwen3-4B-Instruct-MetaSecAlign::adapter" --arm D264 > logs/amend4_qwen_D2.log 2>&1 || exit 1
python ttr/analyze_pairs.py --tag=_64 $O B64 D164 D264 > logs/amend4_pairA_analysis.txt 2>&1
echo done > logs/amend4_done.flag
