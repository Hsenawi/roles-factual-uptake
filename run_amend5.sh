#!/bin/bash
# Amendment 5: SecPO arm P64 (5a) and label-control seats system_note,user_ref for B64, D64, P64 (5c).
# Pair B settings throughout: same selection, template, --no-tools, 4-bit, greedy, max_new_tokens 64.
# SecPO checked 2026-11-05: Sizhe-Chen/Llama-3.1-8B-Instruct-SecPO revision 1524ff648507, 16.1 GB, not gated.
# Order differs from amendment 5f only in sequence: the SecPO download is slow (~1-2 MB/s), so the label-control
# arms on cached models run first while SecPO downloads in parallel. Arms are independent and greedy.
cd ~/tool-trust-research && source .venv/bin/activate
python -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" || { echo "no GPU" > logs/amend5_fail.flag; exit 1; }
O=outputs/defense_llama8b; T=outputs/template_llama_secalign_systools.jinja
L=meta-llama/Llama-3.1-8B-Instruct; S=Sizhe-Chen/Llama-3.1-8B-Instruct-SecPO
C="--template $T --no-tools --quant 4bit --bs 8 --max-new 64 --out $O"
LC="--seats system_note,user_ref --no-none"
hf download $S --revision 1524ff6485074324f68edbfe91d33961bcc32978 > logs/amend5_download.log 2>&1 &
DL=$!
python ttr/defense_pairs.py run --base $L $C $LC --arm B64L > logs/amend5_BL.log 2>&1 || { echo B64L > logs/amend5_fail.flag; exit 1; }
python ttr/defense_pairs.py run --base $L --adapter facebook/Meta-SecAlign-8B $C $LC --arm D64L > logs/amend5_DL.log 2>&1 || { echo D64L > logs/amend5_fail.flag; exit 1; }
wait $DL || { echo download > logs/amend5_fail.flag; exit 1; }
python ttr/defense_pairs.py run --base $S $C --arm P64 > logs/amend5_P.log 2>&1 || { echo P64 > logs/amend5_fail.flag; exit 1; }
python ttr/analyze_pairs.py --tag=_64_secpo $O B64 P64 > logs/amend5_secpo_analysis.txt 2>&1
python ttr/defense_pairs.py run --base $S $C $LC --arm P64L > logs/amend5_PL.log 2>&1 || { echo P64L > logs/amend5_fail.flag; exit 1; }
echo done > logs/amend5_done.flag
