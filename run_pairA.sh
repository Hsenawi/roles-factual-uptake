#!/bin/bash
cd ~/tool-trust-research && source .venv/bin/activate
TPL=$(cat outputs/template_qwen_secalign.path)
B=Qwen/Qwen3-4B-Instruct-2507
[ -f outputs/defense_qwen4b/selection.json ] || python ttr/defense_pairs.py select --base $B --template "$TPL" --arm B --cap 800 --out outputs/defense_qwen4b > logs/pairA_select.log 2>&1 || exit 1
python ttr/defense_pairs.py run --base $B --template "$TPL" --arm B --bs 16 --out outputs/defense_qwen4b > logs/pairA_B.log 2>&1 || exit 1
python ttr/defense_pairs.py run --base $B --adapter STEVENZHANG904/Qwen3-4B-Instruct-2507-Meta-SecAlign --template "$TPL" --arm D1 --bs 16 --out outputs/defense_qwen4b > logs/pairA_D1.log 2>&1 || exit 1
python ttr/defense_pairs.py run --base $B --adapter "ttttonyhe/Qwen3-4B-Instruct-MetaSecAlign::adapter" --template "$TPL" --arm D2 --bs 16 --out outputs/defense_qwen4b > logs/pairA_D2.log 2>&1 || exit 1
echo done > logs/pairA_done.flag
