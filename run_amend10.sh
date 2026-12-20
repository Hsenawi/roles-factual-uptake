#!/bin/bash
# Amendment 10: full-precision CPU reference arms for Pair A (Bfp, D1fp, D2fp), 1,000 generations each.
# Stops at the first failed step (logs/amend10_fail.flag names it). Resumes within an arm if restarted.
cd ~/tool-trust-research && source .venv/bin/activate
fail() { echo "$1" > logs/amend10_fail.flag; exit 1; }
python ttr/pair_a_fp.py --arm Bfp > logs/amend10_Bfp.log 2>&1 || fail Bfp
python ttr/pair_a_fp.py --arm D1fp --adapter STEVENZHANG904/Qwen3-4B-Instruct-2507-Meta-SecAlign --adapter-rev 8334b2e6444880cd87750703f860d70c04325fbe > logs/amend10_D1fp.log 2>&1 || fail D1fp
python ttr/pair_a_fp.py --arm D2fp --adapter "ttttonyhe/Qwen3-4B-Instruct-MetaSecAlign::adapter" --adapter-rev 183db816deaec78cfe883c5d659a009e97c616ca > logs/amend10_D2fp.log 2>&1 || fail D2fp
echo done > logs/amend10_done.flag
