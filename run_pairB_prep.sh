#!/bin/bash
cd ~/tool-trust-research && source .venv/bin/activate
until [ -f logs/pairA_done.flag ]; do sleep 60; done
rm -rf ~/.cache/huggingface/hub/models--Qwen--Qwen3-4B-Instruct-2507
python -c "
from huggingface_hub import snapshot_download
snapshot_download('meta-llama/Llama-3.1-8B-Instruct', allow_patterns=['*.json','*.safetensors'], ignore_patterns=['original/*'])
snapshot_download('facebook/Meta-SecAlign-8B')
print('downloads done')" > logs/pairB_download.log 2>&1 || exit 1
T=outputs/template_llama_secalign.jinja; B=meta-llama/Llama-3.1-8B-Instruct
python ttr/defense_pairs.py select --base $B --template $T --arm smoke --quant 4bit --cap 20 --out outputs/smoke_llama > logs/pairB_smoke.log 2>&1 || exit 1
python ttr/defense_pairs.py run --base $B --adapter facebook/Meta-SecAlign-8B --template $T --arm smoke_D --quant 4bit --limit 10 --out outputs/smoke_llama >> logs/pairB_smoke.log 2>&1 || exit 1
echo done > logs/pairB_smoke_done.flag
