#!/bin/bash
cd ~/tool-trust-research && source .venv/bin/activate
python ttr/pilot_channel.py --model Qwen/Qwen3-0.6B --pool 14267 --cap 1000 --stage all > logs/pilot_qwen06.log 2>&1
python ttr/pilot_channel.py --ollama gemma4:12b-it-qat --pool 6000 --cap 700 --stage decision > logs/pilot_gemma_decision.log 2>&1
echo finished > logs/pilot_decision_done.flag
