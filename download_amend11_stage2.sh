#!/bin/bash
# Amendment 11 stage 2: download the pinned checkpoints as plain files (no symlinks; exFAT) to the external drive.
cd ~/tool-trust-research && source .venv/bin/activate
D="/media/user/One Touch/hf_models"; mkdir -p "$D"
rm -f logs/amend11_dl_fail.flag logs/amend11_dl_done.flag
get() {  # name repo revision
  echo "$(date +%T) start $1" >> logs/amend11_dl_master.log
  hf download "$2" --revision "$3" --local-dir "$D/$1" > logs/amend11_dl_$1.log 2>&1 || { echo "$1" > logs/amend11_dl_fail.flag; exit 1; }
  echo "$2 $3" > "$D/$1/PINNED_REVISION.txt"
  echo "$(date +%T) done $1 $(du -sh "$D/$1" | cut -f1)" >> logs/amend11_dl_master.log
}
get secpo        Sizhe-Chen/Llama-3.1-8B-Instruct-SecPO        1524ff6485074324f68edbfe91d33961bcc32978
get msa_merged   Sizhe-Chen/Llama-3.1-8B-Instruct-MetaSecAlign dbc4ed4aa435b651c85d47c154a8908fe0f7129f
get pairc_vanilla ISTA-MLCV/Qwen2.5-7B_single_emb f73f5bf71de38503853b81ff8993cffebb974cd3
get pairc_ise    ISTA-MLCV/Qwen2.5-7B_ise                      6e9f2fe749572ed2200de4490fc62be1ef55ec8b
get pairc_aside  ISTA-MLCV/Qwen2.5-7B_aside                    eaaaa196b9159b9e5ca686994e1a97110d988913
echo done > logs/amend11_dl_done.flag
