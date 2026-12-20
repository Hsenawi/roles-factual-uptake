#!/bin/bash
# Retry of the failed ASIDE download (first attempt 08:07, network error); same pinned revision. Up to 3 tries.
cd ~/tool-trust-research && source .venv/bin/activate
D="/media/user/One Touch/hf_models"
for t in 1 2 3; do
  echo "$(date +%T) retry $t pairc_aside" >> logs/amend11_dl_master.log
  if hf download ISTA-MLCV/Qwen2.5-7B_aside --revision eaaaa196b9159b9e5ca686994e1a97110d988913 --local-dir "$D/pairc_aside" > logs/amend11_dl_pairc_aside.log 2>&1; then
    echo "ISTA-MLCV/Qwen2.5-7B_aside eaaaa196b9159b9e5ca686994e1a97110d988913" > "$D/pairc_aside/PINNED_REVISION.txt"
    echo "$(date +%T) done pairc_aside $(du -sh "$D/pairc_aside" | cut -f1)" >> logs/amend11_dl_master.log
    rm -f logs/amend11_dl_fail.flag; echo done > logs/amend11_dl_done.flag; exit 0
  fi
  sleep 120
done
exit 1
