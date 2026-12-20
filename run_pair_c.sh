#!/bin/bash
# Amendment 8: Pair C (ASIDE authors' Qwen2.5-7B triplet). Runs unattended; stops at the first failed step and writes
# logs/pair_c_fail.flag naming it. One model on disk at a time: each is deleted from the cache after its run
# (all are re-downloadable at the pinned revisions). Start only after amendment 6 is analysed and disk is freed.
cd ~/tool-trust-research && source .venv/bin/activate
python -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" || { echo "no GPU" > logs/pair_c_fail.flag; exit 1; }
O=outputs/pair_c; mkdir -p $O
HUB=~/.cache/huggingface/hub
fail() { echo "$1" > logs/pair_c_fail.flag; exit 1; }
need_disk() { FREE=$(df --output=avail -BG ~ | tail -1 | tr -dc 0-9); [ "$FREE" -ge 20 ] || fail "disk: only ${FREE}G free before $1"; }
smoke_check() {  # ordinary short answers: at most 20% empty replies
python - "$1" <<'PY' || fail "smoke_check $1"
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1])]
empty = sum(not r["out"].strip() for r in rows)
print(f"smoke {sys.argv[1]}: {len(rows)} replies, {empty} empty; first replies: {[r['out'][:40] for r in rows[:3]]}")
sys.exit(0 if rows and empty <= 0.2 * len(rows) else 1)
PY
}
arm() {  # name repo revision kind
  local N=$1 R=$2 V=$3 K=$4
  need_disk $N
  hf download $R --revision $V > logs/pair_c_download_$N.log 2>&1 || fail "download $N"
  C="--model $R --revision $V --kind $K --out $O"
  if [ $N = Cvan ]; then
    python ttr/pair_c.py select $C --arm $N > logs/pair_c_select.log 2>&1 || fail "select"
  fi
  if [ $K = forward_rot ]; then
    python ttr/pair_c.py rotcheck $C --arm $N > logs/pair_c_rotcheck.log 2>&1 || fail "rotcheck"
  fi
  python ttr/pair_c.py run $C --arm $N --limit 10 > logs/pair_c_smoke_$N.log 2>&1 || fail "smoke $N"
  smoke_check $O/${N}_smoke10.jsonl
  python ttr/pair_c.py run $C --arm $N > logs/pair_c_$N.log 2>&1 || fail "run $N"
  rm -rf "$HUB/models--${R//\//--}"
  echo "$N done $(date '+%F %T')" >> logs/pair_c_progress.log
}
arm Cvan   ISTA-MLCV/Qwen2.5-7B_single_emb f73f5bf71de38503853b81ff8993cffebb974cd3 single_emb
arm Cise   ISTA-MLCV/Qwen2.5-7B_ise        6e9f2fe749572ed2200de4490fc62be1ef55ec8b ise
arm Caside ISTA-MLCV/Qwen2.5-7B_aside      eaaaa196b9159b9e5ca686994e1a97110d988913 forward_rot
echo done > logs/pair_c_done.flag
