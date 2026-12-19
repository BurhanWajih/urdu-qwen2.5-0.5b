#!/usr/bin/env bash
# Q2: CPT->SFT (b) vs direct SFT (a), plus chat vector (c) and Instruct (d). Same SFT data, hyper-parameters and seeds
# for (a) and (b). Two jobs at a time, one per GPU.
# Usage: CPT=runs/cpt_full_ur50_10000000/final SEEDS="42 43 44" scripts/q2_arms.sh
# ENGLISH=0 skips the ~6 h benchmark suite (HellaSwag, ARC-C, MMLU, Belebele, XNLI); run again without it to add it.
# Resumable: finished steps are skipped, so run it again in the next session with the previous output attached.
# Order: everything the predictions need on the first seed, then the other seeds, then the long English suite.
# T0 (epoch seconds, session start) + MAX_HOURS: a step that would not fit is not started, and the script exits 0, so
# the session ends normally and its output is saved (Kaggle kills a session at 12 h).
set -euo pipefail
export USE_TF=0 TRANSFORMERS_NO_TF=1   # keep transformers away from Kaggle's TensorFlow (protobuf clash)
CPT=${CPT:?set CPT to the chosen CPT checkpoint}; SEEDS=${SEEDS:-"42 43 44"}; FIRST=${SEEDS%% *}
T0=${T0:-$(date +%s)}; MAX_HOURS=${MAX_HOURS:-11.2}; SFT_HOURS=${SFT_HOURS:-4.5}

need() {   # need <hours> <step name>: stop cleanly if the step does not fit in this session
  python3 - "$T0" "$MAX_HOURS" "$1" <<'PY' || { echo "STOP: no time left for '$2' ($1 h). Run Q2 again in a new session to continue."; exit 0; }
import sys, time
t0, limit, want = map(float, sys.argv[1:])
sys.exit(0 if (time.time() - t0) / 3600 + want <= limit else 1)
PY
}
pair() {   # pair <tag1> <cmd1> <tag2> <cmd2>: one per GPU; both run to the end, then fail if either failed
  (set -o pipefail; CUDA_VISIBLE_DEVICES=0 bash -c "$2" 2>&1 | sed -u "s/^/[$1] /") & local p1=$!
  (set -o pipefail; CUDA_VISIBLE_DEVICES=1 bash -c "$4" 2>&1 | sed -u "s/^/[$3] /") & local p2=$!
  local rc=0
  wait $p1 || { echo "FAILED: $1"; rc=1; }
  wait $p2 || { echo "FAILED: $3"; rc=1; }
  return $rc
}
EV="bash scripts/phase0_eval.sh"; TR="python src/train/sft.py"
has() { [ -f "$1" ]; }

has data/sft/sft_train.jsonl || python src/data/build_sft_data.py
has runs/chatvec/config.json || python src/train/chat_vector.py --cpt $CPT --out runs/chatvec

for SEED in $SEEDS; do
  A=sft_base_s$SEED; B=sft_cpt_s$SEED
  if ! has runs/$A/final/config.json || ! has runs/$B/final/config.json; then
    need $SFT_HOURS "SFT seed $SEED"; START=$(date +%s)
    pair $A "[ -f runs/$A/final/config.json ] || $TR --model Qwen/Qwen2.5-0.5B --out runs/$A --seed $SEED" \
         $B "[ -f runs/$B/final/config.json ] || $TR --model $CPT --out runs/$B --seed $SEED"
    SFT_HOURS=$(python3 -c "print(round(($(date +%s) - $START) / 3600 * 1.1 + 0.1, 2))"); echo "next SFT pair needs ~$SFT_HOURS h"
  fi
  need 0.7 "light evals seed $SEED"
  pair $A "HARNESS=none $EV runs/$A/final $A chat" $B "HARNESS=none $EV runs/$B/final $B chat"
  if [ $SEED = $FIRST ]; then
    pair chatvec "HARNESS=none $EV runs/chatvec chatvec chat && HARNESS=none $EV Qwen/Qwen2.5-0.5B-Instruct instruct chat" \
         cpt "HARNESS=none $EV $CPT cpt_ur50 base"
  fi
done

if [ "${ENGLISH:-1}" = 0 ]; then echo "Q2 COMPLETE (English suite not run: ENGLISH=0)"; exit 0; fi
done_all() { for t in "$@"; do has results/eval/$t/harness_all_summary.json || return 1; done; }
A=sft_base_s$FIRST; B=sft_cpt_s$FIRST
done_all $A $B || { need 3.4 "harness $A $B"; pair $A "HARNESS=all $EV runs/$A/final $A chat" $B "HARNESS=all $EV runs/$B/final $B chat"; }
done_all cpt_ur50 chatvec || { need 3.4 "harness cpt chatvec"; pair cpt "HARNESS=all $EV $CPT cpt_ur50 base" chatvec "HARNESS=all $EV runs/chatvec chatvec chat"; }
echo "Q2 COMPLETE"
