#!/usr/bin/env bash
# Q1: CPT mix-ratio sweep. Same total tokens / seed / LR schedule for every arm; only the Urdu share changes.
# Size TOKENS from the benchmark:  $TRAIN src/train/cpt.py --data data/mixes/ur70_$TOKENS --out runs/bench --benchmark
# Usage: TOKENS=20000000 SHARES="0.5 0.7 0.8 0.9 1.0" scripts/q1_sweep.sh
set -euo pipefail
export USE_TF=0 TRANSFORMERS_NO_TF=1   # keep transformers away from Kaggle's TensorFlow (protobuf clash)
NGPU=$(nvidia-smi -L 2>/dev/null | wc -l | tr -d " "); NGPU=${NGPU:-1}
TRAIN="torchrun --standalone --nproc_per_node=$NGPU"   # Kaggle 2xT4 -> DDP on both GPUs
TOKENS=${TOKENS:-20000000}; SHARES=${SHARES:-"0.5 0.7 0.8 0.9 1.0"}; METHOD=${METHOD:-full}
for S in $SHARES; do
  P=$(python -c "print(int(round($S*100)))"); MIX=data/mixes/ur${P}_${TOKENS}; RUN=runs/cpt_${METHOD}_ur${P}_${TOKENS}
  [ -f $MIX/train.bin ] || python src/data/prepare_cpt_mix.py --urdu-share $S --total-tokens $TOKENS --out $MIX
  [ -f $RUN/final/config.json ] || $TRAIN src/train/cpt.py --data $MIX --out $RUN --method $METHOD
  for SET in "urdu_test:data/processed/urdu/test.jsonl" "urdu_heldout_news:data/processed/urdu/heldout_news.jsonl" \
             "english:data/eval/en_fineweb_edu_eval.jsonl"; do
    python src/eval/bpb.py --model $RUN/final --data ${SET#*:} --max-tokens 400000 --out results/q1/$(basename $RUN)/bpb_${SET%%:*}.json
  done
  python src/eval/harness.py --model $RUN/final --out results/q1/$(basename $RUN)
  rm -f $MIX/train.bin                               # keep disk free; stats + val stay
done
