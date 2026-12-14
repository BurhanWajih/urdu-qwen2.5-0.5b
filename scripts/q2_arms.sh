#!/usr/bin/env bash
# Q2: CPT->SFT vs direct SFT (+ chat vector). Identical SFT data, hyper-parameters and seeds for (a) and (b).
# Usage: CPT=runs/cpt_full_ur80_20000000/final SEEDS="42 43 44" scripts/q2_arms.sh
set -euo pipefail
export USE_TF=0 TRANSFORMERS_NO_TF=1   # keep transformers away from Kaggle's TensorFlow (protobuf clash)
NGPU=$(nvidia-smi -L 2>/dev/null | wc -l | tr -d " "); NGPU=${NGPU:-1}
TRAIN="torchrun --standalone --nproc_per_node=$NGPU"   # Kaggle 2xT4 -> DDP on both GPUs
CPT=${CPT:?set CPT to the chosen CPT checkpoint}; SEEDS=${SEEDS:-"42 43 44"}
[ -f data/sft/sft_train.jsonl ] || python src/data/build_sft_data.py
for SEED in $SEEDS; do
  [ -f runs/sft_base_s$SEED/final/config.json ] || $TRAIN src/train/sft.py --model Qwen/Qwen2.5-0.5B --out runs/sft_base_s$SEED --seed $SEED
  [ -f runs/sft_cpt_s$SEED/final/config.json ]  || $TRAIN src/train/sft.py --model $CPT --out runs/sft_cpt_s$SEED --seed $SEED
  scripts/phase0_eval.sh runs/sft_base_s$SEED/final sft_base_s$SEED chat
  scripts/phase0_eval.sh runs/sft_cpt_s$SEED/final sft_cpt_s$SEED chat
done
python src/train/chat_vector.py --cpt $CPT --out runs/chatvec
scripts/phase0_eval.sh runs/chatvec chatvec chat
