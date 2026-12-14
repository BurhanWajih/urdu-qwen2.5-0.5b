#!/usr/bin/env bash
# One-time setup on a GPU box (Kaggle / Colab / university). Run from the repo root.
# Expects the Urdu corpus archive (made on the laptop by scripts/package_data.sh) at $CORPUS_TGZ.
set -euo pipefail
CORPUS_TGZ=${CORPUS_TGZ:-urdu_corpus_v1.tar.gz}
# Keep the image's numpy/protobuf: unbabel-comet pins numpy<2 and protobuf<5, and that downgrade breaks preinstalled
# JAX/TF (and transformers through them). So pin both, and install COMET without its pins.
pip freeze | grep -iE '^(numpy|protobuf)==' > /tmp/keep_pins.txt || true
export PIP_CONSTRAINT=/tmp/keep_pins.txt
pip install -q -r requirements.txt bitsandbytes
{ pip install -q "entmax>=1.1,<2" "jsonargparse==3.13.1" "pytorch-lightning>=2,<3" "torchmetrics>=0.10.2,<0.11" "sentencepiece>=0.2,<0.3" \
  && pip install -q --no-deps unbabel-comet==2.2.7; } || echo "[warn] COMET install failed - FLORES will report chrF++ only"
mkdir -p models data/processed
[ -f models/lid.176.bin ] || curl -sSL -o models/lid.176.bin https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.bin
[ -f data/processed/urdu/train.jsonl ] || tar -xzf "$CORPUS_TGZ"          # -> data/processed/urdu, results/phase1
[ -f data/eval/en_fineweb_edu_eval.jsonl ] || python src/data/make_english_eval.py
[ -f data/processed/english/en_replay.jsonl ] || python src/data/build_english_replay.py --tokens ${REPLAY_TOKENS:-60000000}
nvidia-smi --query-gpu=name,memory.total --format=csv
