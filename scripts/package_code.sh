#!/usr/bin/env bash
# On the laptop: zip the code (no data, models, venv, runs, secrets) for upload as a private Kaggle Dataset.
set -euo pipefail
mkdir -p data/upload
rm -f data/upload/project_code.zip
zip -qr data/upload/project_code.zip src scripts notebooks docs tests requirements.txt README.md .gitignore \
    data/eval/judge_prompts.jsonl data/sft/seed_native.jsonl 2>/dev/null || \
zip -qr data/upload/project_code.zip src scripts notebooks docs tests requirements.txt README.md .gitignore
# the verified SFT set itself (7 MB zipped), so every session trains on exactly the same rows
zip -q data/upload/project_code.zip data/sft/sft_train.jsonl data/sft/sft_val.jsonl data/sft/sft_stats.json
[ -f data/sft_v2/sft_train.jsonl ] && zip -q data/upload/project_code.zip data/sft_v2/sft_train.jsonl data/sft_v2/sft_val.jsonl data/sft_v2/sft_stats.json
zip -q data/upload/project_code.zip results/phase1/contamination_sft.json
[ -d results/eval ] && zip -qr data/upload/project_code.zip results/eval
unzip -l data/upload/project_code.zip | tail -1
