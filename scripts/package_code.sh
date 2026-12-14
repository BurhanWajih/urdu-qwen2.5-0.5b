#!/usr/bin/env bash
# On the laptop: zip the code (no data, models, venv, runs, secrets) for upload as a private Kaggle Dataset.
set -euo pipefail
mkdir -p data/upload
rm -f data/upload/project_code.zip
zip -qr data/upload/project_code.zip src scripts notebooks docs tests requirements.txt README.md .gitignore \
    data/eval/judge_prompts.jsonl data/sft/seed_native.jsonl 2>/dev/null || \
zip -qr data/upload/project_code.zip src scripts notebooks docs tests requirements.txt README.md .gitignore
[ -d results/eval ] && zip -qr data/upload/project_code.zip results/eval
unzip -l data/upload/project_code.zip | tail -1
