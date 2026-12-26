#!/usr/bin/env bash
# The submission zip: code, results, decision log, report and demo. No corpus, model weights, secrets, or private notes.
# Usage: bash scripts/package_submission.sh   -> data/upload/submission.zip
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=data/upload/submission.zip; mkdir -p data/upload; rm -f "$OUT"
{ git ls-files; git ls-files -o --exclude-standard; } | sort -u | grep -vE '^(docs/handoff_|docs/study_guide|docs/team_tasks|modal_app/(probe|transfer|transfer2)\.py|results/r3_logs/)' | while read -r f; do [ -f "$f" ] && echo "$f"; done | zip -q "$OUT" -@
L=$(unzip -Z1 "$OUT"); echo "$(wc -l <<< "$L") files"; du -h "$OUT" | cut -f1
if grep -E '\.env|\.safetensors|heldout_news.*\.jsonl|corpus.*\.(gz|jsonl)|\.bin$' <<< "$L"; then echo "STOP: a private or large file is in the zip" >&2; exit 1; fi
for f in README.md report/latex/report.pdf demo/app.py src/train/cpt.py src/train/sft.py docs/decisions.md requirements.txt; do grep -qx "$f" <<< "$L" || { echo "missing $f" >&2; exit 1; }; done; echo "contents OK"
