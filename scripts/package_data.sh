#!/usr/bin/env bash
# On the laptop: bundle the processed Urdu corpus + contamination report for upload (Drive / Kaggle dataset).
# Not redistributable (news + CC-100 text): keep the archive private to the group.
set -euo pipefail
mkdir -p data/upload
tar -czf data/upload/urdu_corpus_v1.tar.gz data/processed/urdu results/phase1/contamination.json results/phase1/corpus_stats.json
ls -lh data/upload/urdu_corpus_v1.tar.gz
