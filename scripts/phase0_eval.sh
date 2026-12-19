#!/usr/bin/env bash
# Full evaluation of one model. Usage: scripts/phase0_eval.sh <model_path_or_hub_id> <tag> <chat|base>
# Phase 0: run for Qwen/Qwen2.5-0.5B (base) and Qwen/Qwen2.5-0.5B-Instruct (chat) BEFORE any training.
set -euo pipefail
export USE_TF=0 TRANSFORMERS_NO_TF=1   # keep transformers away from Kaggle's TensorFlow (protobuf clash)
M=$1; TAG=$2; MODE=$3; OUT=results/eval/$TAG
mkdir -p $OUT
for SET in "urdu_test:data/processed/urdu/test.jsonl" "urdu_heldout_news:data/processed/urdu/heldout_news.jsonl" \
           "urdu_heldout_news_clean:data/processed/urdu/heldout_news_clean.jsonl" \
           "english:data/eval/en_fineweb_edu_eval.jsonl"; do
  [ -f $OUT/bpb_${SET%%:*}.json ] && { echo "skip (done): bpb_${SET%%:*}"; continue; }
  python src/eval/bpb.py --model $M --data ${SET#*:} --max-tokens 400000 --out $OUT/bpb_${SET%%:*}.json
done
HARNESS=${HARNESS:-all}   # all | urdu | english | none (the English suite alone takes ~2.75 h per model on one T4)
# Each step is skipped when its summary already exists, so a run cut off by a dead session resumes where it stopped.
[ $HARNESS = none ] || [ -f $OUT/harness_all_summary.json ] || [ -f $OUT/harness_${HARNESS}_summary.json ] \
  && echo "skip: harness" || python src/eval/harness.py --model $M --out $OUT --suite $HARNESS
[ -f $OUT/flores_summary.json ] && echo "skip (done): flores" || python src/eval/flores.py --model $M --mode $MODE --out $OUT --comet
[ -f $OUT/xlsum_summary.json ] && echo "skip (done): xlsum" || python src/eval/xlsum.py --model $M --mode $MODE --out $OUT
if [ "$MODE" = chat ] && [ -f data/eval/judge_prompts.jsonl ] && [ ! -f $OUT/judge_lang_consistency.json ]; then
  python src/eval/judge_answers.py --model $M --tag $TAG        # answers for the Groq judge (run judge.py anywhere)
fi
python - <<PY
import glob, json
rows = {f.split("/")[-1][:-5]: (lambda d: {k: d[k] for k in ("bpb", "bpb_95ci", "token_ppl") if k in d})(json.load(open(f)))
        for f in glob.glob("$OUT/bpb_*.json")}
print(json.dumps(rows, indent=1))
PY
