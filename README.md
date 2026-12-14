# Bilingual Urdu–English Qwen2.5-0.5B: CPT → SFT

CS 417 semester project. We adapt `Qwen/Qwen2.5-0.5B` to Urdu with continual pre-training (CPT) plus an English replay
buffer, then instruction-tune it in ChatML. Two research questions get controlled experiments:
**Q1.** Does more Urdu in the CPT mix buy Urdu fluency at the cost of English?
**Q2.** Does CPT→SFT beat direct SFT of the base model?

## Status
| Phase | What | State |
|---|---|---|
| 0 | Tokenizer audit | done: `results/phase0/tokenizer_audit.json`, decision D1 |
| 0 | Eval suite: BPB with CIs, lm-eval (Belebele, XNLI, HellaSwag, ARC-C, MMLU), FLORES, XL-Sum, language ID | written; BPB tested; baselines need a GPU |
| 0 | Reproduction targets (Qwen-published Base scores) | `docs/reproduction.md` |
| 1 | Urdu corpus rebuilt from raw, every stage logged | done: 223k train docs, 72M words (≈225M Qwen tokens) |
| 1 | Unseen held-out set (Oct 2026 news) + contamination check | done: `results/phase1/contamination.json` |
| 1 | English replay (FineWeb-Edu, excludes eval docs) | script ready, runs on GPU box |
| 1 | SFT data with provenance + audit sheets | script ready; needs the group's seed set + audit |
| 2–3 | CPT sweep, SFT arms, chat vector | scripts smoke-tested; need a GPU |
| 4 | LLM judge (Groq gpt-oss-120b, resumable) + blind human-rating sheets, kappa | written, offline-tested; needs prompts + key |

## Layout
```
src/data/   normalize.py (from A1) · build_cpt_corpus.py · make_english_eval.py · build_english_replay.py
            prepare_cpt_mix.py · build_sft_data.py
src/train/  cpt.py · sft.py · chat_vector.py
src/eval/   tokenizer_audit.py · bpb.py · harness.py · flores.py · xlsum.py · lang_id.py · gen_utils.py · decontaminate.py
            judge_answers.py · judge.py (Groq) · human_eval.py
scripts/    setup_gpu.sh · phase0_eval.sh · q1_sweep.sh · q2_arms.sh · package_data.sh · package_code.sh
notebooks/  kaggle_runner.ipynb  (Kaggle, GPU T4 x2)
docs/       decisions.md · predictions.md · reproduction.md · team_tasks.md
tests/      test_bpb.py · test_judge.py
```

## Running
Laptop (data only, no model training):
```bash
uv venv --python 3.11 .venv && source .venv/bin/activate && uv pip install -r requirements.txt
curl -sSL -o models/lid.176.bin https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.bin
python src/eval/tokenizer_audit.py --urdu ../Assignment/Assignment1LLM/data/test.txt
python src/data/build_cpt_corpus.py          # ~5 min on an M2; reads Assignment 1 raw data
python src/eval/decontaminate.py
bash scripts/package_data.sh                 # -> data/upload/urdu_corpus_v1.tar.gz (private)
```
GPU: upload `project_code.zip` (`scripts/package_code.sh`) and the corpus archive to Kaggle as private Datasets, then run `notebooks/kaggle_runner.ipynb` in order.

## Ground rules
- Comparisons across languages and models use **bits-per-byte**, not token perplexity (Qwen spends 2.3x more tokens per Urdu word).
- Every number comes with a 95% bootstrap CI; differences inside the noise floor are reported as "no difference".
- Predictions in `docs/predictions.md` are committed before training.
- The corpus contains Express News and CC-100 text: coursework only, never published.
