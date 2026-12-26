# Bilingual Urdu–English Qwen2.5-0.5B: CPT → SFT

CS 417 semester project. We adapt `Qwen/Qwen2.5-0.5B` to Urdu with continual pre-training (CPT) plus an English replay
buffer, then instruction-tune it in ChatML. Two research questions get controlled experiments:
**Q1.** Does more Urdu in the CPT mix buy Urdu fluency at the cost of English?
**Q2.** Does CPT→SFT beat direct SFT of the base model?

## Status (2026-12-22)
| Stage | What | State |
|---|---|---|
| 1 | Urdu corpus (223k docs, 72M words), English replay, unseen 2026 news test set, contamination checks | done: `results/phase1/` |
| 1 | Bilingual SFT set (16,250 rows), statistics and overlap check | done: `data/sft/sft_stats.json`; human audit of open sources incomplete |
| 2 | Q1: five CPT mixes, 50–100% Urdu, 10M tokens each | done: `results/q1/`; 50% Urdu picked (D13) |
| 3 | Q2: SFT of Base and of the CPT model, a chat vector, and SFT of the 70% Urdu model (D16) | done; (a) and (b) with three seeds (D15, D21); Urdu likelihood and translation improve in all three, summaries do not reliably: `results/eval/`, `results/q2/seeds.json` |
| 4 | Base and Instruct baselines; published scores reproduced | done: `results/eval/`, `docs/reproduction.md` |
| 4 | LLM judge | done (64 prompts, 19 wins / 27 ties / 18 losses): `results/judge/`; second judge for the final model; blind human ratings dropped (D22) |
| 5 | Final model: 60M tokens of CPT at 70% Urdu, SFT on 26,452 rebalanced examples (D17) | done: `results/eval/sft_final_s42`; Urdu 0.727 bits/byte, FLORES en→ur 26.4 chrF++ (Q2 model: 0.923, 12.5) |
| 5 | Final model, round 2: 58M more tokens of CPT at 75% Urdu, SFT on 51,600 examples written by Gemma 4 and human translation pairs (D18) | done: `results/eval/sft_v3_s42`; Urdu 0.691 bits/byte, FLORES en→ur 29.0 chrF++; judge (gpt-oss-20b) win rate 75% against Qwen Instruct, 62% against round 1 |
| 5 | **Final model, round 3**: 180M more tokens of CPT at 70% Urdu, the round-2 SFT set with pretraining text mixed in as replay (D19-D20) | done: `results/eval_r3/e`, `results/judge_r3`; Urdu 0.566 bits/byte, FLORES en→ur 29.5 and ur→en 37.6 chrF++; judge (gpt-oss-20b) win rate 70% against Qwen Instruct (28 of 32 Urdu prompts won, English even), 60% against round 2. It costs English: MMLU 35.3 against 47.4 for Base |
| – | Model weights | public: [huggingface.co/hammad911](https://huggingface.co/hammad911) (final model [`qwen2.5-0.5b-urdu-final-v3`](https://huggingface.co/hammad911/qwen2.5-0.5b-urdu-final-v3), its earlier rounds [`qwen2.5-0.5b-urdu-final-v2`](https://huggingface.co/hammad911/qwen2.5-0.5b-urdu-final-v2) and [`qwen2.5-0.5b-urdu-final`](https://huggingface.co/hammad911/qwen2.5-0.5b-urdu-final), plus five Q1/Q2 models) |
| – | Report | `report/report.pdf`; the same text with the NUST cover page: `report/latex/report.pdf` (Word copy: `report/report.docx`) |
| – | Demo | `demo/app.py` |

## Layout
```
src/data/   normalize.py (from A1) · build_cpt_corpus.py · make_english_eval.py · build_english_replay.py
            prepare_cpt_mix.py · prepare_cpt_stage3.py · build_sft_data.py · build_sft_v2.py · build_sft_v3.py
src/train/  cpt.py · sft.py · chat_vector.py · fast_train.py (rounds 2 and 3, one large GPU)
src/eval/   tokenizer_audit.py · bpb.py · harness.py · flores.py · xlsum.py · lang_id.py · gen_utils.py · decontaminate.py
            judge_answers.py · judge.py (Groq or a local server) · judge_scores.py · judge_validity.py · human_eval.py · failures.py · token_loss.py
scripts/    setup_gpu.sh · phase0_eval.sh · q1_sweep.sh · q2_arms.sh · q2_significance.py · q2_seeds.py · r3_significance.py · push_hf.py · package_data.sh · package_code.sh
modal_app/  run.py  (round 3 and the extra Q2 seeds as named steps on Modal; pinned packages in requirements.lock)
notebooks/  kaggle_runner.ipynb  (Kaggle, GPU T4 x2) · push_hf.ipynb (uploads the weights)
docs/       decisions.md · predictions.md · reproduction.md · team_tasks.md · training_data.md (rebuilding the training data)
demo/       app.py  (Gradio chat)
report/     figures.py · build.py · report.pdf · build_tex.py → latex/ (report.tex, report.pdf with the NUST cover page)
tests/      test_bpb.py · test_judge.py · test_sft.py · checks of round 3 (check_*.py, compare_*.py, overlap_baseline.py)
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

Demo: `python demo/app.py` (downloads our final model, about 1 GB, the first time; `--model` takes another Hugging Face model id or a local folder; `--share` gives a public link).
Modal (round 3, private volume `urdu-llm`): `modal run --detach modal_app/run.py --step <name>`; the steps and their order are listed in the file.
Report: `python scripts/q2_significance.py && python scripts/q2_seeds.py && python report/figures.py && python report/fig_forgetting.py && python report/build.py` (needs Google Chrome for the PDF), then `python report/build_tex.py` for the LaTeX edition (needs tectonic and rsvg-convert).

## Ground rules
- Comparisons across languages and models use **bits-per-byte**, not token perplexity (Qwen spends 2.3x more tokens per Urdu word).
- BPB and paired comparisons come with 95% bootstrap CIs; differences inside the noise floor are reported as "no difference".
- Predictions in `docs/predictions.md` are committed before training.
- The corpus contains Express News and CC-100 text: coursework only, never published.
