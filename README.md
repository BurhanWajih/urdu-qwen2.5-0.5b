# Bilingual Urdu–English Qwen2.5-0.5B: CPT → SFT

CS 417 semester project. We adapt `Qwen/Qwen2.5-0.5B` to Urdu with continual pre-training (CPT) plus an English replay
buffer, then instruction-tune it in ChatML. Two research questions get controlled experiments:
**Q1.** Does more Urdu in the CPT mix buy Urdu fluency at the cost of English?
**Q2.** Does CPT→SFT beat direct SFT of the base model?

## Status (2026-12-19)
| Stage | What | State |
|---|---|---|
| 1 | Urdu corpus (223k docs, 72M words), English replay, unseen 2026 news test set, contamination checks | done: `results/phase1/` |
| 1 | Bilingual SFT set (16,250 rows), statistics and overlap check | done: `data/sft/sft_stats.json`; human audit of open sources incomplete |
| 2 | Q1: five CPT mixes, 50–100% Urdu, 10M tokens each | done: `results/q1/`; 50% Urdu picked (D13) |
| 3 | Q2: SFT of Base and of the CPT model, a chat vector, and SFT of the 70% Urdu model (D16) | done, one seed (D15): `results/eval/`, `results/q2/` |
| 4 | Base and Instruct baselines; published scores reproduced | done: `results/eval/`, `docs/reproduction.md` |
| 4 | LLM judge and blind human ratings | judge done (64 prompts, 19 wins / 27 ties / 18 losses): `results/judge/`; human ratings in progress |
| – | Model weights | public: [huggingface.co/hammad911](https://huggingface.co/hammad911) (main model `qwen2.5-0.5b-urdu-cpt-sft`) |
| – | Report | `report/report.pdf` (human ratings and final model pending) |
| – | Demo | `demo/app.py` |

## Layout
```
src/data/   normalize.py (from A1) · build_cpt_corpus.py · make_english_eval.py · build_english_replay.py
            prepare_cpt_mix.py · build_sft_data.py
src/train/  cpt.py · sft.py · chat_vector.py
src/eval/   tokenizer_audit.py · bpb.py · harness.py · flores.py · xlsum.py · lang_id.py · gen_utils.py · decontaminate.py
            judge_answers.py · judge.py (Groq) · human_eval.py
scripts/    setup_gpu.sh · phase0_eval.sh · q1_sweep.sh · q2_arms.sh · package_data.sh · package_code.sh
notebooks/  kaggle_runner.ipynb  (Kaggle, GPU T4 x2) · push_hf.ipynb (uploads the weights)
docs/       decisions.md · predictions.md · reproduction.md · team_tasks.md
demo/       app.py  (Gradio chat)
report/     figures.py · build.py · report.pdf
tests/      test_bpb.py · test_judge.py · test_sft.py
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

Demo: `python demo/app.py --model hammad911/qwen2.5-0.5b-urdu-cpt-sft` (a Hugging Face model id or a local folder; `--share` gives a public link).
Report: `python scripts/q2_significance.py && python report/figures.py && python report/build.py` (needs Google Chrome for the PDF).

## Ground rules
- Comparisons across languages and models use **bits-per-byte**, not token perplexity (Qwen spends 2.3x more tokens per Urdu word).
- BPB and paired comparisons come with 95% bootstrap CIs; differences inside the noise floor are reported as "no difference".
- Predictions in `docs/predictions.md` are committed before training.
- The corpus contains Express News and CC-100 text: coursework only, never published.
