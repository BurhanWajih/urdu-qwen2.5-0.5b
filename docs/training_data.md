# Runbook: rebuild the training data of the Urdu–English Qwen2.5-0.5B

This is written for an agent to follow from top to bottom. Each step gives the command, what it reads, what it writes,
and a check that must pass before going on. All paths are relative to the repo root (`Project/`) unless they start with `../`.

## Rules for the agent

1. **Never publish the Urdu corpus or anything built from it.** That covers `data/processed/urdu/`, the CPT mixes, the teacher outputs and the `.tar.gz` archives.
   They contain Express News articles, which Express News holds the copyright on and which we may use for coursework only, plus CC-100 text.
   Don't upload them to a public Hugging Face or Kaggle dataset, a public GitHub repo, or any public link.
2. Don't print or commit tokens or keys. Ask the user for a Hugging Face token. Don't create accounts.
3. Run every step's check. If a count is off by more than the stated tolerance, stop and report. Don't carry on with bad data.
4. After a step that downloads or copies a large file, check its content, not only its size. A copy can have the right size with zeroed regions (see D23 in `docs/decisions.md`).
5. Don't change filter settings, seeds or token budgets. The point is to reproduce our data exactly.

## Which data made which model

| Model | CPT data | SFT data |
|---|---|---|
| Q1 sweep (5 models) | `prepare_cpt_mix.py` at 50/70/80/90/100% Urdu, 10M tokens each | none |
| Q2 models | Q1's 50% Urdu mix | SFT v1 (`data/sft`) |
| Final round 1 (`hammad911/qwen2.5-0.5b-urdu-final`) | stage 1: 60M tokens, 70% Urdu | SFT v2 (`data/sft_v2`) |
| Final round 2 (`…-final-v2`) | + stage 2: 120M-token mix at 75% Urdu, of which the first 57.8M were trained | SFT v3 |
| **Final round 3 = arm E (`…-final-v3`, the submitted model)** | + stage 3: about 180M tokens, 70% Urdu | **SFT v3** (unchanged) + replay windows from the stage-3 mix |
| Round-3 arms A–C (not chosen) | same as arm E | SFT v4 |

To rebuild the data of the submitted model, do steps 0–7 and 9. Steps 8 and 10 are only needed for Q1/Q2 and the unused arms.

---

## Step 0. Environment

```bash
cd Project
uv venv --python 3.11 .venv && source .venv/bin/activate
uv pip install -r requirements.txt
curl -sSL -o models/lid.176.bin https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.bin
huggingface-cli login        # needs the user's token. On the Hub, accept the terms of CohereLabs/aya_dataset first.
```
**Check:** `python -c "import torch, transformers, datasets, fasttext, datasketch, sacrebleu; print('ok')"` prints `ok`.
The network has stalled during big downloads before. If `uv` shows no progress for several minutes, stop it and retry with `UV_HTTP_TIMEOUT=60`.
**Disk:** about 15 GB free (the raw sources are about 1 GB, the mixes about 3 GB, plus the Hugging Face cache).

## Step 1. Raw Urdu sources (Assignment 1)

The Assignment 1 repo must sit next to the project, at `../Assignment/Assignment1LLM/`. The corpus builder reads `../Assignment/Assignment1LLM/data/raw/`.

```bash
cd ../Assignment/Assignment1LLM
python collect/fetch_wikipedia.py                 # -> data/raw/wikipedia_ur.jsonl  (HF wikimedia/wikipedia, config 20231101.ur)
python collect/fetch_cc100.py                     # -> data/raw/cc100_ur.txt  (streams https://data.statmt.org/cc-100/ur.txt.xz, stops early)
# data/raw/news_express.jsonl: do NOT re-scrape. Use the existing file (see below).
cd -
```
**News:** we scraped express.pk on 2026-10-10 with `collect/scrape_news.py`: 20,484 articles, 67.6 MB.
A new scrape would return different, newer articles and break the held-out "unseen news" set. Use the existing `news_express.jsonl`.
If it's missing, use the shortcut in step 2.

**Check:** `wikipedia_ur.jsonl` has 200,154 lines. `news_express.jsonl` has 20,484 lines. `cc100_ur.txt` holds at least 330 MB.

## Step 2. Clean Urdu corpus

```bash
python src/data/build_cpt_corpus.py --limit 3000  # smoke test first: writes data/processed/urdu_test/
python src/data/build_cpt_corpus.py               # full run, ~5 min on an M2 (up to 1 h on slower machines)
python src/eval/decontaminate.py                  # writes results/phase1/contamination.json
```
Reads step 1's raw files. Writes `data/processed/urdu/{train,val,test,heldout_news}.jsonl` and `results/phase1/corpus_stats.json`.

**Check** (`wc -l data/processed/urdu/*.jsonl`): train 223,119 · val 2,226 · test 2,304 · heldout_news 999.
Exact counts are expected with the same raw files. Allow ±0.5% if CC-100 was fetched again.

**Shortcut, our exact copy:** `data/upload/urdu_corpus_v1.tar.gz` (166 MB), also split into 19 parts in `data/upload/corpus_parts/` with a `.sha256` file.
To use it instead of steps 1–2:
```bash
cat data/upload/corpus_parts/urdu_corpus_v1.tar.gz.part_* > /tmp/urdu_corpus_v1.tar.gz
shasum -a 256 /tmp/urdu_corpus_v1.tar.gz          # must print a51b4a8c4bb78fa0d6e36e90540952e0923d0ea2d656a9197aec55b52e5b7532
tar -xzf /tmp/urdu_corpus_v1.tar.gz               # unpacks data/processed/urdu/ and results/phase1/*.json
```
`data/upload/urdu_corpus_v1.tar.gz` is the same archive in one piece.

## Step 3. English evaluation set and replay buffer (FineWeb-Edu)

```bash
python src/data/make_english_eval.py --n 2000                 # -> data/eval/en_fineweb_edu_eval.jsonl  (docs 0–1,999 of the stream)
python src/data/build_english_replay.py --tokens 60000000     # -> data/processed/english/{en_val.jsonl, en_replay.jsonl, replay_stats.json}
```
Source: `HuggingFaceFW/fineweb-edu`, config `sample-10BT`, streamed in a fixed order. Documents 2,000–2,499 become `en_val`, and replay starts at document 2,500.
**Check:** `en_fineweb_edu_eval.jsonl` has 2,000 lines and `en_val.jsonl` has 500. `replay_stats.json` reports at least 60M tokens.
`data/eval/en_fineweb_edu_eval.jsonl` is gitignored, so compare it by hash with our copy (Hammad's laptop, 2026-12-12): `shasum -a 256 data/eval/en_fineweb_edu_eval.jsonl` must print `ef73386d4b65f31860ffffedd3f0a004cb2ed8d43d399c2f9daf25a090895c45`.

## Step 4. CPT stage 1 mix (60M tokens, 70% Urdu)

```bash
python src/data/prepare_cpt_mix.py --urdu-share 0.7 --total-tokens 60000000 --out data/mixes/stage1
```
Reads `data/processed/urdu/train.jsonl`, `val.jsonl` and `data/processed/english/*`.
Writes `train.bin`, `val_urdu.bin`, `val_english.bin` (uint32 token ids, sequence length 2048) and `mix_stats.json`.
**Check:** `mix_stats.json` shows about 42M Urdu and 18M English tokens, with Urdu epochs ≤ 1.

## Step 5. CPT stage 2 mix (120M tokens, 75% Urdu)

```bash
python src/data/prepare_cpt_stage2.py --urdu data/processed/urdu --out data/mixes/stage2 --total-tokens 120000000 --urdu-share 0.75 --workers 8
python tests/check_stage2_order.py
```
It must be 120M tokens, **not** 100M (see the correction under D19). It repeats stage 1's seeded document order, skips the 42M Urdu and 18M English tokens stage 1 used,
drops short Wikipedia stubs, and streams more FineWeb-Edu itself.
**Check:** the stats show 3,662 steps of 32,768 tokens (58,592 blocks of 2,048). `check_stage2_order.py` passes.
Only the first 1,763 steps were trained, and step 6 relies on that number.

## Step 6. CPT stage 3 mix (about 180M tokens, 70% Urdu)

```bash
python src/data/prepare_cpt_stage3.py --urdu data/processed/urdu --stage2-mix data/mixes/stage2 --out data/mixes/stage3 --workers 8
python tests/check_stage3_mix.py
```
Takes everything never trained: the documents after stage 2, plus the stage-2 blocks after block 1,763 × 16.
The 24M-token Wikipedia/news closing part is written last. Leftover HTML and wiki tags and control characters are stripped.
**Check:** `check_stage3_mix.py` passes. About 180M tokens in total, 70% Urdu. No document overlaps the trained parts of stages 1–2.

## Step 7. Human translation pairs

```bash
python src/data/human_pairs.py --min 0.8          # -> data/human_pairs.jsonl, a few minutes on CPU
```
Sources: `sentence-transformers/parallel-sentences-{global-voices,tatoeba,talks}`, config `en-ur`. Pairs are filtered with LaBSE (`setu4993/LaBSE`) at a cosine similarity of 0.8 or more.
**Check:** the file exists, every row has both an English and an Urdu side, and rows are sorted best first.

## Step 8. SFT v1 and v2 (only their statistics are in the repo; rebuild to verify)

```bash
python src/data/build_sft_data.py --out data/sft          # v1
python src/data/build_sft_v2.py                           # v2 (reads data/sft)
```
| Source | v1 | v2 |
|---|---|---|
| `large-traversaal/urdu-instruct` | 8,000, stratified | filtered (no "Reasoning:" template, no ethics or canned refusals) |
| `CohereLabs/aya_dataset`, Urdu rows | all 654 | kept |
| XL-Sum Urdu **train** (`csebuetnlp/xlsum`, `urdu_XLSum_v2.0.tar.bz2`) | 1,500 | kept |
| `data/sft/seed_native.jsonl` (written by the group, in the repo) | ×2 | kept |
| `HuggingFaceTB/smoltalk`: 3k magpie-ultra, 2k everyday-conversations, 1k smol-summarize | yes | kept |
| `Telugu-LLM-Labs/urdu_alpaca_yahma_cleaned_filtered` | – | added |

**Check:** v1 has 16,250 rows in total (`sft_train` 15,925 + `sft_val`). v2's `sft_train.jsonl` has 26,452 rows.
The JSONL files are gitignored, so compare them by hash with our copies (Hammad's laptop, 2026-12-19): `shasum -a 256 data/sft/sft_*.jsonl data/sft_v2/sft_*.jsonl`.

| File | Rows | SHA-256 of our copy |
|---|---|---|
| `data/sft/sft_train.jsonl` | 15,925 | `6ca1248f2b83595f8636a4b0a589081662c83a360bd2bdb915b36839bcd4dfea` |
| `data/sft/sft_val.jsonl` | 325 | `9504335d160650121e30be8cb5f51b2793e6c7c454ce1ba67d0e330dfed5f03e` |
| `data/sft_v2/sft_train.jsonl` | 26,452 | `507ab9144508d999c9f2f5fab197722397c948d0f52e23819273a4908271627b` |
| `data/sft_v2/sft_val.jsonl` | 400 | `39c3ebc6eb6d39b0ea79e20dc2d1cba8f64b436cba8ae62f975f2eccbcb90f99` |

`git diff --stat data/sft data/sft_v2` must also stay empty: it covers the committed `sft_stats.json` files and the seed set. If Hugging Face datasets changed upstream, report the difference instead of overwriting anything.
Also run `python src/eval/decontaminate.py --train data/sft/sft_train.jsonl` (and the same for v2).

## Step 9. SFT v3: the fine-tuning set of the submitted model

v3 needs the **teacher outputs**: Urdu questions, answers, facts, summaries, translations and conversations written by Gemma 4 26B-A4B (Apache 2.0).

**Option A, our exact teacher outputs** (needs access to the user's Modal workspace; ask the user first):
```bash
.venv/bin/modal volume get urdu-llm /kaggle_v2/gen ./data/teacher_gen       # folders g12, g26, colab
python src/data/build_sft_v3.py --gen data/teacher_gen --out data/sft_v3
```
`modal volume get` writes chunks in parallel. Wait for the command to exit, then make sure every `.jsonl` file parses line by line before using it.
The built set is also on the volume at `/kaggle_out/proj/data/sft_v3`, and you can compare yours against it.

**Option B, generate again** (needs GPUs; the result won't match ours word for word):
```bash
# one llama.cpp server per GPU with the 4-bit GGUF of Gemma 4 26B-A4B:
llama-server -m gemma-4-26b-a4b.gguf --port 8001 -ngl 99 -np 14 -c 8192 -kvu -ub 128 -b 512 -ctk q8_0 -ctv q8_0 --cache-ram 0 --jinja
GSEED=7 python src/data/teacher_gen.py data/processed/urdu/train.jsonl data/teacher_gen/g1 <hours> 8001,8002 14
python src/data/build_sft_v3.py --gen data/teacher_gen --out data/sft_v3
```
`teacher_gen.py` appends each finished item, so it can be stopped and resumed. `GMIX` sets the share of each request kind (chat, core, wiki, summ, trans, multi).

What `build_sft_v3.py` does: it keeps the teacher rows that pass the script, length, repetition and complete-ending checks,
then adds the XL-Sum train rows, the seed set, 2,000 Alpaca translation pairs and SmolTalk from v2, plus 6,000 human pairs from step 7.
It drops urdu-instruct, Aya and the machine-translated Alpaca answers, and removes any row that overlaps a test set (FLORES, Belebele, XL-Sum test 13-grams, or a prompt close to a judge prompt).
It needs `data/dev_prompts.jsonl`, which isn't on this laptop (only `data/dev_prompts_en.jsonl` is). Copy it from `/kaggle_out/proj/data/dev_prompts.jsonl` on the volume.
**Check:** about 51,600 rows in `sft_train.jsonl` + `sft_val.jsonl` (400 in val). With option A, it must equal the volume's copy (the `sft_v3_again` step in `modal_app/run.py` checks exactly this).

## Step 10. SFT v4 (only for round-3 arms A–C, not the submitted model)

```bash
python src/data/build_sft_v3.py --gen data/teacher_gen --core-copies 1 --human-trans 100000 --more-magpie 3000 --more-everyday 260 \
  --more-summarize 1500 --fix-summarize --more-xlsum 3000 --dev data/dev_prompts.jsonl data/dev_prompts_en.jsonl --out data/sft_v4
```

## Step 11. Q1 mixes (only for the Q1 experiment)

The simplest way is `TOKENS=10000000 scripts/q1_sweep.sh`, which builds each mix before training it. To build the mixes alone:

```bash
for s in 0.5 0.7 0.8 0.9 1.0; do python src/data/prepare_cpt_mix.py --urdu-share $s --total-tokens 10000000 --out data/mixes/q1_ur${s/./}; done
```

---

## Evaluation data (never train on it)

| Set | Where |
|---|---|
| FLORES-200 en↔ur | `haoranxu/FLORES-200` |
| Belebele Urdu | `facebook/belebele`, `data/urd_Arab.jsonl` |
| XL-Sum Urdu test | `data/eval/xlsum_urdu_test.jsonl` (written by `src/eval/xlsum.py`) |
| English held-out text | `data/eval/en_fineweb_edu_eval.jsonl` |
| Judge prompts (64) | `data/eval/judge_prompts.jsonl` |
| Unseen Urdu news | `data/processed/urdu/heldout_news.jsonl` (private) |

## Final checklist

- [ ] `data/processed/urdu/` counts match step 2
- [ ] `data/mixes/stage{1,2,3}/` built, and both `tests/check_stage*.py` pass
- [ ] `data/human_pairs.jsonl` and `data/sft_v3/` built, row counts match
- [ ] `decontaminate.py` run on every training file, with no new overlaps
- [ ] nothing in steps 1–7 or 9 uploaded anywhere public
