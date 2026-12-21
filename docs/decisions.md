# Decision log

Each entry: what was decided, the evidence, and what would change the decision.

## D1 - Keep Qwen2.5's tokenizer (no vocabulary extension) for the main pipeline
**Status:** proposed by Claude 2026-12-12, needs group sign-off.

**Evidence** (`results/phase0/tokenizer_audit.json`, 2,000 docs each, Urdu = A1 `test.txt`, English = FineWeb-Edu):

| | Qwen2.5 on Urdu | Qwen2.5 on English | A1 Urdu BPE-50k on Urdu |
|---|---|---|---|
| tokens / word | 3.13 | 1.35 | 1.17 |
| bytes / token | 2.69 | 4.61 | 7.18 |
| words that are 1 token | 4.6% | 79.5% | 79.6% |
| words per 1,024-token window | 327 | 762 | 873 |

Urdu costs 2.3x more tokens per word than English, and almost no Urdu word is a single token.
Qwen is not falling back to raw bytes (only 0.4% of tokens are partial characters); it encodes Urdu
roughly 1-2 letters at a time.

**Why keep it anyway**
1. *Compute is the bottleneck, not data.* The cleaned corpus is ~72M words = ~225M Qwen tokens, more than
   any CPT budget on a free GPU. Extension would let a fixed budget see ~2x more Urdu text, but:
2. *New embeddings need training tokens.* Each Q1 sweep arm will get tens of millions of tokens; tens of
   thousands of freshly initialised embeddings would be under-trained, and the sweep would partly measure
   "how well did the new embeddings train" instead of the Urdu/English mix.
3. *Clean comparisons.* Q1/Q2 and the comparison with Base/Instruct stay like-for-like. We report BPB anyway,
   so extension stays possible later without breaking comparability.
4. *Context cost is tolerable.* 327 Urdu words per 1,024 tokens is enough for QA, summarisation of news-length
   articles (held-out news: mean 377 words) and chat, at a 2,048-token training context.

**What would change it:** if the Q1 sweep shows Urdu BPB still falling steeply at the end of the budget (data-
hungry regime), a vocab-extension arm (mean-of-subword init, train `embed_tokens` + `lm_head`) is the first
ablation to add.

**Consequence for the 1,024-token windows in BPB evaluation:** Urdu docs get ~2.3x less text context per window
than English docs. BPB numbers across languages are comparable as *compression*, not as "equal context".

## D2 - Held-out "unseen" Urdu set = newest 1,000 Express stories (Oct 2026)
Qwen2.5 was released Sept 2024; these stories were published in 2026, so Qwen cannot have seen them.
They are excluded from CPT training, and training docs that near-duplicate them are removed (4 found).
In-distribution `val`/`test` (1% each, seed 42) remain for loss curves.
*Limitation:* one site, one genre (Pakistani news); BPB gains here measure news-Urdu, not Urdu in general.

## D3 - The raw HTML of Assignment 1 was not kept
The scraper stored headline + paragraphs only. Extraction (trafilatura etc.) cannot be re-run, so Phase 1
starts from the stored JSONL / text dumps. Every stage after extraction is redone and logged.

## D4 - Language ID: fastText `lid.176` instead of GlotLID
GlotLID's model is ~1.6 GB and the working machine has < 5 GB free disk. `lid.176` (126 MB) separates Urdu from
Punjabi-Shahmukhi (`pnb`), Persian and Arabic in spot checks. **It does not detect Roman Urdu** (labels it
Estonian etc.), so the language-consistency metric needs a separate Roman-Urdu rule (Latin script + Urdu
function words such as *hai, ka, ki, mein, nahi*).

## D5 - Filter fixes found by inspecting rejected samples
- A doc-level "share of lines ending in punctuation" rule rejected 16% of Wikipedia, almost all good prose:
  headings and category lists outnumber prose lines. Replaced by removing short (< 10 words) unpunctuated
  *lines* (news headline kept) plus a character-weighted doc rule.
- Gopher's repeated-trigram rule rejected ~13k short Wikipedia articles where one phrase occurs twice. Now applied
  only to docs >= 100 words with a trigram seen >= 3 times.
- Known remaining cost: some CC-100 prose written without any punctuation is rejected (~9% of CC-100 docs fail the
  character-weighted punctuation rule; most samples inspected were headline lists, a minority were prose).

## D6 - Contamination check (13-gram overlap with the CPT corpus)
`results/phase1/contamination.json`. FLORES-200 ur: 0/1,012 items. Belebele urd: 0/488. XL-Sum Urdu test:
630/8,458 (7.4%), because CC-100's 2018 crawl contains BBC Urdu text; these are excluded automatically by
`src/eval/xlsum.py`. Held-out news: 136/999 share a 13-gram, but only 0.3% of n-grams overlap (formulaic news
phrasing such as Section-144 notices and gold-price templates, not repeated articles). The full set is primary;
`heldout_news_clean.jsonl` (863 docs) is the robustness check.
*Bug caught on the way:* a first version hashed 13-grams to 32 bits, and random collisions produced fake 1.5%
overlap on every set, including 96% "contaminated" held-out news. Now 64-bit.

## D7 - Open Urdu instruction data is scarce and mostly translated
- Aya: only 654 Urdu rows, some clearly translated (one describes JWST's launch as upcoming).
- Most HF "Urdu instruct" sets are machine-translated Alpaca.
- Best large source: `large-traversaal/urdu-instruct` (51k, CC-BY-SA-4.0, written in Urdu, probably LLM-generated,
  short answers). v1 uses 8k stratified by category, pending the native audit (team_tasks.md section 4).
- Native, task-derived: XL-Sum Urdu *train* (1.5k article->summary). The group's hand-written seed set is the only
  fully native instruction data, so it is upsampled x2.

## D8 - Same system prompt for every model in generation evals
The Base template's default system prompt is "You are a helpful assistant."; Instruct's is "You are Qwen, created by
Alibaba Cloud...". Evaluation passes "You are a helpful assistant." explicitly to every model.

## D9 - Judge = openai/gpt-oss-120b on Groq's free tier; Kaggle 2xT4 for all GPU work
Decided by the group 2026-12-13 (no paid API credits). gpt-oss-120b: strongest non-Qwen production model on Groq
(Groq docs, 2026-12-13; the Llama 3.x models are past their listed shutdown dates; the Qwen preview is excluded to
avoid same-family bias). It supports strict JSON-schema output.
*Budget:* the binding free-tier limit is tokens/day (docs show 200K TPD for gpt-oss-120b; check
console.groq.com/settings/limits for the account's real values). One pairwise judgment is ~1.5-2K tokens, so
~100-130/day, and one model pair (64 prompts x 2 orders) is ~1 day. `judge.py` is resumable and stops cleanly at the quota.
*Pairs, in priority order:* (1) sft_cpt_s42 vs sft_base_s42 [Q2], (2) sft_cpt_s42 vs instruct, (3) chatvec vs
sft_cpt_s42, (4) sft_base_s42 vs instruct. About 4-5 days. Seeds 43/44 are compared on automatic metrics only.
*Validity:* the judge's Urdu ability is unknown, so its verdicts count only if Cohen's kappa with the native-speaker
majority (human_eval.py) is adequate (pre-state the threshold, e.g. >= 0.4); otherwise the report uses the human
ratings and the automatic metrics.

## D10 - Judge prompts drafted by Claude, to be reviewed by the group
Decided 2026-12-14 to save time. The 64 prompts in `data/eval/judge_prompts.jsonl` (8 per language x category) were written by Claude,
not by native speakers, and are marked `"author": "claude-draft"`. All passages and sentences are original (none from FLORES or XL-Sum).
*Required before the judge runs:* a native speaker reads the 32 Urdu prompts, fixes any unnatural Urdu, and changes `author` to their
initials. The report states that the prompts were LLM-drafted and human-reviewed.
*Risk:* LLM-written Urdu may read more like standard written Urdu than everyday speech, so judge results describe that register.

## D11 - Seed SFT set (300 examples) drafted by Claude, upsampled x2
Decided by the group 2026-12-14. `data/sft/seed_native.jsonl` has 300 Claude-written examples: 250 Urdu and 50 English.
Urdu: qa 70, open_chat 70, summarization 40, translation 40, reasoning 30. English: 10 per category.
All passages are original. Rows are marked `author: claude-draft`, and `build_sft_data.py` gives them provenance `claude-draft`.
They are still upsampled x2, as the plan states.
Each row has a `reviewer` (Hammad / Shehryar / Wajih Us Sama, 100 each, random split) who checks the Urdu and the facts.
*Consequence for the report:* the SFT mix contains no data written by native speakers.
The seed set is LLM-written and reviewed by native speakers, and the report must say so.

## D12 - Q1 sweep: 10M tokens per arm, Urdu harness only per arm
Decided 2026-12-14. Throughput on Kaggle 2x T4 is about 2,130 tokens/s, so 10M tokens is 1.3 h of training per arm.
With 20M tokens and the full harness, the sweep would need about 25 h, against about 18 h of weekly quota left.
Each arm gets BPB on four sets (including `heldout_news_clean`, the set the predictions use) plus Belebele and XNLI.
English regression is measured by English BPB, as pre-registered. HellaSwag, ARC-C and MMLU run only on the picked arm, in Q2.
*What would change it:* if Urdu BPB is still falling steeply at the end of training, extend the picked arm rather than the whole sweep.

## D13 - Q1 pick: 50% Urdu (applying the pre-registered rule)
Decided 2026-12-15 from the Q1 sweep (Kaggle version 4, `results/q1/q1_summary.json`).
- Every arm raised English BPB. Paired against Base on the same 372 documents, the rises were: 50% +0.0207 (95% CI 0.0194–0.0219), 70% +0.0248, 80% +0.0285, 90% +0.0316, 100% +0.0445.
- The 50% arm's CI contains the 0.02 threshold. Every other arm's CI lies entirely above it.
- The pre-registered rule defines the threshold as paired, so 50% is the only arm consistent with it.
- The rule did not say what to do in a borderline case. We are stating that here instead of changing `docs/predictions.md`.
- If no arm had qualified, the fallback would have been the arm with the smallest English rise, which is also 50%. Either reading gives the same pick.
- Urdu gain at 50% (heldout_news_clean): −0.381 BPB vs Base, against −0.448 at 100%. The prediction of about −0.20 at 70% was too low by about 2×.
- Belebele and XNLI sit at chance for every arm and for Base (25–32% and 33%), so they cannot separate the arms (floor effect).

**Leakage check of the Q1 gain (2026-12-19).** 13-gram overlap with all 223,119 training documents: `heldout_news_clean`
0 of 863 documents, so its BPB gain is not memorised text. The in-distribution `test` set: 910 of 2,304 documents share at
least one 13-gram, 50 share more than half of theirs, 4.0% of all 13-grams. The report leads with `heldout_news_clean`.

## D14 - SFT data and Q2 protocol, fixed before any SFT run
Decided 2026-12-19. No SFT model had been trained or scored when these changes were made; `docs/predictions.md` is unchanged.
- **Max length 1,024 -> 2,048 tokens, and long rows are dropped instead of cut.** At 1,024 tokens, 73% of the XL-Sum rows
  (500-word Urdu articles, the only native task data) lost their answer. Now 61 rows are dropped, all Aya.
- **English side shortened:** 3k magpie rows of at most 4,000 characters instead of 6k of any length. With long rows kept,
  SFT would have been about 70% English by tokens. Now 15,864 rows, 6.2M tokens per epoch, 2 epochs, 496 steps.
- **Deduplication on all user turns.** On the first turn only, all but 4 of about 1,780 everyday conversations were dropped ("Hi").
- **XL-Sum test overlap removed** from SFT (144 rows sharing a 13-gram with a test article). Overlap with FLORES, Belebele,
  XL-Sum test and held-out news is now 0 (`results/phase1/contamination_sft.json`).
- **System prompt:** SFT uses the same "You are a helpful assistant." as the evals (D8). Before, the template would have
  inserted Qwen's own identity prompt during training only.
- **Chat vector bug fixed:** embeddings and output head are tied, and the old loop added the delta to them twice.
- **Evaluation split:** the English suite (HellaSwag, ARC-C, MMLU) takes about 2.75 h per model, so it runs on seed 42 of (a)
  and (b), the CPT arm and the chat vector. All three seeds get BPB, FLORES, XL-Sum and judge answers.

## D15 - Q2 cut to one seed because of the deadline
Decided 2026-12-19, before any SFT run. The deadline is about one day away, so Q2 runs as one Kaggle session:
- Seed 42 only instead of 42/43/44. Differences between (a) and (b) therefore include run-to-run training variance that
  we cannot estimate, and the report must say so.
- HellaSwag, ARC-C, MMLU, Belebele and XNLI are not run on the Q2 arms (about 6 h). English is measured by BPB and by the
  32 English judge prompts.
- The judge covers the main pair, (b) vs (a), first; other pairs only if the free tier allows.
- The human audit of the SFT sources (200 rows each) is not complete when training starts.

## Open
- KenLM perplexity filter: not run yet (needs `lmplz`, not installable on this Mac without Homebrew boost/cmake;
  plan: run on Colab). Until then quality filtering is heuristic only.

## D16 - Extra arm: CPT->SFT from the 70% Urdu checkpoint
Decided by the group 2026-12-19, before any Q2 result was seen. The assignment asks for a 20-30% English replay buffer; the
pre-registered rule picked 50% (D13). So the 70% Urdu / 30% English checkpoint from Q1 gets the same SFT (seed 42, same data
and settings) as a second Kaggle run. It is scored with the automatic metrics and answers the judge prompts; the judge compares it only if
the free tier allows. It was not pre-registered, so the report presents it as an additional result. Q2's main comparison stays (b) vs (a).

## D17 - Improved final model (60M tokens of CPT, better instruction data)
Decided by the group 2026-12-19, after seeing the Q2 automatic results. The Q2 answers are weak: CPT saw only 10M tokens, and the SFT data has
just 135 open Urdu chat rows against 1,118 "ethics" rows (mostly refusals) and 934 rows with a "Reasoning: ... Answer:" template. So we train
one more model for the demo: 60M tokens at 70% Urdu / 30% English from the original Base, then SFT on rebalanced data. It changes several things
at once, so it answers neither Q1 nor Q2; their results stay as they are and this model is reported separately.

SFT data v2 (`src/data/build_sft_v2.py`, counts in `data/sft_v2/sft_stats.json`): 26,452 train / 400 validation rows. Added from
Telugu-LLM-Labs/urdu_alpaca_yahma_cleaned_filtered: 9,996 Urdu question-answer rows and 5,000 translation pairs (both directions). urdu-instruct
was cut to 3,600 rows without the ethics category, refusals and the "Reasoning:" template. Most of the added Urdu is machine-translated and the
source states no licence. 13-gram overlap with FLORES, Belebele, XL-Sum test and held-out news: 0 items (`results/phase1/contamination_sft_v2.json`).
Demo decoding: on 24 validation prompts, stronger repetition settings (penalty 1.2, or no repeated 4-grams) gave fewer loops but no more sensible
Urdu, so the demo keeps penalty 1.1.

Outcome (2026-12-20): the final model replaces (b) `sft_cpt_s42` in the demo and is public as `hammad911/qwen2.5-0.5b-urdu-final`. The rule, set before its
results were in, was to switch only if its test scores and a side-by-side reading of the 64 Urdu and English answers were better. Unseen Urdu news 0.727 against
0.923 bits/byte; FLORES chrF++ +13.9 [13.3, 14.5] into Urdu and +10.9 [10.2, 11.6] into English; ROUGE-L +3.2 [2.2, 4.3]; 64 of 64 answers in the right language (61). Worse:
English 0.910 against 0.888 bits/byte, and seven Urdu answers loop to the length limit (one answer for (b)). A leakage check stricter than the usual 13-gram one found 8-word overlaps with the
training data in 9 of 1,009 Urdu FLORES references and 0 English ones, all short fragments, so the translation gain is not memorized test data.
Demo settings for this model, tested on 60 translation and 40 Urdu chat rows of the validation split: penalty 1.1 on the answer only, not on the prompt's words
(translation chrF++ 50.1 against 49.6, answers at the length limit 16 against 20), and generation stops when a sequence repeats three times.

## D18 - Second improvement of the final model: more pretraining and teacher-written Urdu data
Decided 2026-12-20, before any result of this run was seen. The final model of D17 still gives weak Urdu answers: wrong facts, loops and stiff, translated-sounding text.
Two causes: only 60M tokens of CPT, and 9,844 machine-translated Alpaca answers in the SFT data. So we repeat both steps with better inputs. Like D17, this answers neither Q1 nor Q2.

- CPT, stage 2 (`src/data/prepare_cpt_stage2.py`): continues from the 60M-token checkpoint of D17 on Urdu documents from our own corpus that stage 1 never used, mixed with new
  FineWeb-Edu text at 75% Urdu / 25% English. Wikipedia articles under 150 words are left out (mostly one-line stubs about foreign towns).
- Trainer (`src/train/fast_train.py`): about four times faster than `cpt.py` on a T4 (3,900 against about 1,000 tokens/s). Its output equals the transformers model's.
  The first attempt used a learning rate of 8e-5 and was stopped after 16 minutes because the loss stayed above that of a low-rate test on the same blocks; the run uses 4e-5.
- SFT data v3 (`src/data/teacher_gen.py`, `src/data/build_sft_v3.py`): Gemma 4 26B-A4B (Apache 2.0) writes Urdu questions and answers, short facts, summaries, translations, reading-comprehension
  items and conversations. The machine-translated Alpaca answers, urdu-instruct and Aya are dropped. The teacher never sees a test set or the judge prompts; overlaps with the test sets and prompts close to
  a judge prompt are removed.
- Human translations (`src/data/human_pairs.py`): TED talks, Global Voices and Tatoeba, kept only when LaBSE gives the two sides a similarity of at least 0.8, because many of the published pairs are
  only loosely aligned. Added after a small pilot (7,400 rows) translated worse than the model of D17.
- Wikipedia lookup for the demo (`demo/wiki_search.py`): keyword search over 278,470 passages of Urdu Wikipedia. It is a feature of the demo and is not used in any comparison between models. The SFT data
  holds examples in exactly this form (question, retrieved passage, answer or "not in the text"). `src/eval/facts.py` measures it on 60 tuning and 60 test questions; the test questions are kept out of training.
- Preference training (`src/train/dpo.py`): DPO in which the teacher's answer is preferred to the model's own sampled answer. It is used only if it helps on the development prompts.
  Result (2026-12-20, 22:26): left out. On the 108 development prompts, judged by the teacher, the pilot without it beats the model of D17 (53 wins, 20 ties, 35 losses) and the pilot with it loses
  (28 wins, 27 ties, 53 losses); it also loses to the pilot it started from.
- Second judge: gpt-oss-20b on our own GPU (`judge.py --url`), because the free quota of gpt-oss-120b (100 requests a day) cannot cover the final model against Base, Instruct and the model of D17.
  Its agreement with gpt-oss-120b is measured on the 196 judgments that already exist, and both are reported.
- Rule for switching, fixed now: the new model replaces the one of D17 only if its test scores and a side-by-side reading of the 64 answers are better. Choices during development are made
  on held-out teacher prompts and validation loss, never on the 64 judge prompts.

Outcome (2026-12-21): the model of D18 (`sft_v3_s42`) replaces the one of D17 in the demo and is public as `hammad911/qwen2.5-0.5b-urdu-final-v2`; the model of D17 stays public.
Test scores against D17: unseen Urdu news 0.691 against 0.727 bits/byte; FLORES chrF++ 29.0 against 26.4 into Urdu and 35.9 against 33.6 into English (COMET 0.649 against 0.582 and 0.736
against 0.710); XL-Sum ROUGE-L 24.8 against 23.4, with 3 against 48 of 300 summaries at the length limit; 0 against 7 judge answers at the length limit. Worse: English 0.984 against 0.910 bits/byte; the stage-2 CPT checkpoint alone is at 0.890, so most of that loss comes from SFT v3.
gpt-oss-20b, both orders, 64 prompts: win rate 62% [52, 72] against D17 (72% on Urdu prompts, 52% on English ones), 75% [65, 84] against Instruct (31 of 32 Urdu prompts won), 82% [74, 89] against Base.
The side-by-side reading of the 64 answers (`scripts/compare_answers.py`) favoured it too: fewer loops (3 against 10) and more natural Urdu, though facts are still often wrong.
Facts (`src/eval/facts.py`, 60 held-out questions): 24 right from memory against 8, 37 against 25 with Wikipedia lookup. But 24 of the 60 resemble a teacher-written training row (all content words in its question and the answer in its reply; `results/facts/test_overlap_sft_v3.json`); on the other 36 the score is 8 against 3 from memory and 17 against 16 with lookup, so most of the gain from memory comes from those near-copies.
Agreement of the two judges on the 98 earlier prompts that both rated (196 verdicts): the same verdict in 136 (69%), opposite outcomes on 5 prompts. gpt-oss-20b also finds (b) and (a) even: 14 wins, 36 ties, 14 losses (120b: 19, 27, 18).
These results were computed on Kaggle and copied into `results/` by hand (files marked `"note": "transcribed ..."`); the per-item rows stay in the output of the Kaggle notebook.

## D19 - Third improvement of the final model: the rest of the corpus, and a lighter SFT with replay
Decided 2026-12-21, before any part of this round was run (the deadline moved to 2026-12-24). The model of D18 is weak in English: 0.984 bits/byte, against 0.890 for its CPT
checkpoint and 0.831 for Base, and only even with Instruct on English judge prompts. Its SFT costs about 0.09 bits/byte in both languages (D17: 0.04): twice the steps of D17 at
1.5 times the learning rate, with the short facts three times. Like D17 and D18, this answers neither Q1 nor Q2.

- CPT, stage 3 (`src/data/prepare_cpt_stage3.py`): continues from the stage-2 checkpoint on all 94.6M Urdu tokens of our corpus that stages 1 and 2 did not take (CC-100 44.8M,
  Wikipedia 39.5M, news 10.3M; counted by replaying their document order), with 30% FineWeb-Edu English, the most replay the brief suggests. 24M tokens of the unseen Wikipedia and
  news form a closing part that is trained last, while the learning rate is lowest. About 135M tokens in all; learning rate 4e-5 as in stage 2, warmup, then cosine decay. No text is seen twice.
- SFT data v4 (`src/data/build_sft_v3.py` with the flags in its docstring): the short facts once instead of three times; all human translation pairs instead of 6,000; 3,000 more SmolTalk
  magpie-ultra rows, the 231 everyday conversations not used yet and 1,500 more summaries; 3,000 more XL-Sum train articles. Fixed: the 1,000 SmolTalk summary rows had lost their
  instruction (SmolTalk keeps it in a system message, which our builder dropped), so they held a bare text and its summary; the instruction now opens the user message.
- SFT with replay (`src/train/fast_train.py --replay`): every step also trains on 3 windows of 1,024 tokens from the stage-3 pretraining mix (15-20% of the trained tokens; the run logs the share), with the usual
  loss on all their tokens. The loss on the Urdu and English validation text of the CPT stages is recorded during SFT: the forgetting curve of the report.
- Arms, all from the stage-3 checkpoint, seed 42, other settings as in D18: (A) learning rate 2e-5, 1 epoch, with replay; (B) 2e-5, 2 epochs, with replay, also kept after its first
  epoch; (C) as A without replay, only if there is GPU time, to measure what replay does.
- Choice among the arms, on development prompts only: answers (greedy) to the 108 Urdu development prompts of D18 and 40 new English ones (`src/eval/dev_compare.py prompts_en`, from the
  SmolTalk test splits; the SFT data uses only the train splits), judged by the teacher in both orders against the model of D18. Chosen: the highest mean of the Urdu and English scores,
  among arms whose Urdu score is at least 0.45 (about one standard error below even on 108 prompts). If no arm qualifies, the model of D18 stays.
- Rule for switching, fixed now: the chosen model replaces the one of D18 only if (1) English is better than 0.984 bits/byte, (2) unseen Urdu news is not worse than 0.691 bits/byte,
  (3) FLORES chrF++ in both directions and XL-Sum ROUGE-L are each at most 0.5 below those of D18 (29.0, 35.9, 24.8), (4) gpt-oss-20b, in both orders on the 64 judge prompts, gives it
  at least 50% against the model of D18, and (5) a side-by-side reading of the 64 answers shows no new kind of failure. Otherwise the model of D18 stays, and this round is reported as it is.
- Judges as in D18: gpt-oss-20b against Base, Instruct and the model of D18; gpt-oss-120b (100 requests a day) against Instruct, over two days.

## D20 - What the report may call better in round 3, and the measurements added for the brief
Decided 2026-12-21 (19:30 PKT), before any part of round 3 was run. D19 still decides which model is shipped. D20 decides what the report may call an improvement, and adds
measurements that the brief asks for and we lack. Numbers below come from files already in `results/`.

- One GPU for every reported number: Base, Instruct, D18 and the round-3 models are scored again on the same Modal A100 with the scripts unchanged. Earlier Kaggle and Colab
  numbers stay in D15-D18 only. Base ARC-C (25-shot) runs first and must be within 0.5 of 35.75; if it is not, we find out why before anything else.
- Noise measured so far:
  - bits per byte: ±0.014-0.016 for one model (bootstrap over documents);
  - paired differences (`results/q2/significance.json`): FLORES chrF++ ±0.35-0.75, XL-Sum ROUGE-L ±0.94-1.23;
  - judge score on 64 prompts in both orders: ±0.08-0.10, ±0.12-0.15 per language, about ±0.20 per category; 27-30% of prompts change verdict when the answer order is swapped;
  - MMLU ±0.8, HellaSwag ±1.0, ARC-C ±2.7, Belebele ±2.9 points (stderr of the Base run).
  - Seed-to-seed noise is not measured yet.
- Called better or worse in the report only if one of the following holds; anything else is reported as "no detectable difference":
  - bits per byte change by at least 0.010 and the paired per-document 95% CI excludes 0;
  - chrF++ changes by at least 0.5, COMET by 0.010 or ROUGE-L by 1.0, and the paired bootstrap CI excludes 0;
  - a judge score's 95% CI excludes 0.5, overall or per language (categories are never compared);
  - a benchmark changes by more than the margins above, with McNemar p < 0.05 on the paired items;
  - for Q2 with three seeds: all three seeds agree in sign and the pooled CI excludes 0.
- Judge validity:
  - (1) raw and length-controlled win rate for every pair (logistic fit on the word-count difference); so far the longer answer won 19 of 36 and 17 of 28 decisive prompts (gpt-oss-120b);
  - (2) Cohen's kappa between gpt-oss-20b and gpt-oss-120b on the final model against Instruct (so far: the same verdict in 136 of 196);
  - (3) 40 blind pairs of D18 against Instruct (30 Urdu, 10 English prompts), rated by two or three native Urdu speakers outside the group with `src/eval/human_eval.py`.
    We report Fleiss' kappa between the raters and Cohen's kappa of each judge against their majority. Judge kappa 0.4 or more: the judge stays the main evidence.
    0.2-0.4: the judge is reported with that caveat. Below 0.2: the human ratings lead and the judge results are reported as unreliable. Ratings by group members are not used for this.
- Failure counts: one script (`src/eval/failures.py`) runs on the same outputs of Base, Instruct, D18 and the final model. Counts are given with Wilson 95% intervals.
  - Categories:
    - wrong language: not the expected language; for translation, the expected language is the target language;
    - code-switching: two or more Latin-script words in an answer that should be Urdu, or sentences detected as Persian or Hindi;
    - loops: under 60% distinct 4-word sequences in an answer of 30 or more words;
    - cut-off: the token limit was hit;
    - wrong facts: `facts.py`, also scored on the 36 questions without a near-copy in the training data;
    - translationese: blind labels by two native speakers on 30 Urdu answers per model, with their agreement.
  - Sets: the 64 judge prompts, FLORES in both directions, XL-Sum, the fact questions, and 24 two-turn probes.
- Attribution: arm C (A without replay) is now required; arm D (the stage-2 checkpoint trained with A's settings) is optional. Test-set scores of C and D are computed only after the choice of D19
  is recorded.
- Added measurements:
  - lm-eval (MMLU 5-shot, HellaSwag 10-shot, ARC-C 25-shot, Belebele-urd 5-shot) on the stage-3 checkpoint and the final model;
  - per-token losses of Base, stage 2, stage 3 and the final model on the Urdu news and English sets, grouped by how often the word occurs in the corpus;
  - absolute 1-10 judge scores for Base, Instruct, D18 and the final model;
  - 24 two-turn probes, 12 of which switch language in the second turn;
  - a trl check: SFTTrainer runs 50 steps on the same data and masks, and its loss is compared with fast_train's.
- Cleaning: we checked every tenth corpus document (22,312 in all). 55 (0.25%) still contain HTML or wiki tags (`</i>`, `<ref>`, `<p>`, `<span ...>`), 40 (0.18%) control characters
  and 11 (0.05%) U+FFFD. The stage-3 mix strips these; stages 1 and 2 are reported as they were trained.
- Predictions, written before the runs:
  - the stage-3 checkpoint reaches 0.54-0.56 bits/byte on unseen Urdu news;
  - the final model reaches 0.57-0.58 on Urdu and about 0.92 on English;
  - replay (A against C) lowers English bits per byte by 0.01 or more.
