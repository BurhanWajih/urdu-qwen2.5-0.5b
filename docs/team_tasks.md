# Work only the group can do (native Urdu speakers)

These are the parts of the plan that make the result trustworthy. No script can do them.

## 1. Pre-registered predictions - before the first CPT run
Fill in `docs/predictions.md`, commit it, and don't edit it afterwards.

## 2. Judge prompt set - 64 prompts written in Urdu or English by you, not translated
File: `data/eval/judge_prompts.jsonl`, one JSON object per line:
```json
{"id": "ur-qa-01", "lang": "ur", "category": "qa", "prompt": "...", "reference": "optional ideal answer", "author": "initials"}
```
For translation prompts, `lang` is the language the prompt is *written* in, and you may add `"answer_lang": "en"`/`"ur"`
(by default the expected answer language is the opposite of `lang`). It is used for the language-consistency score.
Quota: 2 languages x 4 categories x 8 prompts = 64.
| category | what to write |
|---|---|
| qa | factual or explanatory questions (Pakistani history, science, everyday knowledge) |
| summarization | paste a paragraph you wrote or a 2026 article (not BBC Urdu: XL-Sum is in the eval) and ask for a summary |
| translation | a sentence/paragraph to translate ur->en or en->ur (not taken from FLORES) |
| open_chat | advice, explanation, writing requests ("ایک درخواست لکھیں...") |

Rules: write the Urdu prompts directly in Urdu (no translating from English); mix easy and hard; no prompt copied
from a dataset. These prompts are removed from SFT data automatically by `build_sft_data.py`.

## 3. Native seed SFT set - ~300 examples
File: `data/sft/seed_native.jsonl`:
```json
{"instruction": "...", "response": "...", "lang": "ur", "category": "qa|summarization|translation|open_chat|reasoning", "author": "initials"}
```
About 60 per person. Mostly Urdu (~250), with some English (~50). Answers should be the quality you want the model to imitate:
correct, natural Urdu, and no longer than needed. These are upsampled x2 in training, because they are the only fully native data.

## 4. Audit of the open Urdu instruction data - 200 rows per source
After `build_sft_data.py` runs: `data/sft/audit/urdu-instruct.csv` and `data/sft/audit/aya.csv`.
Fill the columns: fluent (1-5), translationese (y/n), factually correct (y/n/na), notes.
Report: % translationese, % incorrect, mean fluency per source. If a source is > 30% incorrect or
translationese, drop it or filter it, and record the decision in `docs/decisions.md`.
Already spotted: an Aya "Urdu" answer describes JWST's launch as upcoming, so it was translated from older English text.

## 5. Blind human ratings (Phase 4) - at least 3 raters
For a 40-prompt subset of the judge set, rate pairs of answers (model names hidden, order randomised):
A better / B better / tie, for Urdu quality and helpfulness. Cohen's/Fleiss' kappa is computed from these.
The same ratings validate the LLM judge.

## 6. Language-ID spot check (Phase 4)
Label 100 model answers as urdu / english / roman_urdu / mixed by hand, to measure how accurate
`src/eval/lang_id.py` is (it decides the language-consistency metric).
