# Reproduction check (Phase 0, step 3)

Before trusting any difference our harness reports, it must reproduce Qwen's published Base numbers.
Published values: Qwen2.5 blog (qwenlm.github.io/blog/qwen2.5-llm, 2024-09-19) and Qwen2.5 Technical
Report (arXiv:2412.15115) Table 5 - the two agree. Shots from the report, Sec. 5.1.

| Benchmark | Shots | Published Qwen2.5-0.5B | Ours (lm-eval) | Diff | OK? |
|---|---|---|---|---|---|
| MMLU | 5 | 47.5 | 47.77 (acc) | +0.27 | yes |
| HellaSwag | 10 | 52.1 | 51.26 (acc_norm); acc 40.05 | -0.84 | yes |
| ARC-C | 25 | 35.6 | 35.75 (acc_norm); acc 33.19 | +0.15 | yes |

**Tolerance:** within 2 points counts as reproduced (prompt formats differ slightly between Qwen's internal
harness and lm-eval). Record whether `acc` or `acc_norm` matches (HellaSwag and ARC are usually `acc_norm`).
If a gap is larger, find out why before running any other evaluation.

Not reproducible from published numbers:
- Urdu tasks: Qwen reports only multilingual *aggregates* for 0.5B (Multi-Understanding 41.0, which includes
  BELEBELE 5-shot; Multi-Translation 15.3 on Flores-101 5-shot). Our Belebele-urd / FLORES numbers have no
  published per-language reference, so the Base numbers we measure become the reference.
- Qwen2.5-0.5B-Instruct: published scores (MMLU-redux 24.1, IFEval strict-prompt 27.9, ...) cover none of
  our tasks, so Instruct is measured, not reproduced.

## Result (2026-12-14)

All three are within the 2-point tolerance, so the harness reproduces Qwen's published Base numbers.
HellaSwag and ARC match on `acc_norm`, MMLU on `acc`.
Source: `results/eval/base/harness_all_summary.json`. That run was on Colab, 2026-12-13; the scores were recovered
from the cell log, and there are no per-sample files for Base. Everything else is from Kaggle Version 3, 2026-12-14.

## Phase 0 measured baselines (the reference for everything after)

| Metric | Base | Instruct |
|---|---|---|
| BPB Urdu heldout_news_clean (95% CI) | 1.2851 (1.2702-1.2989) | 1.3142 (1.2991-1.3277) |
| BPB Urdu heldout_news | 1.2681 | 1.2971 |
| BPB Urdu test | 1.3329 | 1.3663 |
| BPB English (FineWeb-Edu) | 0.8305 | 0.8467 |
| Belebele urd 5-shot acc | 27.44 | 31.33 |
| XNLI ur 0-shot acc | 33.41 | 33.33 (degenerate, see below) |
| HellaSwag 10-shot acc_norm | 51.26 | 50.85 |
| ARC-C 25-shot acc_norm | 35.75 | 35.92 |
| MMLU 5-shot acc | 47.77 | 46.92 |
| FLORES en->ur chrF++ / COMET-22 | 6.0 / 0.2225 | 11.84 / 0.3271 |
| FLORES en->ur output in Urdu | 88.6% | 61.3% |
| FLORES ur->en chrF++ / COMET-22 | 16.7 / 0.4807 | 20.24 / 0.5314 |
| XL-Sum ur (n=300) ROUGE-L / chrF | 4.87 / 8.67 | 4.37 / 7.48 |

Caveats:
- **XNLI is uninformative at this scale.** Instruct predicts label 2 on 2487 of 2490 items, scoring 1 only where target = 2.
  The Base score of 33.4 is also at chance; its per-sample file is lost, so the collapse can't be confirmed for Base.
  Don't use XNLI to compare arms.
- Base generation (FLORES, XL-Sum) runs to max_new_tokens on almost every item: 1009/1009 on FLORES, 90/300 on XL-Sum.
  The scorer keeps the first line, so these numbers measure that line.
- Instruct XL-Sum hits the token cap on 280/300 items. It writes long text instead of a one-sentence summary.
- Instruct has higher BPB than Base on both Urdu and English. This fits chat tuning moving the model away from
  raw-text likelihood, so use Base as the BPB reference for Q1.
