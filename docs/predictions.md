# Pre-registered predictions (fill in BEFORE any CPT/SFT run)

Write each prediction, commit this file, and do not edit it after the first training run.
The report compares every number here with what was observed. Being wrong is fine; that is the point.

Committed by: Hammad Ahmed. Values drafted by Claude at Hammad's request, from the Phase 0 baselines only, before any training run.  Date: 2026-12-14  Git commit: the first commit that contains this file (`git log --diff-filter=A -- docs/predictions.md`)

## Q1 - Does more Urdu in the CPT mix improve Urdu fluency at the expense of English?

Arms (same total tokens, seed and LR schedule): Urdu share = 50%, 70%, 80%, 90%, 100%.

| Prediction | Your answer |
|---|---|
| Urdu held-out BPB falls as the Urdu share rises (yes / no / flat after X%) | Yes, but flat after ~80%: 80/90/100% arms within 0.02 of each other |
| Expected Urdu BPB drop, 70% arm vs Base (in bits/byte) | -0.20 (heldout_news_clean 1.285 -> ~1.08) |
| English BPB rises as the Urdu share rises (yes / no) | Yes, monotonically |
| Expected English BPB rise at 100% Urdu vs Base | +0.06 (0.831 -> ~0.89) |
| Urdu share where English loss becomes "unacceptable" (define the threshold) | Threshold: English BPB rise > 0.02 vs Base (paired). Expected to be crossed at 90% |
| Selection rule for the final ratio (stated now, applied later) | Largest Urdu BPB gain with English BPB rise <= 0.02; ties (Urdu BPB within 0.01) go to the lower Urdu share. Expected pick: 80% |

## Q2 - Does CPT -> SFT beat direct SFT of the base model?

Arms: (a) Base->SFT, (b) CPT->SFT, (c) CPT + chat vector, (d) Qwen2.5-0.5B-Instruct (reference only).

| Prediction | Your answer |
|---|---|
| Pairwise judge win rate of (b) over (a) on Urdu prompts | 62% (ties counted as half) |
| Same on English prompts | 48% (no detectable difference) |
| FLORES en->ur chrF++: (b) minus (a) | +3 chrF++ |
| Language-consistency rate (answers Urdu when asked in Urdu): (a), (b) | (a) 85%, (b) 93% |
| Does (c) chat-vector come within the noise of (b)? | No: (c) loses to (b) on Urdu (~40% win rate) but beats (a) on Urdu fluency |
| Does SFT erase part of the CPT BPB gain? By how much? | Yes, ~15% of the CPT Urdu BPB gain |

## Minimum detectable effect (fill in after Phase 0 noise-floor measurement)
- BPB 95% CI half-width on the Urdu held-out set: ±0.014 bits/byte (Base, heldout_news_clean: 1.2851, CI 1.2702-1.2989; heldout_news ±0.014 too).
  This bootstrap is over documents for a single model. Arms are scored on the same documents, so a paired per-document comparison will detect smaller differences.
- Judge win-rate CI half-width at 60+ prompts: ±12.7 points at n=60 (binomial, p=0.5; ±10.0 at n=96). Theoretical; the judge has not run yet.
- Differences smaller than these are reported as "no detectable difference".
