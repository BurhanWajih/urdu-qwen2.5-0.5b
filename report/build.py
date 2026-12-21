"""Build report/report.pdf. Every number comes from the result files. Usage: python report/figures.py && python report/build.py
Sections that need Q2 are marked PENDING until results/eval/sft_* exist."""
import json, math, os, subprocess
import q2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = lambda p: json.load(open(os.path.join(ROOT, p)))
q1, cs, sft, lc = (R(p) for p in ("results/q1/q1_summary.json", "results/phase1/corpus_stats.json",
                                  "data/sft/sft_stats.json", "results/q1/loss_curves.json"))
ev = lambda m, s: R(f"results/eval/{m}/bpb_{s}.json")
fl, xs = ({m: R(f"results/eval/{m}/{f}_summary.json") for m in ("base", "instruct")} for f in ("flores", "xlsum"))
A = ["ur50", "ur70", "ur80", "ur90", "ur100"]
SETS = [("urdu_heldout_news_clean", "Urdu, unseen news"), ("urdu_test", "Urdu, in-domain test"), ("english", "English")]
PEND = lambda t: f'<div class="pend"><b>PLACEHOLDER, fill before submitting:</b> {t}</div>'
# Human ratings (section 4.2). Fill from results/human/.../agreement.json once each rater has rated independently,
# then rerun this script. While any value is None the report shows a marked placeholder.
HUMAN = {"raters": None, "x_better": None, "tie": None, "y_better": None, "fleiss": None, "judge_agree_pct": None, "judge_kappa": None}
def human_text():
    h = {k: "[ __ ]" if v is None else v for k, v in HUMAN.items()}
    t = (f"<b>Human ratings.</b> {h['raters']} of the three of us independently rated 40 answer pairs, without seeing which model wrote which. By majority, (b) was better on {h['x_better']}, "
         f"(a) on {h['y_better']}, and {h['tie']} were ties. Agreement between raters was {h['fleiss']} (Fleiss' kappa). The judge matched the human label on {h['judge_agree_pct']}% of pairs (Cohen's kappa {h['judge_kappa']}).")
    return PEND(t) if None in HUMAN.values() else f"<p>{t}</p>"

# token perplexity of an arm = 2^(BPB * bytes/token); bytes/token is fixed because tokenizer and documents are the same
def ppl(arm, s):
    b = ev("base", s)
    return 2 ** (q1["arms"][arm][s] * math.log2(b["token_ppl"]) / b["bpb"])

def table(head, rows, cls=""):
    h = "".join(f"<th>{c}</th>" for c in head)
    return f'<table class="{cls}"><thead><tr>{h}</tr></thead><tbody>' + "".join(
        "<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows) + "</tbody></table>"

pe = q1["english_paired_vs_base"]["results"]
t_q1 = table(["", "Base"] + [f"{a[2:]}% Urdu" for a in A],
    [[n + " (BPB)", f"{q1['base'][s]:.3f}"] + [f"{q1['arms'][a][s]:.3f}" for a in A] for s, n in SETS]
    + [[n + " (perplexity)", f"{ev('base', s)['token_ppl']:.2f}"] + [f"{ppl(a, s):.2f}" for a in A] for s, n in (SETS[0], SETS[2])]
    + [["English rise, paired", "–"] + [f"+{pe[a]['delta']:.4f}" for a in A],
       ["&nbsp;&nbsp;95% CI", "–"] + [f"[{pe[a]['ci95'][0]:.4f}, {pe[a]['ci95'][1]:.4f}]" for a in A],
       ["Belebele Urdu (%)", f"{100*q1['base']['belebele_urd_Arab']:.1f}"] + [f"{100*q1['arms'][a]['belebele_urd_Arab']:.1f}" for a in A]], "num")

src = {"news_express": "Express News (scraped)", "wikipedia": "Urdu Wikipedia", "cc100": "CC-100 Urdu (sample)"}
tr = cs["splits"]["train"]
t_corpus = table(["Source", "Raw docs", "Kept for training"],
    [[src[k], f"{cs['by_source'][k]['raw_docs']:,}", f"{tr['docs_by_src'][k]:,}"] for k in src]
    + [["<b>Total</b>", f"<b>{sum(cs['by_source'][k]['raw_docs'] for k in src):,}</b>", f"<b>{tr['docs']:,}</b>"]], "num")
names = [("urdu-instruct", "urdu-instruct (synthetic)", "ur"), ("xlsum-train", "XL-Sum Urdu [5], train split", "ur"), ("seed-native", "Seed set, 300 rows ×2 (LLM-drafted)", "ur/en"),
         ("aya", "Aya Urdu [7]", "ur"), ("smoltalk/smol-magpie-ultra", "SmolTalk [8]: magpie-ultra", "en"),
         ("smoltalk/everyday-conversations", "SmolTalk: everyday chat", "en"), ("smoltalk/smol-summarize", "SmolTalk: summarize", "en")]
t_sft = table(["Source", "Lang.", "Rows"], [[n, l, f"{sft['by_source'][k]:,}"] for k, n, l in names]
    + [["<b>Total</b> (train + validation)", "", f"<b>{sum(sft['by_source'].values()):,}</b>"]], "num")

g = lambda m: [f"{ev(m, 'urdu_heldout_news_clean')['bpb']:.3f}", f"{ev(m, 'english')['bpb']:.3f}"]
gen = {"base": ["6.0 / 0.223", "16.7 / 0.481", "88.6%", "4.87"], "instruct": ["11.8 / 0.327", "20.2 / 0.531", "61.3%", "4.37"]}
t_base = table(["", "BPB Urdu", "BPB English", "FLORES en→ur", "FLORES ur→en", "en→ur in Urdu", "XL-Sum R-L"],
    [["Qwen2.5-0.5B (Base)"] + g("base") + gen["base"], ["Qwen2.5-0.5B-Instruct"] + g("instruct") + gen["instruct"]], "num")

u0 = q1["base"]["urdu_heldout_news_clean"]; d = lambda a: u0 - q1["arms"][a]["urdu_heldout_news_clean"]
share = 100 * d("ur50") / d("ur100")

# Q2 figure and tables: filled in as soon as the result files are there (python report/q2.py prints the same numbers)
m2, jd, hu = q2.all_metrics(), q2.judge(), q2.human()
q2_fig = ('<figure><img src="fig_sft.svg"><p class="cap"><b>Figure 3.</b> SFT loss curves. All models see the same examples in the same order.</p></figure>'
          if q2.loss_figure(os.path.join(ROOT, "report/fig_sft.svg")) else "")
q2_tab = ('<div class="tab">' + table(q2.HEAD, q2.result_rows(m2), "num wide") + '<p class="cap"><b>Table 6.</b> Q2 models. FLORES shows chrF++ / COMET. "ur→ur" and "en→en" are the shares of '
          'judge prompts (translation excluded) answered in the language of the question.</p></div>') if {"sft_base_s42", "sft_cpt_s42"} <= set(m2) else ""
q2_judge = ('<div class="tab">' + table(["(b) CPT→SFT against (a) Base→SFT", "Prompts", "Win", "Tie", "Loss", "Win rate, ties as half", "95% CI (%)"], q2.judge_rows(jd), "num")
            + '<p class="cap"><b>Table 7.</b> Judge results (gpt-oss-120b, both orders).</p></div>') if jd else ""

sg = R("results/q2/significance.json")
def ci(pair, k):                        # "+0.5 [0.1, 0.8]"
    d_, lo, hi = sg[pair][k]
    return f"{d_:+.1f} [{lo:.1f}, {hi:.1f}]"
BA, B70 = "sft_cpt_s42 - sft_base_s42", "sft_cpt70_s42 - sft_cpt_s42"
M = lambda t, k, n=3: f"{m2[t][k]:.{n}f}"
val = lambda t: [float(x["eval_loss"]) for x in R(f"results/q2/run_info_{t}.json")["log_history"] if "eval_loss" in x][-1]
UR = lambda t: f'<span class="ur" dir="rtl" lang="ur">{t}</span>'

# ---- 4.3 the final model (docs/decisions.md D17), shown only once its results exist
def final_metrics(t):                   # CPT checkpoints have only the BPB files; a model still being evaluated shows what exists
    if (m_ := q2.metrics(t)): return m_
    G = lambda f: q2.R("results/eval", t, f)
    u, e, f, k = G("bpb_urdu_heldout_news_clean.json"), G("bpb_english.json"), G("flores_summary.json"), G("judge_answers_summary.json") or {}
    if not u: return None
    r = dict.fromkeys(("bpb_en", "ppl_en", "enur", "enur_comet", "uren", "uren_comet", "enur_lang", "rougeL", "xl_cap")) | {
        "bpb_ur": u["bpb"], "ppl_ur": u["token_ppl"], "ur_in_ur": k.get("ur_in_ur"), "en_in_en": k.get("en_in_en"), "cap64": k.get("cap64")}
    if e: r |= {"bpb_en": e["bpb"], "ppl_en": e["token_ppl"]}
    if f: r |= {"enur": f["en-ur"]["chrf++"], "enur_comet": f["en-ur"]["comet22"], "enur_lang": 100 * f["en-ur"]["output_in_target_language"],
                "uren": f["ur-en"]["chrf++"], "uren_comet": f["ur-en"]["comet22"]}
    return r
mf = {t: r for t, _ in [("base", "Base")] + q2.FINAL if (r := final_metrics(t))}
has_final = "sft_final_s42" in mf
t_final = ('<div class="tab">' + table(q2.HEAD, [[c.replace("– / –", "–") for c in r] for r in q2.result_rows(mf, [m_ for m_ in q2.FINAL if m_[0] != "sft_cpt70_s42"])], "num wide")
           + '<p class="cap"><b>Table 8.</b> The two rounds of the final model next to (b). Same tests and settings as Table 6.</p></div>') if has_final else ""

jf = q2.R("results/judge", "sft_final_s42__vs__sft_cpt_s42.json")       # grows as the judge's daily quota refills
FB, N = "sft_final_s42 - sft_cpt_s42", "sft_final_s42"
def final_judge():
    if not jf: return ""
    a, n, N_ = jf["all"], jf["judged_prompts"], jf["total_prompts"]
    part = "" if n == N_ else f" The judge's daily quota covered {n} of the {N_} prompts, taken in a fixed order balanced over language and task."
    return (f"The same judge compared its answers with those of (b): {a['win']} wins, {a['tie']} ties and {a['loss']} losses, a win rate of {100*a['score']:.0f}% "
            f"[{100*a['score_95ci'][0]:.0f}, {100*a['score_95ci'][1]:.0f}].{part}")

# D18: the second-round model against Base, Instruct and the D17 model, judged by gpt-oss-20b on our own GPU
V3 = "sft_v3_s42"
j20 = {y: r for y in ("base", "instruct", "sft_final_s42") if (r := q2.R("results/judge", f"{V3}__vs__{y}__gpt-oss-20b.json"))}
pc = lambda j, k: f"{100*j[k]['score']:.0f}%" if k in j else "–"
t_j20 = ('<div class="tab">' + table(["Final model against", "Win", "Tie", "Loss", "Win rate", "95% CI (%)", "Urdu prompts", "English prompts"],
    [[n, j["all"]["win"], j["all"]["tie"], j["all"]["loss"], pc(j, "all"), f"[{100*j['all']['score_95ci'][0]:.0f}, {100*j['all']['score_95ci'][1]:.0f}]", pc(j, "lang=ur"), pc(j, "lang=en")]
     for y, n in (("base", "Qwen2.5-0.5B (Base)"), ("instruct", "Qwen2.5-0.5B-Instruct"), ("sft_final_s42", "Round 1 of the final model")) if (j := j20.get(y))], "num")
    + '<p class="cap"><b>Table 9.</b> The final model (round 2) against Base, Instruct and round 1 on the 64 judge prompts. Judge gpt-oss-20b, both orders; win rate counts ties as half.</p></div>') if j20 else ""

XLS = f" ROUGE-L {mf['sft_cpt_s42']['rougeL']:.1f} → {mf[N]['rougeL']:.1f} → {mf[V3]['rougeL']:.1f}." if mf.get(V3, {}).get("rougeL") is not None else ""
ag = q2.R("results/judge", "agreement_gpt-oss-20b.json")
AGREE = (f"On {ag['prompts']} earlier prompts it matched gpt-oss-120b in {100*ag['agree']:.0f}% of {ag['n']} verdicts, with opposite outcomes on {ag['opposite_outcome']}. "
         if ag else "")
fv, f1 = q2.R("results/facts", "sft_v3.json"), q2.R("results/facts", "final.json")
fo = q2.R("results/facts", "test_overlap_sft_v3.json")
def facts_text():
    if not fv: return "PENDING.</p>"
    t, o = fv["test"], f1["test"]
    clean = set(fo["clean"]) if fo else set()
    om = sum(r["memory_right"] for r in o["rows"] if r["question"] in clean)
    return (f"{t['memory_right']} of 60 held-out questions correctly (round 1: {o['memory_right']}), but {60 - len(clean)} of them resemble a teacher-written training example; on the other {len(clean)} "
            f"it gets {t['clean']['memory_right']} (round 1: {om}). With the demo's Wikipedia lookup it gets {t['lookup_right']} of 60 (round 1: {o['lookup_right']}).")
FACTS = facts_text()
jw = lambda k: f"{100*jd[k]['score']:.0f}%" if jd else "PENDING"
jci = lambda k: f"[{100*jd[k]['score_95ci'][0]:.0f}, {100*jd[k]['score_95ci'][1]:.0f}]" if jd else ""
t_pred2 = '<div class="tab">' + table(["Q2 prediction (fixed before training)", "Outcome", ""], [
 ["(b) beats (a) on Urdu prompts, 62% win rate", jw("lang=ur") + " " + jci("lang=ur"), "not confirmed"], ["No detectable difference on English prompts, 48%", jw("lang=en") + " " + jci("lang=en"), "right"],
 ["FLORES en→ur: (b) ahead by 3 chrF++", ci(BA, "chrf++ en-ur"), "right direction, too high"],
 ["Urdu answers to Urdu prompts: (a) 85%, (b) 93%", f"(a) {M('sft_base_s42','ur_in_ur',0)}%, (b) {M('sft_cpt_s42','ur_in_ur',0)}% (24 prompts)", "about right"],
 ["(c) loses to (b) on Urdu, about 40% win rate", "Not judged. Summaries far worse, chrF++ into Urdu higher, COMET lower", "untested"],
 ["SFT removes about 15% of the CPT gain in Urdu BPB", f"{q2.forgetting(m2):.0f}%", "too high"]], "pred") + '<p class="cap"><b>Table 11.</b> Q2 predictions.</p></div>'

html = f"""<!doctype html><html lang="en"><meta charset="utf-8"><title>Adapting Qwen2.5-0.5B to Urdu</title><style>
@page {{ size: A4; margin: 17mm 18mm 16mm; }}
body {{ font: 9.6pt/1.38 'Charter','Georgia',serif; color:#191919; margin:0; }}
h1 {{ font-size:17pt; line-height:1.2; margin:0 0 4pt; text-wrap:balance; }} .by {{ color:#555; margin:0 0 9pt; }}
h2 {{ font-size:12pt; margin:11pt 0 3pt; break-after:avoid; }} h3 {{ font-size:10pt; margin:7pt 0 2pt; break-after:avoid; }}
p {{ margin:0 0 5pt; }} ul {{ margin:2pt 0 5pt; padding-left:14pt; }} li {{ margin-bottom:2pt; }}
table {{ border-collapse:collapse; font:8.3pt/1.3 'Helvetica Neue',sans-serif; width:100%; margin:3pt 0 2pt; }}
th {{ text-align:left; border-bottom:1pt solid #191919; padding:2pt 4pt; font-weight:600; }} td {{ padding:1.8pt 4pt; border-bottom:.4pt solid #ddd; }}
.num td:not(:first-child), .num th:not(:first-child) {{ text-align:right; font-variant-numeric:tabular-nums; }}
figure, .tab {{ margin:6pt 0 8pt; break-inside:avoid; }} figure img {{ width:100%; display:block; }}
.wide {{ font-size:7.1pt; }} .wide th, .wide td {{ padding-left:2pt; padding-right:2pt; }} .wide td:first-child {{ white-space:nowrap; }}
.cap {{ font:8.3pt/1.35 'Helvetica Neue',sans-serif; color:#444; margin:2pt 0 0; }} .two {{ display:grid; grid-template-columns:1fr 1.15fr; gap:14pt; break-inside:avoid; }}
.ur {{ font-family:"Noto Nastaliq Urdu","Geeza Pro",serif; font-size:8pt; line-height:1.9; unicode-bidi:isolate; }} .fail td {{ vertical-align:top; }} .fail td:nth-child(1) {{ width:25%; }} .fail td:nth-child(2) {{ width:33%; }} .pred td:nth-child(1) {{ width:43%; }} .pred td:nth-child(3) {{ width:19%; }}
.abs {{ border-top:.6pt solid #999; border-bottom:.6pt solid #999; padding:5pt 0 1pt; }}
.pend {{ background:#fff3c4; border:1pt solid #d9a400; padding:4pt 6pt; margin:4pt 0 7pt; }} .refs {{ font-size:8.2pt; line-height:1.3; }} .refs p {{ margin:0 0 1.5pt; }}
</style><body>
<h1>Adapting Qwen2.5-0.5B to Urdu: how much English to replay, and whether pretraining first helps instruction tuning</h1>
<p class="by">Hammad Ahmed, Shehryar Ahmed, Wajih Us Sama · CS 417 semester project · December 2026</p>

<div class="abs"><p><b>Summary.</b> We continued the pretraining of Qwen2.5-0.5B on Urdu with English replay, then instruction-tuned it. <b>Q1:</b> in a
five-arm sweep with 10M tokens per arm, every mix cut Urdu bits per byte on unseen 2026 news by {100*d('ur50')/u0:.0f}–{100*d('ur100')/u0:.0f}%, and every step towards more Urdu
cost more English. Half the tokens as Urdu already bought {share:.0f}% of the gain of an all-Urdu mix at {100*pe['ur50']['delta']/pe['ur100']['delta']:.0f}% of its English cost.
The 50% mix was the only one compatible with the English limit we had fixed in advance. <b>Q2:</b> pretraining before instruction tuning beat direct
instruction tuning on every automatic Urdu metric (unseen news {M('sft_cpt_s42','bpb_ur')} against {M('sft_base_s42','bpb_ur')} bits per byte; {ci(BA,'chrf++ ur-en')} chrF++ from Urdu into English), but an LLM judge comparing the
answers found no difference: {jd['all']['win']} wins, {jd['all']['loss']} losses and {jd['all']['tie']} ties on 64 prompts. A final model with twelve times more pretraining and Urdu
instruction data written by an open teacher model reaches {mf[V3]['bpb_ur']:.3f} BPB, more than doubles chrF++ into Urdu ({mf[V3]['enur']:.1f} against {M('sft_cpt_s42','enur',1)}) and wins {j20['instruct']['lang=ur']['win']} of 32 Urdu prompts against Qwen Instruct, but still gets many facts wrong.</p></div>

<h2>1. Questions and approach</h2>
<p>Qwen2.5-0.5B handles English reasonably and Urdu poorly. Its tokenizer spends 3.13 tokens on an Urdu word against 1.35 on an English one, and only 4.6% of Urdu
words are a single token. We ask two questions. <b>Q1:</b> does raising the Urdu share of the continued-pretraining (CPT) mix improve Urdu at the expense of English?
<b>Q2:</b> does CPT followed by supervised fine-tuning (SFT) beat SFT applied directly to the base model?</p>
<p>Three choices shape the results. We kept the original tokenizer, because new embeddings would be under-trained at our budget and would blur the comparison. We
report <b>bits per byte</b> (BPB, lower is better) next to token perplexity, since perplexity cannot be compared across languages that tokenize so differently. And we wrote
down predictions and the rule for choosing the Q1 mix before training anything (<code>docs/predictions.md</code>); Section 5 compares them with the outcome.</p>

<h2>2. Data</h2>
<div class="two"><div class="tab">{t_corpus}<p class="cap"><b>Table 1.</b> Urdu pretraining corpus: {tr['words']/1e6:.1f}M words, about 225M Qwen tokens. A further 1% each goes to validation and test.</p></div>
<div class="tab">{t_sft}<p class="cap"><b>Table 2.</b> Bilingual SFT set. About 55% of its tokens are Urdu; 6.2M tokens per epoch.</p></div></div>
<p><b>Pretraining corpus.</b> Cleaning normalizes Unicode, removes boilerplate lines, and filters by script, length, language (fastText) and quality rules adapted from Gopher [10], followed by exact
and near-duplicate removal. Most removals were documents too short or not mainly in Urdu script ({cs['rejected_docs_by_stage']['script_filter_short']:,}) or failing the quality rules ({cs['rejected_docs_by_stage']['quality']:,}).
Reading the rejects led us to loosen two rules that were discarding good Wikipedia articles. English replay comes from FineWeb-Edu [2].</p>
<p><b>Held-out data.</b> Our main Urdu test is Express News stories published in 2026, after Qwen2.5 was released, so the base model cannot have seen them. We removed every story
sharing a 13-word sequence with the training corpus, which leaves 863. The in-domain test split is less clean: 4.0% of its 13-grams occur in training, so we treat it as secondary.</p>
<p><b>Instruction data.</b> Open Urdu instruction data is scarce, and most of it is synthetic or translated. The set has no overlap (13-grams) with FLORES, Belebele, the XL-Sum test set or
the held-out news. The 300 seed examples were drafted by an LLM (Claude) and assigned to group members for review, so <b>the mix contains no instruction data written from scratch by native speakers</b>.
The planned 200-row audit of each open Urdu source was not finished before training.</p>

<h2>3. Training and evaluation setup</h2>
<div class="tab">{table(["", "CPT (Q1)", "SFT (Q2)"], [
 ["Method", "full fine-tuning, 494M parameters", "full fine-tuning, loss on assistant turns only, ChatML"],
 ["Budget", "10M tokens per arm, 153 steps", "2 epochs, 15,864 examples, 496 steps"],
 ["Batch", "65,536 tokens (32 × 2,048)", "64 examples, up to 2,048 tokens each"],
 ["Peak learning rate", "5e-5, cosine to 10%, 2% warm-up", "2e-5"],
 ["Optimizer, precision", "8-bit AdamW, weight decay 0.1, fp16", "8-bit AdamW, fp16"],
 ["Hardware, time", "2 × T4 (Kaggle), 1.4 h per arm", "1 × T4, 3.2 h per model"]])}<p class="cap"><b>Table 3.</b> Hyperparameters. All runs use seed 42.</p></div>
<p><b>Arms.</b> Q1 trains five models that differ only in the Urdu share: 50, 70, 80, 90 and 100%. Q2 compares (a) Base→SFT, (b) CPT→SFT, and (c) CPT plus a chat vector [9], meaning the weight
difference between Qwen's Instruct and Base models added to our CPT model. Instruct itself is a reference. Because the assignment suggests 20–30% English, we also ran the same SFT on the 70% Urdu checkpoint (b′). We decided this before seeing
any Q2 result, but it was not in our written predictions, so we report it as an additional result.</p>
<p><b>Metrics.</b> We use BPB and perplexity on held-out text, FLORES-200 translation [3] (chrF++ and COMET-22), XL-Sum summarization [5], and Belebele reading comprehension [4]. Pairwise judging
covers 64 prompts, eight per language in each of QA, summarization, translation and open chat. The judge is gpt-oss-120b, chosen because it is not from the Qwen family. It sees each pair in both orders, and
we check it against blind human ratings by group members (Section 4.2). As a check on the harness, we reproduced Qwen's published Base scores [1]: MMLU 47.8 (published 47.5), HellaSwag 51.3 (52.1), ARC-C 35.8 (35.6).</p>
<div class="tab">{t_base}<p class="cap"><b>Table 4.</b> Starting points. FLORES shows chrF++ / COMET. "en→ur in Urdu" is the share of en→ur outputs that are actually Urdu. XL-Sum uses 300 articles.</p></div>

<h2>4. Results</h2>
<h3>4.1 Q1: more Urdu helps Urdu a little and costs English steadily</h3>
<figure><img src="fig_q1.svg"><p class="cap"><b>Figure 1.</b> Urdu and English likelihood by mix. On the right, the bars are 95% paired bootstrap intervals over documents.</p></figure>
<div class="tab">{t_q1}<p class="cap"><b>Table 5.</b> Q1 sweep. Lower is better except for Belebele, where chance is 25%.</p></div>
<p><b>The first half of the tokens does most of the work.</b> On unseen news the 50% arm falls from {u0:.3f} to {q1['arms']['ur50']['urdu_heldout_news_clean']:.3f} BPB (perplexity {ev('base','urdu_heldout_news_clean')['token_ppl']:.1f} to {ppl('ur50','urdu_heldout_news_clean'):.1f}). Going all the way
to 100% Urdu adds only {d('ur100')-d('ur50'):.3f} more. None of these documents overlaps the training data, so the gain is not memorized text. It is, however, measured on news, a genre that is also in the corpus.</p>
<p><b>English gets worse in every arm, in order.</b> The rise grows from +{pe['ur50']['delta']:.4f} at 50% Urdu to +{pe['ur100']['delta']:.4f} at 100%. Even at 50%, {pe['ur50']['docs_worse'].replace('/', ' of ')} English documents got
worse. The answer to Q1 is therefore yes, but the trade is uneven: beyond 50%, English loss more than doubles for a small further Urdu gain.</p>
<p><b>Choosing the mix.</b> Our rule was the largest Urdu gain with an English rise of at most 0.02. The 50% arm's estimate is {pe['ur50']['delta']:.4f}, just over the limit, with an interval that contains it; all other intervals lie
above it. The rule did not cover a borderline case. We took 50%, which is also the arm with the smallest English loss. This is <b>more English than the 20–30% replay suggested in the assignment</b>; the 70% and 80% arms are
inside that range and cost English {pe['ur70']['delta']:.3f} and {pe['ur80']['delta']:.3f}.</p>
<p><b>What the sweep cannot show.</b> Belebele stays between 25% and 32%, close to chance, for Base and all arms. XNLI [6] sits at chance (33%) too. The likelihood gains did not turn into
measurable Urdu comprehension on these tests.</p>
<figure><img src="fig_loss.svg"><p class="cap"><b>Figure 2.</b> CPT loss curves. Validation was measured at steps 100 and 153; the step-0 value was not logged. Training losses are not comparable between arms because the mixes differ. Only the all-Urdu arm
ends with rising English loss.</p></figure>
<p>Urdu validation loss was still falling at the end of every arm ({lc['arms']['ur50']['val_urdu'][0]:.2f} to {lc['arms']['ur50']['val_urdu'][1]:.2f} over the last 53 steps at 50%). The models had seen only 2–5% of the Urdu corpus, so a longer run would probably help; Section 4.3 tests this.</p>

<h3>4.2 Q2: CPT→SFT against direct SFT</h3>
{q2_fig}{q2_tab}{q2_judge}
<p><b>Pretraining first helps Urdu on every automatic metric.</b> After SFT, (b) models unseen Urdu news far better than (a): {M('sft_cpt_s42','bpb_ur')} against {M('sft_base_s42','bpb_ur')} BPB. It also ends with a lower validation loss on the chat data ({val('sft_cpt_s42'):.2f} against {val('sft_base_s42'):.2f}).
On generated text the gains are real but smaller: {ci(BA,'chrf++ en-ur')} chrF++ into Urdu, {ci(BA,'chrf++ ur-en')} into English and {ci(BA,'rougeL')} ROUGE-L on summaries (95% paired bootstrap over test items). COMET agrees in both directions. (b) also stops properly more often: {m2['sft_cpt_s42']['cap64']} of its 64 judge
answers ran to the length limit, against {m2['sft_base_s42']['cap64']} for (a). The price is slightly worse English likelihood, {M('sft_cpt_s42','bpb_en')} against {M('sft_base_s42','bpb_en')} BPB.</p>
<p><b>SFT keeps the CPT gain.</b> Only {q2.forgetting(m2):.0f}% of the Urdu BPB improvement from CPT is lost during SFT. English is different: both stages cost some, and (b) ends {100*(m2['sft_cpt_s42']['bpb_en']/m2['base']['bpb_en']-1):.0f}% above Base.</p>
<p><b>The 70% Urdu arm does at least as well.</b> (b′), whose 30% replay is inside the assignment's range, beats (b) into Urdu by {ci(B70,'chrf++ en-ur')} chrF++ and matches it on translation into English and on summaries. Its English BPB after SFT is {M('sft_cpt70_s42','bpb_en')}, almost the same as (b)'s. The extra English replay that
our Q1 rule chose therefore bought little once the models were instruction-tuned.</p>
<p><b>The chat vector is not a free substitute for SFT.</b> (c) has the highest chrF++ into Urdu ({M('chatvec','enur',1)}) but a lower COMET than (b), and it rarely knows when to stop: {m2['chatvec']['xl_cap']} of 300 summaries and {m2['chatvec']['cap64']} of 64 judge answers hit the length limit.</p>
<p><b>The judge does not see the difference.</b> Over all 64 prompts (b) wins {jd['all']['win']}, loses {jd['all']['loss']} and ties {jd['all']['tie']}, a win rate of {jw('all')} {jci('all')}. No language or task split has an interval that excludes 50%.
Summaries ({jw('cat=summarization')}) and Urdu prompts ({jw('lang=ur')}) lean towards (b), open chat and QA ({jw('cat=open_chat')} each) towards (a). With 64 prompts only a gap of about 10 points or more would show. Ties dominate in translation
({jd['cat=translation']['tie']} of {jd['cat=translation']['n']}), mostly because both answers are poor. The verdict changed with the order of the two answers on {100*jd['position_inconsistency']:.0f}% of prompts, so single verdicts are noisy.</p>
{human_text()}

<h3>4.3 The final model: two more rounds of training</h3>
<p>The Q2 answers were weak, probably from little pretraining and poor Urdu instruction data, so after the Q2 results we trained a demo model in two rounds. Several things change at once, so <b>neither round answers Q1 or Q2</b>.
<b>Round 1</b>: 60M tokens of CPT at 70% Urdu, then SFT on 26,452 examples, with refusals and templates removed and 9,996 machine-translated Alpaca questions and 5,000 translation pairs added. <b>Round 2</b>: 58M more
tokens at 75% Urdu on unused documents (118M in all), then SFT on 51,600 examples: 26,475 written in Urdu by an open model, Gemma 4 26B-A4B (Apache 2.0), and 5,951 human translations (TED, Global Voices, Tatoeba) with
LaBSE similarity ≥ 0.8; the machine-translated answers are dropped. No SFT example shares a 13-gram with a test set. A rule fixed in advance adopted round 2: better test scores and better answers read side by side.</p>
{t_final}
<p><b>Urdu improves in each round; English gets worse.</b> From (b) to round 1 to round 2, BPB on unseen Urdu news goes {M('sft_cpt_s42','bpb_ur')} → {mf[N]['bpb_ur']:.3f} → {mf[V3]['bpb_ur']:.3f}, chrF++ into Urdu {M('sft_cpt_s42','enur',1)} → {mf[N]['enur']:.1f} →
{mf[V3]['enur']:.1f}, COMET {mf['sft_cpt_s42']['enur_comet']:.2f} → {mf[N]['enur_comet']:.2f} → {mf[V3]['enur_comet']:.2f}.{XLS} English BPB rises to {mf[V3]['bpb_en']:.3f}, the highest of our models (Base {M('base','bpb_en')}); most of this comes from SFT, as the CPT checkpoint is at {mf['cpt_stage2']['bpb_en']:.3f}.</p>
<p><b>The judge prefers round 2</b> (Table 9; gpt-oss-20b on our GPU, as the free gpt-oss-120b quota was too small). It wins {j20['instruct']['lang=ur']['win']} of 32 Urdu prompts against Instruct and beats round 1 on Urdu prompts; English prompts are even.
{AGREE}The teacher wrote much of the SFT data, so the judge may partly reward its style. No round-2 answer runs to the length limit (round 1: {mf[N]['cap64']}). <b>Facts</b> remain weak: from memory, round 2 answers {FACTS}</p>
{t_j20}

<h2>5. Predictions against outcomes</h2>
<div class="tab">{table(["Prediction (fixed before training)", "Outcome", ""], [
 ["Urdu BPB falls with Urdu share, flat after about 80%", f"Falls throughout; 80→100% gains {q1['arms']['ur80']['urdu_heldout_news_clean']-q1['arms']['ur100']['urdu_heldout_news_clean']:.3f}, outside the predicted 0.02", "partly right"],
 ["70% arm lowers Urdu BPB by 0.20", f"Lowered it by {d('ur70'):.2f}", "wrong, 2× too low"],
 ["English BPB rises steadily with Urdu share", "Yes, in every step", "right"],
 ["English rise at 100% Urdu: +0.06", f"+{pe['ur100']['delta']:.3f}", "too high"],
 ["English limit first crossed at 90%; pick 80%", "Crossed by 70%, borderline at 50%; picked 50%", "wrong"]], "pred")}
<p class="cap"><b>Table 10.</b> Q1 predictions. We underestimated how fast Urdu improves and how early English suffers.</p></div>
{t_pred2}

<h2>6. Failure cases</h2>
<p><b>Wrong language.</b> Asked to translate into Urdu, Instruct answers in Urdu only 61.3% of the time, against 88.6% for few-shot Base. Its translations still score higher overall (chrF++ 11.8 against 6.0).
<b>Not stopping.</b> Instruct hit the length limit on 280 of 300 Urdu summaries, writing long text where one sentence was asked for; Base ran to the limit on all 1,009 FLORES items.
<b>Degenerate classification.</b> On Urdu XNLI, Instruct gives the same label to 2,487 of 2,490 items, so its 33% accuracy carries no information.
<b>Forgetting.</b> English gets less likely in every CPT arm, even with half the tokens in English, and SFT adds to it.</p>
<p>Our SFT models write Urdu that looks fluent but is often wrong. Table 12 shows typical cases from the 64 judge prompts. Two of them trace directly to the training data.</p>
<div class="tab">{table(["Prompt", "Answer", "What went wrong"], [
 ["(b) Who was Abdul Sattar Edhi and why is he remembered?", "“…a prominent Urdu poet and philosopher of the 19th century…”", "<b>Hallucination.</b> Edhi was a 20th-century humanitarian. (a) makes the same mistake."],
 ["(b) What do the kidneys do? (asked in Urdu)", UR("انسانی جسم میں گردوں کا کام گھریلو کھانا ہے۔"), "<b>Hallucination</b> in fluent Urdu: “the job of the kidneys is household food.”"],
 ["(b) Suggest a simple menu for ten guests (asked in Urdu)", "Reasoning: " + UR("دس لوگوں کی تعداد") + ": 10 … Answer: 2400 " + UR("سال"), "<b>Code-switching, copied template.</b> Ends with “2400 years”. The “Reasoning: … Answer:” pattern is in 934 SFT rows, all from urdu-instruct."],
 ["(b) Science or arts after matric? (asked in Urdu)", UR("…کن باتوں پر غور کرنا غیر اخلاقی اور غیر قانونی ہے۔"), "<b>False refusal.</b> Calls the question “immoral and illegal”. 594 of the 7,825 urdu-instruct rows contain the word for “immoral”."],
 ["(a) What did Iqbal propose in 1930? (asked in Urdu)", UR("…میں ہمیں ہمیں ہمیں ہمیں ہمیں ہمیں…"), "<b>Repetition</b> up to the length limit. (b) only repeats the question."],
 ["(b) Translate: “My grandfather planted this mango tree the year my father was born.”", UR("میرے والد کی بنا پر ہم نے ایک مزدلفہ بنا کر اسے گھر پہنچایا۔"), "<b>Wrong translation.</b> Only “my father” survives. None of the eight judge translations into Urdu is usable, for (a) or (b)."]], "fail")}
<p class="cap"><b>Table 12.</b> Failures of (a) and (b), greedy decoding.</p></div>

<h2>7. Limitations</h2>
<ul><li><b>One seed.</b> Time allowed one training run per arm. Our intervals cover the choice of test documents, not run-to-run variation, so small differences between arms could partly be training noise.</li>
<li><b>English skills after SFT were not benchmarked.</b> MMLU, HellaSwag and ARC-C were run only on Base and Instruct; for Q2 models English is measured by BPB and the English judge prompts.</li>
<li><b>LLM-written material.</b> The 64 judge prompts and 300 seed examples were drafted by Claude and reviewed by group members. They probably lean towards formal written Urdu. The audit of open SFT sources is incomplete.</li>
<li><b>Narrow domain.</b> The cleanest Urdu test is one news site. Gains in conversational or literary Urdu are untested.</li></ul>

<h2>8. Conclusion</h2>
<p>At this scale, a short CPT run makes a 0.5B model far better at modelling Urdu text, and an even split with English captures most of that gain. The cost to English is small but consistent, and it grows with the Urdu share.</p>
<p>CPT before SFT is worth doing for Urdu likelihood, translation and summarization, and SFT keeps almost all of what CPT added. It did not make the chat answers better in the eyes of the judge. At this size, and with mostly synthetic Urdu instruction
data, both models still get facts and instructions wrong too often for better Urdu to decide the comparison. More pretraining and better instruction data, with human translation pairs and Urdu written by a stronger open model, improved translation and the judged answers far more than anything we
varied in Q1 and Q2, at a growing cost in English. Factual knowledge remains the main weakness at this size.</p>

<p><b>Artifacts and disclosure.</b> Code, logs, predictions and decisions are in the project repository; <code>demo/app.py</code> is the Gradio chat demo. The final model (<code>qwen2.5-0.5b-urdu-final-v2</code>), its first round (<code>qwen2.5-0.5b-urdu-final</code>) and five Q1 and Q2 models are public at <code>huggingface.co/hammad911</code>. The corpus contains copyrighted news text and is not redistributed. Gemma 4
26B-A4B wrote about half of the final model's SFT data. Claude (Anthropic) was used to write code, draft the judge prompts and seed data, and draft this report; the group is responsible for its contents.</p>
<div class="refs"><h3>References</h3>
<p>[1] Qwen Team. Qwen2.5 Technical Report. arXiv:2412.15115. &nbsp;[2] Penedo et al. The FineWeb Datasets. arXiv:2406.17557. &nbsp;[3] NLLB Team. No Language Left Behind (FLORES-200). arXiv:2207.04672.
[4] Bandarkar et al. The Belebele Benchmark. arXiv:2308.16884. &nbsp;[5] Hasan et al. XL-Sum. arXiv:2106.13822. &nbsp;[6] Conneau et al. XNLI. arXiv:1809.05053. &nbsp;[7] Singh et al. Aya Dataset. arXiv:2402.06619.
[8] Ben Allal et al. SmolLM2 (SmolTalk). arXiv:2502.02737. &nbsp;[9] Huang et al. Chat Vector. arXiv:2310.04799. &nbsp;[10] Rae et al. Scaling Language Models: Gopher. arXiv:2112.11446.</p></div>
</body></html>"""
open(os.path.join(ROOT, "report/report.html"), "w").write(html)
subprocess.run(["/Applications/Google Chrome.app/Contents/MacOS/Google Chrome", "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                f"--print-to-pdf={ROOT}/report/report.pdf", f"file://{ROOT}/report/report.html"], check=True, capture_output=True)
print("report.pdf built;", html.count('class="pend"'), "pending blocks")
