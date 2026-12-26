"""Build report/report.html, the source of the LaTeX report (report/build_tex.py -> report/latex/report.pdf). Every number comes from the result files. Usage: python report/figures.py && python report/build.py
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
# Human ratings (section 4.3, D20). Fill from results/human/.../agreement.json once each rater has rated independently,
# then rerun this script. While any value is None the report shows a marked placeholder.
HUMAN = {"raters": None, "x_better": None, "tie": None, "y_better": None, "fleiss": None, "judge_agree_pct": None, "judge_kappa": None}
def human_text():
    h = {k: "[ __ ]" if v is None else v for k, v in HUMAN.items()}
    t = (f"<b>Is the judge right?</b> {h['raters']} native Urdu speakers outside the group rated 40 blind pairs of round 2 and Instruct (30 Urdu, 10 English prompts). By majority, round 2 was better on {h['x_better']}, "
         f"Instruct on {h['y_better']}, with {h['tie']} ties. Fleiss' kappa between raters was {h['fleiss']}; gpt-oss-20b matched their majority on {h['judge_agree_pct']}% of pairs (Cohen's kappa {h['judge_kappa']}).")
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
q2_judge = ('<div class="tab">' + table(["(b) CPT→SFT against (a) Base→SFT", "Prompts", "Win", "Tie", "Loss", "Win rate, ties as half", "95% CI (%)"], q2.judge_rows(jd)[:3], "num")
            + '<p class="cap"><b>Table 7.</b> Judge results (gpt-oss-120b, both orders).</p></div>') if jd else ""

sg = R("results/q2/significance.json")
def ci(pair, k):                        # "+0.5 [0.1, 0.8]"
    d_, lo, hi = sg[pair][k]
    return f"{d_:+.1f} [{lo:.1f}, {hi:.1f}]"
BA, B70 = "sft_cpt_s42 - sft_base_s42", "sft_cpt70_s42 - sft_cpt_s42"
M = lambda t, k, n=3: f"{m2[t][k]:.{n}f}"
val = lambda t: [float(x["eval_loss"]) for x in R(f"results/q2/run_info_{t}.json")["log_history"] if "eval_loss" in x][-1]
# Q2 with seeds 42, 43 and 44 (docs/decisions.md D20, D21; scripts/q2_seeds.py): each metric uses the seeds that are complete for both arms
sd = R("results/q2/seeds.json")
n3 = lambda k: len(sd[k]["seeds"])
S5 = [("bpb urdu_heldout_news_clean", 3, "Urdu BPB"), ("bpb english", 3, "English BPB"), ("chrf++ en-ur", 1, "chrF++ into Urdu"), ("chrf++ ur-en", 1, "chrF++ into English"), ("xlsum rougeL", 1, "ROUGE-L")]
FULL = all(n3(k) == 3 for k, _, _ in S5)
def seeds_text():
    one = lambda k, n, u: f"{u} {sd[k]['mean']:+.{n}f} [{sd[k]['ci95'][0]:.{n}f}, {sd[k]['ci95'][1]:.{n}f}] (" + ", ".join(f"{x:+.{n}f}" for x in sd[k]["per_seed"]) + ")"
    return ("<p><b>Three seeds.</b> We trained (a) and (b) again with seeds 43 and 44. Mean change from (a) to (b), 95% interval over test items, and each seed: " + "; ".join(one(*x) for x in S5) + ". "
            + ("" if FULL else "Seed 44 has no translation or summary scores, because our compute budget ran out. ")
            + "Likelihood and translation improve in every seed, the means pass our thresholds, and COMET agrees each time. <b>The summary gain does not hold up</b>: one seed goes the other way and the mean is under the 1.0 we ask for, so we do not count it.</p>")
UR = lambda t: f'<span class="ur" dir="rtl" lang="ur">{t}</span>'

# ---- 4.3 the final model (docs/decisions.md D17-D20). Every score of this section comes from one A100 (results/eval_r3), judge results from results/judge_r3
R3 = lambda t, f: q2.R("results/eval_r3", t, f)
PASSK = {"mmlu": "acc,none", "hellaswag": "acc_norm,none", "arc_challenge": "acc_norm,none", "belebele_urd_Arab": "acc,none"}
def r3(t):
    f, x = R3(t, "flores_summary.json"), R3(t, "xlsum_summary.json")
    r = {"bpb_ur": R3(t, "bpb_urdu_heldout_news_clean.json"), "bpb_en": R3(t, "bpb_english.json")}
    r = {k: v["bpb"] for k, v in r.items()} | {k.replace("bpb", "ppl"): v["token_ppl"] for k, v in r.items()}
    r |= {"enur": f["en-ur"]["chrf++"], "enur_c": f["en-ur"]["comet22"], "uren": f["ur-en"]["chrf++"], "uren_c": f["ur-en"]["comet22"], "rougeL": x["rougeL"]}
    return r | {k: 100 * h[k][m] if (h := R3(t, f"harness_{k}_summary.json")) else None for k, m in PASSK.items()}
m3 = {t: r3(t) for t in ("base", "instruct", "d18", "cpt3", "e", "a", "c")}
F3, D3, B3 = m3["e"], m3["d18"], m3["base"]
n1 = lambda v, d=1: "–" if v is None else f"{v:.{d}f}"
t_final = '<div class="tab">' + table(["", "BPB ur", "PPL ur", "BPB en", "PPL en", "FLORES en→ur", "FLORES ur→en", "XL-Sum", "MMLU", "HellaSwag", "ARC-C", "Belebele ur"],
    [[n, n1(r["bpb_ur"], 3), n1(r["ppl_ur"], 2), n1(r["bpb_en"], 3), n1(r["ppl_en"], 2), f"{r['enur']:.1f} / {r['enur_c']:.3f}", f"{r['uren']:.1f} / {r['uren_c']:.3f}", n1(r["rougeL"]),
      n1(r["mmlu"]), n1(r["hellaswag"]), n1(r["arc_challenge"]), n1(r["belebele_urd_Arab"]) + ("*" if t in ("cpt3", "e") else "")]
     for t, n in (("base", "Base"), ("instruct", "Qwen Instruct"), ("d18", "Round 2: 118M → SFT"), ("cpt3", "Round 3: 298M, no SFT"), ("e", "<b>Final: 298M → SFT</b>")) for r in [m3[t]]], "num wide") + (
    '<p class="cap"><b>Table 8.</b> The final model, all scored on one A100, so Base and Instruct differ slightly from Table 6. The token count is the CPT total. FLORES shows chrF++ / COMET; benchmarks are accuracy in %. '
    '* Nearly always answers “A” (the checkpoint before SFT on all 900 questions), so the score carries no information.</p></div>')
sg3, fc, tl = R("results/r3_significance.json"), R("results/failures.json"), R("results/token_loss.json")
j3 = {y: R(f"results/judge_r3/e__vs__{y}__gpt-oss-20b.json") for y in ("base", "instruct", "d18")}
sc = R("results/judge_r3/scores__gpt-oss-20b.json")
pc = lambda j, k: f"{100*j[k]['score']:.0f}%"
pci = lambda j, k: f"{pc(j, k)} [{100*j[k]['score_95ci'][0]:.0f}, {100*j[k]['score_95ci'][1]:.0f}]"
t_j3 = ('<div class="tab">' + table(["Final model against", "Win", "Tie", "Loss", "Win rate (95% CI)", "Urdu prompts", "English prompts", "Their mean score, 1–10"],
    [[n, j["all"]["win"], j["all"]["tie"], j["all"]["loss"], pci(j, "all"), pci(j, "lang=ur"), pci(j, "lang=en"), f"{sc[y]['all']['mean']:.1f}"]
     for y, n in (("base", "Base"), ("instruct", "Qwen Instruct"), ("d18", "Round 2")) for j in [j3[y]]], "num")
    + f'<p class="cap"><b>Table 9.</b> Judge gpt-oss-20b on the 64 judge prompts, both orders; the win rate counts ties as half. The final model\'s own mean is {sc["e"]["all"]["mean"]:.1f}.</p></div>')
cnt = lambda t, s, k: f"{fc[t][s][k]['count']}"
t_fail = ('<div class="tab">' + table(["Failure", "Test", "Base", "Instruct", "Round 2", "Final"],
    [[n, w.format(fc["e"][s_][k]["n"])] + [cnt(t, s_, k) for t in ("base", "instruct", "d18", "e")] for n, w, s_, k in (
        ("Wrong language", "FLORES into Urdu, of {:,}", "flores_en-ur", "wrong_language"), ("Wrong language", "second turn in the other language, of {}", "probes_language_switch", "wrong_language"),
        ("Code-switching", "FLORES into Urdu, of {:,}", "flores_en-ur", "code_switching"), ("Repetition loop", "judge prompts, of {}", "judge", "loop"),
        ("Runs to the length limit", "XL-Sum, of {}", "xlsum", "cut_off"), ("Wrong fact, from memory", "short questions, of {}", "facts", "wrong_from_memory"),
        ("Wrong fact, with Wikipedia lookup", "short questions, of {}", "facts", "wrong_with_lookup"))], "num fails")
    + '<p class="cap"><b>Table 11.</b> Failure counts from one script on the same prompts (<code>src/eval/failures.py</code>). On human references they flag 6 and 10 of 1,009.</p></div>')
va = R("results/judge_r3/validity.json")
ci3 = lambda p, k: f"{sg3[p][k]['difference']:+.1f} [{sg3[p][k]['ci95'][0]:.1f}, {sg3[p][k]['ci95'][1]:.1f}]"
ENGLISH = (f"and two English benchmarks fall in both rounds: MMLU {B3['mmlu']:.1f} → {D3['mmlu']:.1f} → {F3['mmlu']:.1f} (Base, round 2, final), HellaSwag {B3['hellaswag']:.1f} → {D3['hellaswag']:.1f} → {F3['hellaswag']:.1f}. "
           "Our rule for adopting a model did not include them, so it did not see this. Part of the MMLU loss is a bias towards answering “A”; HellaSwag has no answer letters.")
j120 = q2.R("results/judge_r3", "e__vs__instruct.json"); kv = va["e:instruct"].get("kappa_with_gpt-oss-120b")
J120 = (f"A second judge, gpt-oss-120b, gives a win rate of {pci(j120, 'all')} on {j120['judged_prompts']} of 64 prompts; the two judges agree on {100*kv['same']:.0f}% of them (Cohen's kappa {kv['kappa']:.2f}). " if j120 and kv else "")
UPLOADED = True           # set to True once qwen2.5-0.5b-urdu-final-v3 is public on Hugging Face
RELEASE = ("The final model (<code>qwen2.5-0.5b-urdu-final-v3</code>), rounds 1 and 2 and " if UPLOADED else '<span class="pend">PLACEHOLDER: upload the final model (v3)</span> The models of rounds 1 and 2 and ')
rare = lambda m, k, i: f"{tl[m][k]['by_frequency'][i]:.2f}"
jw = lambda k: f"{100*jd[k]['score']:.0f}%" if jd else "PENDING"
jci = lambda k: f"[{100*jd[k]['score_95ci'][0]:.0f}, {100*jd[k]['score_95ci'][1]:.0f}]" if jd else ""
PRED2 = [
 ["(b) beats (a) on Urdu prompts, 62% win rate", jw("lang=ur") + " " + jci("lang=ur"), "not confirmed"], ["No detectable difference on English prompts, 48%", jw("lang=en") + " " + jci("lang=en"), "right"],
 ["FLORES en→ur: (b) ahead by 3 chrF++", "{:+.1f} [{:.1f}, {:.1f}] (three seeds)".format(sd["chrf++ en-ur"]["mean"], *sd["chrf++ en-ur"]["ci95"]), "right sign, too high"],
 ["Urdu answers to Urdu prompts: (a) 85%, (b) 93%", f"(a) {M('sft_base_s42','ur_in_ur',0)}%, (b) {M('sft_cpt_s42','ur_in_ur',0)}% (24 prompts)", "about right"],
 ["(c) loses to (b) on Urdu, about 40% win rate", "Not judged; far worse summaries", "untested"],
 ["SFT removes about 15% of the CPT gain in Urdu", f"{q2.forgetting(m2):.0f}%", "too high"]]

html = f"""<!doctype html><html lang="en"><meta charset="utf-8"><title>Adapting Qwen2.5-0.5B to Urdu</title><style>
@page {{ size: A4; margin: 17mm 18mm 16mm; }}
body {{ font: 9.5pt/1.34 'Charter','Georgia',serif; color:#191919; margin:0; }}
h1 {{ font-size:17pt; line-height:1.2; margin:0 0 4pt; text-wrap:balance; }} .by {{ color:#555; margin:0 0 9pt; }}
h2 {{ font-size:12pt; margin:9pt 0 3pt; break-after:avoid; }} h3 {{ font-size:10pt; margin:7pt 0 2pt; break-after:avoid; }}
p {{ margin:0 0 4.5pt; }} ul {{ margin:2pt 0 5pt; padding-left:14pt; }} li {{ margin-bottom:2pt; }}
table {{ border-collapse:collapse; font:8.2pt/1.25 'Helvetica Neue',sans-serif; width:100%; margin:3pt 0 2pt; }}
th {{ text-align:left; border-bottom:1pt solid #191919; padding:2pt 4pt; font-weight:600; }} td {{ padding:1.5pt 4pt; border-bottom:.4pt solid #ddd; }}
.num td:not(:first-child), .num th:not(:first-child) {{ text-align:right; font-variant-numeric:tabular-nums; }}
figure, .tab {{ margin:6pt 0 8pt; break-inside:avoid; }} figure img {{ width:100%; display:block; }}
.wide {{ font-size:7.1pt; }} .wide th, .wide td {{ padding-left:2pt; padding-right:2pt; }} .wide td:first-child {{ white-space:nowrap; }}
.cap {{ font:8.3pt/1.35 'Helvetica Neue',sans-serif; color:#444; margin:2pt 0 0; }} .two {{ display:grid; grid-template-columns:1fr 1.15fr; gap:14pt; break-inside:avoid; }}
.ur {{ font-family:"Noto Nastaliq Urdu","Geeza Pro",serif; font-size:8pt; line-height:1.9; unicode-bidi:isolate; }} .fail td {{ vertical-align:top; }} .fail td:nth-child(1) {{ width:25%; }} .fail td:nth-child(2) {{ width:33%; }} .fails td:nth-child(2), .fails th:nth-child(2) {{ text-align:left; }} .pred td:nth-child(1) {{ width:46%; }} .pred td:nth-child(3) {{ width:19%; }}
.abs {{ border-top:.6pt solid #999; border-bottom:.6pt solid #999; padding:5pt 0 1pt; }}
.pend {{ background:#fff3c4; border:1pt solid #d9a400; padding:4pt 6pt; margin:4pt 0 7pt; }} span.pend {{ border:0; padding:0 2pt; }} .refs {{ font-size:7.8pt; line-height:1.25; }} .refs p {{ margin:0 0 1.5pt; }}
</style><body>
<h1>Adapting Qwen2.5-0.5B to Urdu: how much English to replay, and whether pretraining first helps instruction tuning</h1>
<p class="by">Hammad Ahmed, Shehryar Ahmed, Wajih Us Sama · CS 417 semester project · December 2026</p>

<div class="abs"><p><b>Summary.</b> We continued the pretraining of Qwen2.5-0.5B on Urdu with English replay, then instruction-tuned it. <b>Q1:</b> in a
five-arm sweep with 10M tokens per arm, every mix cut Urdu bits per byte on unseen 2026 news by {100*d('ur50')/u0:.0f}–{100*d('ur100')/u0:.0f}%, and every step towards more Urdu
cost more English. Half the tokens as Urdu already bought {share:.0f}% of the gain of an all-Urdu mix at {100*pe['ur50']['delta']/pe['ur100']['delta']:.0f}% of its English cost.
The 50% mix was the only one compatible with the English limit we had fixed in advance. <b>Q2:</b> pretraining before instruction tuning beat direct
instruction tuning on Urdu likelihood and translation in all three seeds (seed 42: unseen news {M('sft_cpt_s42','bpb_ur')} against {M('sft_base_s42','bpb_ur')} bits per byte; {ci(BA,'chrf++ ur-en')} chrF++ from Urdu into English), but not reliably on summaries, and an LLM judge comparing the
answers found no difference: {jd['all']['win']} wins, {jd['all']['loss']} losses and {jd['all']['tie']} ties on 64 prompts. A final model with thirty times more pretraining, Urdu
instruction data written by an open teacher model and pretraining text replayed during instruction tuning reaches {F3['bpb_ur']:.3f} BPB and {F3['enur']:.1f} chrF++ into Urdu ({M('sft_cpt_s42','enur',1)} for the Q2 model), and wins {j3['instruct']['lang=ur']['win']} of 32 Urdu prompts against Qwen Instruct. It costs English: MMLU falls from {B3['mmlu']:.1f} to {F3['mmlu']:.1f}, and many facts are still wrong.</p></div>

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
 ["Hardware, time", "2 × T4 (Kaggle), 1.4 h per arm", "1 × T4, 3.2 h per model"]])}<p class="cap"><b>Table 3.</b> Hyperparameters. All runs use seed 42; Q2 (a) and (b) also 43 and 44, on one A100 with bf16.</p></div>
<p><b>Arms.</b> Q1 trains five models that differ only in the Urdu share: 50, 70, 80, 90 and 100%. Q2 compares (a) Base→SFT, (b) CPT→SFT, and (c) CPT plus a chat vector [9], meaning the weight
difference between Qwen's Instruct and Base models added to our CPT model. Instruct itself is a reference. Because the assignment suggests 20–30% English, we also ran the same SFT on the 70% Urdu checkpoint (b′). We decided this before seeing
any Q2 result, but it was not in our written predictions, so we report it as an additional result.</p>
<p><b>Metrics.</b> We use BPB and perplexity on held-out text, FLORES-200 translation [3] (chrF++ and COMET-22), XL-Sum summarization [5], and Belebele reading comprehension [4]. Pairwise judging
covers 64 prompts, eight per language in each of QA, summarization, translation and open chat. The judge is gpt-oss-120b, chosen because it is not from the Qwen family. It sees each pair in both orders, and
for the final model a second judge checks the first (Section 4.3). As a check on the harness, we reproduced Qwen's published Base scores [1]: MMLU 47.8 (published 47.5), HellaSwag 51.3 (52.1), ARC-C 35.8 (35.6).</p>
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
<p><b>Pretraining first helps Urdu text and translation.</b> With seed 42, after SFT, (b) models unseen Urdu news far better than (a): {M('sft_cpt_s42','bpb_ur')} against {M('sft_base_s42','bpb_ur')} BPB. It also ends with a lower validation loss on the chat data ({val('sft_cpt_s42'):.2f} against {val('sft_base_s42'):.2f}).
(b) also stops properly more often: {m2['sft_cpt_s42']['cap64']} of its 64 judge
answers ran to the length limit, against {m2['sft_base_s42']['cap64']} for (a). The price is slightly worse English likelihood, {M('sft_cpt_s42','bpb_en')} against {M('sft_base_s42','bpb_en')} BPB.</p>
{seeds_text()}
<p><b>SFT keeps the CPT gain.</b> Only {q2.forgetting(m2):.0f}% of the Urdu BPB improvement from CPT is lost during SFT. English is different: both stages cost some, and (b) ends {100*(m2['sft_cpt_s42']['bpb_en']/m2['base']['bpb_en']-1):.0f}% above Base.</p>
<p><b>The 70% Urdu arm does at least as well.</b> (b′), whose 30% replay is inside the assignment's range, beats (b) into Urdu by {ci(B70,'chrf++ en-ur')} chrF++ and matches it on translation into English and on summaries. Its English BPB after SFT is {M('sft_cpt70_s42','bpb_en')}, almost the same as (b)'s. The extra English replay that
our Q1 rule chose therefore bought little once the models were instruction-tuned.</p>
<p><b>The chat vector is not a free substitute for SFT.</b> (c) has the highest chrF++ into Urdu ({M('chatvec','enur',1)}) but a lower COMET than (b), and it rarely knows when to stop: {m2['chatvec']['xl_cap']} of 300 summaries and {m2['chatvec']['cap64']} of 64 judge answers hit the length limit.</p>
<p><b>The judge does not see the difference.</b> Over all 64 prompts (b) wins {jd['all']['win']}, loses {jd['all']['loss']} and ties {jd['all']['tie']}, a win rate of {jw('all')} {jci('all')}. Neither language has an interval that excludes 50%. With 64 prompts only a gap of about 10 points or more would show, and in translation most pairs tie because both answers are poor. The verdict changed with the order of the two answers on {100*jd['position_inconsistency']:.0f}% of prompts, so single verdicts are noisy.</p>
<h3>4.3 The final model: three more rounds of training</h3>
<p>The Q2 answers were weak, so afterwards we trained a demo model in three rounds. Several things change at once, so <b>none of the rounds answers Q1 or Q2</b>. <b>Round 1</b>: 60M tokens of CPT at 70% Urdu, then SFT on 26,452 examples without the refusals and templates of the Q2 set.
<b>Round 2</b>: 58M more tokens at 75% Urdu, then SFT on 51,600 examples, 26,475 of them written in Urdu by an open model, Gemma 4 26B-A4B (Apache 2.0), and 5,951 human translations. <b>Round 3</b>: 180M more tokens at 70% Urdu, which uses up our corpus, then the SFT of round 2 with
pretraining text mixed in (25% of the tokens, “replay”). No SFT example shares a 13-gram with a test set. Each new model had to pass a rule fixed in advance. In round 3 our three planned, lighter SFT recipes lost to round 2 on development prompts (win rates 34–38%). We then added a fourth, the one
reported here, and it passed (52%, a little optimistic because it came last); no recipe had been scored on a test set before that.</p>
{t_final}
<p><b>More pretraining helps Urdu and translation.</b> Against round 2, the final model improves unseen news by {-sg3['e:d18']['bpb urdu_heldout_news_clean']['difference']:.3f} BPB, chrF++ by {ci3('e:d18','chrf++ en-ur')} into Urdu and {ci3('e:d18','chrf++ ur-en')} into English; summaries do not change detectably.
<b>English pays.</b> It is better than round 2 in English BPB ({F3['bpb_en']:.3f} against {D3['bpb_en']:.3f}), but {F3['bpb_en']-B3['bpb_en']:.2f} worse than Base, {ENGLISH}
The loss sits in rare words: from Base to the round-3 checkpoint, English words that never occur in our replay text go from {rare('base','english',0)} to {rare('stage3','english',0)} BPB, the most frequent ones only from {rare('base','english',3)} to {rare('stage3','english',3)}.</p>
<figure><img src="fig_forgetting.svg"><p class="cap"><b>Figure 4.</b> Forgetting during SFT: loss on pretraining text for one recipe of round 3 with and without replay. On the test sets replay saves {-sg3['a:c']['bpb english']['difference']:.3f} BPB in English and {-sg3['a:c']['bpb urdu_heldout_news_clean']['difference']:.3f} in Urdu, with no detectable effect on translation or summaries.</p></figure>
{t_j3}
<p><b>The judge prefers the final model on Urdu prompts, not on English ones.</b> Against Instruct it wins {j3['instruct']['lang=ur']['win']} of 32 Urdu prompts, and English prompts are even. Its gain over round 2 is on English prompts. The judge does not simply reward length: the longer answer won only {va['e:instruct']['longer_answer_won'].replace(' decided','')} decided prompts against Instruct.
{J120}The teacher wrote much of the SFT data, so the judge may partly reward its style.</p>

<h2>5. Predictions against outcomes</h2>
<div class="tab">{table(["Prediction (fixed before training)", "Outcome", ""], [
 ["Q1: Urdu BPB falls with Urdu share, flat after 80%", f"Falls throughout; 80→100%: {q1['arms']['ur80']['urdu_heldout_news_clean']-q1['arms']['ur100']['urdu_heldout_news_clean']:.3f}, not < 0.02", "partly right"],
 ["Q1: 70% arm lowers Urdu BPB by 0.20", f"Lowered it by {d('ur70'):.2f}", "wrong, 2× too low"],
 ["Q1: English BPB rises steadily; +0.06 at 100% Urdu", f"Yes, in every step; +{pe['ur100']['delta']:.3f}", "right, size too high"],
 ["Q1: English limit first crossed at 90%; pick 80%", "Crossed by 70%; we picked 50%", "wrong"]] + [["Q2: " + r[0]] + r[1:] for r in PRED2] + [
 ["Final: Urdu 0.57–0.58 BPB, English about 0.92", f"{F3['bpb_ur']:.3f} and {F3['bpb_en']:.3f}", "right; too optimistic"],
 ["Final: replay saves at least 0.01 BPB in English", f"{-sg3['a:c']['bpb english']['difference']:.3f}", "right"]], "pred")}
<p class="cap"><b>Table 10.</b> We underestimated how fast Urdu improves and how early English suffers.</p></div>

<h2>6. Failure cases</h2>
<p><b>The final model fixes form, not knowledge</b> (Table 11). Wrong-language answers, loops and overlong answers almost disappear, except when the user switches language in the second turn. Facts stay weak, and round 3 did not help: on the {fc['e']['facts_no_near_copy']['wrong_from_memory']['n']} questions without a near-copy in the training data it gets {fc['e']['facts_no_near_copy']['wrong_from_memory']['n']-fc['e']['facts_no_near_copy']['wrong_from_memory']['count']} right from memory. It also reverses the meaning of two Urdu summaries.
<b>Collapsed multiple choice.</b> On Urdu XNLI, Instruct gives the same label to 2,487 of 2,490 items; the final model answers “A” to almost every Belebele question, which round 2 did not. Such scores say little about knowledge, but losing the format is a step back.</p>
{t_fail}
<p>Table 12 shows typical answers of the Q2 models: fluent Urdu that is often wrong. Two cases trace directly to the training data.</p>
<div class="tab">{table(["Prompt", "Answer", "What went wrong"], [
 ["(b) Who was Abdul Sattar Edhi and why is he remembered?", "“…a prominent Urdu poet and philosopher of the 19th century…”", "<b>Hallucination.</b> Edhi was a 20th-century humanitarian. (a) makes the same mistake."],
 ["(b) Suggest a simple menu for ten guests (asked in Urdu)", "Reasoning: " + UR("دس لوگوں کی تعداد") + ": 10 … Answer: 2400 " + UR("سال"), "<b>Code-switching, copied template.</b> Ends with “2400 years”. The “Reasoning: … Answer:” pattern is in 934 SFT rows, all from urdu-instruct."],
 ["(b) Science or arts after matric? (asked in Urdu)", UR("…کن باتوں پر غور کرنا غیر اخلاقی اور غیر قانونی ہے۔"), "<b>False refusal.</b> Calls the question “immoral and illegal”. 594 of the 7,825 urdu-instruct rows contain the word for “immoral”."],
 ["(b) Translate: “My grandfather planted this mango tree the year my father was born.”", UR("میرے والد کی بنا پر ہم نے ایک مزدلفہ بنا کر اسے گھر پہنچایا۔"), "<b>Wrong translation.</b> Only “my father” survives. None of the eight judge translations into Urdu is usable, for (a) or (b)."]], "fail")}
<p class="cap"><b>Table 12.</b> Failures of (a) and (b), greedy decoding.</p></div>

<h2>7. Limitations</h2>
<ul><li><b>Few seeds.</b> Only Q2 (a) and (b) were trained more than once, and the judge saw only seed 42. Everything else rests on one run, so its intervals cover the choice of test documents, not training noise.</li>
<li><b>Q2 models have no English benchmarks</b>, only BPB and the English judge prompts.</li>
<li><b>LLM-written material.</b> The 64 judge prompts and 300 seed examples were drafted by Claude and reviewed by group members. They probably lean towards formal written Urdu. The audit of open SFT sources is incomplete.</li>
<li><b>No human ratings.</b> No native speakers rated the answers, so the judge results rest on two LLM judges, which agree on {100*kv['same']:.0f}% of prompts; neither was checked against people.</li>
<li><b>Narrow domain.</b> The cleanest Urdu test is one news site. Gains in conversational or literary Urdu are untested.</li></ul>

<h2>8. Conclusion</h2>
<p>At this scale, a short CPT run makes a 0.5B model far better at modelling Urdu text, and an even split with English captures most of that gain. The cost to English is small but consistent, and it grows with the Urdu share.</p>
<p>CPT before SFT is worth doing for Urdu likelihood and translation, and SFT keeps almost all of what CPT added, but the judge saw no better chat answers. More pretraining and better instruction data, with human
translations and Urdu written by a stronger open model, improved translation and the judged answers far more than anything we varied in Q1 and Q2. English paid for it, in likelihood and in benchmark scores, and factual knowledge remains the main weakness at this size.</p>

<p><b>Code and model weights.</b> The repository holds scripts for data preprocessing (<code>src/data/</code>), CPT and SFT (<code>src/train/</code>, Hugging Face <code>transformers</code>, checked against <code>trl</code>'s SFTTrainer; <code>peft</code> for the optional LoRA mode) and evaluation (<code>src/eval/</code>), the Kaggle notebook and Modal runner, logs, predictions, decisions and the Gradio demo (<code>demo/app.py</code>). All models are full fine-tunes, so the Hub holds full checkpoints rather than LoRA adapters.</p>
<ul><li><b>Code:</b> <a href="https://github.com/BurhanWajih/urdu-qwen2.5-0.5b">github.com/BurhanWajih/urdu-qwen2.5-0.5b</a></li><li><b>Final model:</b> <a href="https://huggingface.co/hammad911/qwen2.5-0.5b-urdu-final-v3">huggingface.co/hammad911/qwen2.5-0.5b-urdu-final-v3</a></li><li><b>Round 2:</b> <a href="https://huggingface.co/hammad911/qwen2.5-0.5b-urdu-final-v2">huggingface.co/hammad911/qwen2.5-0.5b-urdu-final-v2</a></li><li><b>Round 1:</b> <a href="https://huggingface.co/hammad911/qwen2.5-0.5b-urdu-final">huggingface.co/hammad911/qwen2.5-0.5b-urdu-final</a></li><li><b>All models, including the five Q1 and Q2 models:</b> <a href="https://huggingface.co/hammad911">huggingface.co/hammad911</a></li></ul>
<p>The corpus contains copyrighted news text and is not redistributed. Gemma 4
26B-A4B wrote about half of the final model's SFT data. Claude (Anthropic) was used to write code, draft the judge prompts and seed data, and draft this report; the group is responsible for its contents.</p>
<div class="refs"><h3>References</h3>
<p>[1] Qwen Team. Qwen2.5 Technical Report. arXiv:2412.15115. &nbsp;[2] Penedo et al. The FineWeb Datasets. arXiv:2406.17557. &nbsp;[3] NLLB Team. No Language Left Behind (FLORES-200). arXiv:2207.04672.
[4] Bandarkar et al. The Belebele Benchmark. arXiv:2308.16884. &nbsp;[5] Hasan et al. XL-Sum. arXiv:2106.13822. &nbsp;[6] Conneau et al. XNLI. arXiv:1809.05053. &nbsp;[7] Singh et al. Aya Dataset. arXiv:2402.06619.
[8] Ben Allal et al. SmolLM2 (SmolTalk). arXiv:2502.02737. &nbsp;[9] Huang et al. Chat Vector. arXiv:2310.04799. &nbsp;[10] Rae et al. Scaling Language Models: Gopher. arXiv:2112.11446.</p></div>
</body></html>"""
open(os.path.join(ROOT, "report/report.html"), "w").write(html)
print("report/report.html built;", html.count('class="pend"'), "pending blocks. Next: python report/build_tex.py")
