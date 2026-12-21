"""Q2 tables and SFT loss figure, from results/eval/*, results/q2/run_info_*.json, results/judge and results/human.
Usage: python report/q2.py   (prints the numbers; build.py imports the functions)"""
import json, os
ROOT = os.environ.get("REPORT_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P = lambda *a: os.path.join(ROOT, *a)
def R(*a):
    return json.load(open(P(*a), encoding="utf-8")) if os.path.exists(P(*a)) else None

MODELS = [("base", "Base"), ("cpt_ur50", "CPT only (50% Urdu)"), ("sft_base_s42", "(a) Base → SFT"), ("sft_cpt_s42", "(b) CPT → SFT"),
          ("chatvec", "(c) CPT + chat vector"), ("instruct", "(d) Qwen Instruct"), ("cpt_ur70", "CPT only (70% Urdu)"), ("sft_cpt70_s42", "(b′) CPT 70% → SFT")]
MAIN = "sft_cpt_s42__vs__sft_base_s42"
# the improved final model (docs/decisions.md D17) is reported next to (b), outside the Q2 comparison
FINAL = [("sft_cpt_s42", "(b) CPT 10M → SFT"), ("sft_cpt70_s42", "(b′) CPT 10M, 70% → SFT"), ("sft_final_s42", "Round 1: CPT 60M → SFT"),
         ("cpt_stage2", "CPT 118M, no SFT"), ("sft_v3_s42", "Final, round 2: CPT 118M → SFT")]      # D18, shown once the results exist

def answers(tag):
    p = P("results", "eval", tag, "judge_answers.jsonl")
    return [json.loads(l) for l in open(p, encoding="utf-8")] if os.path.exists(p) else []

def metrics(tag):
    u, e = R("results/eval", tag, "bpb_urdu_heldout_news_clean.json"), R("results/eval", tag, "bpb_english.json")
    f, x = R("results/eval", tag, "flores_summary.json"), R("results/eval", tag, "xlsum_summary.json")
    if not (u and e and f and x):
        return None
    a = answers(tag)
    def share(lang):                # asked in this language, translation prompts excluded: answered in this language?
        s = [r["lang_consistent"] for r in a if r["lang"] == lang and r["category"] != "translation"]
        return 100 * sum(s) / len(s) if s else None
    k = R("results/eval", tag, "judge_answers_summary.json") if not a else None   # counts copied from a run whose answers stayed remote
    if k: share = lambda lang: k[f"{lang}_in_{lang}"]
    return {"bpb_ur": u["bpb"], "ppl_ur": u["token_ppl"], "bpb_en": e["bpb"], "ppl_en": e["token_ppl"],
            "enur": f["en-ur"]["chrf++"], "enur_comet": f["en-ur"]["comet22"], "enur_lang": 100 * f["en-ur"]["output_in_target_language"],
            "uren": f["ur-en"]["chrf++"], "uren_comet": f["ur-en"]["comet22"], "rougeL": xs_(x), "xl_cap": x["hit_max_tokens"],
            "ur_in_ur": share("ur"), "en_in_en": share("en"), "cap64": sum(r["hit_max_tokens"] for r in a) if a else (k or {}).get("cap64")}
xs_ = lambda x: x["rougeL"]

def all_metrics():
    return {t: m for t, _ in MODELS if (m := metrics(t))}

def judge():
    return R("results/judge", MAIN + ".json")

def human():
    return R("results/human", MAIN, "agreement.json")

def forgetting(m):                  # share of the CPT Urdu BPB gain that SFT removes
    return 100 * (m["sft_cpt_s42"]["bpb_ur"] - m["cpt_ur50"]["bpb_ur"]) / (m["base"]["bpb_ur"] - m["cpt_ur50"]["bpb_ur"])

def result_rows(m, models=MODELS):
    f = lambda v, d=1: "–" if v is None else f"{v:.{d}f}"
    return [[n, f(r["bpb_ur"], 3), f(r["ppl_ur"], 2), f(r["bpb_en"], 3), f(r["ppl_en"], 2), f"{f(r['enur'])} / {f(r['enur_comet'], 3)}",
             f"{f(r['uren'])} / {f(r['uren_comet'], 3)}", f(r["enur_lang"]), f(r["rougeL"]), f(r["ur_in_ur"], 0), f(r["en_in_en"], 0)]
            for t, n in models if (r := m.get(t))]
HEAD = ["", "BPB ur", "PPL ur", "BPB en", "PPL en", "FLORES en→ur", "FLORES ur→en", "en→ur in Urdu %", "XL-Sum R-L", "ur→ur %", "en→en %"]

def judge_rows(j):
    names = [("all", "All prompts"), ("lang=ur", "Urdu prompts"), ("lang=en", "English prompts"), ("cat=qa", "QA"), ("cat=summarization", "Summarization"),
             ("cat=translation", "Translation"), ("cat=open_chat", "Open chat")]
    return [[n, j[k]["n"], j[k]["win"], j[k]["tie"], j[k]["loss"], f"{100*j[k]['score']:.0f}%",
             f"[{100*j[k]['score_95ci'][0]:.0f}, {100*j[k]['score_95ci'][1]:.0f}]"] for k, n in names if k in j]

def loss_figure(out):
    """SFT curves; returns False until the run_info files are there."""
    runs = [(t, n, c, i) for t, n, c in (("sft_base_s42", "(a) Base → SFT", "#257de0"), ("sft_cpt_s42", "(b) CPT → SFT", "#f47230"),
            ("sft_cpt70_s42", "(b′) CPT 70% → SFT", "#00b894")) if (i := R("results/q2", f"run_info_{t}.json"))]
    if not runs:
        return False
    import figures as F
    fig, ax = F.plt.subplots(1, 2, figsize=(6.9, 1.95))
    for _, n, c, i in runs:
        h = i["log_history"]
        ax[0].plot([r["step"] for r in h if "loss" in r], [float(r["loss"]) for r in h if "loss" in r], color=c, lw=1.7, label=n)
        v = {r["step"]: float(r["eval_loss"]) for r in h if "eval_loss" in r}
        ax[1].plot(list(v), list(v.values()), color=c, lw=1.7, marker="o", ms=5, mec="white", mew=1)
    ax[0].set(title="SFT training loss", xlabel="step", ylabel="nats per token"); ax[1].set(title="SFT validation loss", xlabel="step")
    fig.tight_layout(w_pad=2, rect=(0, 0, 1, .91))
    fig.legend(*ax[0].get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False, fontsize=7.5, labelcolor=F.INK)
    fig.savefig(out, metadata={"Date": None}); F.plt.close(fig)
    return True

if __name__ == "__main__":
    m = all_metrics()
    print(json.dumps(m, indent=1, ensure_ascii=False))
    if {"base", "cpt_ur50", "sft_cpt_s42"} <= set(m):
        print(f"SFT removes {forgetting(m):.1f}% of the CPT Urdu BPB gain")
    for d in (judge(), human()):
        if d:
            print(json.dumps({k: v for k, v in d.items() if k != "rows"}, indent=1, ensure_ascii=False))
