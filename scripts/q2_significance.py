"""Paired bootstrap (1,000 resamples of the test items) for Q2: corpus chrF++ on FLORES and ROUGE-L on XL-Sum.
Usage: python scripts/q2_significance.py  -> results/q2/significance.json"""
import json, os, sys
import numpy as np
from sacrebleu.metrics import CHRF
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src", "eval"))
import xlsum
J = lambda t, f: [json.loads(l) for l in open(f"{ROOT}/results/eval/{t}/{f}.jsonl", encoding="utf-8")]
PAIRS = [("sft_cpt_s42", "sft_base_s42"), ("sft_cpt70_s42", "sft_base_s42"), ("sft_cpt70_s42", "sft_cpt_s42"), ("sft_cpt_s42", "chatvec"),
         ("sft_final_s42", "sft_cpt_s42"), ("sft_final_s42", "sft_cpt70_s42"), ("sft_v3_s42", "sft_final_s42"), ("sft_v3_s42", "sft_cpt_s42")]      # final model (D17), once its results are there
PAIRS = [p for p in PAIRS if all(os.path.exists(f"{ROOT}/results/eval/{t}/xlsum_summary.json") for t in p)]
m = CHRF(word_order=2)

def chrf_stats(t, d):
    r = J(t, f"flores_{d}")
    return np.array(m._extract_corpus_statistics([x["hyp"] for x in r], [[x["ref"] for x in r]]), dtype=float), [x["ref"] for x in r]
score = lambda s: m._compute_f_score(list(s.sum(0)))

out = {}
C = {(t, d): chrf_stats(t, d) for t in {t for p in PAIRS for t in p} for d in ("en-ur", "ur-en")}
X = {}
for t in {t for p in PAIRS for t in p}:
    r = J(t, "xlsum_ur"); X[t] = (np.array([xlsum.rouge_l(xlsum.normalize(x["hyp"]).split(), xlsum.normalize(x["ref"]).split()) for x in r]) * 100, [x["id"] for x in r])
    for d in ("en-ur", "ur-en"):            # must reproduce the stored corpus scores
        s = json.load(open(f"{ROOT}/results/eval/{t}/flores_summary.json"))[d]["chrf++"]
        assert abs(score(C[t, d][0]) - s) < .01, (t, d, score(C[t, d][0]), s)
    assert abs(X[t][0].mean() - json.load(open(f"{ROOT}/results/eval/{t}/xlsum_summary.json"))["rougeL"]) < .01, t
for a, b in PAIRS:
    rng = np.random.default_rng(0); res = {}
    for d in ("en-ur", "ur-en"):
        (sa, ra), (sb, rb) = C[a, d], C[b, d]; assert ra == rb
        I = rng.integers(0, len(sa), (1000, len(sa)))
        res["chrf++ " + d] = [score(sa) - score(sb), *np.percentile([score(sa[i]) - score(sb[i]) for i in I], [2.5, 97.5])]
    (xa, ia), (xb, ib) = X[a], X[b]; assert ia == ib
    D = xa - xb; I = rng.integers(0, len(D), (1000, len(D)))
    res["rougeL"] = [D.mean(), *np.percentile(D[I].mean(1), [2.5, 97.5])]
    out[f"{a} - {b}"] = {k: [round(float(v), 2) for v in x] for k, x in res.items()}
json.dump(out, open(f"{ROOT}/results/q2/significance.json", "w"), indent=1); print(json.dumps(out, indent=1))
