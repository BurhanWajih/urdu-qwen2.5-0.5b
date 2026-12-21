"""Paired comparisons of round 3 with the rules of docs/decisions.md D20 (what may be called better or worse).

Bits per byte: bootstrap over documents, at least 0.010. FLORES chrF++: at least 0.5. XL-Sum ROUGE-L: at least 1.0. COMET has no per-sentence rows here, so only the change is
given. Benchmarks: exact McNemar test, p < 0.05 and a change above the standard error margins of D20. Everything else is "no detectable difference".

Usage: python scripts/r3_significance.py --pairs final:d18 final:base ...   -> results/r3_significance.json   (reads results/eval_r3/<tag>/; on the Modal volume pass --dir eval)"""
import argparse, json, os, sys
import numpy as np
from sacrebleu.metrics import CHRF
from scipy.stats import binomtest
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(ROOT, "src", "eval"))
import xlsum
DIR = "eval_r3"      # the scores of round 3, all from one A100; results/eval holds the earlier Kaggle and Colab runs
E = lambda t, f: os.path.join(ROOT, "results", DIR, t, f)
J, L = lambda p: json.load(open(p, encoding="utf-8")), lambda p: [json.loads(l) for l in open(p, encoding="utf-8")]
chrf = CHRF(word_order=2)
corpus = lambda s: chrf._compute_f_score(list(s.sum(0)))
MARGIN = {"mmlu": .8, "hellaswag": 1.0, "arc_challenge": 2.7, "belebele_urd_Arab": 2.9}
ACC = {"hellaswag": "acc_norm", "arc_challenge": "acc_norm"}


def verdict(d, ci, need, lower_is_better=False):
    if abs(d) < need or ci[0] <= 0 <= ci[1]: return "no detectable difference"
    return "better" if (d < 0) == lower_is_better else "worse"


def compare(a, b, n=2000):
    out, have = {}, lambda f: os.path.exists(E(a, f)) and os.path.exists(E(b, f))
    for s in ("urdu_heldout_news_clean", "urdu_heldout_news", "urdu_test", "english"):
        f = f"bpb_{s}.json"
        if not have(f): continue
        x, y = J(E(a, f))["per_doc"], J(E(b, f))["per_doc"]; assert [r["bytes"] for r in x] == [r["bytes"] for r in y], s
        bx, by, nb = (np.array([r[k] for r in q], float) for q, k in ((x, "bits"), (y, "bits"), (x, "bytes")))
        I = np.random.default_rng(0).integers(0, len(nb), (n, len(nb))); d = (bx.sum() - by.sum()) / nb.sum()
        ci = np.percentile((bx[I].sum(1) - by[I].sum(1)) / nb[I].sum(1), [2.5, 97.5])
        out["bpb " + s] = {a: bx.sum() / nb.sum(), b: by.sum() / nb.sum(), "difference": d, "ci95": ci, "verdict": verdict(d, ci, .010, True)}
    for d_ in ("en-ur", "ur-en"):
        f = f"flores_{d_}.jsonl"
        if not have(f): continue
        x, y = L(E(a, f)), L(E(b, f)); assert [r["ref"] for r in x] == [r["ref"] for r in y]
        sx, sy = (np.array(chrf._extract_corpus_statistics([r["hyp"] for r in q], [[r["ref"] for r in q]]), float) for q in (x, y))
        for t, s in ((a, sx), (b, sy)): assert abs(corpus(s) - J(E(t, "flores_summary.json"))[d_]["chrf++"]) < .01
        I = np.random.default_rng(0).integers(0, len(x), (n // 2, len(x))); d = corpus(sx) - corpus(sy)
        ci = np.percentile([corpus(sx[i]) - corpus(sy[i]) for i in I], [2.5, 97.5])
        out["chrf++ " + d_] = {a: corpus(sx), b: corpus(sy), "difference": d, "ci95": ci, "verdict": verdict(d, ci, .5),
                               "comet": {t: J(E(t, "flores_summary.json"))[d_].get("comet22") for t in (a, b)}}
    if have("xlsum_ur.jsonl"):
        x, y = L(E(a, "xlsum_ur.jsonl")), L(E(b, "xlsum_ur.jsonl")); assert [r["id"] for r in x] == [r["id"] for r in y]
        rx, ry = (np.array([xlsum.rouge_l(xlsum.normalize(r["hyp"]).split(), xlsum.normalize(r["ref"]).split()) for r in q]) * 100 for q in (x, y))
        I = np.random.default_rng(0).integers(0, len(rx), (n, len(rx))); D = rx - ry; ci = np.percentile(D[I].mean(1), [2.5, 97.5])
        out["xlsum rougeL"] = {a: rx.mean(), b: ry.mean(), "difference": D.mean(), "ci95": ci, "verdict": verdict(D.mean(), ci, 1.0)}
    for task, need in MARGIN.items():
        f = f"harness_{task}_samples.jsonl"
        if not have(f): continue
        k = ACC.get(task, "acc"); x, y = ({(r["task"], r["doc_id"]): float(r[k]) for r in L(E(t, f))} for t in (a, b)); assert x.keys() == y.keys()
        up, down = sum(x[i] > y[i] for i in x), sum(x[i] < y[i] for i in x); d = 100 * (up - down) / len(x)
        p = binomtest(up, up + down).pvalue if up + down else 1.0
        out[task] = {a: 100 * np.mean(list(x.values())), b: 100 * np.mean(list(y.values())), "difference": d, "only_first_right": up, "only_second_right": down, "p_mcnemar": p,
                     "verdict": "no detectable difference" if abs(d) <= need or p >= .05 else "better" if d > 0 else "worse"}
    return out


def plain(v):
    if isinstance(v, dict): return {k: plain(x) for k, x in v.items()}
    if isinstance(v, (list, np.ndarray)): return [plain(x) for x in v]
    return round(float(v), 4) if isinstance(v, (float, np.floating)) else int(v) if isinstance(v, np.integer) else v


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--pairs", nargs="+", required=True); ap.add_argument("--dir", default=DIR); a = ap.parse_args(); DIR = a.dir; res = {}
    for p in a.pairs:
        x, y = p.split(":"); res[p] = r = plain(compare(x, y)); print("==", p)
        for k, v in r.items(): print(f"  {k:28s} {v[x]:9.4f} vs {v[y]:9.4f}  {v['difference']:+8.4f}  {str(v.get('ci95', 'p=' + str(v.get('p_mcnemar')))):22s} {v['verdict']}")
    json.dump(res, open(os.path.join(ROOT, "results", "r3_significance.json"), "w"), indent=1)
