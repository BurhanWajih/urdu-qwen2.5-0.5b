"""Is the judge only rewarding length? (docs/decisions.md D20) For each pair: the raw win rate, and the win rate expected for answers of equal length, from a logistic fit of the
outcome (win 1, tie 0.5, loss 0) on the difference in words. 95% intervals: bootstrap over prompts. With --kappa also the agreement of two judges on the same pair.

Usage: python src/eval/judge_validity.py --pairs d18:instruct d18:base [--judge gpt-oss-20b] [--kappa gpt-oss-120b]   -> results/judge_r3/validity.json"""
import argparse, json, os
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
J, Y = os.path.join(ROOT, "results", "judge_r3"), {"win": 1.0, "tie": .5, "loss": 0.0}


def fit(d, y, ridge=1e-2, steps=25):
    """Newton steps for P(win) = sigmoid(a + b * d), with d in standard deviations (not centred, so a is the log-odds at equal length). The small ridge keeps b finite when wins separate by length."""
    X, w = np.stack([np.ones_like(d), d], 1), np.zeros(2); R = np.diag([ridge, ridge])
    for _ in range(steps):
        p = 1 / (1 + np.exp(-np.clip(X @ w, -30, 30))); w = w + np.linalg.solve(X.T @ (X * (p * (1 - p))[:, None]) + R, X.T @ (y - p) - R @ w).clip(-3, 3)
    return w


def one(d, y, n=2000):
    d = d / (d.std() or 1); w = fit(d, y); I = np.random.default_rng(0).integers(0, len(y), (n, len(y)))
    eq = lambda w: 1 / (1 + np.exp(-w[0])); B = np.array([fit(d[i], y[i]) for i in I]); q = lambda v: np.percentile(v, [2.5, 97.5]).round(3).tolist()
    return {"n": len(y), "raw": round(y.mean(), 3), "raw_ci95": q(y[I].mean(1)), "equal_length": round(eq(w), 3), "equal_length_ci95": q(1 / (1 + np.exp(-B[:, 0]))),
            "log_odds_per_sd_of_words": round(w[1], 2), "log_odds_ci95": q(B[:, 1])}


def kappa(a, b):
    L = list(Y); po = np.mean([x == y for x, y in zip(a, b)]); pe = sum(a.count(l) * b.count(l) for l in L) / len(a) ** 2
    return {"n": len(a), "same": round(float(po), 3), "opposite": sum({x, y} == {"win", "loss"} for x, y in zip(a, b)), "kappa": round(float((po - pe) / (1 - pe)), 3)}


ap = argparse.ArgumentParser(); ap.add_argument("--pairs", nargs="+", required=True); ap.add_argument("--judge", default="gpt-oss-20b"); ap.add_argument("--kappa"); a = ap.parse_args()
out = {"judge": a.judge}
for pair in a.pairs:
    x, y = pair.split(":"); rows = json.load(open(os.path.join(J, f"{x}__vs__{y}__{a.judge}.json"), encoding="utf-8"))["rows"]
    words = {t: {r["id"]: len(r["answer"].split()) for r in map(json.loads, open(os.path.join(ROOT, "results", "eval_r3", t, "judge_answers.jsonl"), encoding="utf-8"))} for t in (x, y)}
    d, o = np.array([words[x][r["id"]] - words[y][r["id"]] for r in rows], float), np.array([Y[r["outcome"]] for r in rows]); lang = np.array([r["lang"] for r in rows])
    r = {"median_words": {t: float(np.median(list(w.values()))) for t, w in words.items()}, "longer_answer_won": f"{int(((d > 0) & (o == 1) | (d < 0) & (o == 0)).sum())} of {int(((d != 0) & (o != .5)).sum())} decided"}
    for k, m in (("all", lang != ""), ("ur", lang == "ur"), ("en", lang == "en")): r[k] = one(d[m], o[m])
    p2 = os.path.join(J, f"{x}__vs__{y}.json" if a.kappa == "gpt-oss-120b" else f"{x}__vs__{y}__{a.kappa}.json")
    if a.kappa and os.path.exists(p2):
        q = {r_["id"]: r_["outcome"] for r_ in json.load(open(p2, encoding="utf-8"))["rows"]}; both = [r_ for r_ in rows if r_["id"] in q]
        r["kappa_with_" + a.kappa] = kappa([r_["outcome"] for r_ in both], [q[r_["id"]] for r_ in both])
    out[pair] = r; print(pair, r["median_words"], r["longer_answer_won"], r.get("kappa_with_" + str(a.kappa), ""))
    for k in ("all", "ur", "en"): print("  ", k, r[k])
json.dump(out, open(os.path.join(J, "validity.json"), "w"), indent=1)
