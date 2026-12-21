"""Q2 with three seeds: (b) CPT->SFT against (a) Base->SFT for seeds 42, 43 and 44, with the rule of docs/decisions.md D20 and D21.

For each metric: the difference (b) - (a) of every seed, their mean, and a pooled 95% interval. The interval resamples the test items (the same resample for all seeds) and
averages the three differences. "better" or "worse" needs all of: the same sign in every seed, an interval that excludes 0, and a mean change above the D20 margin.

A metric uses the seeds whose files are complete for both arms. With fewer than three it can only be "no detectable difference" (the signs differ) or "same sign, not three seeds yet".

Usage: python scripts/q2_seeds.py   -> results/q2/seeds.json"""
import json, os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(ROOT, "scripts"))
import r3_significance as r3
from r3_significance import J, L, corpus, chrf, xlsum
SEEDS = (42, 43, 44)
E = lambda arm, s, f: os.path.join(ROOT, "results", "eval", f"sft_{arm}_s{s}", f)
have = lambda *f: [s for s in SEEDS if all(os.path.exists(E(arm, s, x)) for arm in ("base", "cpt") for x in f)]


def summary(seeds, A, B, per_seed, boot, need, lower=False):
    """A, B: scores of (a) and (b) per seed; boot: one array of differences per seed, all from the same resamples"""
    d = float(np.mean(per_seed)); ci = np.percentile(np.mean(boot, 0), [2.5, 97.5]); same = len({np.sign(x) for x in per_seed}) == 1
    return {"seeds": seeds, "a": A, "b": B, "per_seed": per_seed, "mean": d, "ci95": ci, "seed_sd": float(np.std(per_seed, ddof=1)) if len(per_seed) > 1 else None, "same_sign": bool(same),
            "verdict": "no detectable difference" if not same else r3.verdict(d, ci, need, lower) if len(seeds) == len(SEEDS) else "same sign, not three seeds yet"}


def main():
    out, n = {}, 2000
    for s_ in ("urdu_heldout_news_clean", "english"):
        A, B, D, W, seeds = [], [], [], [], have(f"bpb_{s_}.json")
        for s in seeds:
            x, y = (J(E(arm, s, f"bpb_{s_}.json"))["per_doc"] for arm in ("base", "cpt")); assert [r["bytes"] for r in x] == [r["bytes"] for r in y]
            bx, by, nb = np.array([r["bits"] for r in x], float), np.array([r["bits"] for r in y], float), np.array([r["bytes"] for r in x], float)
            I = np.random.default_rng(0).integers(0, len(nb), (n, len(nb)))
            A.append(bx.sum() / nb.sum()); B.append(by.sum() / nb.sum()); D.append(B[-1] - A[-1]); W.append((by[I].sum(1) - bx[I].sum(1)) / nb[I].sum(1))
        out["bpb " + s_] = summary(seeds, A, B, D, W, .010, True)
    for d_ in ("en-ur", "ur-en"):
        A, B, D, W, C, seeds = [], [], [], [], [], have(f"flores_{d_}.jsonl", "flores_summary.json")
        for s in seeds:
            x, y = (L(E(arm, s, f"flores_{d_}.jsonl")) for arm in ("base", "cpt")); assert [r["ref"] for r in x] == [r["ref"] for r in y] and len(x) == 1009
            sx, sy = (np.array(chrf._extract_corpus_statistics([r["hyp"] for r in q], [[r["ref"] for r in q]]), float) for q in (x, y))
            f = [J(E(arm, s, "flores_summary.json"))[d_] for arm in ("base", "cpt")]
            for g, q in zip(f, (sx, sy)): assert abs(corpus(q) - g["chrf++"]) < .01
            I = np.random.default_rng(0).integers(0, len(x), (n // 2, len(x)))
            A.append(corpus(sx)); B.append(corpus(sy)); D.append(B[-1] - A[-1]); W.append(np.array([corpus(sy[i]) - corpus(sx[i]) for i in I])); C.append([g["comet22"] for g in f])
        out["chrf++ " + d_] = summary(seeds, A, B, D, W, .5) | {"comet_a": [c[0] for c in C], "comet_b": [c[1] for c in C]}
    A, B, D, W, seeds = [], [], [], [], have("xlsum_ur.jsonl", "xlsum_summary.json")
    for s in seeds:
        x, y = (L(E(arm, s, "xlsum_ur.jsonl")) for arm in ("base", "cpt")); assert [r["id"] for r in x] == [r["id"] for r in y]
        rx, ry = (np.array([xlsum.rouge_l(xlsum.normalize(r["hyp"]).split(), xlsum.normalize(r["ref"]).split()) for r in q]) * 100 for q in (x, y))
        for r, arm in ((rx, "base"), (ry, "cpt")): assert abs(r.mean() - J(E(arm, s, "xlsum_summary.json"))["rougeL"]) < .01
        I = np.random.default_rng(0).integers(0, len(rx), (n, len(rx)))
        A.append(rx.mean()); B.append(ry.mean()); D.append(B[-1] - A[-1]); W.append((ry - rx)[I].mean(1))
    out["xlsum rougeL"] = summary(seeds, A, B, D, W, 1.0)
    return r3.plain(out)


if __name__ == "__main__":
    res = main(); json.dump(res, open(os.path.join(ROOT, "results/q2/seeds.json"), "w"), indent=1)
    for k, v in res.items():
        print(f"{k:30s} seeds {v['seeds']} (b)-(a) {v['per_seed']}  mean {v['mean']:+.4f} {v['ci95']}  {v['verdict']}")
