"""Phase 4 - Blind human ratings and validation of the LLM judge.

export:    sample N prompts judged for pair X:Y, randomise which model is A/B per row, hide model names.
           Writes results/human/<X>__vs__<Y>/sheet.csv (give a copy to each rater) and key.json (keep hidden).
agreement: read the filled sheets (rater_*.csv in the same folder; column 'better' = A / B / tie),
           compute inter-rater agreement (Fleiss' kappa) and judge-vs-human agreement (Cohen's kappa against
           the human majority label). If the judge's kappa is low, its scores are not used in the report.

Usage:
  python src/eval/human_eval.py export --pair sft_cpt_s42:sft_base_s42 --n 40
  python src/eval/human_eval.py agreement --pair sft_cpt_s42:sft_base_s42
"""
import argparse
import csv
import glob
import json
import os
import random
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LABELS = ["X", "Y", "tie"]
EVAL = "eval"                           # folder under results/ with the answers (--eval-dir)


def answers(tag):
    p = os.path.join(ROOT, "results", EVAL, tag, "judge_answers.jsonl")
    return {r["id"]: r for r in (json.loads(l) for l in open(p, encoding="utf-8"))}


def folder(x, y):
    d = os.path.join(ROOT, "results", "human", f"{x}__vs__{y}")
    os.makedirs(d, exist_ok=True)
    return d


def export(x, y, n, seed, urdu=None):
    ax, ay = answers(x), answers(y)
    ids = sorted(set(ax) & set(ay))
    rng = random.Random(seed)
    if urdu is None:
        ids = rng.sample(ids, min(n, len(ids)))
    else:                                         # a fixed number of Urdu prompts, the rest English (docs/decisions.md D20: 30 and 10)
        ur, en = ([i for i in ids if ax[i]["lang"] == l] for l in ("ur", "en"))
        ids = rng.sample(ur, urdu) + rng.sample(en, n - urdu)
        rng.shuffle(ids)
    sides = None if urdu is None else rng.sample([True, False] * ((len(ids) + 1) // 2), len(ids))     # each model is answer A in half of the rows
    key = {}
    with open(os.path.join(folder(x, y), "sheet.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["row", "prompt", "answer_A", "answer_B", "better (A/B/tie)", "notes"])
        for i, pid in enumerate(ids):
            x_is_a = rng.random() < 0.5 if sides is None else sides[i]
            a, b = (ax[pid], ay[pid]) if x_is_a else (ay[pid], ax[pid])
            w.writerow([i, ax[pid]["prompt"], a["answer"], b["answer"], "", ""])
            key[str(i)] = {"id": pid, "A": x if x_is_a else y, "B": y if x_is_a else x}
    json.dump({"x": x, "y": y, "seed": seed, "rows": key}, open(os.path.join(folder(x, y), "key.json"), "w"), indent=1)
    print(f"wrote {len(ids)} rows to {folder(x, y)}/sheet.csv - copy it to rater_<initials>.csv for each rater")


def to_xy(letter, k, x):
    letter = letter.strip().upper()
    if letter in ("TIE", "T", "="):
        return "tie"
    if letter in ("A", "B"):
        return "X" if k[letter] == x else "Y"
    return None


def fleiss(table):
    """table: list of per-item Counters over LABELS, each with the same number of raters."""
    n = sum(table[0].values())
    N = len(table)
    p_j = [sum(t[c] for t in table) / (N * n) for c in LABELS]
    P_i = [(sum(t[c] ** 2 for c in LABELS) - n) / (n * (n - 1)) for t in table]
    P_bar, P_e = sum(P_i) / N, sum(p * p for p in p_j)
    return (P_bar - P_e) / (1 - P_e) if P_e < 1 else 1.0


def cohen(a, b):
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[c] * cb[c] for c in LABELS) / (n * n)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def agreement(x, y, judge=""):
    d = folder(x, y)
    key = json.load(open(os.path.join(d, "key.json")))["rows"]
    raters = {}
    for path in sorted(glob.glob(os.path.join(d, "rater_*.csv"))):
        with open(path, encoding="utf-8-sig") as f:
            raters[os.path.basename(path)] = {r["row"]: to_xy(r["better (A/B/tie)"], key[r["row"]], x)
                                              for r in csv.DictReader(f)}
    if len(raters) < 2:
        raise SystemExit("need at least 2 filled rater_*.csv files")
    rows = [r for r in key if all(rt.get(r) for rt in raters.values())]
    table = [Counter(rt[r] for rt in raters.values()) for r in rows]
    def vote(t):                                  # plurality label; a tie between top labels counts as "tie"
        mc = t.most_common()
        return mc[0][0] if len(mc) == 1 or mc[0][1] > mc[1][1] else "tie"
    majority = {r: vote(t) for r, t in zip(rows, table)}
    jpath = os.path.join(ROOT, "results", EVAL.replace("eval", "judge"), f"{x}__vs__{y}{'__' + judge if judge else ''}.json")
    jrows = {r["id"]: r["outcome"] for r in json.load(open(jpath))["rows"]} if os.path.exists(jpath) else {}
    jmap = {"win": "X", "loss": "Y", "tie": "tie"}
    both = [r for r in rows if key[r]["id"] in jrows]
    human_lab = [majority[r] for r in both]
    judge_lab = [jmap[jrows[key[r]["id"]]] for r in both]
    hc = Counter(majority.values())
    res = {"pair": f"{x} vs {y}", "raters": list(raters), "items": len(rows),
           "fleiss_kappa": round(fleiss(table), 3),
           "human_majority": {"x_better": hc["X"], "y_better": hc["Y"], "tie": hc["tie"]},
           "human_score_x": round((hc["X"] + 0.5 * hc["tie"]) / max(1, len(rows)), 3),
           "judge_vs_human_items": len(both)}
    if both:
        res["judge_vs_human_accuracy"] = round(sum(h == j for h, j in zip(human_lab, judge_lab)) / len(both), 3)
        res["judge_vs_human_cohen_kappa"] = round(cohen(human_lab, judge_lab), 3)
    json.dump(res, open(os.path.join(d, f"agreement{'__' + judge if judge else ''}.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["export", "agreement"])
    ap.add_argument("--pair", required=True)
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--urdu", type=int, default=None, help="export: exactly this many Urdu prompts among the --n")
    ap.add_argument("--eval-dir", default="eval", help="folder under results/ that holds the answers")
    ap.add_argument("--judge", default="", help="agreement: suffix of the judge file, e.g. gpt-oss-20b (default: the main judge)")
    args = ap.parse_args()
    global EVAL
    EVAL = args.eval_dir
    x, y = args.pair.split(":")
    export(x, y, args.n, args.seed, args.urdu) if args.cmd == "export" else agreement(x, y, args.judge)


if __name__ == "__main__":
    main()
