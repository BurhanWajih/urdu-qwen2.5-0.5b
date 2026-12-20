"""Side-by-side answers of two models on the judge prompts, with counts of the failures we look for.
Usage: python scripts/compare_answers.py <tag1> <tag2> [--show ur|en|all]"""
import json, os, re, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
A = lambda t: {r["id"]: r for r in map(json.loads, open(f"{ROOT}/results/eval/{t}/judge_answers.jsonl", encoding="utf-8"))}
REFUSE = re.compile("غیر اخلاقی|غیر قانونی|غیراخلاقی|غیرقانونی")

def rep(s):                                   # share of repeated 3-word sequences
    w = s.split(); g = [tuple(w[i:i + 3]) for i in range(len(w) - 2)]
    return 1 - len(set(g)) / len(g) if g else 0

def stats(t):
    r = list(A(t).values()); n = len(r)
    return {"n": n, "right language": sum(x["lang_consistent"] for x in r), "hit length limit": sum(x["hit_max_tokens"] for x in r), "false refusal words": sum(bool(REFUSE.search(x["answer"])) for x in r),
            "Reasoning:/Answer: template": sum("Reasoning:" in x["answer"] or "Answer:" in x["answer"] for x in r), "looping (>20% repeated 3-grams)": sum(rep(x["answer"]) > .2 for x in r),
            "repeats the question": sum(x["answer"].strip()[:60] == x.get("prompt", "\0").strip()[:60] for x in r), "mean words": round(sum(len(x["answer"].split()) for x in r) / n)}

if __name__ == "__main__":
    a, b = sys.argv[1:3]; show = sys.argv[sys.argv.index("--show") + 1] if "--show" in sys.argv else None
    sa, sb = stats(a), stats(b)
    for k in sa: print(f"{k:34s} {a}: {sa[k]:<6} {b}: {sb[k]}")
    if show:
        x, y = A(a), A(b); P = {r["id"]: r for r in map(json.loads, open(f"{ROOT}/data/eval/judge_prompts.jsonl", encoding="utf-8"))}
        for i in P:
            if show in ("all", P[i]["lang"]):
                print(f"\n## {i}\nQ: {P[i]['prompt'][:400]}\n  [{a}] {x[i]['answer'][:450]}\n  [{b}] {y[i]['answer'][:450]}")
