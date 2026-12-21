"""Absolute 1-10 scores from the local judge (docs/decisions.md D20), next to the pairwise results of judge.py: every answer is scored alone, with the same criteria.

Usage: python src/eval/judge_scores.py --tags base instruct d18 final --url http://127.0.0.1:8002/v1/chat/completions   -> results/judge/scores__gpt-oss-20b.json"""
import argparse, json, os, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np, requests
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from judge import ROOT, RUBRIC, load_answers                            # noqa: E402

CRITERIA = RUBRIC[RUBRIC.index("1. Language"):RUBRIC.index("Ignore answer length")]
SYSTEM = ("You are an expert bilingual (Urdu and English) evaluator. Score one assistant answer to a user prompt from 1 (useless) to 10 (excellent). Judge, in this order of importance:\n" + CRITERIA +
          "An answer in the wrong language gets at most 3; an answer with a serious factual error gets at most 5. Ignore answer length except where it affects helpfulness.\n"
          'Return JSON: {"reasoning": "<at most 2 sentences>", "score": <integer 1-10>}')
SCHEMA = {"type": "json_schema", "json_schema": {"name": "score", "strict": True, "schema": {"type": "object", "additionalProperties": False, "required": ["reasoning", "score"],
          "properties": {"reasoning": {"type": "string"}, "score": {"type": "integer", "minimum": 1, "maximum": 10}}}}}

ap = argparse.ArgumentParser(); ap.add_argument("--tags", nargs="+", required=True); ap.add_argument("--url", required=True); ap.add_argument("--judge-model", default="openai/gpt-oss-20b"); ap.add_argument("--par", type=int, default=4)
a = ap.parse_args()


def ask(r):
    body = {"model": a.judge_model, "temperature": 0, "max_completion_tokens": 1024, "reasoning_effort": "low", "response_format": SCHEMA,
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": f"[User prompt]\n{r['prompt']}\n\n[Answer]\n{r['answer'][:2500]}"}]}
    for _ in range(3):
        try:
            v = json.loads(requests.post(a.url, json=body, timeout=900).json()["choices"][0]["message"]["content"]); return {"id": r["id"], "lang": r["lang"], "category": r["category"], **v}
        except Exception as e: err = e
    return {"id": r["id"], "lang": r["lang"], "category": r["category"], "score": None, "reasoning": f"FAILED {err}"}


OUT = os.path.join(ROOT, "results", "judge", f"scores__{a.judge_model.split('/')[-1]}.json")
out = json.load(open(OUT, encoding="utf-8")) if os.path.exists(OUT) else {"judge": a.judge_model}      # models can be added later
for t in a.tags:
    with ThreadPoolExecutor(a.par) as ex: rows = list(ex.map(ask, load_answers(t).values()))
    ok, s = [r for r in rows if r["score"] is not None], {}
    for name, sel in (("all", ok), ("ur", [r for r in ok if r["lang"] == "ur"]), ("en", [r for r in ok if r["lang"] == "en"])):
        v = np.array([r["score"] for r in sel], float); b = v[np.random.default_rng(0).integers(0, len(v), (5000, len(v)))].mean(1)
        s[name] = {"n": len(v), "mean": round(v.mean(), 2), "ci95": [round(x, 2) for x in np.percentile(b, [2.5, 97.5]).tolist()]}
    out[t] = {**s, "failed": len(rows) - len(ok), "rows": rows}; print(t, s, "failed", len(rows) - len(ok), flush=True)
json.dump(out, open(OUT, "w"), ensure_ascii=False, indent=1)
