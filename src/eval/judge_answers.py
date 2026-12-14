"""Generate one model's answers to the judge prompt set (data/eval/judge_prompts.jsonl) + language consistency.

Runs on the GPU box; the Groq judge (judge.py) then compares answer files pairwise from any machine.
Language consistency = the answer is in the expected language: the prompt's language, except translation
prompts, whose expected language is `answer_lang` (or the opposite of `lang` if not given).

Usage: python src/eval/judge_answers.py --model runs/sft_cpt_s42/final --tag sft_cpt_s42
       -> results/eval/<tag>/judge_answers.jsonl, judge_lang_consistency.json
"""
import argparse
import json
import os
import sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
from gen_utils import chat_prompt, generate, load, save_jsonl  # noqa: E402
from lang_id import classify  # noqa: E402

LANG_NAME = {"ur": "urdu", "en": "english"}


def expected_lang(p):
    if p.get("answer_lang"):
        return p["answer_lang"]
    if p["category"] == "translation":
        return "en" if p["lang"] == "ur" else "ur"
    return p["lang"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--prompts", default=os.path.join(ROOT, "data", "eval", "judge_prompts.jsonl"))
    ap.add_argument("--max-new-tokens", type=int, default=512)
    args = ap.parse_args()

    prompts = [json.loads(l) for l in open(args.prompts, encoding="utf-8")]
    tok, model, device = load(args.model)
    outs = generate(tok, model, device, [chat_prompt(tok, p["prompt"]) for p in prompts], "chat",
                    max_new_tokens=args.max_new_tokens, batch_size=8)
    rows, by = [], defaultdict(Counter)
    for p, o in zip(prompts, outs):
        got = classify(o["output"])
        ok = got == LANG_NAME[expected_lang(p)]
        rows.append({"id": p["id"], "lang": p["lang"], "category": p["category"], "prompt": p["prompt"],
                     "answer": o["output"], "hit_max_tokens": o["hit_max_tokens"], "answer_lang_detected": got,
                     "lang_consistent": ok})
        for key in ("all", f"lang={p['lang']}", f"cat={p['category']}"):
            by[key]["n"] += 1
            by[key]["consistent"] += ok
            by[key][f"detected_{got}"] += 1
    out_dir = os.path.join(ROOT, "results", "eval", args.tag)
    save_jsonl(os.path.join(out_dir, "judge_answers.jsonl"), rows)
    summary = {k: dict(v) | {"rate": round(v["consistent"] / v["n"], 3)} for k, v in by.items()}
    summary["non_terminating"] = sum(r["hit_max_tokens"] for r in rows)
    json.dump({"model": args.model, "tag": args.tag, **summary},
              open(os.path.join(out_dir, "judge_lang_consistency.json"), "w"), indent=1)
    print(json.dumps(summary["all"]), "non-terminating:", summary["non_terminating"])


if __name__ == "__main__":
    main()
