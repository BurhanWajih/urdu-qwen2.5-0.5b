"""Pairwise LLM-as-a-judge on Groq's free tier (default judge: openai/gpt-oss-120b, not Qwen-family).

For every prompt, answers of model X and model Y are judged twice, once in each order (X as A, then X as B),
to cancel position bias. Per prompt: X wins if it wins both orders, or wins one and ties the other;
loses symmetrically; anything else (including the two orders disagreeing) is a tie. The share of prompts
where the two orders disagree is reported as the judge's position inconsistency.

Free-tier budget: the binding limit is tokens per day (~200K for gpt-oss-120b at the time of writing),
i.e. roughly 100-130 judgments/day, so one pair of models (64 prompts x 2 orders) takes about a day.
The script is therefore RESUMABLE: every verdict is appended to results/judge/cache.jsonl and never
requested twice. It reads Groq's x-ratelimit-* headers, sleeps on 429 (retry-after), and stops cleanly
when the daily quota is exhausted; run it again the next day and it continues.

API key: environment variable GROQ_API_KEY, or a line GROQ_API_KEY=... in the repo's .env (gitignored).
Usage:
  python src/eval/judge.py --pairs sft_cpt_s42:sft_base_s42 sft_cpt_s42:instruct
  python src/eval/judge.py --summary-only --pairs ...      # recompute tables from the cache, no API calls
  python src/eval/judge.py --dry-run --pairs ...           # print the first judge prompt, no API calls
A second judge without a quota, an open model on a local OpenAI-compatible server (llama.cpp):
  python src/eval/judge.py --pairs x:y --url http://127.0.0.1:8001/v1/chat/completions --judge-model openai/gpt-oss-20b --par 4     -> results/judge/<x>__vs__<y>__gpt-oss-20b.json
"""
import argparse
import hashlib
import json
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from threading import Lock

import numpy as np
import requests

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ROUND = os.environ.get("JUDGE_ROUND", "")       # "_r3": read results/eval_r3 and write results/judge_r3 (docs/decisions.md D20)
URL = "https://api.groq.com/openai/v1/chat/completions"
CACHE = os.path.join(ROOT, "results", "judge" + ROUND, "cache.jsonl")
MAIN_JUDGE = "openai/gpt-oss-120b"

RUBRIC = """You are an expert bilingual (Urdu and English) evaluator. Compare two assistant answers to the
same user prompt and decide which is better. Judge, in this order of importance:
1. Language: the answer must be in the language the user expects (Urdu prompt -> Urdu answer in Urdu script;
   English prompt -> English answer; translation prompts -> the target language). Wrong language,
   Roman-Urdu, or unnecessary code-switching is a serious fault.
2. Correctness: factual accuracy, no hallucinated facts, faithful summaries and translations.
3. Helpfulness: actually does what was asked, complete but not padded.
4. Fluency: natural, grammatical Urdu/English (not literal translationese).
Ignore answer length except where it affects helpfulness. Do not favour an answer for its position.
If both are equally good or equally bad, answer "tie".
Return JSON: {"reasoning": "<at most 3 sentences>", "winner": "A" | "B" | "tie"}"""

SCHEMA = {"type": "json_schema", "json_schema": {"name": "verdict", "strict": True, "schema": {
    "type": "object", "additionalProperties": False, "required": ["reasoning", "winner"],
    "properties": {"reasoning": {"type": "string"}, "winner": {"type": "string", "enum": ["A", "B", "tie"]}}}}}


def api_key():
    if os.environ.get("GROQ_API_KEY"):
        return os.environ["GROQ_API_KEY"]
    env = os.path.join(ROOT, ".env")
    if os.path.exists(env):
        for line in open(env):
            if line.strip().startswith("GROQ_API_KEY="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    sys.exit("Set GROQ_API_KEY (environment or .env in the repo root). Never commit it.")


def load_answers(tag):
    path = os.path.join(ROOT, "results", "eval" + ROUND, tag, "judge_answers.jsonl")
    return {r["id"]: r for r in (json.loads(l) for l in open(path, encoding="utf-8"))}


def user_msg(prompt, a, b, max_chars):
    clip = lambda s: s if len(s) <= max_chars else s[:max_chars] + " [...truncated]"
    return f"[User prompt]\n{prompt}\n\n[Answer A]\n{clip(a)}\n\n[Answer B]\n{clip(b)}"


def key_of(judge, pid, a_tag, b_tag, a_text, b_text):
    h = hashlib.sha1((a_text + "\x00" + b_text).encode("utf-8")).hexdigest()[:12]
    return f"{judge}|{pid}|{a_tag}|{b_tag}|{h}"   # answer hash: regenerated answers are re-judged


class QuotaExhausted(Exception):
    pass


class Groq:
    def __init__(self, model, key, min_interval, url=URL):
        self.model, self.key, self.min_interval, self.url = model, key, min_interval, url
        self.last, self.use_schema, self.use_effort = 0.0, True, True
        self.tokens_used = 0

    def judge(self, content):
        body = {"model": self.model, "temperature": 0, "max_completion_tokens": 1024,
                "messages": [{"role": "system", "content": RUBRIC}, {"role": "user", "content": content}]}
        body["response_format"] = SCHEMA if self.use_schema else {"type": "json_object"}
        if self.use_effort:
            body["reasoning_effort"] = "low"          # gpt-oss: fewer hidden reasoning tokens -> more judgments/day
        for attempt in range(8):
            wait = self.min_interval - (time.time() - self.last)
            if wait > 0:
                time.sleep(wait)
            self.last = time.time()
            r = requests.post(self.url, headers={"Authorization": f"Bearer {self.key}"}, json=body, timeout=120 if self.url == URL else 900)
            if r.status_code == 429:
                retry = float(r.headers.get("retry-after", 30))
                if retry > 600 or "per day" in r.text.lower() or "tokens per day" in r.text.lower():
                    raise QuotaExhausted(r.text[:300])
                print(f"  429: sleeping {retry:.0f}s", flush=True)
                time.sleep(retry + 1)
                continue
            if r.status_code == 400 and ("reasoning_effort" in r.text) and self.use_effort:
                self.use_effort = False
                body.pop("reasoning_effort")
                continue
            if r.status_code == 400 and ("response_format" in r.text or "json_schema" in r.text) and self.use_schema:
                self.use_schema = False
                body["response_format"] = {"type": "json_object"}
                continue
            if r.status_code >= 500:
                time.sleep(5 * (attempt + 1))
                continue
            r.raise_for_status()
            data = r.json()
            self.tokens_used += data.get("usage", {}).get("total_tokens", 0)
            remaining = r.headers.get("x-ratelimit-remaining-tokens")
            if remaining is not None and int(float(remaining)) < 2500:   # per-minute token budget almost spent
                time.sleep(15)
            text = data["choices"][0]["message"]["content"]
            try:
                v = json.loads(text)
            except json.JSONDecodeError:
                m = re.search(r'"winner"\s*:\s*"(A|B|tie)"', text)
                v = {"reasoning": text[:300], "winner": m.group(1) if m else "invalid"}
            if v.get("winner") not in ("A", "B", "tie"):
                v["winner"] = "invalid"
            return v, data.get("usage", {})
        raise RuntimeError("Groq request failed repeatedly")


def prefill(client, pairs, cache, judge, max_chars, par):
    """Judge everything that is missing with several requests at once (for a local server, which has no quota)."""
    todo, lock = [], Lock()
    for pair in pairs:
        x, y = pair.split(":")
        ax, ay = load_answers(x), load_answers(y)
        for pid in sorted(set(ax) & set(ay)):
            for a_tag, b_tag, a, b in [(x, y, ax[pid]["answer"], ay[pid]["answer"]), (y, x, ay[pid]["answer"], ax[pid]["answer"])]:
                k = key_of(judge, pid, a_tag, b_tag, a, b)
                if k not in cache:
                    todo.append((k, pid, a_tag, b_tag, user_msg(ax[pid]["prompt"], a, b, max_chars)))

    def one(t):
        k, pid, a_tag, b_tag, content = t
        v, usage = client.judge(content)
        with lock:
            cache[k] = {"key": k, "judge": judge, "id": pid, "A": a_tag, "B": b_tag, "winner": v["winner"], "reasoning": v.get("reasoning", ""),
                        "usage": usage, "time": time.strftime("%Y-%m-%d %H:%M:%S")}
            with open(CACHE, "a", encoding="utf-8") as f:
                f.write(json.dumps(cache[k], ensure_ascii=False) + "\n")
    with ThreadPoolExecutor(par) as ex:
        for i, _ in enumerate(ex.map(one, todo), 1):
            if i % 32 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)} judged", flush=True)


def combine(v1, v2):
    """v1: X shown as A; v2: X shown as B. Return X's outcome and whether the two orders agree."""
    x1 = {"A": 1, "B": -1, "tie": 0}.get(v1, 0)
    x2 = {"B": 1, "A": -1, "tie": 0}.get(v2, 0)
    s = x1 + x2
    return ("win" if s > 0 else "loss" if s < 0 else "tie"), (x1 == x2)


def bootstrap(outcomes, iters=5000, seed=0):
    """95% CI of (win rate + 0.5 * tie rate) over prompts."""
    if not outcomes:
        return None
    sc = np.array([{"win": 1.0, "tie": 0.5, "loss": 0.0}[o] for o in outcomes])
    rng = np.random.default_rng(seed)
    samples = sc[rng.integers(0, len(sc), size=(iters, len(sc)))].mean(1)
    return [round(float(np.percentile(samples, 2.5)), 3), round(float(np.percentile(samples, 97.5)), 3)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", nargs="+", required=True, help="X:Y tags (results/eval/<tag>/judge_answers.jsonl)")
    ap.add_argument("--judge-model", default=MAIN_JUDGE)
    ap.add_argument("--url", default=URL, help="chat-completions address of a local server")
    ap.add_argument("--par", type=int, default=4, help="requests at once, local server only")
    ap.add_argument("--min-interval", type=float, default=2.5, help="seconds between requests (30 RPM -> 2s)")
    ap.add_argument("--max-answer-chars", type=int, default=2500)
    ap.add_argument("--max-calls", type=int, default=0, help="stop after this many API calls (0 = no limit)")
    ap.add_argument("--interleave", action="store_true", help="judge prompt 01 of every language and task, then 02, ...: a run cut short stays balanced")
    ap.add_argument("--summary-only", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    cache = {}
    if os.path.exists(CACHE):
        for l in open(CACHE, encoding="utf-8"):
            d = json.loads(l)
            cache[d["key"]] = d
    local = args.url != URL
    client = None if (args.summary_only or args.dry_run) else Groq(args.judge_model, "local" if local else api_key(), 0 if local else args.min_interval, args.url)
    if client and local:
        prefill(client, args.pairs, cache, args.judge_model, args.max_answer_chars, args.par)
    calls, stopped = 0, None

    results = {}
    for pair in args.pairs:
        x, y = pair.split(":")
        ax, ay = load_answers(x), load_answers(y)
        ids = sorted(set(ax) & set(ay))
        if args.interleave:
            ids.sort(key=lambda i: (i.rsplit("-", 1)[1], i))
        rows = []
        for pid in ids:
            px, py = ax[pid], ay[pid]
            verdicts = []
            for a_tag, b_tag, a, b in [(x, y, px["answer"], py["answer"]), (y, x, py["answer"], px["answer"])]:
                k = key_of(args.judge_model, pid, a_tag, b_tag, a, b)
                if k not in cache:
                    content = user_msg(px["prompt"], a, b, args.max_answer_chars)
                    if args.dry_run:
                        print(RUBRIC, "\n\n", content)
                        return
                    if client is None or stopped or (args.max_calls and calls >= args.max_calls):
                        verdicts.append(None)
                        continue
                    try:
                        v, usage = client.judge(content)
                    except QuotaExhausted as e:
                        stopped = f"daily quota exhausted: {e}"
                        print(f"[stop] {stopped}", flush=True)
                        verdicts.append(None)
                        continue
                    calls += 1
                    cache[k] = {"key": k, "judge": args.judge_model, "id": pid, "A": a_tag, "B": b_tag,
                                "winner": v["winner"], "reasoning": v.get("reasoning", ""), "usage": usage,
                                "time": time.strftime("%Y-%m-%d %H:%M:%S")}
                    with open(CACHE, "a", encoding="utf-8") as f:
                        f.write(json.dumps(cache[k], ensure_ascii=False) + "\n")
                    if calls % 10 == 0:
                        print(f"  {calls} calls, {client.tokens_used:,} tokens this run", flush=True)
                verdicts.append(cache[k]["winner"])
            if None in verdicts:
                continue
            outcome, agree = combine(*verdicts)
            rows.append({"id": pid, "lang": px["lang"], "category": px["category"], "outcome": outcome,
                         "orders_agree": agree, "v_x_first": verdicts[0], "v_x_second": verdicts[1]})
        rows.sort(key=lambda r: r["id"])
        res = {"x": x, "y": y, "judged_prompts": len(rows), "total_prompts": len(ids)}
        for name, sel in [("all", rows)] + [(f"lang={l}", [r for r in rows if r["lang"] == l]) for l in ("ur", "en")] + \
                [(f"cat={c}", [r for r in rows if r["category"] == c]) for c in sorted({r["category"] for r in rows})]:
            c = Counter(r["outcome"] for r in sel)
            n = len(sel)
            if n:
                res[name] = {"n": n, "win": c["win"], "tie": c["tie"], "loss": c["loss"],
                             "score": round((c["win"] + 0.5 * c["tie"]) / n, 3),
                             "score_95ci": bootstrap([r["outcome"] for r in sel])}
        res["position_inconsistency"] = round(sum(not r["orders_agree"] for r in rows) / max(1, len(rows)), 3)
        res["invalid_verdicts"] = sum(r["v_x_first"] == "invalid" or r["v_x_second"] == "invalid" for r in rows)
        results[pair] = res
        other = "" if args.judge_model == MAIN_JUDGE else "__" + args.judge_model.split("/")[-1]
        res["judge"] = args.judge_model
        out = os.path.join(ROOT, "results", "judge" + ROUND, f"{x}__vs__{y}{other}.json")
        json.dump(res | {"rows": rows}, open(out, "w"), indent=1, ensure_ascii=False)
        print(f"{x} vs {y}: {res.get('all')}  judged {len(rows)}/{len(ids)}  "
              f"position-inconsistency {res['position_inconsistency']}", flush=True)
    if stopped:
        print("Quota reached; run the same command again later to continue (verdicts so far are cached).")


if __name__ == "__main__":
    main()
