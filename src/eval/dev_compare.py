"""Choices during the development of the final model (docs/decisions.md D18), made on held-out teacher prompts, never on the 64 judge prompts.

  python src/eval/dev_compare.py prompts --data data/sft_v3p            # draw the development prompts once; build_sft_v3.py keeps them out of the training set
  python src/eval/dev_compare.py prompts_en                            # 40 English ones from the SmolTalk *test* splits (D19); use with DEV_PROMPTS=data/dev_prompts_en.jsonl
  python src/eval/dev_compare.py gen --model <folder or id> --tag T     # answers of one model (greedy, as in the evaluation; --penalty for other decoding)
  python src/eval/dev_compare.py judge --pairs X:Y --port 8001          # pairwise judge in both orders: the teacher model on a local llama.cpp server
  python src/eval/dev_compare.py show --pairs X:Y --n 6 --source chat   # read the answers side by side

The teacher wrote the training data, so as a judge it favours its own style: these numbers only compare our own variants. The reported results use another judge (judge.py).
"""
import argparse, json, os, random, sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE)); sys.path.insert(0, HERE)
PROMPTS, OUT = os.environ.get("DEV_PROMPTS", os.path.join(ROOT, "data", "dev_prompts.jsonl")), os.path.join(ROOT, "results", "dev")
PLAN = {"teacher-chat": 60, "teacher-core": 16, "teacher-wikiqa": 6, "teacher-openbook": 6, "teacher-summ": 8, "teacher-trans": 12}
read = lambda p: [json.loads(l) for l in open(p, encoding="utf-8")]


def prompts(a):
    by = defaultdict(list)
    for s in ("val", "train"):
        for r in read(os.path.join(ROOT, a.data, f"sft_{s}.jsonl")):
            if r["source"] in PLAN and len(r["messages"][-2]["content"].split()) < 330: by[r["source"]].append(r)
    rng, rows = random.Random(1), []
    for s, n in PLAN.items():
        for r in rng.sample(by[s], min(n, len(by[s]))):
            rows.append({"id": f"{s[8:]}-{len(rows):03d}", "source": s[8:], "prompt": r["messages"][-2]["content"], "reference": r["messages"][-1]["content"]})
    with open(PROMPTS, "w", encoding="utf-8") as f: f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    print(len(rows), dict(Counter(r["source"] for r in rows)))


def prompts_en(a):
    """English development prompts (docs/decisions.md D19), so that choices are measured in English too. They come from the SmolTalk test splits;
    the training data uses only the train splits. The summary task keeps its instruction (the system message) at the start of the prompt."""
    from datasets import load_dataset
    rng, rows = random.Random(2), []
    for cfg, n in (("smol-magpie-ultra", 28), ("smol-summarize", 12)):
        ok = []
        for r in load_dataset("HuggingFaceTB/smoltalk", cfg, split="test"):
            if sum(len(m["content"]) for m in r["messages"]) > 4000: continue         # the length limit of the training rows
            sysm = " ".join(m["content"] for m in r["messages"] if m["role"] == "system")
            m = [x for x in r["messages"] if x["role"] in ("user", "assistant")]
            if len(m) >= 2 and m[0]["role"] == "user" and m[1]["role"] == "assistant" and 5 <= len(m[0]["content"].split()) < 330:
                ok.append(((sysm + "\n\n" if sysm else "") + m[0]["content"], m[1]["content"]))
        for p, ref in rng.sample(ok, n):
            rows.append({"id": f"en-{cfg.split('-')[-1]}-{len(rows):03d}", "source": "en-" + cfg.split("-")[-1], "prompt": p, "reference": ref})
    path = os.path.join(ROOT, "data", "dev_prompts_en.jsonl")
    with open(path, "w", encoding="utf-8") as f: f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    print(len(rows), dict(Counter(r["source"] for r in rows)), "->", path)


def gen(a):
    import torch
    from transformers import LogitsProcessorList, RepetitionPenaltyLogitsProcessor
    from gen_utils import chat_prompt, load, save_jsonl
    tok, model, dev = load(a.model); stop = [151645, 151643]; P = read(PROMPTS); out = [None] * len(P)
    order = sorted(range(len(P)), key=lambda i: len(P[i]["prompt"]))
    for i in range(0, len(P), 24):
        b = order[i:i + 24]; enc = tok([chat_prompt(tok, P[j]["prompt"]) for j in b], return_tensors="pt", padding=True, add_special_tokens=False).to(dev); n = enc["input_ids"].shape[1]
        kw = dict(logits_processor=LogitsProcessorList([RepetitionPenaltyLogitsProcessor(a.penalty, prompt_ignore_length=n)])) if a.penalty != 1 else {}
        with torch.no_grad(): g = model.generate(**enc, max_new_tokens=a.max_new, do_sample=False, eos_token_id=stop, pad_token_id=151643, **kw)[:, n:]
        for j, r in zip(b, g): out[j] = {**P[j], "answer": tok.decode(r, skip_special_tokens=True).strip(), "cut": not any(t in stop for t in r.tolist())}
    save_jsonl(os.path.join(OUT, a.tag + ".jsonl"), out)
    print(a.tag, "| at the length limit:", sum(r["cut"] for r in out), "of", len(out), "| mean words:", round(sum(len(r["answer"].split()) for r in out) / len(out), 1))


def judge(a):
    import requests
    from judge import RUBRIC, SCHEMA, combine, user_msg
    def ask(x, y):
        body = {"temperature": 0, "max_tokens": 400, "response_format": SCHEMA, "chat_template_kwargs": {"enable_thinking": False},
                "messages": [{"role": "system", "content": RUBRIC}, {"role": "user", "content": user_msg(x["prompt"], x["answer"], y["answer"], 2500)}]}
        for _ in range(3):
            try: return json.loads(requests.post(f"http://127.0.0.1:{a.port}/v1/chat/completions", json=body, timeout=600).json()["choices"][0]["message"]["content"])
            except Exception as e: err = e
        return {"winner": "tie", "reasoning": f"FAILED {err}"}
    for pair in a.pairs:
        x, y = (read(os.path.join(OUT, t + ".jsonl")) if t != "teacher" else [{**r, "answer": r["reference"]} for r in read(PROMPTS)] for t in pair.split(":"))
        with ThreadPoolExecutor(a.par) as ex: v = list(ex.map(lambda t: ask(*t), [p for r, s in zip(x, y) for p in ((r, s), (s, r))]))
        print("failed requests:", sum(r["reasoning"].startswith("FAILED") for r in v), next((r["reasoning"][:200] for r in v if r["reasoning"].startswith("FAILED")), ""))
        rows = [{"id": r["id"], "source": r["source"], "outcome": combine(v[2 * i]["winner"], v[2 * i + 1]["winner"])[0], "why": v[2 * i]["reasoning"]} for i, r in enumerate(x)]
        json.dump(rows, open(os.path.join(OUT, pair.replace(":", "__vs__") + ".json"), "w"), ensure_ascii=False, indent=1)
        for s in ["all"] + sorted({r["source"] for r in rows}):
            c = Counter(r["outcome"] for r in rows if s in ("all", r["source"])); n = sum(c.values())
            print(f"{pair:40s} {s:9s} win {c['win']:3d}  tie {c['tie']:3d}  loss {c['loss']:3d}  score {(c['win'] + c['tie'] / 2) / n:.2f}", flush=True)


def show(a):
    for pair in a.pairs:
        x, y = (read(os.path.join(OUT, t + ".jsonl")) for t in pair.split(":")); p = os.path.join(OUT, pair.replace(":", "__vs__") + ".json")
        v = {r["id"]: r["outcome"] for r in json.load(open(p))} if os.path.exists(p) else {}
        k = [i for i, r in enumerate(x) if a.source in ("", r["source"])]
        for i in k[a.skip:a.skip + a.n]:
            print(f"#### {x[i]['id']} {v.get(x[i]['id'], '')}\nQ: {x[i]['prompt'][-400:]}\n[{pair.split(':')[0]}] {x[i]['answer'][:a.chars]}\n[{pair.split(':')[1]}] {y[i]['answer'][:a.chars]}\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("what", choices=["prompts", "prompts_en", "gen", "judge", "show"]); ap.add_argument("--data", default="data/sft_v3p"); ap.add_argument("--model"); ap.add_argument("--tag")
    ap.add_argument("--penalty", type=float, default=1.0); ap.add_argument("--max-new", type=int, default=320); ap.add_argument("--pairs", nargs="*", default=[]); ap.add_argument("--port", type=int, default=8001)
    ap.add_argument("--par", type=int, default=3, help="requests at once; they share the server's cache"); ap.add_argument("--n", type=int, default=6); ap.add_argument("--skip", type=int, default=0); ap.add_argument("--chars", type=int, default=700); ap.add_argument("--source", default="")
    a = ap.parse_args(); globals()[a.what](a)
