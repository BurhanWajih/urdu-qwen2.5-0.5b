"""Failure counts on the outputs that the other evaluation scripts saved (docs/decisions.md D20): the same rules for every model, no human or LLM judgment.

  wrong language   the answer is not in the expected language (lang_id.classify); for translations the expected language is the target language
  code-switching   an answer that should be Urdu has two or more Latin-script words, any Devanagari, or a sentence of 5+ words that fastText calls Persian (p >= 0.5)
  loop             under 60% distinct 4-word sequences in an answer of 30 or more words
  cut-off          generation stopped at the token limit
  wrong facts      results/facts/<tag>.json, all 60 test questions and the 36 without a near-copy in the SFT data

Sets: 64 judge prompts, FLORES in both directions, XL-Sum, fact questions, 24 two-turn probes (data/eval/two_turn_probes.jsonl; only the second answer is scored).
Counts come with Wilson 95% intervals. The human references of FLORES and XL-Sum are scored too: what the rules flag there is their false-alarm rate.

Usage: python src/eval/failures.py probes --model <folder or id> --tag T [--mode chat]     answers to the two-turn probes -> results/eval/T/probes.jsonl
       python src/eval/failures.py count --tags base instruct d18 final                    -> results/failures.json
"""
import argparse, json, math, os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE)); sys.path.insert(0, HERE)
import lang_id                                                          # noqa: E402
from judge_answers import LANG_NAME, expected_lang                      # noqa: E402

PROBES = os.path.join(ROOT, "data", "eval", "two_turn_probes.jsonl")
read = lambda p: [json.loads(l) for l in open(p, encoding="utf-8")]


def wilson(k, n, z=1.96):
    if not n: return [None, None]
    p, d = k / n, 1 + z * z / n
    m, w = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0, m - w), 3), round(min(1, m + w), 3)]


def loops(t):
    w = t.split(); g = [tuple(w[i:i + 4]) for i in range(len(w) - 3)]
    return len(w) >= 30 and len(set(g)) < .6 * len(g)


def switched(t):
    if len(re.findall(r"[A-Za-z]{2,}", t)) >= 2 or re.search(r"[\u0900-\u097F]", t): return True
    for s in re.split(r"[۔؟!?\n]+", t):
        if len(s.split()) >= 5:
            lab, p = lang_id._ft().predict(s.strip(), k=1)
            if lab and lab[0] == "__label__fa" and p[0] >= .5: return True
    return False


def score(rows):
    """rows: (answer, expected language 'ur'/'en', cut at the token limit or None if not saved per row)"""
    n, ur = len(rows), [r for r in rows if r[1] == "ur"]
    c = {"wrong_language": (sum(lang_id.classify(a) != LANG_NAME[l] for a, l, _ in rows), n), "loop": (sum(loops(a) for a, _, _ in rows), n)}
    if ur: c["code_switching"] = (sum(switched(a) for a, _, _ in ur), len(ur))
    if all(k is not None for *_, k in rows): c["cut_off"] = (sum(k for *_, k in rows), n)
    return {k: {"n": n_, "count": int(v), "rate": round(v / n_, 3), "ci95": wilson(v, n_)} for k, (v, n_) in c.items()}


def probes(a):
    from gen_utils import SYSTEM, generate, load, save_jsonl
    tok, model, dev = load(a.model); P = read(PROBES); talk = [[{"role": "system", "content": SYSTEM}] for _ in P]
    for turn in ("turn1", "turn2"):
        for t, p in zip(talk, P): t.append({"role": "user", "content": p[turn]})
        outs = generate(tok, model, dev, [tok.apply_chat_template(t, tokenize=False, add_generation_prompt=True) for t in talk], "chat", max_new_tokens=320, batch_size=8)
        for t, p, o in zip(talk, P, outs): t.append({"role": "assistant", "content": o["output"]}); p["answer_" + turn], p["cut_" + turn] = o["output"], o["hit_max_tokens"]
    save_jsonl(os.path.join(ROOT, "results", "eval", a.tag, "probes.jsonl"), P); print(a.tag, len(P), "probes")


def count(a):
    out, near = {}, set()
    p = os.path.join(ROOT, "results", "facts", "test_overlap_sft_v3.json")
    if os.path.exists(p):
        d = json.load(open(p, encoding="utf-8")); near = set(d["overlap"])
    for tag in a.tags:
        D, r = os.path.join(ROOT, "results", "eval", tag), {}
        f = lambda n: os.path.join(D, n)
        if os.path.exists(f("judge_answers.jsonl")):
            J = read(f("judge_answers.jsonl")); P = {x["id"]: x for x in read(os.path.join(ROOT, "data", "eval", "judge_prompts.jsonl"))}
            r["judge"] = score([(x["answer"], expected_lang(P[x["id"]]), x["hit_max_tokens"]) for x in J])
        for s, t in (("en", "ur"), ("ur", "en")):
            if os.path.exists(f(f"flores_{s}-{t}.jsonl")):
                F = read(f(f"flores_{s}-{t}.jsonl")); r[f"flores_{s}-{t}"] = score([(x["hyp"], t, None) for x in F]); out.setdefault("references", {})[f"flores_{s}-{t}"] = score([(x["ref"], t, None) for x in F])
                k = json.load(open(f("flores_summary.json")))[f"{s}-{t}"]["hit_max_tokens"]; r[f"flores_{s}-{t}"]["cut_off"] = {"n": len(F), "count": k, "rate": round(k / len(F), 3), "ci95": wilson(k, len(F))}
        if os.path.exists(f("xlsum_ur.jsonl")):
            X = read(f("xlsum_ur.jsonl")); r["xlsum"] = score([(x["hyp"], "ur", None) for x in X]); out.setdefault("references", {})["xlsum"] = score([(x["ref"], "ur", None) for x in X])
            k = json.load(open(f("xlsum_summary.json")))["hit_max_tokens"]; r["xlsum"]["cut_off"] = {"n": len(X), "count": k, "rate": round(k / len(X), 3), "ci95": wilson(k, len(X))}
        if os.path.exists(f("probes.jsonl")):
            Q = read(f("probes.jsonl")); r["probes"] = score([(x["answer_turn2"], x["lang2"], x["cut_turn2"]) for x in Q])
            r["probes_language_switch"] = score([(x["answer_turn2"], x["lang2"], x["cut_turn2"]) for x in Q if x["lang1"] != x["lang2"]])
        p = os.path.join(ROOT, "results", "facts", tag + ".json")
        if os.path.exists(p):
            T = json.load(open(p, encoding="utf-8"))["test"]["rows"]
            for name, rows in (("facts", T), ("facts_no_near_copy", [x for x in T if x["question"] not in near])):
                r[name] = {k: {"n": len(rows), "count": (w := sum(not x[c] for x in rows)), "rate": round(w / len(rows), 3), "ci95": wilson(w, len(rows))}
                           for k, c in (("wrong_from_memory", "memory_right"), ("wrong_with_lookup", "lookup_right")) if c in rows[0]}
        out[tag] = r
    json.dump(out, open(os.path.join(ROOT, "results", "failures.json"), "w"), indent=1)
    for tag, r in out.items():
        for s, v in r.items(): print(f"{tag:12s} {s:24s}", "  ".join(f"{k} {x['count']}/{x['n']}" for k, x in v.items()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("what", choices=["probes", "count"]); ap.add_argument("--model"); ap.add_argument("--tag"); ap.add_argument("--tags", nargs="*", default=[])
    a = ap.parse_args(); globals()[a.what](a)
