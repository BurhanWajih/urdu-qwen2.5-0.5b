"""Offline test of judge.py: order-combining rule, resumability, summary. No API calls (Groq is stubbed)."""
import json, os, shutil, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src", "eval"))
import judge

assert judge.combine("A", "B") == ("win", True)     # X won as A and as B
assert judge.combine("A", "A") == ("tie", False)    # position bias: always picks A -> tie, inconsistent
assert judge.combine("tie", "B") == ("win", False)
assert judge.combine("B", "A") == ("loss", True)

root = tempfile.mkdtemp()
judge.ROOT, judge.CACHE = root, os.path.join(root, "results", "judge", "cache.jsonl")
for tag, ans in [("x", "اچھا جواب"), ("y", "bad")]:
    os.makedirs(f"{root}/results/eval/{tag}")
    with open(f"{root}/results/eval/{tag}/judge_answers.jsonl", "w") as f:
        for i in range(6):
            f.write(json.dumps({"id": f"p{i}", "lang": "ur" if i < 3 else "en", "category": "qa",
                                "prompt": "سوال", "answer": ans}, ensure_ascii=False) + "\n")
calls = []
class Stub:
    def __init__(self, *a): self.tokens_used = 0
    def judge(self, content):
        calls.append(content)
        a = content.split("[Answer A]\n")[1].split("\n\n[Answer B]")[0]
        return {"winner": "A" if a == "اچھا جواب" else "B", "reasoning": "stub"}, {"total_tokens": 10}
judge.Groq, judge.api_key = Stub, lambda: "k"
sys.argv = ["judge.py", "--pairs", "x:y", "--min-interval", "0", "--max-calls", "5"]
judge.main()                                        # stops after 5 calls -> only 2 prompts complete
assert len(calls) == 5
sys.argv = ["judge.py", "--pairs", "x:y", "--min-interval", "0"]
judge.main()                                        # resumes: 7 more calls, none repeated
assert len(calls) == 12, len(calls)
res = json.load(open(f"{root}/results/judge/x__vs__y.json"))
assert res["all"]["win"] == 6 and res["position_inconsistency"] == 0.0, res["all"]
print("judge tests OK:", res["all"])
shutil.rmtree(root)
