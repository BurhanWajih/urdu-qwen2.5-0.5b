"""Log-likelihood benchmarks through lm-evaluation-harness, saved per sample.

Urdu:    belebele_urd_Arab (reading comprehension, 4-way, 5-shot), xnli_ur (NLI, 3-way, 0-shot)
English: hellaswag (10-shot), arc_challenge (25-shot), mmlu (5-shot)  -> the forgetting check

Shots are those stated in the Qwen2.5 technical report (Sec. 5.1), so Base numbers can be compared with
the published ones (Phase 0 step 3, docs/reproduction.md).

Usage:
  python src/eval/harness.py --model Qwen/Qwen2.5-0.5B --out results/eval/base
  python src/eval/harness.py --model ... --suite urdu --limit 200     # quick check
"""
import argparse
import json
import os

import torch

SUITES = {
    "urdu": [("belebele_urd_Arab", 5), ("xnli_ur", 0)],
    "english": [("hellaswag", 10), ("arc_challenge", 25), ("mmlu", 5)],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--suite", choices=["urdu", "english", "all"], default="all")
    ap.add_argument("--tasks", default="", help="only these tasks of the suite, e.g. arc_challenge,mmlu; the summary is then harness_<tasks>_summary.json")
    ap.add_argument("--limit", type=int, default=None, help="examples per task (quick runs only)")
    ap.add_argument("--batch-size", default="auto")
    args = ap.parse_args()

    import lm_eval
    dtype = "bfloat16" if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8 else "float16"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tasks = SUITES["urdu"] + SUITES["english"] if args.suite == "all" else SUITES[args.suite]
    if args.tasks:
        tasks = [t for t in tasks if t[0] in args.tasks.split(",")]
    os.makedirs(args.out, exist_ok=True)
    summary = {"model": args.model, "limit": args.limit}
    for task, shots in tasks:
        r = lm_eval.simple_evaluate(model="hf", model_args=f"pretrained={args.model},dtype={dtype}",
                                    tasks=[task], num_fewshot=shots, batch_size=args.batch_size,
                                    device=device, limit=args.limit, log_samples=True, random_seed=0,
                                    numpy_random_seed=0, torch_random_seed=0, fewshot_random_seed=0)
        metrics = r["results"][task]
        summary[task] = {"shots": shots, **{k: v for k, v in metrics.items() if isinstance(v, (int, float))}}
        # A group task (mmlu) logs samples under its subtasks (mmlu_abstract_algebra, ...), so keep every key;
        # doc_id restarts in each subtask, so (task, doc_id) is the sample's identity.
        n = 0
        with open(os.path.join(args.out, f"harness_{task}_samples.jsonl"), "w", encoding="utf-8") as f:
            for sub, rows in sorted(r.get("samples", {}).items()):
                for s in rows:
                    f.write(json.dumps({"task": sub, "doc_id": s["doc_id"], "target": str(s.get("target")),
                                        "acc": s.get("acc"), "acc_norm": s.get("acc_norm")}) + "\n")
                    n += 1
        if n == 0:
            raise RuntimeError(f"{task}: lm-eval returned no per-sample results")
        print(task, summary[task], f"({n} samples logged)", flush=True)
    with open(os.path.join(args.out, f"harness_{args.tasks.replace(',', '+') or args.suite}_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
