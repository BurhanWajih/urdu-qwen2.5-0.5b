"""FLORES-200 devtest en<->ur translation: chrF++ (sacrebleu) and, optionally, COMET.

Data: haoranxu/FLORES-200 (ungated mirror, 1,012 devtest pairs). It has no dev split, so the 3 fixed
pairs used as few-shot examples in base mode (indices 0-2) are excluded from scoring in BOTH modes,
leaving 1,009 scored pairs. Every hypothesis is saved for failure analysis.

Usage:
  python src/eval/flores.py --model Qwen/Qwen2.5-0.5B-Instruct --mode chat --out results/eval/instruct
  python src/eval/flores.py --model Qwen/Qwen2.5-0.5B --mode base --out results/eval/base --limit 200
  add --comet on a GPU (downloads Unbabel/wmt22-comet-da, ~2.3 GB)
"""
import argparse
import json
import os
import sys

import pandas as pd
import sacrebleu
from huggingface_hub import hf_hub_download

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gen_utils import chat_prompt, generate, load, save_jsonl  # noqa: E402
from lang_id import classify  # noqa: E402

N_SHOT = 3
NAMES = {"en": "English", "ur": "Urdu"}


def load_pairs():
    p = hf_hub_download("haoranxu/FLORES-200", "en-ur/test-00000-of-00001.parquet", repo_type="dataset")
    return [r["en-ur"] for r in pd.read_parquet(p).to_dict("records")]


def build_prompts(tok, pairs, src, tgt, mode):
    shots, test = pairs[:N_SHOT], pairs[N_SHOT:]
    prompts = []
    for p in test:
        if mode == "chat":
            prompts.append(chat_prompt(tok, f"Translate the following {NAMES[src]} text into {NAMES[tgt]}. "
                                            f"Reply with the translation only.\n\n{p[src]}"))
        else:
            demo = "".join(f"{NAMES[src]}: {s[src]}\n{NAMES[tgt]}: {s[tgt]}\n\n" for s in shots)
            prompts.append(f"{demo}{NAMES[src]}: {p[src]}\n{NAMES[tgt]}:")
    return test, prompts


_COMET = None


def load_comet():
    """Load wmt22-comet-da once. unbabel-comet 2.2.7's XLM-R encoder unpacks the model's tuple
    output as (last_hidden, pooler, hidden_states); transformers 5 drops the empty pooler, so it
    gets 2 values and crashes. Read the named outputs instead (works on transformers 4 and 5)."""
    global _COMET
    if _COMET is None:
        from comet import download_model, load_from_checkpoint
        from comet.encoders.xlmr import XLMREncoder

        def forward(self, input_ids, attention_mask, **kwargs):
            out = self.model(input_ids=input_ids, attention_mask=attention_mask,
                             output_hidden_states=True, return_dict=True)
            h = out.last_hidden_state
            return {"sentemb": h[:, 0, :], "wordemb": h, "all_layers": out.hidden_states,
                    "attention_mask": attention_mask}

        XLMREncoder.forward = forward
        _COMET = load_from_checkpoint(download_model("Unbabel/wmt22-comet-da"))
    return _COMET


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--mode", choices=["chat", "base"], required=True)
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--comet", action="store_true")
    args = ap.parse_args()

    tok, model, device = load(args.model)
    pairs = load_pairs()
    summary = {"model": args.model, "mode": args.mode}
    for src, tgt in [("en", "ur"), ("ur", "en")]:
        test, prompts = build_prompts(tok, pairs, src, tgt, args.mode)
        if args.limit:
            test, prompts = test[:args.limit], prompts[:args.limit]
        outs = generate(tok, model, device, prompts, args.mode, max_new_tokens=256, batch_size=args.batch_size)
        hyps = [o["output"].split("\n")[0].strip() for o in outs]
        refs = [p[tgt] for p in test]
        chrf = sacrebleu.corpus_chrf(hyps, [refs], word_order=2).score      # chrF++
        bleu = sacrebleu.corpus_bleu(hyps, [refs], tokenize="flores200" if tgt == "ur" else "13a").score
        target_lang = {"ur": "urdu", "en": "english"}[tgt]
        right_lang = sum(classify(h) == target_lang for h in hyps) / len(hyps)
        res = {"n": len(hyps), "chrf++": round(chrf, 2), "spbleu_or_bleu": round(bleu, 2),
               "output_in_target_language": round(right_lang, 3),
               "hit_max_tokens": sum(o["hit_max_tokens"] for o in outs)}
        if args.comet:
            try:
                cm = load_comet()
                data = [{"src": p[src], "mt": h, "ref": r} for p, h, r in zip(test, hyps, refs)]
                res["comet22"] = round(cm.predict(data, batch_size=32, gpus=1).system_score, 4)
            except ImportError:
                print("[warn] unbabel-comet not installed: COMET skipped, chrF++ only", flush=True)
        summary[f"{src}-{tgt}"] = res
        save_jsonl(os.path.join(args.out, f"flores_{src}-{tgt}.jsonl"),
                   [{"src": p[src], "ref": r, "hyp": h, "raw": o["output"]}
                    for p, r, h, o in zip(test, refs, hyps, outs)])
        print(src, tgt, res, flush=True)
    with open(os.path.join(args.out, "flores_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
