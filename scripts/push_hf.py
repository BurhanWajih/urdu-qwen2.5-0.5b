"""Upload trained models to the Hugging Face Hub (run on Kaggle, where the weights are; HF_TOKEN from Kaggle Secrets).
Each repo is created PRIVATE unless --public is given. Only the model folder and the model card are uploaded, never the corpus.
Usage: python scripts/push_hf.py --user <hf-username> --models runs/sft_cpt_s42/final:qwen2.5-0.5b-urdu-cpt-sft ... [--public] [--dry-run]
"""
import argparse, glob, json, os, shutil, tempfile

ALLOWED = {"config.json", "generation_config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja",
           "vocab.json", "merges.txt", "special_tokens_map.json", "added_tokens.json"}
ABOUT = {"cpt_full": "Qwen2.5-0.5B after continued pretraining on {mix}. A base model: it completes text and does not follow instructions.",
         "sft_base": "Qwen2.5-0.5B with supervised fine-tuning only (no Urdu pretraining). The control model of our Q2 experiment.",
         "sft_cpt": "Qwen2.5-0.5B after continued pretraining on {mix}, then supervised fine-tuning on 15,864 bilingual ChatML examples.",
         "sft_final": "Qwen2.5-0.5B after continued pretraining on 60M tokens ({mix}), then supervised fine-tuning on 26,452 bilingual ChatML examples. "
                      "The first final model of the project.",
         "sft_v3": "Qwen2.5-0.5B after two stages of continued pretraining (60M tokens at 70% Urdu, then 58M more tokens at 75% Urdu), "
                   "then supervised fine-tuning on 51,600 bilingual ChatML examples, most of them written in Urdu by an open teacher model. "
                   "The final model of the project, used in its demo."}

def card(path, repo, kind):
    share = "70% Urdu / 30% English" if ("ur70" in path or "cpt70" in path or kind in ("sft_final", "sft_v3")) else "50% Urdu / 50% English"
    scores = ""
    tag = path.split("/")[1]
    tag = {"cpt_full_ur50_10000000": "cpt_ur50", "cpt_full_ur70_10000000": "cpt_ur70", "cpt_full_ur70_60000000": "cpt_ur70_60M"}.get(tag, tag)
    f = {s: f"results/eval/{tag}/bpb_{s}.json" for s in ("urdu_heldout_news_clean", "english")}
    base = {s: f"results/eval/base/bpb_{s}.json" for s in f}
    if all(map(os.path.exists, [*f.values(), *base.values()])):
        v = {s: json.load(open(p)) for s, p in f.items()}
        b = {s: json.load(open(p)) for s, p in base.items()}
        scores = "\n## Held-out likelihood\n| | Base bits/byte | This model bits/byte | This model perplexity |\n|---|---|---|---|\n" + "".join(
            f"| {n} | {b[s]['bpb']:.3f} | {v[s]['bpb']:.3f} | {v[s]['token_ppl']:.2f} |\n"
            for s, n in (("urdu_heldout_news_clean", "Urdu (unseen 2026 news)"), ("english", "English (FineWeb-Edu)")))
    chat = "" if kind == "cpt_full" else f"""
## Use
```python
from transformers import AutoModelForCausalLM, AutoTokenizer
tok = AutoTokenizer.from_pretrained("{repo}"); model = AutoModelForCausalLM.from_pretrained("{repo}")
msgs = [{{"role": "system", "content": "You are a helpful assistant."}}, {{"role": "user", "content": "پاکستان کا قومی پھول کون سا ہے؟"}}]
ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True)
print(tok.decode(model.generate(**ids, max_new_tokens=200)[0][ids["input_ids"].shape[1]:], skip_special_tokens=True))
```
"""
    tokens = "60M" if kind == "sft_final" or "60000000" in path else "10M"
    if kind == "sft_v3": tokens = "about 118M"
    data = f"Pretraining text: Express News, Urdu Wikipedia, CC-100 Urdu and FineWeb-Edu ({tokens} tokens in total{' over two stages' if kind == 'sft_v3' else ''}). The corpus is not redistributed.\n" if kind != "sft_base" else ""
    if kind == "sft_v3":
        data += ("\nInstruction data (51,600 rows, about 70% Urdu): Urdu questions and answers, facts, summaries, translations, reading-comprehension items and conversations "
                 "written by Gemma 4 26B-A4B (Apache 2.0); sentence pairs translated by people (TED talks, Global Voices, Tatoeba), kept only when LaBSE similarity is at least 0.8; "
                 "XL-Sum Urdu train summaries (CC-BY-NC-SA-4.0); SmolTalk for English; 300 seed examples drafted by an LLM (Claude). Rows overlapping our test sets or "
                 "close to our judge prompts were removed. No machine-translated Alpaca, urdu-instruct or Aya rows.\n")
    elif kind != "cpt_full":
        data += ("\nInstruction data: large-traversaal/urdu-instruct (CC-BY-SA-4.0), Aya, XL-Sum Urdu (train split, CC-BY-NC-SA-4.0), SmolTalk, and 300 examples drafted "
                 "by an LLM (Claude). Most of the Urdu instruction data is synthetic.\n")
    if kind == "sft_final":
        data += ("\nAlso Telugu-LLM-Labs/urdu_alpaca_yahma_cleaned_filtered (Alpaca, machine-translated to Urdu; its page states no licence), used for "
                 "Urdu questions and for translation pairs. Refusal and template rows of urdu-instruct were removed.\n")
    english = "" if kind == "sft_base" else " Continued pretraining slightly reduced its English quality."
    if kind == "sft_v3": english = " Continued pretraining reduced its English quality: 0.98 bits per byte on English web text, against 0.83 for Qwen2.5-0.5B."
    return f"""---
base_model: Qwen/Qwen2.5-0.5B
language: [ur, en]
library_name: transformers
pipeline_tag: text-generation
---
# {repo.split('/')[-1]}

{ABOUT[kind].format(mix=share)} Made for a university course project (CS 417).
{scores}{chat}
## Training data
{data}
## Limitations
A 0.5B research model trained with one seed. It states wrong facts confidently and may mix languages or fail to stop. Do not rely on it for
medical, legal, religious or other important questions.{english}
"""

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", required=True)
    ap.add_argument("--models", nargs="+", required=True, help="<local folder>:<repo name>")
    ap.add_argument("--public", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    for m in a.models:
        path, name = m.rsplit(":", 1)
        path = path.rstrip("/")
        kind = next(k for k in ("cpt_full", "sft_base", "sft_cpt", "sft_final", "sft_v3") if path.split("/")[1].startswith(k))
        assert os.path.exists(f"{path}/config.json") and glob.glob(f"{path}/*.safetensors"), f"no model in {path}"
        repo = f"{a.user}/{name}"
        with tempfile.TemporaryDirectory() as d:      # not beside the model: a Kaggle input folder is read-only
            for f in os.listdir(path):
                if f in ALLOWED:
                    try: os.link(f"{path}/{f}", f"{d}/{f}")
                    except OSError: shutil.copy(f"{path}/{f}", d)
            open(f"{d}/README.md", "w", encoding="utf-8").write(card(path, repo, kind))
            print(repo, "PUBLIC" if a.public else "private", sorted(os.listdir(d)), flush=True)
            if a.dry_run:
                print(open(f"{d}/README.md", encoding="utf-8").read())
                continue
            from huggingface_hub import HfApi
            api = HfApi(token=os.environ["HF_TOKEN"])
            api.create_repo(repo, private=not a.public, exist_ok=True)
            api.upload_folder(repo_id=repo, folder_path=d, commit_message="Upload model")
            print("uploaded https://huggingface.co/" + repo, flush=True)

if __name__ == "__main__":
    main()
