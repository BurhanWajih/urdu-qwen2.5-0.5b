"""Round 3 on Modal (docs/decisions.md D19, D20): every step is a named list of shell commands, run from a copy of this repository.

  modal run --detach modal_app/run.py --step stage2_mix          one step
  modal run modal_app/run.py --step smoke_a100,smoke_h100        several steps at the same time, each on its own machine
  modal run modal_app/run.py --cmd "ls /vol" --on cpu            any command

Data, checkpoints and results live in the private volume 'urdu-llm' (mounted at /vol; it holds corpus text, so it must stay private).
Modal can restart a job at any time. Training steps use --resume, and the other steps skip what is already done, so a restart only repeats
the last minutes. Prices per hour (2026-12-21): A100 40 GB $2.19, H100 $4.29, CPU core $0.047, GiB of memory $0.008.
"""
import os
import subprocess
import time

import modal

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
app = modal.App("urdu-round3")
vol = modal.Volume.from_name("urdu-llm")
LOCK = os.path.join(HERE, "requirements.lock")          # pip freeze of the first build, so later builds are identical
base = modal.Image.debian_slim(python_version="3.11")
if modal.is_local():
    base = (base.pip_install_from_requirements(LOCK) if os.path.exists(LOCK) else
            base.pip_install("torch", "transformers>=4.56", "tokenizers", "datasets", "huggingface_hub", "accelerate", "bitsandbytes", "safetensors",
                             "numpy", "regex", "scipy", "pandas", "sacrebleu", "requests", "tqdm", "peft", "trl", "lm-eval", "fasttext-numpy2-wheel"))
    image = base.apt_install("curl", "libgomp1").env({"HF_HOME": "/vol/hf", "TOKENIZERS_PARALLELISM": "false", "PYTHONUNBUFFERED": "1"})
    for d in ("src", "scripts", "tests", "modal_app"):
        image = image.add_local_dir(os.path.join(ROOT, d), f"/root/proj/{d}", ignore=["**/__pycache__/**", "**/*.pyc"])
    image = image.add_local_file(os.path.join(ROOT, "data", "dev_prompts_en.jsonl"), "/root/dev_prompts_en.jsonl")
    # COMET without its pins on numpy and protobuf, as in scripts/setup_gpu.sh
    eval_image = base.apt_install("curl", "libgomp1").pip_install("entmax>=1.1,<2", "jsonargparse==3.13.1", "pytorch-lightning>=2,<3", "torchmetrics>=0.10.2,<0.11", "sentencepiece>=0.2,<0.3") \
        .run_commands("pip install --no-deps unbabel-comet==2.2.7").pip_install("gradio>=6").env({"HF_HOME": "/vol/hf", "TOKENIZERS_PARALLELISM": "false", "PYTHONUNBUFFERED": "1"})
    for d in ("src", "scripts", "tests", "modal_app"):
        eval_image = eval_image.add_local_dir(os.path.join(ROOT, d), f"/root/proj/{d}", ignore=["**/__pycache__/**", "**/*.pyc"])
    eval_image = eval_image.add_local_dir(os.path.join(ROOT, "results", "phase1"), "/root/phase1").add_local_file(os.path.join(ROOT, "data", "eval", "two_turn_probes.jsonl"), "/root/two_turn_probes.jsonl")
    for f in ("app.py", "wiki_search.py"):
        eval_image = eval_image.add_local_file(os.path.join(ROOT, "demo", f), f"/root/demo_now/{f}")
else:
    image = eval_image = base

CPT = "python src/train/fast_train.py --task cpt --init /vol/kaggle_v2/cpt2/final --lr 4e-5 --min-lr 0.06 --warmup 20 --batch-tokens 32768 --resume"
# D19: settings of D18 (64 rows per step, warmup 30, final rate 8% of the peak) with rate 2e-5; the loss on the pretraining validation text is logged in every arm
SFT = ("python src/train/fast_train.py --task sft --data /vol/data/sft_v4 --replay /vol/mixes/stage3 --lr 2e-5 --min-lr 0.08 --warmup 30 --batch-rows 64 --micro-tokens 32768 "
       "--eval-every 1 --save-every 4 --resume")
STEPS = {
    "freeze": ("cpu", ["pip freeze > /vol/requirements.lock", "wc -l /vol/requirements.lock"]),
    "corpus": ("cpu", ["[ -f /vol/corpus/urdu/train.jsonl ] || (mkdir -p /tmp/c /vol/corpus/urdu && tar -xzf /vol/corpus/urdu_corpus_v1.tar.gz -C /tmp/c "
                       "&& cp /tmp/c/data/processed/urdu/*.jsonl /vol/corpus/urdu/)", "ls -la /vol/corpus/urdu"]),
    # stage 2 as it was trained on Kaggle: 3,662 steps of 32,768 tokens = 120M tokens, of which 1,763 steps were run
    "stage2_mix": ("mix", ["python src/data/prepare_cpt_stage2.py --urdu /vol/corpus/urdu --out /vol/mixes/stage2 --total-tokens 120000000 --urdu-share 0.75 --workers 16"]),
    "stage3_mix": ("mix", ["python src/data/prepare_cpt_stage3.py --urdu /vol/corpus/urdu --stage2-mix /vol/mixes/stage2 --out /vol/mixes/stage3 --workers 16",
                           "python tests/check_stage3_mix.py"]),
    "check_order": ("a100", ["python tests/check_stage2_order.py"]),
    # step 0 must repeat the last validation losses of the Kaggle run: 1.1379 Urdu, 2.7681 English
    "smoke_a100": ("a100", [f"rm -rf /tmp/s && {CPT} --data /vol/mixes/stage2 --max-steps 200 --micro-tokens 16384 --out /tmp/s"]),
    "smoke_h100": ("h100", [f"rm -rf /tmp/s && {CPT} --data /vol/mixes/stage2 --max-steps 200 --micro-tokens 32768 --out /tmp/s"]),
    "cpt3": ("h100", [f"{CPT} --data /vol/mixes/stage3 --micro-tokens 32768 --eval-every 4 --save-every 5 --out /vol/runs/cpt3"]),
    # SFT v3 again with the default flags: must equal the file the round-2 model was trained on
    "sft_v3_again": ("cpu", ["md5sum data/eval/*.jsonl demo/wiki_search.py", "python src/data/build_sft_v3.py --gen /vol/kaggle_v2/gen --out /vol/data/sft_v3_again > /tmp/v3.txt && head -4 /tmp/v3.txt",
                             "python tests/compare_sft.py data/sft_v3 /vol/data/sft_v3_again"]),
    "sft_v4": ("cpu", ["python src/data/build_sft_v3.py --gen /vol/kaggle_v2/gen --core-copies 1 --human-trans 100000 --more-magpie 3000 --more-everyday 260 --more-summarize 1500 "
                       "--fix-summarize --more-xlsum 3000 --dev data/dev_prompts.jsonl /root/dev_prompts_en.jsonl --out /vol/data/sft_v4",
                       "python tests/compare_sft.py data/sft_v3 /vol/data/sft_v4"]),
    "fetch": ("cpu", ["mkdir -p /vol/judge /vol/models && cd /vol/judge && R=https://github.com/ggml-org/llama.cpp/releases/download/b13548 H=https://huggingface.co; "
                      "get() { [ -s $2 ] || (curl -fsSL --retry 5 -o $2.part $1 && mv $2.part $2); }; "
                      "get $R/llama-b13548-bin-ubuntu-cuda-12.8-x64.tar.gz llama-b13548-bin-ubuntu-cuda-12.8-x64.tar.gz & "
                      "get $R/cudart-llama-b13548-bin-ubuntu-cuda-12.8-x64.tar.gz cudart-llama-b13548-bin-ubuntu-cuda-12.8-x64.tar.gz & "
                      "get $H/unsloth/gemma-4-26B-A4B-it-qat-GGUF/resolve/main/gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf & "
                      "get $H/ggml-org/gpt-oss-20b-GGUF/resolve/main/gpt-oss-20b-MXFP4.gguf gpt-oss-20b-MXFP4.gguf & "
                      "get https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.bin /vol/models/lid.176.bin & wait; ls -la /vol/judge /vol/models"]),
    # the teacher as a judge on answers it already judged on Kaggle (D18: 53 wins, 20 ties, 35 losses)
    "check_teacher": ("a100", ["mkdir -p /tmp/dev && cp /vol/kaggle_out/proj/results/dev/*.jsonl /tmp/dev/ && rm -f results && mkdir results && ln -s /tmp/dev results/dev && "
                               "modal_app/with_server.sh teacher 'python src/eval/dev_compare.py judge --pairs pilot1:final1 --port 8001 --par 14' && "
                               "python tests/compare_verdicts.py /vol/kaggle_out/proj/results/dev/pilot1__vs__final1.json /tmp/dev/pilot1__vs__final1.json"]),
    "smoke_sft": ("h100", [f"{SFT} --init /vol/kaggle_v2/cpt2/final --epochs 1 --replay-blocks 0 --max-steps 40 --out /tmp/c"]),
    "sft_a": ("h100", [f"{SFT} --init /vol/runs/cpt3/final --epochs 1 --replay-blocks 3 --out /vol/runs/sft_a"]),
    "sft_b": ("h100", [f"{SFT} --init /vol/runs/cpt3/final --epochs 2 --replay-blocks 3 --keep-at 0.5 --out /vol/runs/sft_b"]),
    "sft_c": ("h100", [f"{SFT} --init /vol/runs/cpt3/final --epochs 1 --replay-blocks 0 --out /vol/runs/sft_c"]),
    # added after A-C were judged (D19): the fine-tuning of D18 unchanged, on the stage-3 checkpoint, with replay
    "sft_e": ("h100", [f"{SFT.replace('/vol/data/sft_v4', 'data/sft_v3').replace('--lr 2e-5', '--lr 3e-5')} --init /vol/runs/cpt3/final --epochs 2 --replay-blocks 3 --out /vol/runs/sft_e"]),
    "check_resume_cpt": ("a100", ["python tests/check_resume.py cpt"]),
    "check_resume_sft": ("a100", ["python tests/check_resume.py sft"]),
}

# D19, choice of the arm on development prompts: greedy answers to 108 Urdu and 40 English prompts, judged by the teacher in both orders against the model of D18
DEV = {"d18": "/vol/kaggle_v2/sft3/final", "a": "/vol/runs/sft_a/final", "b1": "/vol/runs/sft_b/ckpt_050", "b2": "/vol/runs/sft_b/final", "c": "/vol/runs/sft_c/final", "e": "/vol/runs/sft_e/final"}
EN = "DEV_PROMPTS=/root/dev_prompts_en.jsonl"
for t, m in DEV.items():
    STEPS[f"dev_gen_{t}"] = ("a100", [f"python src/eval/dev_compare.py gen --model {m} --tag {t}", f"{EN} python src/eval/dev_compare.py gen --model {m} --tag {t}_en"])
    if t != "d18":
        STEPS[f"dev_{t}"] = ("a100", STEPS[f"dev_gen_{t}"][1] + [f"modal_app/with_server.sh teacher 'python src/eval/dev_compare.py judge --pairs {t}:d18 --port 8001 --par 14' "
                                            f"'{EN} python src/eval/dev_compare.py judge --pairs {t}_en:d18_en --port 8001 --par 14'"])

# D20: every reported number on one kind of GPU (A100 40 GB). gen = bits per byte, FLORES with COMET, XL-Sum, judge answers; the benchmarks run on machines of their own
EVAL = {"base": ("Qwen/Qwen2.5-0.5B", "base"), "instruct": ("Qwen/Qwen2.5-0.5B-Instruct", "chat"), "d18": ("/vol/kaggle_v2/sft3/final", "chat"), "cpt3": ("/vol/runs/cpt3/final", "base"),
        **{t: (f"/vol/runs/sft_{t}/final", "chat") for t in "ace"}}      # E: the candidate; A and C: with and without replay
for t, (m, mode) in EVAL.items():
    STEPS[f"gen_{t}"] = ("a100eval", ["mkdir -p results/phase1 && cp /root/phase1/contamination.json results/phase1/", f"HARNESS=none bash scripts/phase0_eval.sh {m} {t} {mode}"])
    if t != "cpt3":                                     # chat outputs of the comparison: judge answers (Base too, as in D18), two-turn probes, facts
        STEPS[f"chat_{t}"] = ("a100eval", ["cp /root/two_turn_probes.jsonl data/eval/", f"[ -f results/eval/{t}/judge_answers.jsonl ] || python src/eval/judge_answers.py --model {m} --tag {t}",
                                           f"python src/eval/failures.py probes --model {m} --tag {t}", f"python src/eval/facts.py --model {m} --tag {t}"])
    for k, tasks in (("arc", "arc_challenge"), ("hsw", "hellaswag"), ("mmlu", "mmlu"), ("bele", "belebele_urd_Arab")):
        out = f"results/eval/{t}/harness_{tasks}_summary.json"
        STEPS[f"{k}_{t}"] = ("a100eval", [f"[ -f {out} ] || python src/eval/harness.py --model {m} --out results/eval/{t} --tasks {tasks}", f"cat {out}"])


# gpt-oss-20b on the 64 judge prompts: pairs in both orders, then absolute 1-10 scores. One machine, because all verdicts go to one cache file
J20 = "--url http://127.0.0.1:8002/v1/chat/completions --judge-model openai/gpt-oss-20b --par 4"
STEPS["judge20"] = ("a100", ["mkdir -p results/judge && modal_app/with_server.sh judge20 "
                             f"'python src/eval/judge.py --pairs e:d18 e:instruct e:base {J20}' "
                             "'python src/eval/judge_scores.py --tags e --url http://127.0.0.1:8002/v1/chat/completions'"])
STEPS["judge20_d18"] = ("a100", ["mkdir -p results/judge && modal_app/with_server.sh judge20 "       # the pairs that do not depend on the final model
                                 f"'python src/eval/judge.py --pairs d18:instruct d18:base {J20}' "
                                 "'python src/eval/judge_scores.py --tags base instruct d18 --url http://127.0.0.1:8002/v1/chat/completions'"])
LOSS = "python src/eval/token_loss.py --corpus /vol/corpus/urdu/train.jsonl --mixes /vol/mixes/stage2 /vol/mixes/stage3 --models"
STEPS["loss"] = ("a100eval", [f"{LOSS} base=Qwen/Qwen2.5-0.5B stage2=/vol/kaggle_v2/cpt2/final stage3=/vol/runs/cpt3/final d18=/vol/kaggle_v2/sft3/final"])
STEPS["loss_e"] = ("a100eval", [f"{LOSS} e=/vol/runs/sft_e/final"])
# Q2 with two more seeds (D20). Same script, data and settings as on Kaggle; 4 sequences at a time instead of 1 (still 64 per step), and bf16, because this is an A100 and not a T4
Q2 = {"base": "Qwen/Qwen2.5-0.5B", "cpt": "hammad911/qwen2.5-0.5b-urdu-cpt"}
for arm, m in Q2.items():
    for seed in (43, 44):
        t = f"sft_{arm}_s{seed}"; run = f"/vol/runs/q2/{t}"
        STEPS[f"q2_{arm}_{seed}"] = ("a100eval", ["mkdir -p results/phase1 results/check && cp /root/phase1/contamination.json results/phase1/",
            *(["python src/eval/bpb.py --model %s --data data/processed/urdu/heldout_news_clean.jsonl --max-tokens 400000 --out results/check/q2_cpt.json && "
               "python -c \"import json; b = json.load(open('results/check/q2_cpt.json'))['bpb']; print('CPT check', b); assert abs(b - 0.905) < 0.004\"" % m] if (arm, seed) == ("cpt", 43) else []),
            f"[ -f {run}/run_info.json ] || PYTORCH_ALLOC_CONF=expandable_segments:True timeout 1800 python src/train/sft.py --model {m} --out {run} --seed {seed} --micro-batch 4 --no-checkpointing",
            f"HARNESS=none timeout 1800 bash scripts/phase0_eval.sh {run}/final {t} chat"])
# the translation and summary tests of seed 44 that the cost guard cut off: all four side by side on one GPU, at most 20 minutes
T44 = " & ".join(f"python src/eval/{f}.py --model /vol/runs/q2/sft_{arm}_s44/final --mode chat --out results/eval/sft_{arm}_s44{x} > /tmp/{f}_{arm}.log 2>&1"
                 for arm in Q2 for f, x in (("flores", " --comet"), ("xlsum", "")))
STEPS["q2_tests_44"] = ("a100eval", [f"mkdir -p results/phase1 && cp /root/phase1/contamination.json results/phase1/; timeout 1200 bash -c '{T44} & wait'; tail -n 4 /tmp/flores_*.log /tmp/xlsum_*.log; "
                                     "ls results/eval/sft_base_s44/flores_summary.json results/eval/sft_cpt_s44/flores_summary.json results/eval/sft_base_s44/xlsum_summary.json results/eval/sft_cpt_s44/xlsum_summary.json"])
STEPS["demo"] = ("demo", ["rm demo && mkdir demo && ln -s /vol/kaggle_out/proj/demo/wiki_index demo/ && cp /root/demo_now/*.py demo/",
                           "OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 timeout 3500 python -u demo/app.py --model /vol/runs/sft_e/final --share"])
STEPS["check_trl"] = ("a100", ["python tests/check_trl.py"])
STEPS["failures_test"] = ("a100eval", ["cp /root/two_turn_probes.jsonl data/eval/; rm -f results; mkdir -p results/eval && cp -r /vol/kaggle_out/proj/results/eval/sft_v3_s42 results/eval/ && "
                                       "cp -r /vol/kaggle_out/proj/results/facts results/ && cp results/facts/sft_v3.json results/facts/sft_v3_s42.json && python src/eval/failures.py count --tags sft_v3_s42"])


def go(name, cmds):
    vol.reload()
    for d in ("data", "demo"):                          # the evaluation sets, SFT v2/v3, human pairs and the search index, as they were on Kaggle
        if not os.path.exists(f"/root/proj/{d}"):
            os.symlink(f"/vol/kaggle_out/proj/{d}", f"/root/proj/{d}")
    if not os.path.exists("/root/proj/models"):
        os.symlink("/vol/models", "/root/proj/models")
    os.makedirs("/vol/results/dev", exist_ok=True)      # everything round 3 measures; the Kaggle results stay in /vol/kaggle_out
    if not os.path.exists("/root/proj/results"):
        os.symlink("/vol/results", "/root/proj/results")
    for c in cmds:
        t = time.time()
        print(f"[{name}] $ {c}", flush=True)
        r = subprocess.run(["bash", "-o", "pipefail", "-c", c], cwd="/root/proj")
        vol.commit()
        print(f"[{name}] exit {r.returncode} after {time.time() - t:.0f} s", flush=True)
        if r.returncode:
            raise RuntimeError(f"{name}: exit {r.returncode}")


opts = dict(image=image, volumes={"/vol": vol}, timeout=6 * 3600)


@app.function(cpu=2, memory=8192, **opts)
def cpu(name, cmds):
    go(name, cmds)


@app.function(cpu=16, memory=32768, **opts)
def mix(name, cmds):
    go(name, cmds)


@app.function(gpu="A100-40GB", cpu=4, memory=24576, **opts)
def a100(name, cmds):
    go(name, cmds)


@app.function(gpu="A100-40GB", cpu=4, memory=24576, **(opts | {"image": eval_image}))
def a100eval(name, cmds):
    go(name, cmds)


@app.function(gpu="H100", cpu=4, memory=24576, **opts)
def h100(name, cmds):
    go(name, cmds)


# the chat demo without a GPU, about $0.25 an hour. Modal stops it after one hour, whatever happens on this side
@app.function(cpu=4, memory=8192, max_containers=1, **(opts | {"image": eval_image, "timeout": 3600}))
def demo(name, cmds):
    go(name, cmds)


@app.local_entrypoint()
def main(step: str = "", cmd: str = "", on: str = "cpu"):
    where = {"cpu": cpu, "mix": mix, "a100": a100, "a100eval": a100eval, "h100": h100, "demo": demo}
    jobs = [(s, *STEPS[s]) for s in step.split(",") if s] or [("cmd", on, [cmd])]
    calls = [where[m].spawn(name, cmds) for name, m, cmds in jobs]
    for c in calls:
        c.get()
