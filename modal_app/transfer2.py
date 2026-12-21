"""Second copy: stage-2 checkpoint from version 2 of notebook09e8a6aa45, and the outputs of the other two notebooks
(teacher data), skipping any GGUF files. Into the private volume 'urdu-llm'."""
import modal
app = modal.App("urdu-transfer2")
vol = modal.Volume.from_name("urdu-llm")
image = modal.Image.debian_slim(python_version="3.11").pip_install("kaggle>=1.8", "six")
@app.function(image=image, volumes={"/vol": vol}, secrets=[modal.Secret.from_name("Kaggle-Secret")], timeout=3 * 3600, cpu=2, memory=4096)
def pull():
    import os, subprocess
    env = dict(os.environ)
    for k in ("KAGGLE_USERNAME", "KAGGLE_KEY"):
        env[k] = (env.get(k) or env.get(k.lower(), "")).strip()
    env["KAGGLE_API_TOKEN"] = env["KAGGLE_KEY"]
    jobs = [("hammadahmed911012/notebook09e8a6aa45/2", "/vol/kaggle_v2", r"(gen|teacher).*\.jsonl$"),
            ("hammadahmed911012/notebook8dbf920484", "/vol/kaggle_8dbf", r"\.(jsonl|json|log)$"),
            ("hammadahmed911012/notebook15351369b6", "/vol/kaggle_1535", r"\.(jsonl|json|log)$")]
    for ref, out, pat in jobs:
        os.makedirs(out, exist_ok=True)
        r = subprocess.run(["kaggle", "kernels", "output", ref, "-p", out, "-o", "-q", "--file-pattern", pat], env=env, capture_output=True, text=True); print(r.stderr[-400:])
        print(ref, "exit", r.returncode); subprocess.run(f"du -sh {out}; find {out} -maxdepth 2 | head -40", shell=True)
        vol.commit()
