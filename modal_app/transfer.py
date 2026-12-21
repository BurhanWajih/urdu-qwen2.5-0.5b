"""Copy the Kaggle notebook output (stage-2 checkpoint, round-2 model, teacher data, per-item results) into the
private Modal volume 'urdu-llm'. Run detached: modal run --detach modal_app/transfer.py"""
import modal

app = modal.App("urdu-transfer")
vol = modal.Volume.from_name("urdu-llm", create_if_missing=True)
image = modal.Image.debian_slim(python_version="3.11").pip_install("kaggle>=1.8", "six")


@app.function(image=image, volumes={"/vol": vol}, secrets=[modal.Secret.from_name("Kaggle-Secret")],
              timeout=3 * 3600, cpu=2, memory=4096)
def pull():
    import os, subprocess
    env = dict(os.environ)
    for k in ("KAGGLE_USERNAME", "KAGGLE_KEY"):
        env[k] = (env.get(k) or env.get(k.lower(), "")).strip()
    key = env["KAGGLE_KEY"]
    print("username:", env["KAGGLE_USERNAME"], "| new-style token:", key.startswith("KGAT_"))
    if key.startswith("KGAT_"):
        env["KAGGLE_API_TOKEN"] = key   # new Kaggle API tokens are read from this variable
    subprocess.run("kaggle --version; kaggle kernels list --mine --page-size 5", shell=True, env=env)
    out = "/vol/kaggle_out"
    os.makedirs(out, exist_ok=True)
    subprocess.run(["kaggle", "kernels", "output", "hammadahmed911012/notebook09e8a6aa45", "-p", out, "-o"],
                   check=True, env=env)
    subprocess.run(f"du -sh {out}; find {out} -maxdepth 2 | head -60", shell=True)
    vol.commit()
