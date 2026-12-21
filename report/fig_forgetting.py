"""Forgetting during fine-tuning (docs/decisions.md D19, D20): loss on the pretraining validation text while the SFT arms train. Reads results/r3_logs/, writes report/fig_forgetting.svg.
Usage: python report/fig_forgetting.py"""
import json, os
import figures as F                                                        # style of the other figures
ROOT = F.ROOT
ARMS = [("sft_a", "with English and Urdu replay (A)", "#257de0", 1), ("sft_c", "without replay (C)", "#f47230", 1)]

def curve(run, epochs):
    rows = [json.loads(l) for l in open(os.path.join(ROOT, f"results/r3_logs/{run}_log_0.jsonl"))]
    v = [r for r in rows if "val_urdu" in r]; last = v[-1]["step"]
    return [r["step"] / last * epochs for r in v], v

fig, ax = F.plt.subplots(1, 2, figsize=(6.9, 1.75))
for run, name, c, ep in ARMS:
    x, v = curve(run, ep)
    for a, k in zip(ax, ("val_urdu", "val_english")):
        y = [r[k] for r in v]; a.plot(x, y, color=c, lw=2, marker="o", ms=5, mec="white", mew=1, label=name)
        a.text(x[-1] + .02, y[-1], f"{y[-1]:.3f}", va="center", color=F.INK)
for a, k, t in zip(ax, ("val_urdu", "val_english"), ("Urdu pretraining text", "English pretraining text")):
    s = curve(ARMS[0][0], 1)[1][0][k]; a.axhline(s, color=F.MUTED, lw=1.2, ls=(0, (5, 3)), zorder=1)
    a.text(1.0, s - (.002 if k == "val_urdu" else .003), f"before fine-tuning {s:.3f}", ha="right", va="top", color=F.MUTED)
    lo, hi = a.get_ylim(); a.set(title=t, xlabel="epoch", xlim=(-.03, 1.14), xticks=[0, .25, .5, .75, 1], ylim=(lo - .12 * (hi - lo), hi))
ax[0].set_ylabel("validation loss (nats per token)")
fig.tight_layout(w_pad=2, rect=(0, 0, 1, .91))
fig.legend(*ax[0].get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False, fontsize=7.5, labelcolor=F.INK)
fig.savefig(os.path.join(ROOT, "report/fig_forgetting.svg"), metadata={"Date": None}); fig.savefig(os.environ.get("PNG", os.devnull), format="png", dpi=170)
