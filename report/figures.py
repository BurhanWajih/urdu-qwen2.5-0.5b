"""Report figures, drawn from the committed result files. Usage: python report/figures.py"""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = lambda p: json.load(open(os.path.join(ROOT, p)))
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
RAMP = dict(zip(["ur50", "ur70", "ur80", "ur90", "ur100"], ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0e3d7e"]))
plt.rcParams.update({"font.family": ["Helvetica Neue", "DejaVu Sans"], "svg.hashsalt": "report", "font.size": 8, "axes.edgecolor": GRID, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.axisbelow": True, "svg.fonttype": "path", "axes.titlesize": 8.5, "axes.titlelocation": "left"})


def main():
    q1, lc = R("results/q1/q1_summary.json"), R("results/q1/loss_curves.json")
    arms = list(RAMP); x = [int(a[2:]) for a in arms]

    fig, (a, b) = plt.subplots(1, 2, figsize=(6.9, 2.35))
    y = [q1["arms"][k]["urdu_heldout_news_clean"] for k in arms]
    a.plot(x, y, color="#257de0", lw=2, marker="o", ms=6, mec="white", mew=1.2)
    base = q1["base"]["urdu_heldout_news_clean"]
    a.axhline(base, color=MUTED, lw=1.2, ls=(0, (5, 3)), zorder=1); a.text(100, base - .012, f"Base {base:.3f}", ha="right", va="top", color=MUTED)
    for i in (0, 4): a.text(x[i], y[i] + .018, f"{y[i]:.3f}", ha="center")
    a.set(title="Urdu: unseen 2026 news", ylabel="bits per byte (lower is better)", xlabel="Urdu share of the CPT mix (%)", ylim=(.78, 1.32), xticks=x, xlim=(45, 105))
    p = q1["english_paired_vs_base"]["results"]; d = [p[k]["delta"] for k in arms]
    b.errorbar(x, d, yerr=[[p[k]["delta"] - p[k]["ci95"][0] for k in arms], [p[k]["ci95"][1] - p[k]["delta"] for k in arms]],
               color="#257de0", lw=2, marker="o", ms=6, mec="white", mew=1.2, elinewidth=1.2, capsize=2.5)
    b.axhline(.02, color=MUTED, lw=1.2, ls=(0, (5, 3)), zorder=1); b.text(100, .0188, "pre-registered limit 0.02", ha="right", va="top", color=MUTED)
    for i in (0, 4): b.text(x[i] + (1.5 if i == 0 else -1.5), d[i] + (.0035 if i == 0 else .001), f"+{d[i]:.4f}", ha="left" if i == 0 else "right")
    b.set(title="English: rise over Base, same 372 documents", ylabel="Δ bits per byte (95% CI)", xlabel="Urdu share of the CPT mix (%)", ylim=(0, .052), xticks=x, xlim=(45, 105))
    fig.tight_layout(w_pad=2.5); fig.savefig(os.path.join(ROOT, "report/fig_q1.svg"), metadata={"Date": None}); plt.close(fig)

    fig, ax = plt.subplots(1, 3, figsize=(6.9, 1.95), gridspec_kw={"width_ratios": [1.5, 1, 1]})
    for k in arms:
        v = lc["arms"][k]; c = RAMP[k]
        ax[0].plot(lc["train_steps"], v["train"], color=c, lw=1.7, label=f"{k[2:]}% Urdu")
        for i, s in ((1, "val_urdu"), (2, "val_english")):
            ax[i].plot(lc["val_steps"], v[s], color=c, lw=1.7, marker="o", ms=5, mec="white", mew=1)
    ax[0].set(title="Training loss", ylabel="nats per token", xlabel="step")
    for i, t in ((1, "Validation loss, Urdu"), (2, "Validation loss, English")):
        ax[i].set(title=t, xlabel="step", xticks=lc["val_steps"], xlim=(90, 163))
    fig.tight_layout(w_pad=1.5, rect=(0, 0, 1, .91))
    fig.legend(*ax[0].get_legend_handles_labels(), loc="upper center", ncol=5, frameon=False, fontsize=7.5, labelcolor=INK)
    fig.savefig(os.path.join(ROOT, "report/fig_loss.svg"), metadata={"Date": None}); plt.close(fig)


if __name__ == "__main__":
    main()
