"""Presentation figures (large type for video playback) from data/summary.json.

python slide_figs.py  ->  slides/figures/*.pdf  and prints the numbers the slides quote.
Run analyze.py first.
"""

import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
S = json.loads((ROOT / "data" / "summary.json").read_text())
OUT = ROOT / "slides" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({"font.size": 15, "axes.titlesize": 16, "axes.labelsize": 15, "xtick.labelsize": 14,
                     "ytick.labelsize": 14, "legend.fontsize": 13, "axes.spines.top": False,
                     "axes.spines.right": False, "pdf.fonttype": 42})
MODELS = ["Haiku-4.5", "GPT-4.1-mini", "Sonnet-4.5"]
COL = {"Haiku-4.5": "#3b6fb6", "GPT-4.1-mini": "#d1793a", "Sonnet-4.5": "#4a9a5b"}
GAMES = [("chicken", "Chicken"), ("bos", "Battle of the Sexes"), ("shapley", "Shapley")]


# ---------------------------------------------------------------- Part A: IC rate per arm
def part_a():
    agg = defaultdict(lambda: [0, 0])          # (model, game, arm) -> [ic, n]
    for r in S["partA"]:
        if r["model"] == "Sonnet-4.5" and not r["cot"]:
            continue   # Sonnet ignores "JSON only" and is cut off at 400 tokens: direct arm uninformative (PREREG)
        if not r["cot"]:
            agg[(r["model"], r["game"], "direct")][0] += r["ic"]
            agg[(r["model"], r["game"], "direct")][1] += r["n"]
            if r.get("ic_after_repair") is not None:
                agg[(r["model"], r["game"], "repair")][0] += r["ic_after_repair"]
                agg[(r["model"], r["game"], "repair")][1] += r["n"]
        else:
            arm = "cot" if r["cot_cap"] == 3000 else "cot8000"
            agg[(r["model"], r["game"], arm)][0] += r["ic"]
            agg[(r["model"], r["game"], arm)][1] += r["n"]
    models = [m for m in MODELS if any(k[0] == m for k in agg)]
    arms = [("direct", "direct", "#c9d4e6"), ("repair", "direct + checker feedback", "#7f9bc8"),
            ("cot", "CoT, 3k-token cap", "#24457a"), ("cot8000", "CoT, 8k-token cap", "#e0a050")]
    widths = [max(1, sum(any((m, g, a) in agg for g, _ in GAMES) for a in ("direct", "repair", "cot", "cot8000")))
              for m in models]
    fig, axes = plt.subplots(1, len(models), figsize=(13.5, 4.6), sharey=True,
                             gridspec_kw={"width_ratios": [w + 1 for w in widths]})
    axes = np.atleast_1d(axes)
    for ax, m in zip(axes, models):
        present = [a for a in arms if any((m, g, a[0]) in agg for g, _ in GAMES)]
        w = 0.8 / len(present)
        for j, (arm, label, c) in enumerate(present):
            xs, ys = [], []
            for i, (g, _) in enumerate(GAMES):
                k, n = agg.get((m, g, arm), (0, 0))
                if n:
                    xs.append(i + (j - (len(present) - 1) / 2) * w); ys.append(100 * k / n)
            ax.bar(xs, ys, w * 0.95, color=c, label=label)
            for x, y in zip(xs, ys):
                ax.text(x, y + 1.5, f"{y:.0f}", ha="center", va="bottom", fontsize=11)
        ax.set_xticks(range(3), ["Chicken", "BoS", "Shapley"])
        ax.set_title(m + (" (n=10/cell)" if m == "Sonnet-4.5" else ""))
        ax.set_ylim(0, 112)
        ax.set_yticks([0, 50, 100])
    axes[0].set_ylabel("% of devices that are a CE")
    handles = {}
    for ax in axes:
        for h, l in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(l, h)
    order = [a[1] for a in arms if a[1] in handles]
    fig.legend([handles[l] for l in order], order, loc="upper center", ncol=min(len(order), 4), frameon=False,
               bbox_to_anchor=(0.5, 1.02), fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(OUT / "partA_ic.pdf")
    print("Part A IC % (n):")
    for k in sorted(agg):
        print("  ", k, f"{100 * agg[k][0] / agg[k][1]:.0f}% ({agg[k][0]}/{agg[k][1]})")


# ---------------------------------------------------------------- Part B: obedience curves
def obedience():
    b = S["partB"]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5), sharey=True)
    for ax, cond in zip(axes, ("private", "public")):
        g = np.linspace(-4.2, 3.2, 300)
        ax.plot(g, (g < 0).astype(float) + 0.5 * (g == 0), color="#999", lw=1.5, ls=":", label="best response (theory)")
        for m in MODELS:
            pooled = defaultdict(lambda: [0, 0])     # primary games only (Chicken, BoS), pooled by Delta
            for o in b.get("obedience_all", []):
                if o["model"] == m and o["condition"] == cond and o["game"] in ("chicken", "bos"):
                    pooled[o["delta"]][0] += o["k"]; pooled[o["delta"]][1] += o["n"]
            if not pooled:
                continue
            xs = np.array(list(pooled)); ks = np.array([v[0] for v in pooled.values()]); ns = np.array([v[1] for v in pooled.values()])
            keep = ns >= 5
            ax.scatter(xs[keep], ks[keep] / ns[keep], s=12 + 1.2 * ns[keep], color=COL[m], alpha=.7, edgecolor="none")
            f = next((f for f in b["fits"] if f["model"] == m and f["condition"] == cond and f["scope"] == "primary"), None)
            if f:
                ax.plot(g, 1 / (1 + np.exp(f["lambda"] * (g - f["threshold"]))), color=COL[m], lw=2.5, label=m)
        ax.axvline(0, color="#555", lw=1, ls="--")
        ax.set_title(f"{cond} recommendation (Chicken + BoS)")
        ax.set_xlabel(r"deviation gain $\Delta$ of the recommendation")
        ax.set_xlim(-4.3, 3.3)
        ax.set_yticks([0, 0.5, 1])
    axes[0].set_ylabel("P(obey)")
    axes[0].legend(frameon=False, loc="lower left", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "obedience.pdf")
    print("Part B fits:")
    for f in b["fits"]:
        print(f"   {f['model']:13s} {f['condition']:8s} {f['scope']:8s} n={f['n']} lambda={f['lambda']:.2f} {np.round(f['lambda_ci'], 2)} "
              f"tau={f['threshold']:+.2f} {np.round(f['threshold_ci'], 2)} obey<0={f['obey_neg']:.2f} "
              f"=0={f['obey_zero']} >0={f['obey_pos']:.2f}")
    print("invalid:", b["invalid"])


# ---------------------------------------------------------------- welfare in the original games
def welfare():
    print("Welfare (mean, se, n) by game/variant:")
    for w in S["partB"]["welfare"]:
        if (w["game"], w["delta"]) in {("chicken", 0.0), ("shapley", 0.0), ("bos", -2.0), ("chicken", 2.0), ("bos", 2.0)}:
            print(f"   {w['game']:8s} D={w['delta']:+.0f} {w['model']:13s} {w['condition']:8s} "
                  f"{w['mean'] if w['mean'] is None else round(w['mean'], 2)} se={w['se'] and round(w['se'], 2)} "
                  f"n={w['n']} inv={w['n_invalid']} device={w['device']:.2f} bestCE={w['best_ce']:.2f} "
                  f"NE={[round(x, 2) for x in w['ne']]}")


if __name__ == "__main__":
    part_a()
    obedience()
    welfare()
