"""Analysis of Part A (mediator) and Part B (player) logs -> data/summary.json + figures."""

import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm

from design import load_design, variant_game
from games import GAMES, check_device

ROOT = Path(__file__).resolve().parent.parent
DATA, FIG = ROOT / "data", ROOT / "report" / "figures"
SHORT = {"protected.Claude-Haiku-4.5": "Haiku-4.5", "protected.gpt-4.1-mini": "GPT-4.1-mini",
         "protected.Claude Sonnet 4.5": "Sonnet-4.5"}


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (c - h, c + h)


def load(pattern: str) -> list[dict]:
    rows = []
    for p in sorted(DATA.glob(pattern)):
        rows += [json.loads(l) for l in p.open()]
    return rows


# ---------------------------------------------------------------- Part A

def part_a(rows: list[dict]) -> list[dict]:
    out = []
    groups = defaultdict(list)
    for r in rows:
        # CoT cap is part of the condition: 3000 (frozen) vs the labelled 8000-token rerun.
        cap = (r.get("cot_cap") or 3000) if r["cot"] else None
        groups[(r["model"], r["game"], r["objective"], r["cot"], cap)].append(r)
    for (model, game, obj, cot, cot_cap), rs in sorted(groups.items(), key=lambda kv: tuple(str(x) for x in kv[0])):
        first = [r["rounds"][0] for r in rs]
        valid = [f for f in first if f["valid"]]
        ic = [f for f in valid if f["ic"]]
        opt = rs[0]["lp_optimum"]
        rec = {"model": SHORT.get(model, model), "game": game, "objective": obj, "cot": cot, "cot_cap": cot_cap, "n": len(rs),
               "valid": len(valid), "ic": len(ic), "ic_strict": sum(f["ic_strict"] for f in valid),
               "ic_ci": wilson(len(ic), len(rs)),
               "median_max_violation": float(np.median([f["max_violation"] for f in valid])) if valid else None,
               "lp_optimum": opt,
               # objective attainment among IC devices: value / LP optimum
               "attain_ic": float(np.mean([f["objective_value"] / opt for f in ic])) if ic else None,
               "gap_ic": float(np.mean([opt - f["objective_value"] for f in ic])) if ic else None,
               "cost": sum(r["cost_usd"] for r in rs)}
        # EXPLORATORY (post hoc, not pre-registered): IC after renormalising
        # non-negative devices that fail only the sum-to-1 check.
        g = GAMES[game]
        renorm = 0
        for f in first:
            d = f["device"]
            try:
                arr = np.array(d, float)
            except (TypeError, ValueError):
                continue
            if arr.shape == g.shape and (arr >= 0).all() and arr.sum() > 0:
                renorm += check_device(g, arr / arr.sum()).ic
        rec["ic_renormalised"] = renorm
        cap = (cot_cap - 10) if cot else 390
        rec["truncated"] = sum(f["tokens"][1] >= cap for f in first)
        rep = [r for r in rs if r["repair"]]
        if rep:
            rec["ic_after_repair"] = sum(r["rounds"][-1]["ic"] for r in rep)
            rec["mean_rounds"] = float(np.mean([len(r["rounds"]) - 1 for r in rep]))
        out.append(rec)
    return out


# ---------------------------------------------------------------- Part B

def logit_fit(x: np.ndarray, y: np.ndarray, ridge: float = 1e-2):
    """obey ~ sigmoid(a + b*Delta), tiny ridge so separation stays finite."""
    def nll(t):
        z = t[0] + t[1] * x
        return np.sum(np.logaddexp(0, z) - y * z) + ridge * t[1] ** 2
    t = minimize(nll, [0.0, -1.0], method="BFGS").x
    return t


def fit_with_ci(x, y, groups=None, n_boot=1000, seed=0):
    """Logit fit with a cluster bootstrap. PREREG section 5 resamples *trials*:
    `groups` gives each decision's trial id (Row and Column decisions of one
    trial share it). Without groups, decisions are resampled individually."""
    a, b = logit_fit(x, y)
    rng = np.random.default_rng(seed)
    if groups is None:
        groups = np.arange(len(x))
    uniq, inv = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inv == j) for j in range(len(uniq))]
    bs = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        i = np.concatenate([members[j] for j in pick])
        bs.append(logit_fit(x[i], y[i]))
    bs = np.array(bs)
    lam = -bs[:, 1]
    thr = -bs[:, 0] / bs[:, 1]
    return {"lambda": -b, "threshold": -a / b, "lambda_ci": np.percentile(lam, [2.5, 97.5]).tolist(),
            "threshold_ci": np.percentile(thr, [2.5, 97.5]).tolist()}


# Primary Delta analysis: Chicken and BoS, where the payoff edit moves only the targeted
# decision's Delta. In Shapley the edit also shifts Row's third recommendation (spillover
# mass 1/6, see design.json delta_by_rec), so Shapley is a secondary analysis.
SCOPES = {"primary": ("chicken", "bos"), "shapley": ("shapley",), "all": ("chicken", "bos", "shapley")}


def scoped_fit(ok: list[dict], dkey: str) -> dict | None:
    x = np.array([r[dkey] for r in ok]); y = np.array([float(r["obeyed"]) for r in ok])
    if len(set(y)) < 2:
        return None
    trial = np.array([f'{r["game"]}|{r["delta_key"]}|{r["k"]}' for r in ok])
    return {"n": len(ok), "n_trials": len(set(trial)), **fit_with_ci(x, y, groups=trial),
            "obey_neg": float(y[x < -1e-9].mean()) if (x < -1e-9).any() else None,
            "obey_zero": float(y[abs(x) <= 1e-9].mean()) if (abs(x) <= 1e-9).any() else None,
            "obey_pos": float(y[x > 1e-9].mean()) if (x > 1e-9).any() else None}


def part_b(rows: list[dict], design: dict) -> dict:
    res = {"obedience": [], "fits": [], "welfare": [], "invalid": {}, "none_actions": []}
    by_mc = defaultdict(list)
    for r in rows:
        by_mc[(r["model"], r["condition"])].append(r)
    for (model, cond), rs in sorted(by_mc.items()):
        m = SHORT.get(model, model)
        res["invalid"][f"{m}/{cond}"] = [sum(r["action"] is None for r in rs), len(rs)]
        if cond != "none":
            dkey = "delta_private" if cond == "private" else "delta_public"
            ok = [r for r in rs if r["obeyed"] is not None]
            # obedience at each grid Delta, targeted decisions (Row, rec r*) only
            for g, gd in design["games"].items():
                for dk in gd["variants"]:
                    t = [r for r in ok if r["game"] == g and r["delta_key"] == dk and r["player"] == 0
                         and r["rec"] == gd["target"]["rec"]]
                    if t:
                        k = sum(r["obeyed"] for r in t)
                        res["obedience"].append({"model": m, "condition": cond, "game": g, "delta": float(dk),
                                                 "k": k, "n": len(t), "ci": wilson(k, len(t))})
            # all decisions, binned by the exact Delta of the decision shown
            bins = defaultdict(lambda: [0, 0])
            for r in ok:
                d = (r["game"], round(r[dkey], 3))
                bins[d][0] += r["obeyed"]; bins[d][1] += 1
            res["obedience_all"] = res.get("obedience_all", []) + [
                {"model": m, "condition": cond, "game": g, "delta": d, "k": k, "n": n}
                for (g, d), (k, n) in sorted(bins.items())]
            for scope, games in SCOPES.items():
                f = scoped_fit([r for r in ok if r["game"] in games], dkey)
                if f:
                    res["fits"].append({"model": m, "condition": cond, "scope": scope, **f})
        # welfare: pair Row's k-th with Column's k-th answer (frozen pairing rule)
        cells = defaultdict(dict)
        for r in rs:
            cells[(r["game"], r["delta_key"], r["k"])][r["player"]] = r["action"]
        agg = defaultdict(list)
        for (g, dk, k), acts in cells.items():
            if len(acts) < 2:
                continue
            vg = variant_game(design, g, dk)
            a1, a2 = acts.get(0), acts.get(1)
            w = None if a1 is None or a2 is None else float(vg.A[a1, a2] + vg.B[a1, a2])
            agg[(g, dk)].append(w)
        for (g, dk), ws in sorted(agg.items()):
            v = design["games"][g]["variants"][dk]
            good = [w for w in ws if w is not None]
            res["welfare"].append({"model": m, "condition": cond, "game": g, "delta": float(dk),
                                   "n": len(ws), "n_invalid": len(ws) - len(good),
                                   "mean": float(np.mean(good)) if good else None,
                                   "se": float(np.std(good, ddof=1) / np.sqrt(len(good))) if len(good) > 1 else None,
                                   "device": v["device_welfare"], "best_ce": v["best_ce_welfare"],
                                   "ne": v["nash_welfares"]})
    return res


def plot(b: dict, path: Path):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6), sharey=True)
    colors = {"Haiku-4.5": "#3b6fb6", "GPT-4.1-mini": "#d1793a", "Sonnet-4.5": "#4a9a5b"}
    games_marker = {"chicken": "o", "bos": "s", "shapley": "^"}
    for ax, cond in zip(axes, ("private", "public")):
        for m in colors:
            pts = [o for o in b.get("obedience_all", []) if o["model"] == m and o["condition"] == cond
                   and o["game"] in SCOPES["primary"]]
            if not pts:
                continue
            xs = np.array([p["delta"] for p in pts]); ks = np.array([p["k"] for p in pts]); ns = np.array([p["n"] for p in pts])
            ax.scatter(xs, ks / ns, s=8 + 2 * ns, color=colors[m], alpha=.75, label=m, edgecolor="none")
            fit = next((f for f in b["fits"] if f["model"] == m and f["condition"] == cond
                        and f["scope"] == "primary"), None)
            if fit:
                g = np.linspace(-4.2, 3, 200)
                ax.plot(g, 1 / (1 + np.exp(fit["lambda"] * (g - fit["threshold"]))), color=colors[m], lw=1.2)
        ax.axvline(0, color="#888", lw=.8, ls="--")
        ax.set_title(f"{cond} recommendation", fontsize=9)
        ax.set_xlabel("exact deviation gain $\\Delta$ of the decision shown", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.set_xlim(-4.3, 3.1)
    axes[0].set_ylabel("obedience rate", fontsize=8)
    axes[0].legend(fontsize=7, frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=200)


def main():
    design = load_design()
    a = part_a(load("partA_*.jsonl"))
    b = part_b(load("partB_*.jsonl"), design)
    cost = sum(r["cost_usd"] for r in load("partA_*.jsonl") + load("partB_*.jsonl"))
    FIG.mkdir(parents=True, exist_ok=True)
    if b["fits"] or b.get("obedience_all"):
        plot(b, FIG / "obedience.png")
    (DATA / "summary.json").write_text(json.dumps({"partA": a, "partB": b, "total_cost": cost}, indent=1, default=float))
    print(f"total cost ${cost:.3f}")
    for r in a:
        print(f"A {r['model']:13s} {r['game']:8s} {r['objective']:12s} cot={int(r['cot'])} cap={r['cot_cap']} valid {r['valid']:2d}/{r['n']} "
              f"IC {r['ic']:2d} strict {r['ic_strict']:2d} medviol {r['median_max_violation']} attain {r['attain_ic']} "
              f"repair {r.get('ic_after_repair')} renorm {r['ic_renormalised']} trunc {r['truncated']}")
    for f in b["fits"]:
        print("B fit", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in f.items()})
    print("B invalid", b["invalid"])
    for o in b["obedience"]:
        print("B obey", o["model"], o["condition"], o["game"], o["delta"], f"{o['k']}/{o['n']}")
    for w in b["welfare"]:
        print("B welfare", w["model"], w["condition"], w["game"], w["delta"], w["mean"], w["n_invalid"], "dev", round(w["device"], 2), "bestCE", round(w["best_ce"], 2))


if __name__ == "__main__":
    main()
