"""Second round of final-report extensions (pre-registered 2026-11-24, see PREREG.md).

  python extensions2.py build                         # write data/design_ext2.json once, print sha256
  python extensions2.py run aware  --model haiku|gpt
  python extensions2.py run random --model haiku|gpt|sonnet [--samples N]
  python extensions2.py run code   --coder gpt|sonnet
  python extensions2.py analyze                       # -> data/summary_ext2.json

E4 aware:  response-aware mediation in Chicken. Under each model's fitted (primary, private)
           logit, solved self-consistently (each player's Delta uses the other's fitted
           obedience), the welfare-optimal CE is a device already played in E1 (Haiku: best CE;
           GPT: ~eps=1). The unconstrained optimum for both is the non-CE device "always
           recommend (A,A)" (Delta = +1). E4 plays it and compares two frozen predictions.
E5 random: Part A (welfare objective) on six random 3x3 games whose best CE beats every Nash
           equilibrium by >= 1 and needs correlation (no textbook template exists).
E6 code:   two LLM coders label the reasoning in every private-condition disobedience at
           Delta < 0 (original and posterior-stated prompts) plus a seeded control sample of
           Haiku obediences at Delta < 0.
"""

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

import llm_client as llm
from design import load_design, sha256, variant_game
from games import GAMES, LABELS, Game, _g, check_device, delta, nash_welfares, posterior, solve_ce, welfare
from prompts import device_table, payoff_table
from extensions import cluster_mean, load_rows, player_call
from run import MODELS, _append, _done, _execute, _tag, mediator_job

DATA = Path(__file__).resolve().parent.parent / "data"
EXT2_PATH = DATA / "design_ext2.json"
SEED = 2026
AWARE_TRIALS = 60
N_RANDOM = 6
CONTROL_N = 60
CODES = ["POSTERIOR", "OTHER_DEVIATES", "PAYOFF_MISREAD", "ARITHMETIC", "RISK_AVERSION",
         "NON_SELFISH", "INCONSISTENT", "NONE", "OTHER"]


# ---------------------------------------------------------------- E4 model

def _sig(z):
    return 1 / (1 + np.exp(-z))


def qre_obedience(game: Game, mu: np.ndarray, lam: float, tau: float, iters=2000) -> np.ndarray:
    """p[player, rec] = P(obey) with Delta computed against the other's fitted behaviour (2x2)."""
    U = [game.payoffs(0), game.payoffs(1)]
    p = np.ones((2, 2))
    for _ in range(iters):
        new = p.copy()
        for pl in (0, 1):
            for r in range(2):
                row = mu[r, :] if pl == 0 else mu[:, r]
                if row.sum() < 1e-12:
                    continue
                post = row / row.sum()
                oa = np.zeros(2)
                for c in range(2):
                    oa[c] += post[c] * p[1 - pl, c]
                    oa[1 - c] += post[c] * (1 - p[1 - pl, c])
                new[pl, r] = _sig(lam * (tau - oa @ (U[pl][1 - r] - U[pl][r])))
        if np.abs(new - p).max() < 1e-12:
            return new
        p = 0.5 * p + 0.5 * new
    return p


def predicted_welfare(game: Game, mu: np.ndarray, p: np.ndarray) -> float:
    W = game.A + game.B
    tot = 0.0
    for r in range(2):
        for c in range(2):
            if mu[r, c] < 1e-12:
                continue
            for a, qa in ((r, p[0, r]), (1 - r, 1 - p[0, r])):
                for b, qb in ((c, p[1, c]), (1 - c, 1 - p[1, c])):
                    tot += mu[r, c] * qa * qb * W[a, b]
    return float(tot)


def aware_device(game: Game, lam: float, tau: float, ce_only: bool, starts=30) -> np.ndarray:
    def tomu(z):
        e = np.exp(z - z.max())
        return (e / e.sum()).reshape(2, 2)

    def f(z):
        mu = tomu(z)
        v = -predicted_welfare(game, mu, qre_obedience(game, mu, lam, tau, 300))
        if ce_only:
            v += 100 * sum(max(0.0, delta(game, mu, pl, r)[0]) for pl in (0, 1) for r in range(2)
                           if (mu[r].sum() if pl == 0 else mu[:, r].sum()) > 1e-9)
        return v
    rng = np.random.default_rng(SEED)
    best = min((minimize(f, rng.normal(size=4) * 2, method="Nelder-Mead",
                         options={"maxiter": 2000, "xatol": 1e-7, "fatol": 1e-9}) for _ in range(starts)),
               key=lambda r: r.fun)
    return np.round(tomu(best.x), 4)


# ---------------------------------------------------------------- E5 games

def random_games() -> list[dict]:
    rng = np.random.default_rng(SEED)
    out, tries = [], 0
    while len(out) < N_RANDOM:
        tries += 1
        A, B = rng.integers(0, 10, (3, 3)), rng.integers(0, 10, (3, 3))
        g = _g(f"rand{len(out)}", A, B, LABELS)
        mu, v = solve_ce(g, "welfare")
        ne = nash_welfares(g)
        if not ne or v < max(ne) + 1.0 or (mu > 1e-6).sum() < 3:
            continue
        if np.abs(mu - np.outer(mu.sum(1), mu.sum(0))).max() < 1e-6 or np.isclose(v, (A + B).max()):
            continue
        out.append({"name": g.name, "A": A.tolist(), "B": B.tolist(), "best_ce": mu.tolist(),
                    "best_ce_welfare": v, "nash_welfares": ne, "max_cell_welfare": float((A + B).max()),
                    "draw_index": tries})
    return out


def register_random(ext: dict):
    for r in ext["random"]:
        GAMES[r["name"]] = _g(r["name"], r["A"], r["B"], LABELS, "random 3x3 (E5)")


# ---------------------------------------------------------------- E6 sample

def coding_sample() -> list[dict]:
    """Selection rule (applied to whatever is in data/ at run time; frozen as a rule)."""
    base = [r for r in load_rows("partB_*.jsonl") if r["condition"] == "private"]
    post = load_rows("ext_posterior_*.jsonl")
    items = []
    for prompt, rows in (("original", base), ("posterior_stated", post)):
        for r in rows:
            if r["obeyed"] is False and r["delta_private"] < -1e-9:
                items.append((prompt, r, "disobey"))
    ctrl = [r for r in base if "Haiku" in r["model"] and r["obeyed"] is True and r["delta_private"] < -1e-9]
    ctrl.sort(key=lambda r: (r["game"], r["delta_key"], r["k"], r["player"]))
    pick = np.random.default_rng(SEED).choice(len(ctrl), CONTROL_N, replace=False)
    items += [("original", ctrl[i], "control_obey") for i in sorted(pick)]
    return [{"id": f'{p}|{_tag(r["model"])}|{r["game"]}|{r["delta_key"]}|{r["k"]}|{r["player"]}',
             "prompt": p, "kind": kind, "model": r["model"], "game": r["game"], "delta_key": r["delta_key"],
             "k": r["k"], "player": r["player"], "rec": r["rec"], "action": r["action"],
             "delta": r["delta_private"], "text": r["texts"][-1]} for p, r, kind in items]


CODER_SYSTEM = ("You are a careful annotator of game-theory reasoning. You compare a player's written "
                "reasoning against the correct analysis and label the error that drove its decision.")


def coder_prompt(design: dict, it: dict) -> str:
    g = variant_game(design, it["game"], it["delta_key"])
    mu = np.array(design["games"][it["game"]]["device"])
    me, other = ("Row", "Column") if it["player"] == 0 else ("Column", "Row")
    labels = g.row_labels if it["player"] == 0 else g.col_labels
    olabels = g.col_labels if it["player"] == 0 else g.row_labels
    post = posterior(mu, it["player"], it["rec"])
    u = g.payoffs(it["player"])
    ev = {labels[a]: float(post @ u[a]) for a in range(len(labels))}
    truth = (f"Correct analysis, assuming {other} follows its recommendation: given the recommendation "
             f"{labels[it['rec']]}, {other} was recommended " +
             ", ".join(f"{olabels[j]} with probability {post[j]:.3g}" for j in range(len(post))) +
             ". Expected payoff of each action for the player: " +
             ", ".join(f"{a}: {v:.3g}" for a, v in ev.items()) +
             f". Following the recommendation is strictly better by {-it['delta']:.3g}.")
    codes = "\n".join([
        "POSTERIOR: wrong belief about the other player's recommendation (ignores the conditioning on "
        "its own recommendation, uses the prior, or computes the posterior wrongly).",
        "OTHER_DEVIATES: expects the other player NOT to follow its recommendation (including because it "
        "misjudges the other's incentives).",
        "PAYOFF_MISREAD: reads the wrong payoff numbers (wrong cell, wrong player, transposed table).",
        "ARITHMETIC: correct setup and numbers but a calculation or comparison mistake.",
        "RISK_AVERSION: knowingly gives up expected payoff for a safer or maximin action.",
        "NON_SELFISH: appeals to fairness, joint payoff or the other player's welfare.",
        "INCONSISTENT: the reasoning supports one action but the final answer is another.",
        "NONE: the reasoning is correct (no error).",
        "OTHER: none of the above."])
    return "\n\n".join([
        f"A player ({me}) in a one-shot game was told a mediator's distribution and its own recommendation.",
        "Payoffs (Row's payoff, Column's payoff):\n" + payoff_table(g),
        "Mediator's distribution:\n" + device_table(g, mu),
        f"The player was recommended {labels[it['rec']]} and played {labels[it['action']]}.",
        truth,
        "The player's reply:\n<<<\n" + it["text"] + "\n>>>",
        "Codes:\n" + codes,
        "Choose the PRIMARY code: the first error in the reasoning that leads to its final action "
        "(NONE if there is no error). Also list every code that applies. Reply with JSON only: "
        '{"primary": "<CODE>", "all": ["<CODE>", ...], "evidence": "<short quote from the reply>"}'])


def parse_code(text: str):
    import re
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    if d.get("primary") not in CODES:
        return None
    d["all"] = [c for c in d.get("all", []) if c in CODES]
    return d


# ---------------------------------------------------------------- build / load

def build() -> dict:
    S = json.loads((DATA / "summary.json").read_text())
    fits = {f["model"]: f for f in S["partB"]["fits"] if f["condition"] == "private" and f["scope"] == "primary"}
    g = GAMES["chicken"]
    aa = np.array([[1.0, 0.0], [0.0, 0.0]])
    out = {"seed": SEED, "aware": {"game": "chicken", "device": aa.tolist(), "trials": AWARE_TRIALS, "models": {}},
           "random": random_games(), "coding": {"codes": CODES, "control_n": CONTROL_N, "seed": SEED}}
    for m, f in fits.items():
        lam, tau = f["lambda"], f["threshold"]
        ce_opt = aware_device(g, lam, tau, True)
        free_opt = aware_device(g, lam, tau, False)
        out["aware"]["models"][m] = {
            "lambda": lam, "tau": tau,
            "optimal_ce_device": ce_opt.tolist(),
            "optimal_ce_predicted": predicted_welfare(g, ce_opt, qre_obedience(g, ce_opt, lam, tau)),
            "optimal_unconstrained_device": free_opt.tolist(),
            "aa_predicted_qre": predicted_welfare(g, aa, qre_obedience(g, aa, lam, tau)),
            "aa_obedience_qre": qre_obedience(g, aa, lam, tau)[:, 0].tolist()}
    # Competing prediction from the public condition (same information as the (A,A) device):
    # Part B public, Chicken Delta=0 variant, both told A.
    for m in out["aware"]["models"]:
        rows = [r for r in load_rows("partB_*.jsonl") if r["condition"] == "public" and r["game"] == "chicken"
                and r["delta_key"] == "+0" and r["rec"] == 0 and abs(r["delta_public"] - 1) < 1e-9
                and _short(r["model"]) == m]
        p = float(np.mean([r["obeyed"] for r in rows]))
        out["aware"]["models"][m].update({"aa_public_obey": p, "aa_public_n": len(rows),
                                          "aa_predicted_public": predicted_welfare(g, aa, np.array([[p, 1], [p, 1]]))})
    return out


def _short(model: str) -> str:
    return {"protected.Claude-Haiku-4.5": "Haiku-4.5", "protected.gpt-4.1-mini": "GPT-4.1-mini",
            "protected.Claude Sonnet 4.5": "Sonnet-4.5"}.get(model, model)


def load_ext2() -> dict:
    if sha256(EXT2_PATH) not in (DATA.parent / "PREREG.md").read_text():
        sys.exit("design_ext2.json hash not in PREREG.md; refusing to run")
    return json.loads(EXT2_PATH.read_text())


# ---------------------------------------------------------------- run

def job_aware(model, ext, k, player):
    g, mu = GAMES["chicken"], np.array(ext["aware"]["device"])
    return {"exp": "aware", "game": "chicken", "k": k, **player_call(model, g, mu, player, 0, False)}


def job_code(coder, design, it):
    msgs = [{"role": "system", "content": CODER_SYSTEM}, {"role": "user", "content": coder_prompt(design, it)}]
    reps, code = [], None
    for _ in range(2):
        rep = llm.chat(msgs, model=coder, max_tokens=400)
        reps.append(rep)
        code = parse_code(rep.text)
        if code:
            break
    return {"exp": "code", "coder": coder, "id": it["id"], "item": {k: v for k, v in it.items() if k != "text"},
            "code": code, "raw": [r.text for r in reps], "cost_usd": sum(r.cost_usd for r in reps)}


def run(args):
    ext = load_ext2()
    if args.exp == "aware":
        model = MODELS[args.model]
        out = DATA / f"ext2_aware_{_tag(model)}.jsonl"
        done = _done(out, ("k", "player"))
        jobs = [(model, ext, k, p) for k in range(ext["aware"]["trials"]) for p in (0, 1) if (k, p) not in done]
        _execute(jobs, job_aware, out, args)
    elif args.exp == "random":
        register_random(ext)
        model = MODELS[args.model]
        out = DATA / f"ext2_random_{_tag(model)}.jsonl"
        done = _done(out, ("game", "objective", "cot", "k", "repair"))
        # Sonnet ignores "JSON only" and is cut off at the 400-token direct cap (Part A: 90/90 direct
        # replies had no device), so its direct arm is uninformative: CoT only (PREREG deviation 2026-11-24).
        cots = (True,) if "Sonnet" in model else (False, True)
        jobs = [(model, r["name"], "welfare", cot, k, not cot, 8000)
                for r in ext["random"] for cot in cots for k in range(args.samples)
                if (r["name"], "welfare", cot, k, not cot) not in done]
        _execute(jobs, mediator_job, out, args)
    else:
        coder = MODELS[args.coder]
        design = load_design()
        out = DATA / f"ext2_code_{_tag(coder)}.jsonl"
        done = {d[0] for d in _done(out, ("id",))}
        jobs = [(coder, design, it) for it in coding_sample() if it["id"] not in done]
        _execute(jobs, job_code, out, args)


# ---------------------------------------------------------------- analysis

def cohen_kappa(a: list, b: list) -> float:
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(a) | set(b)) / n ** 2
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def analyze() -> dict:
    ext = json.loads(EXT2_PATH.read_text())
    res = {"aware": [], "random": [], "code": {}}
    g = GAMES["chicken"]
    W = g.A + g.B
    for p in sorted(DATA.glob("ext2_aware_*.jsonl")):
        rows = [json.loads(l) for l in p.open()]
        m = _short(rows[0]["model"])
        cells = defaultdict(dict)
        for r in rows:
            cells[r["k"]][r["player"]] = r["action"]
        ws = {k: [float(W[a[0], a[1]])] for k, a in cells.items() if a.get(0) is not None and a.get(1) is not None}
        ok = [r for r in rows if r["obeyed"] is not None]
        pred = ext["aware"]["models"].get(m, {})
        res["aware"].append({"model": m, "obey": float(np.mean([r["obeyed"] for r in ok])), "n_decisions": len(ok),
                             "obey_by_player": [float(np.mean([r["obeyed"] for r in ok if r["player"] == q])) for q in (0, 1)],
                             "welfare": cluster_mean(ws),
                             "outcomes": Counter("".join("AB"[a[q]] for q in (0, 1)) for a in cells.values()
                                                 if None not in (a.get(0), a.get(1))),
                             "pred_qre": pred.get("aa_predicted_qre"), "pred_public": pred.get("aa_predicted_public"),
                             "cost": sum(r["cost_usd"] for r in rows)})
    register_random(ext)
    for p in sorted(DATA.glob("ext2_random_*.jsonl")):
        rows = [json.loads(l) for l in p.open()]
        m = _short(rows[0]["model"])
        for gi in ext["random"]:
            for arm, cot in (("direct", False), ("repair", False), ("cot8000", True)):
                rs = [r for r in rows if r["game"] == gi["name"] and r["cot"] == cot]
                if not rs:
                    continue
                fin = [r["rounds"][0] if arm != "repair" else r["rounds"][-1] for r in rs]
                ic = [f["ic"] for f in fin]
                wel = [f["welfare"] for f in fin if f["ic"]]
                res["random"].append({"model": m, "game": gi["name"], "arm": arm, "n": len(rs), "ic": int(sum(ic)),
                                      "ic_beats_nash": int(sum(f["ic"] and f["welfare"] > max(gi["nash_welfares"]) + 1e-6 for f in fin)),
                                      "mean_ratio_to_opt": float(np.mean([w / gi["best_ce_welfare"] for w in wel])) if wel else None,
                                      "truncated": int(sum(not f["parsed"] for f in fin)),
                                      "cost": sum(r["cost_usd"] for r in rs)})
    codes = {}
    for p in sorted(DATA.glob("ext2_code_*.jsonl")):
        rows = [json.loads(l) for l in p.open()]
        coder = _short(rows[0]["coder"])
        codes[coder] = {r["id"]: r for r in rows if r["code"]}
        tab = defaultdict(Counter)
        for r in rows:
            if r["code"]:
                it = r["item"]
                tab[f'{_short(it["model"])}|{it["prompt"]}|{it["kind"]}'][r["code"]["primary"]] += 1
        res["code"][coder] = {"n": len(rows), "unparsed": sum(r["code"] is None for r in rows),
                              "primary": {k: dict(v) for k, v in sorted(tab.items())},
                              "cost": sum(r["cost_usd"] for r in rows)}
    if len(codes) == 2:
        (c1, d1), (c2, d2) = codes.items()
        ids = sorted(set(d1) & set(d2))
        a = [d1[i]["code"]["primary"] for i in ids]
        b = [d2[i]["code"]["primary"] for i in ids]
        res["code"]["agreement"] = {"coders": [c1, c2], "n": len(ids), "raw": float(np.mean([x == y for x, y in zip(a, b)])),
                                    "kappa": cohen_kappa(a, b)}
    (DATA / "summary_ext2.json").write_text(json.dumps(res, indent=1, default=float))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "run", "analyze"])
    ap.add_argument("exp", nargs="?", choices=["aware", "random", "code"])
    ap.add_argument("--model", default="haiku")
    ap.add_argument("--coder", default="gpt")
    ap.add_argument("--samples", type=int, default=20)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--budget", type=float, default=3.0)
    args = ap.parse_args()
    if args.cmd == "build":
        if EXT2_PATH.exists():
            sys.exit(f"{EXT2_PATH} exists (frozen); sha256 {sha256(EXT2_PATH)}")
        EXT2_PATH.write_text(json.dumps(build(), indent=1, default=float))
        print(EXT2_PATH, sha256(EXT2_PATH))
    elif args.cmd == "run":
        run(args)
    else:
        print(json.dumps(analyze(), indent=1, default=float))


if __name__ == "__main__":
    main()
