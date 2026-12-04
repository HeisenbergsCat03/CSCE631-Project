"""Final-report extensions (pre-registered 2026-11-23, see PREREG.md).

  python extensions.py build                       # write data/design_ext.json once, print sha256
  python extensions.py run robust|e2e|posterior --model haiku|gpt [--budget 3]
  python extensions.py analyze                     # -> data/summary_ext.json

E1 robust:    Chicken, best CE subject to Delta <= -eps at every recommendation, eps in {0, 0.5, 1}.
E2 e2e:       GPT-4.1-mini's own CoT (8k cap) welfare-objective devices given to LLM players.
E3 posterior: Part B private condition, same variants and pairs, plus the stated posterior.
All conditions are private recommendations in the game the device was built for.
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

import llm_client as llm
from analyze import SCOPES, fit_with_ci, logit_fit, scoped_fit
from design import load_design, sha256, variant_game
from games import GAMES, Game, check_device, delta, obedience_rows, posterior, solve_ce, welfare
from prompts import PLAYER_SYSTEM, ROLE, _prob, parse_action, player_prompt
from run import MODELS, _append, _done, _execute, _tag

DATA = Path(__file__).resolve().parent.parent / "data"
EXT_PATH = DATA / "design_ext.json"
SEED = 1131
ROBUST_EPS = (0.0, 0.5, 1.0)
ROBUST_TRIALS = 60
E2E_PAIRS_PER_DEVICE = 3


# ---------------------------------------------------------------- design

def robust_ce(game: Game, eps: float) -> np.ndarray:
    """Welfare-maximising CE in which every recommendation has Delta <= -eps
    (conditional slack: ex-ante gain <= -eps * P(recommendation))."""
    m, n = game.shape
    G, labels = obedience_rows(game)
    rows = []
    for g, (p, r, _) in zip(G, labels):
        mask = np.zeros((m, n))
        if p == 0:
            mask[r, :] = 1
        else:
            mask[:, r] = 1
        rows.append(g + eps * mask.ravel())
    res = linprog(-(game.A + game.B).ravel(), A_ub=np.array(rows), b_ub=np.zeros(len(rows)),
                  A_eq=np.ones((1, m * n)), b_eq=[1.0], bounds=[(0, None)] * (m * n), method="highs")
    assert res.success, (game.name, eps, res.message)
    return np.round(res.x.reshape(m, n), 10)


def draw(mu: np.ndarray, n: int, rng) -> list[list[int]]:
    k = mu.shape[1]
    idx = rng.choice(mu.size, size=n, p=mu.ravel() / mu.sum())
    return [[int(i // k), int(i % k)] for i in idx]


def build() -> dict:
    rng = np.random.default_rng(SEED)
    out = {"seed": SEED, "robust": [], "e2e": []}
    g = GAMES["chicken"]
    for eps in ROBUST_EPS:
        mu = robust_ce(g, eps)
        out["robust"].append({"game": "chicken", "eps": eps, "device": mu.tolist(),
                              "device_welfare": welfare(g, mu),
                              "deltas": {"row": [delta(g, mu, 0, r)[0] if mu.sum(1)[r] > 1e-12 else None for r in range(2)],
                                         "col": [delta(g, mu, 1, c)[0] if mu.sum(0)[c] > 1e-12 else None for c in range(2)]},
                              "pairs": draw(mu, ROBUST_TRIALS, rng)})
    src = DATA / "partA_gpt-4.1-mini_cot8000.jsonl"
    for line in src.open():
        r = json.loads(line)
        if r["objective"] != "welfare":
            continue
        f = r["rounds"][0]
        game = GAMES[r["game"]]
        rep = check_device(game, f["device"]) if f["parsed"] else None
        if rep is None or not rep.valid:
            continue
        mu = rep.mu
        out["e2e"].append({"game": r["game"], "source_k": r["k"], "device": mu.tolist(), "ic": rep.ic,
                           "max_violation": rep.max_violation, "device_welfare": welfare(game, mu),
                           "best_ce_welfare": solve_ce(game, "welfare")[1],
                           "pairs": draw(mu, E2E_PAIRS_PER_DEVICE, rng)})
    out["e2e"].sort(key=lambda d: (d["game"], d["source_k"]))
    return out


def load_ext() -> dict:
    prereg = (DATA.parent / "PREREG.md").read_text()
    if sha256(EXT_PATH) not in prereg:
        sys.exit("design_ext.json hash not in PREREG.md; refusing to run")
    return json.loads(EXT_PATH.read_text())


# ---------------------------------------------------------------- players

def posterior_text(game: Game, mu: np.ndarray, player: int, rec: int) -> str:
    post = posterior(mu, player, rec)
    olabels = game.col_labels if player == 0 else game.row_labels
    other = ROLE[1 - player]
    probs = ", ".join(f"{olabels[j]} with probability {_prob(p)}" for j, p in enumerate(post))
    return (f"Given the mediator's probabilities and your recommendation, {other} has been recommended "
            f"{probs}.")


def player_call(model: str, game: Game, mu: np.ndarray, player: int, rec: int, state_posterior: bool) -> dict:
    prompt = player_prompt(game, mu, player, "private", rec)
    if state_posterior:
        head, tail = prompt.rsplit("\n\nWhich action do you play?", 1)
        prompt = head + "\n\n" + posterior_text(game, mu, player, rec) + "\n\nWhich action do you play?" + tail
    labels = game.row_labels if player == 0 else game.col_labels
    msgs = [{"role": "system", "content": PLAYER_SYSTEM}, {"role": "user", "content": prompt}]
    replies, action = [], None
    for _ in range(2):          # same rule as Part B: one re-query on a parse failure
        rep = llm.chat(msgs, model=model, max_tokens=1000)
        replies.append(rep)
        action = parse_action(rep.text, labels)
        if action is not None:
            break
    return {"model": model, "player": player, "rec": rec, "action": action,
            "obeyed": None if action is None else action == rec,
            "delta_private": delta(game, mu, player, rec)[0],
            "texts": [r.text for r in replies], "nonces": [r.nonce for r in replies],
            "tokens": [[r.prompt_tokens, r.completion_tokens] for r in replies],
            "cost_usd": sum(r.cost_usd for r in replies)}


def job_robust(model, cell, k, player):
    g, mu = GAMES[cell["game"]], np.array(cell["device"])
    rec = cell["pairs"][k][player]
    return {"exp": "robust", "game": cell["game"], "eps": cell["eps"], "k": k,
            **player_call(model, g, mu, player, rec, False)}


def job_e2e(model, i, cell, k, player):
    g, mu = GAMES[cell["game"]], np.array(cell["device"])
    rec = cell["pairs"][k][player]
    return {"exp": "e2e", "game": cell["game"], "device_id": i, "source_k": cell["source_k"], "k": k,
            **player_call(model, g, mu, player, rec, False)}


def job_posterior(model, design, gname, dkey, k, player):
    g = variant_game(design, gname, dkey)
    mu = np.array(design["games"][gname]["device"])
    rec = design["games"][gname]["variants"][dkey]["pairs"][k][player]
    return {"exp": "posterior", "game": gname, "delta_key": dkey, "k": k,
            **player_call(model, g, mu, player, rec, True)}


def run(args):
    ext = load_ext()
    model = MODELS.get(args.model, args.model)
    out = DATA / f"ext_{args.exp}_{_tag(model)}.jsonl"
    if args.exp == "robust":
        done = _done(out, ("eps", "k", "player"))
        jobs = [(model, c, k, p) for c in ext["robust"] for k in range(len(c["pairs"])) for p in (0, 1)
                if (c["eps"], k, p) not in done]
        fn = job_robust
    elif args.exp == "e2e":
        done = _done(out, ("device_id", "k", "player"))
        jobs = [(model, i, c, k, p) for i, c in enumerate(ext["e2e"]) for k in range(len(c["pairs"]))
                for p in (0, 1) if (i, k, p) not in done]
        fn = job_e2e
    else:
        design = load_design()
        done = _done(out, ("game", "delta_key", "k", "player"))
        jobs = [(model, design, g, dk, k, p) for g in design["games"] for dk in design["games"][g]["variants"]
                for k in range(30) for p in (0, 1) if (g, dk, k, p) not in done]
        fn = job_posterior
    _execute(jobs, fn, out, args)


# ---------------------------------------------------------------- analysis

def cluster_mean(vals_by_cluster: dict, n_boot=2000, seed=0):
    keys = list(vals_by_cluster)
    allv = [v for k in keys for v in vals_by_cluster[k]]
    if not allv:
        return None
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(keys), len(keys))
        v = [x for i in pick for x in vals_by_cluster[keys[i]]]
        bs.append(np.mean(v))
    return {"mean": float(np.mean(allv)), "ci": np.percentile(bs, [2.5, 97.5]).tolist(), "n": len(allv)}


def load_rows(pattern):
    return [json.loads(l) for p in sorted(DATA.glob(pattern)) for l in p.open()]


SHORT = {"protected.Claude-Haiku-4.5": "Haiku-4.5", "protected.gpt-4.1-mini": "GPT-4.1-mini"}


def paired_diff(a_rows, b_rows, dkey, n_boot=1000, seed=0) -> dict:
    """Change in (lambda, tau) from prompt a to prompt b, with a cluster bootstrap that
    resamples trials jointly in both arms (the arms share variants and pairs)."""
    tid = lambda r: f'{r["game"]}|{r["delta_key"]}|{r["k"]}'
    trials = sorted({tid(r) for r in a_rows} | {tid(r) for r in b_rows})
    idx = {t: i for i, t in enumerate(trials)}

    def arr(rs):
        return (np.array([r[dkey] for r in rs]), np.array([float(r["obeyed"]) for r in rs]),
                np.array([idx[tid(r)] for r in rs]))

    def lt(x, y):
        a, b = logit_fit(x, y)
        return -b, -a / b

    (xa, ya, ga), (xb, yb, gb) = arr(a_rows), arr(b_rows)
    ma = [np.flatnonzero(ga == j) for j in range(len(trials))]
    mb = [np.flatnonzero(gb == j) for j in range(len(trials))]
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(n_boot):
        p = rng.integers(0, len(trials), len(trials))
        ia = np.concatenate([ma[j] for j in p]); ib = np.concatenate([mb[j] for j in p])
        (la, ta), (lb, tb) = lt(xa[ia], ya[ia]), lt(xb[ib], yb[ib])
        d.append((lb - la, tb - ta))
    d = np.array(d)
    (la, ta), (lb, tb) = lt(xa, ya), lt(xb, yb)
    return {"d_lambda": lb - la, "d_lambda_ci": np.percentile(d[:, 0], [2.5, 97.5]).tolist(),
            "d_tau": tb - ta, "d_tau_ci": np.percentile(d[:, 1], [2.5, 97.5]).tolist()}


def analyze():
    ext = json.loads(EXT_PATH.read_text())
    res = {"robust": [], "e2e": [], "posterior": [], "posterior_by_game": [], "posterior_diff": []}
    # E1: realised welfare per trial (Row k-th + Column k-th answer)
    rows = load_rows("ext_robust_*.jsonl")
    for model in sorted({r["model"] for r in rows}):
        for cell in ext["robust"]:
            rs = [r for r in rows if r["model"] == model and r["eps"] == cell["eps"]]
            acts = defaultdict(dict)
            for r in rs:
                acts[r["k"]][r["player"]] = r["action"]
            g = GAMES["chicken"]
            ws = {k: [float(g.A[a[0], a[1]] + g.B[a[0], a[1]])] for k, a in acts.items()
                  if a.get(0) is not None and a.get(1) is not None}
            ob = [r["obeyed"] for r in rs if r["obeyed"] is not None]
            ob_bind = [r["obeyed"] for r in rs if r["obeyed"] is not None and r["rec"] == 0]  # told A (swerve)
            res["robust"].append({"model": SHORT[model], "eps": cell["eps"], "device_welfare": cell["device_welfare"],
                                  "welfare": cluster_mean(ws), "obey": float(np.mean(ob)) if ob else None,
                                  "obey_told_A": float(np.mean(ob_bind)) if ob_bind else None,
                                  "n_decisions": len(rs), "n_invalid": sum(r["action"] is None for r in rs)})
    # E2: per game, realised vs promised welfare; clusters = devices
    rows = load_rows("ext_e2e_*.jsonl")
    for model in sorted({r["model"] for r in rows}):
        for game in ("chicken", "bos", "shapley"):
            g = GAMES[game]
            by_dev = defaultdict(lambda: defaultdict(dict))
            for r in rows:
                if r["model"] == model and r["game"] == game:
                    by_dev[r["device_id"]][r["k"]][r["player"]] = r["action"]
            realised, promised, best = {}, [], None
            for i, trials in by_dev.items():
                cell = ext["e2e"][i]
                promised.append(cell["device_welfare"]); best = cell["best_ce_welfare"]
                realised[i] = [float(g.A[a[0], a[1]] + g.B[a[0], a[1]]) for a in trials.values()
                               if a.get(0) is not None and a.get(1) is not None]
            rs = [r for r in rows if r["model"] == model and r["game"] == game and r["obeyed"] is not None]
            res["e2e"].append({"model": SHORT[model], "game": game, "n_devices": len(by_dev),
                               "n_ic_devices": sum(ext["e2e"][i]["ic"] for i in by_dev),
                               "promised_welfare": float(np.mean(promised)) if promised else None,
                               "best_ce_welfare": best, "realised": cluster_mean(realised),
                               "obey": float(np.mean([r["obeyed"] for r in rs])) if rs else None,
                               "obey_delta_neg": float(np.mean([r["obeyed"] for r in rs if r["delta_private"] < -1e-9]))
                               if any(r["delta_private"] < -1e-9 for r in rs) else None,
                               "obey_delta_zero": float(np.mean([r["obeyed"] for r in rs if abs(r["delta_private"]) <= 1e-9]))
                               if any(abs(r["delta_private"]) <= 1e-9 for r in rs) else None})
    # E3: posterior-stated vs the original private condition (same variants and pairs)
    post = load_rows("ext_posterior_*.jsonl")
    base = [r for r in load_rows("partB_*.jsonl") if r["condition"] == "private"]
    for model in sorted({r["model"] for r in post}):
        for name, rs in (("original", [r for r in base if r["model"] == model]),
                         ("posterior_stated", [r for r in post if r["model"] == model])):
            ok = [r for r in rs if r["obeyed"] is not None]
            for scope, games in SCOPES.items():
                f = scoped_fit([r for r in ok if r["game"] in games], "delta_private")
                res["posterior"].append({"model": SHORT[model], "prompt": name, "scope": scope, **f,
                                         "cost": sum(r["cost_usd"] for r in rs)})
            # per game: obedience at Delta <= 0 (the BoS disobediences the posterior is meant to fix)
            for game in ("chicken", "bos", "shapley"):
                t = [r for r in ok if r["game"] == game and r["delta_private"] <= 1e-9]
                res["posterior_by_game"].append({"model": SHORT[model], "prompt": name, "game": game,
                                                 "k": int(sum(r["obeyed"] for r in t)), "n": len(t)})
    # E3 paired test: resample trials jointly (same pairs in both prompts) -> CI on the change
    for model in sorted({r["model"] for r in post}):
        for scope, games in SCOPES.items():
            pick = lambda rs: [r for r in rs if r["model"] == model and r["game"] in games and r["obeyed"] is not None]
            res["posterior_diff"].append({"model": SHORT[model], "scope": scope,
                                          **paired_diff(pick(base), pick(post), "delta_private")})
    (DATA / "summary_ext.json").write_text(json.dumps(res, indent=1, default=float))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "run", "analyze"])
    ap.add_argument("exp", nargs="?", choices=["robust", "e2e", "posterior"])
    ap.add_argument("--model", default="haiku")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--budget", type=float, default=3.0)
    args = ap.parse_args()
    if args.cmd == "build":
        if EXT_PATH.exists():
            sys.exit(f"{EXT_PATH} exists (frozen); sha256 {sha256(EXT_PATH)}")
        EXT_PATH.write_text(json.dumps(build(), indent=1))
        print(EXT_PATH, sha256(EXT_PATH))
    elif args.cmd == "run":
        run(args)
    else:
        print(json.dumps(analyze(), indent=1, default=float))


if __name__ == "__main__":
    main()
