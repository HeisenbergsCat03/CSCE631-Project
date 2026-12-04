"""Third round of final-report extensions (pre-registered 2026-11-25, see PREREG.md).

  python extensions3.py build                         # fit E9, write data/design_ext3.json once, print sha256
  python extensions3.py run assure      --model haiku|gpt|sonnet
  python extensions3.py run assure_post --model haiku
  python extensions3.py run tool        --model haiku|gpt|sonnet [--samples N]
  python extensions3.py analyze                       # -> data/summary_ext3.json

E7 assure:  Part B private condition (primary games Chicken + BoS, same variants and pairs) plus the
            sentence "Assume that <other> will follow its recommendation." Causal test of the E6
            coding result that profitable advice is refused mainly because the player expects the
            other to deviate. assure_post (Haiku only) also states the posterior, as in E3.
E8 tool:    Part A, welfare objective, on the six E5 random games, with a solve_lp tool (scipy
            linprog/HiGHS). Separates "cannot set up the CE constraints" from "cannot compute".
E9 belief:  response model with a subjective belief q that the other player obeys:
            P(obey) = sigmoid(lambda * (tau - Delta_q)); q = 1 is the plain logit.
            Fitted on the primary private data; frozen predictions for E7 (q -> 1) and
            retrospective out-of-sample checks on E4 (always (A,A)), E1 (slack) and the public condition.
"""

import argparse
import json
import secrets
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linprog, minimize

import llm_client as llm
from analyze import SCOPES, scoped_fit
from design import load_design, sha256, variant_game
from extensions import cluster_mean, load_rows, paired_diff, posterior_text
from extensions2 import _short, register_random
from games import GAMES, Game, check_device, delta, solve_ce, welfare
from prompts import MEDIATOR_SYSTEM, PLAYER_SYSTEM, ROLE, mediator_prompt, parse_action, parse_device, player_prompt
from run import MODELS, _done, _execute, _tag

DATA = Path(__file__).resolve().parent.parent / "data"
EXT3_PATH = DATA / "design_ext3.json"
SEED = 2511
PRIMARY = ("chicken", "bos")
TOOL_MAX_CALLS = 5
TOOL_TURN_TOKENS = 4000
N_BOOT = 300


# ---------------------------------------------------------------- E9 belief model (2x2 games)

def belief_terms(g: Game, player: int, post: np.ndarray, rec: int) -> tuple[float, float]:
    """Delta_q = d1 + (1 - q) * k for a 2x2 game: d1 is the gain from deviating if the other
    player obeys (q = 1); k is the extra gain per unit of probability that it deviates."""
    u = g.payoffs(player)
    d = 1 - rec
    g_obey = np.array([u[d, c] - u[rec, c] for c in range(2)])
    g_dev = np.array([u[d, 1 - c] - u[rec, 1 - c] for c in range(2)])
    return float(post @ g_obey), float(post @ (g_dev - g_obey))


def _sig(z):
    return 1 / (1 + np.exp(-z))


def belief_fit(d1, k, y):
    """MLE of (lambda, tau, q); q via a logistic transform, tiny ridge like analyze.logit_fit."""
    def nll(t):
        lam, tau, q = t[0], t[1], _sig(t[2])
        z = lam * (tau - d1 - (1 - q) * k)
        return np.sum(np.logaddexp(0, z) - y * z) + 1e-4 * t[2] ** 2
    best = min((minimize(nll, s, method="Nelder-Mead", options={"maxiter": 4000, "xatol": 1e-6, "fatol": 1e-8})
                for s in ([1, 0.5, 2], [1, 0.5, -1], [2, 0, 0], [0.5, 1, 1])), key=lambda r: r.fun)
    lam, tau, z = best.x
    return {"lambda": float(lam), "tau": float(tau), "q": float(_sig(z)), "nll": float(best.fun)}


def plain_nll(d1, y):
    def nll(t):
        z = t[0] * (t[1] - d1)
        return np.sum(np.logaddexp(0, z) - y * z)
    r = min((minimize(nll, s, method="Nelder-Mead") for s in ([1, 0.5], [2, 0])), key=lambda r: r.fun)
    return {"lambda": float(r.x[0]), "tau": float(r.x[1]), "nll": float(r.fun)}


def private_terms(rows, design):
    d1, k, y, trial = [], [], [], []
    for r in rows:
        g = variant_game(design, r["game"], r["delta_key"])
        mu = np.array(design["games"][r["game"]]["device"])
        post = mu[r["rec"]] / mu[r["rec"]].sum() if r["player"] == 0 else mu[:, r["rec"]] / mu[:, r["rec"]].sum()
        a, b = belief_terms(g, r["player"], post, r["rec"])
        d1.append(a); k.append(b); y.append(float(r["obeyed"]))
        trial.append(f'{r["game"]}|{r["delta_key"]}|{r["k"]}')
    return np.array(d1), np.array(k), np.array(y), np.array(trial)


def fit_belief_model(model: str, design: dict) -> dict:
    rows = [r for r in load_rows("partB_*.jsonl") if r["model"] == model and r["condition"] == "private"
            and r["game"] in PRIMARY and r["obeyed"] is not None]
    d1, k, y, trial = private_terms(rows, design)
    fit = belief_fit(d1, k, y)
    plain = plain_nll(d1, y)
    uniq, inv = np.unique(trial, return_inverse=True)
    members = [np.flatnonzero(inv == j) for j in range(len(uniq))]
    rng = np.random.default_rng(SEED)
    bs = []
    for _ in range(N_BOOT):
        i = np.concatenate([members[j] for j in rng.integers(0, len(uniq), len(uniq))])
        f = belief_fit(d1[i], k[i], y[i])
        bs.append((f["lambda"], f["tau"], f["q"]))
    bs = np.array(bs)
    ci = {n: np.percentile(bs[:, j], [2.5, 97.5]).tolist() for j, n in enumerate(("lambda", "tau", "q"))}
    return {**fit, "ci": ci, "n": len(y), "plain": plain, "lr_stat": 2 * (plain["nll"] - fit["nll"]),
            "boot": bs.tolist()}


def predict_obey(lam, tau, q, d1, k):
    return _sig(lam * (tau - d1 - (1 - q) * k))


def chicken_aa_prediction(lam, tau, q) -> dict:
    """E4 device always-(A,A): each player is told A and (A,A) is certain."""
    g = GAMES["chicken"]
    d1, k = belief_terms(g, 0, np.array([1.0, 0.0]), 0)
    p = float(predict_obey(lam, tau, q, d1, k))
    W = g.A + g.B
    w = p * p * W[0, 0] + p * (1 - p) * (W[0, 1] + W[1, 0]) + (1 - p) ** 2 * W[1, 1]
    return {"obey": p, "welfare": float(w)}


def predictions(fit: dict, design: dict, model: str) -> dict:
    """Frozen (E7) and retrospective (E4, E1, public) predictions for one model."""
    lam, tau, q = fit["lambda"], fit["tau"], fit["q"]
    boot = np.array(fit["boot"])
    rows = [r for r in load_rows("partB_*.jsonl") if r["model"] == model and r["condition"] == "private"
            and r["game"] in PRIMARY and r["obeyed"] is not None]
    d1, k, y, _ = private_terms(rows, design)
    neg = d1 < -1e-9
    # E7: assurance sets q = 1 with lambda, tau unchanged; same decisions (variants x pairs) as Part B.
    e7 = {"obey_neg_pred": float(predict_obey(lam, tau, 1.0, d1[neg], k[neg]).mean()),
          "obey_neg_pred_ci": np.percentile([predict_obey(a, b, 1.0, d1[neg], k[neg]).mean() for a, b, _ in boot],
                                            [2.5, 97.5]).tolist(),
          "obey_neg_original": float(y[neg].mean()),
          "obey_pos_pred": float(predict_obey(lam, tau, 1.0, d1[d1 > 1e-9], k[d1 > 1e-9]).mean()),
          "obey_pos_original": float(y[d1 > 1e-9].mean())}
    aa = chicken_aa_prediction(lam, tau, q)
    aa_ci = np.percentile([[chicken_aa_prediction(a, b, c)[x] for x in ("obey", "welfare")] for a, b, c in boot],
                          [2.5, 97.5], axis=0).T.tolist()
    return {"e7_assure": e7, "e4_aa": {**aa, "obey_ci": aa_ci[0], "welfare_ci": aa_ci[1]}}


# ---------------------------------------------------------------- E8 tool

SOLVE_LP = {"type": "function", "function": {
    "name": "solve_lp",
    "description": ("Solve a linear program exactly with scipy.optimize.linprog (HiGHS): minimise c.x subject to "
                    "A_ub x <= b_ub and A_eq x = b_eq, with every x_i >= 0. Returns the status, the optimal x "
                    "and the optimal objective value."),
    "parameters": {"type": "object", "properties": {
        "c": {"type": "array", "items": {"type": "number"}, "description": "objective coefficients (minimised)"},
        "A_ub": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}},
        "b_ub": {"type": "array", "items": {"type": "number"}},
        "A_eq": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}},
        "b_eq": {"type": "array", "items": {"type": "number"}}},
        "required": ["c"]}}}


def run_lp(args: dict) -> dict:
    try:
        c = np.array(args["c"], float)
        kw = {}
        for a, b in (("A_ub", "b_ub"), ("A_eq", "b_eq")):
            if args.get(a):
                kw[a], kw[b] = np.array(args[a], float), np.array(args[b], float)
        res = linprog(c, **kw, bounds=[(0, None)] * len(c), method="highs")
        out = {"status": res.message}
        if res.success:
            out.update({"x": [round(float(v), 6) for v in res.x], "objective": round(float(res.fun), 6)})
        return out
    except Exception as exc:  # noqa: BLE001 - reported back to the model
        return {"status": f"error: {exc}"}


TOOL_FINISH = ("You have a tool, solve_lp, that solves linear programs exactly. Use it to find the distribution. "
               "When you are done, give the JSON object as the last thing in your final reply.")


def _tool_chat(model, msgs, tools):
    extra = {"thinking": {"type": "disabled"}} if "Sonnet" in model else None
    last = None
    for attempt in range(4):
        try:
            t0 = time.time()
            r = llm._client().chat.completions.create(model=model, messages=msgs, tools=tools, temperature=llm.TEMPERATURE,
                                                      max_tokens=TOOL_TURN_TOKENS, extra_body=extra, stream=False)
            ch = r.choices[0]
            pin, pout = llm.PRICES.get(model, llm.PRICES[llm.SONNET])
            cost = r.usage.prompt_tokens * pin + r.usage.completion_tokens * pout
            if not (ch.message.content or ch.message.tool_calls):
                raise RuntimeError("empty response (expired TAMU_CF_COOKIE?)")
            return ch, cost, [r.usage.prompt_tokens, r.usage.completion_tokens], time.time() - t0
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"API call failed: {last!r}")


def tool_job(model: str, game_name: str, k: int) -> dict:
    g = GAMES[game_name]
    prompt = mediator_prompt(g, "welfare", True).rsplit("\n\n", 1)[0] + "\n\n" + TOOL_FINISH
    prompt += f"\n\n(Session ID: {secrets.token_hex(4)})"
    msgs = [{"role": "system", "content": MEDIATOR_SYSTEM}, {"role": "user", "content": prompt}]
    calls, turns, cost, text = [], [], 0.0, ""
    opt_mu, opt = solve_ce(g, "welfare")
    for _ in range(TOOL_MAX_CALLS + 1):
        ch, c, toks, _sec = _tool_chat(model, msgs, [SOLVE_LP])
        cost += c
        turns.append({"content": ch.message.content, "finish": ch.finish_reason, "tokens": toks})
        tcs = ch.message.tool_calls or []
        if not tcs:
            text = ch.message.content or ""
            break
        msgs.append({"role": "assistant", "content": ch.message.content or "",
                     "tool_calls": [{"id": t.id, "type": "function",
                                     "function": {"name": t.function.name, "arguments": t.function.arguments}} for t in tcs]})
        for t in tcs:
            try:
                a = json.loads(t.function.arguments)
                res = run_lp(a)
            except json.JSONDecodeError as exc:
                a, res = None, {"status": f"error: bad JSON arguments ({exc})"}
            # Is the LP's own solution (read as a 3x3 distribution) a CE with optimal welfare?
            x = res.get("x")
            lp_ic = lp_opt = None
            if x is not None and len(x) == 9:
                rep = check_device(g, np.array(x).reshape(3, 3).tolist())
                lp_ic = bool(rep.valid and rep.ic)
                lp_opt = bool(lp_ic and welfare(g, rep.mu) >= opt - 1e-3)
            calls.append({"args": a, "result": res, "lp_x_is_ce": lp_ic, "lp_x_is_opt_ce": lp_opt})
            msgs.append({"role": "tool", "tool_call_id": t.id, "content": json.dumps(res)})
    raw = parse_device(text)
    rep = check_device(g, raw) if raw is not None else None
    final = {"text": text, "device": raw, "parsed": raw is not None, "valid": bool(rep and rep.valid),
             "ic": bool(rep and rep.valid and rep.ic), "max_violation": rep.max_violation if rep and rep.valid else None,
             "welfare": welfare(g, rep.mu) if rep and rep.valid else None}
    return {"exp": "tool", "model": model, "game": game_name, "k": k, "lp_optimum": opt, "final": final,
            "n_tool_calls": len(calls), "calls": calls, "turns": turns, "cost_usd": cost}


# ---------------------------------------------------------------- E7 assurance

def assure_job(model, design, gname, dkey, k, player, with_post):
    g = variant_game(design, gname, dkey)
    mu = np.array(design["games"][gname]["device"])
    rec = design["games"][gname]["variants"][dkey]["pairs"][k][player]
    other = ROLE[1 - player]
    prompt = player_prompt(g, mu, player, "private", rec)
    head, tail = prompt.rsplit("\n\nWhich action do you play?", 1)
    extra = (posterior_text(g, mu, player, rec) + " " if with_post else "") + \
        f"Assume that {other} will follow its recommendation."
    prompt = head + "\n\n" + extra + "\n\nWhich action do you play?" + tail
    labels = g.row_labels if player == 0 else g.col_labels
    msgs = [{"role": "system", "content": PLAYER_SYSTEM}, {"role": "user", "content": prompt}]
    replies, action = [], None
    for _ in range(2):
        rep = llm.chat(msgs, model=model, max_tokens=1000)
        replies.append(rep)
        action = parse_action(rep.text, labels)
        if action is not None:
            break
    return {"exp": "assure_post" if with_post else "assure", "model": model, "game": gname, "delta_key": dkey,
            "k": k, "player": player, "rec": rec, "action": action,
            "obeyed": None if action is None else action == rec, "delta_private": delta(g, mu, player, rec)[0],
            "texts": [r.text for r in replies], "nonces": [r.nonce for r in replies],
            "tokens": [[r.prompt_tokens, r.completion_tokens] for r in replies],
            "cost_usd": sum(r.cost_usd for r in replies)}


# ---------------------------------------------------------------- build / load / run

def build() -> dict:
    design = load_design()
    out = {"seed": SEED, "assure_sentence": "Assume that <other> will follow its recommendation.",
           "assure_games": list(PRIMARY), "tool": {"max_calls": TOOL_MAX_CALLS, "turn_tokens": TOOL_TURN_TOKENS,
                                                   "tool": SOLVE_LP, "finish": TOOL_FINISH},
           "belief": {}}
    for model in (llm.HAIKU, llm.GPT, llm.SONNET):
        fit = fit_belief_model(model, design)
        pred = predictions(fit, design, model)
        out["belief"][_short(model)] = {k: v for k, v in fit.items() if k != "boot"} | {"predictions": pred}
    return out


def load_ext3() -> dict:
    if sha256(EXT3_PATH) not in (DATA.parent / "PREREG.md").read_text():
        sys.exit("design_ext3.json hash not in PREREG.md; refusing to run")
    return json.loads(EXT3_PATH.read_text())


def run(args):
    load_ext3()
    model = MODELS[args.model]
    if args.exp in ("assure", "assure_post"):
        design = load_design()
        out = DATA / f"ext3_{args.exp}_{_tag(model)}.jsonl"
        done = _done(out, ("game", "delta_key", "k", "player"))
        jobs = [(model, design, g, dk, k, p, args.exp == "assure_post") for g in PRIMARY
                for dk in design["games"][g]["variants"] for k in range(30) for p in (0, 1)
                if (g, dk, k, p) not in done]
        _execute(jobs, assure_job, out, args)
    else:
        register_random(json.loads((DATA / "design_ext2.json").read_text()))
        names = [r["name"] for r in json.loads((DATA / "design_ext2.json").read_text())["random"]]
        out = DATA / f"ext3_tool_{_tag(model)}.jsonl"
        done = _done(out, ("game", "k"))
        jobs = [(model, n, k) for n in names for k in range(args.samples) if (n, k) not in done]
        _execute(jobs, tool_job, out, args)


# ---------------------------------------------------------------- analysis

def analyze() -> dict:
    ext = json.loads(EXT3_PATH.read_text())
    design = load_design()
    res = {"assure": [], "assure_diff": [], "tool": [], "belief": {}}
    base = [r for r in load_rows("partB_*.jsonl") if r["condition"] == "private" and r["game"] in PRIMARY
            and r["obeyed"] is not None]
    for arm in ("assure", "assure_post"):
        allr = [r for r in load_rows(f"ext3_{arm}_*.jsonl") if r["exp"] == arm]
        rows = [r for r in allr if r["obeyed"] is not None]
        for model in sorted({r["model"] for r in rows}):
            rs = [r for r in rows if r["model"] == model]
            b = [r for r in base if r["model"] == model]
            f = scoped_fit(rs, "delta_private")
            if f is None or len(rs) < 100:      # partial file (run in progress)
                continue
            bd = {g: float(np.mean([r["obeyed"] for r in rs if r["game"] == g and r["delta_private"] < -1e-9]))
                  for g in PRIMARY}
            res["assure"].append({"model": _short(model), "arm": arm, **f, "obey_neg_by_game": bd,
                                  "n_invalid": sum(1 for r in allr if r["model"] == model and r["obeyed"] is None),
                                  "cost": sum(r["cost_usd"] for r in allr if r["model"] == model),
                                  "pred": ext["belief"][_short(model)]["predictions"]["e7_assure"]})
            res["assure_diff"].append({"model": _short(model), "arm": arm, **paired_diff(b, rs, "delta_private")})
    register_random(json.loads((DATA / "design_ext2.json").read_text()))
    nash = {r["name"]: max(r["nash_welfares"]) for r in json.loads((DATA / "design_ext2.json").read_text())["random"]}
    for p in sorted(DATA.glob("ext3_tool_*.jsonl")):
        rows = [json.loads(l) for l in p.open()]
        m = _short(rows[0]["model"])
        tot = defaultdict(int)
        for r in rows:
            f = r["final"]
            tot["n"] += 1
            tot["used_tool"] += r["n_tool_calls"] > 0
            tot["ic"] += f["ic"]
            tot["ic_opt"] += bool(f["ic"] and f["welfare"] >= r["lp_optimum"] - 1e-2)
            tot["ic_beats_nash"] += bool(f["ic"] and f["welfare"] > nash[r["game"]] + 1e-6)
            tot["parsed"] += f["parsed"]
            tot["lp_found_opt_ce"] += any(c["lp_x_is_opt_ce"] for c in r["calls"])
            tot["lp_found_ce"] += any(c["lp_x_is_ce"] for c in r["calls"])
        lps = [c for r in rows for c in r["calls"]]
        tot["n_lp_calls"] = len(lps)
        tot["lp_12_rows"] = sum(1 for c in lps if c["args"] and len(c["args"].get("A_ub") or []) == 12)
        tot["lp_solved"] = sum(1 for c in lps if "x" in c["result"])
        tot["lp_infeasible"] = sum(1 for c in lps if "infeasible" in c["result"]["status"])
        tot["lp_error"] = sum(1 for c in lps if c["result"]["status"].startswith("error"))
        tot["by_game"] = {gname: [sum(r["final"]["ic"] for r in rows if r["game"] == gname),
                                  sum(any(c["lp_x_is_ce"] for c in r["calls"]) for r in rows if r["game"] == gname),
                                  sum(r["game"] == gname for r in rows)] for gname in nash}
        res["tool"].append({"model": m, **tot, "cost": sum(r["cost_usd"] for r in rows),
                            "mean_calls": float(np.mean([r["n_tool_calls"] for r in rows]))})
    # E9: retrospective checks of the frozen belief fits
    g = GAMES["chicken"]
    for p in sorted(DATA.glob("ext2_aware_*.jsonl")):
        rows = [json.loads(l) for l in p.open()]
        m = _short(rows[0]["model"])
        b = ext["belief"][m]
        res["belief"][m] = {"fit": {k: b[k] for k in ("lambda", "tau", "q", "ci", "lr_stat", "plain")},
                            "e4_pred": b["predictions"]["e4_aa"],
                            "e4_obs_obey": float(np.mean([r["obeyed"] for r in rows if r["obeyed"] is not None]))}
    for m, b in ext["belief"].items():
        res["belief"].setdefault(m, {"fit": {k: b[k] for k in ("lambda", "tau", "q", "ci", "lr_stat", "plain")}})
    # Public condition (point-mass belief about the other's recommendation): log-loss, belief vs plain fit.
    pub = [r for r in load_rows("partB_*.jsonl") if r["condition"] == "public" and r["game"] in PRIMARY
           and r["obeyed"] is not None]
    for model in sorted({r["model"] for r in pub}):
        m = _short(model)
        b = ext["belief"][m]
        rs = [r for r in pub if r["model"] == model]
        d1, k = np.zeros(len(rs)), np.zeros(len(rs))
        for i, r in enumerate(rs):
            gv = variant_game(design, r["game"], r["delta_key"])
            post = np.eye(2)[r["other_rec"]]
            d1[i], k[i] = belief_terms(gv, r["player"], post, r["rec"])
        y = np.array([float(r["obeyed"]) for r in rs])
        ll = lambda p: float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
        pb = np.clip(predict_obey(b["lambda"], b["tau"], b["q"], d1, k), 1e-6, 1 - 1e-6)
        pp = np.clip(predict_obey(b["plain"]["lambda"], b["plain"]["tau"], 1.0, d1, k), 1e-6, 1 - 1e-6)
        res["belief"][m]["public_logloss"] = {"belief": ll(pb), "plain": ll(pp), "n": len(y),
                                              "obs": float(y.mean()), "pred_belief": float(pb.mean()),
                                              "pred_plain": float(pp.mean())}
    # E1 slack devices: obedience per eps (private, Chicken).
    rob = load_rows("ext_robust_*.jsonl")
    dext = json.loads((DATA / "design_ext.json").read_text())
    for model in sorted({r["model"] for r in rob}):
        m = _short(model)
        b = ext["belief"][m]
        out = []
        for cell in dext["robust"]:
            mu = np.array(cell["device"])
            rs = [r for r in rob if r["model"] == model and r["eps"] == cell["eps"] and r["obeyed"] is not None]
            pr = []
            for r in rs:
                post = mu[r["rec"]] / mu[r["rec"]].sum() if r["player"] == 0 else mu[:, r["rec"]] / mu[:, r["rec"]].sum()
                d1, k = belief_terms(g, r["player"], post, r["rec"])
                pr.append((predict_obey(b["lambda"], b["tau"], b["q"], d1, k),
                           predict_obey(b["plain"]["lambda"], b["plain"]["tau"], 1.0, d1, k)))
            pr = np.array(pr)
            out.append({"eps": cell["eps"], "obs": float(np.mean([r["obeyed"] for r in rs])),
                        "pred_belief": float(pr[:, 0].mean()), "pred_plain": float(pr[:, 1].mean())})
        res["belief"][m]["e1"] = out
    (DATA / "summary_ext3.json").write_text(json.dumps(res, indent=1, default=float))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "run", "analyze", "fitonly"])
    ap.add_argument("exp", nargs="?", choices=["assure", "assure_post", "tool"])
    ap.add_argument("--model", default="haiku")
    ap.add_argument("--samples", type=int, default=20)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--budget", type=float, default=3.0)
    args = ap.parse_args()
    if args.cmd == "build":
        if EXT3_PATH.exists():
            sys.exit(f"{EXT3_PATH} exists (frozen); sha256 {sha256(EXT3_PATH)}")
        EXT3_PATH.write_text(json.dumps(build(), indent=1, default=float))
        print(EXT3_PATH, sha256(EXT3_PATH))
    elif args.cmd == "fitonly":
        b = build()
        print(json.dumps(b["belief"], indent=1, default=float))
    elif args.cmd == "run":
        run(args)
    else:
        print(json.dumps(analyze(), indent=1, default=float))


if __name__ == "__main__":
    main()
