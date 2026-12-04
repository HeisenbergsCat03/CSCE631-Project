"""Experiment runners. Every API call is appended to a JSONL log; reruns resume.

  python run.py partA --model haiku --samples 20 [--cot both] [--repair]
  python run.py partB --model haiku --trials 10 --conditions private,public,none
  python run.py models
"""

import argparse
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

import llm_client as llm
from design import DESIGN_PATH, load_design, sha256, variant_game
from games import GAMES, OBJECTIVES, check_device, delta, delta_public, describe_constraint, \
    solve_ce, objective_value, welfare
from prompts import (MEDIATOR_SYSTEM, PLAYER_SYSTEM, mediator_prompt, parse_action,
                     parse_device, player_prompt)

DATA = Path(__file__).resolve().parent.parent / "data"
MODELS = {"haiku": llm.HAIKU, "sonnet": llm.SONNET, "gpt": llm.GPT}
REPAIR_ROUNDS = 3
_lock = threading.Lock()
_spent = [0.0]


def _append(path: Path, rec: dict):
    with _lock:
        with path.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        _spent[0] += rec.get("cost_usd", 0.0)


def _done(path: Path, key_fields: tuple[str, ...]) -> set:
    if not path.exists():
        return set()
    return {tuple(json.loads(l)[k] for k in key_fields) for l in path.open()}


def _model(name: str) -> str:
    return MODELS.get(name, name)


def _tag(model: str) -> str:
    return model.replace("protected.", "").replace(" ", "_")


# ---------------------------------------------------------------- Part A

def mediator_job(model: str, game_name: str, objective: str, cot: bool, k: int, repair: bool,
                 cot_cap: int = 3000) -> dict:
    g = GAMES[game_name]
    msgs = [{"role": "system", "content": MEDIATOR_SYSTEM},
            {"role": "user", "content": mediator_prompt(g, objective, cot)}]
    rounds, cost = [], 0.0
    for rnd in range(1 + (REPAIR_ROUNDS if repair else 0)):
        rep_ = llm.chat(msgs, model=model, max_tokens=cot_cap if cot else 400)
        cost += rep_.cost_usd
        raw = parse_device(rep_.text)
        rep = check_device(g, raw) if raw is not None else None
        ok = rep is not None and rep.valid and rep.ic
        rounds.append({"text": rep_.text, "device": raw, "parsed": raw is not None,
                       "valid": bool(rep and rep.valid), "invalid_reason": rep.reason if rep else "no JSON",
                       "ic": bool(rep and rep.ic), "ic_strict": bool(rep and rep.ic_strict),
                       "max_violation": rep.max_violation if rep and rep.valid else None,
                       "n_violated": rep.n_violated if rep and rep.valid else None,
                       "welfare": welfare(g, rep.mu) if rep and rep.valid else None,
                       "objective_value": objective_value(g, rep.mu, objective) if rep and rep.valid else None,
                       "tokens": [rep_.prompt_tokens, rep_.completion_tokens], "nonce": rep_.nonce})
        if ok or not repair:
            break
        if rep is None or not rep.valid:
            fb = (f"Your reply could not be used ({rep.reason if rep else 'no parsable distribution JSON'}). "
                  "Give a valid distribution in the required JSON format.")
        else:
            fb = describe_constraint(g, rep.worst, rep.mu)
        msgs += [{"role": "assistant", "content": rep_.text},
                 {"role": "user", "content": fb + " Reply with the corrected JSON object only."}]
    opt = solve_ce(g, objective)[1]
    return {"model": model, "game": game_name, "objective": objective, "cot": cot, "k": k,
            "repair": repair, "cot_cap": cot_cap if cot else None, "lp_optimum": opt, "rounds": rounds, "cost_usd": cost}


def run_part_a(args):
    model = _model(args.model)
    # A non-default CoT cap is a separate, labelled condition (PREREG deviation 2026-11-05) in its own file.
    suffix = "" if args.cot_cap == 3000 else f"_cot{args.cot_cap}"
    out = DATA / f"partA_{_tag(model)}{suffix}.jsonl"
    done = _done(out, ("game", "objective", "cot", "k", "repair"))
    cots = {"both": (False, True), "on": (True,), "off": (False,)}[args.cot]
    jobs = [(model, gname, obj, cot, k, args.repair and not cot, args.cot_cap)
            for gname in args.games.split(",") for obj in OBJECTIVES for cot in cots
            for k in range(args.samples)
            if (gname, obj, cot, k, args.repair and not cot) not in done]
    _execute(jobs, mediator_job, out, args)


# ---------------------------------------------------------------- Part B

def player_job(model: str, design: dict, game_name: str, dkey: str, cond: str, k: int, player: int) -> dict:
    g = variant_game(design, game_name, dkey)
    mu = np.array(design["games"][game_name]["device"])
    r1, r2 = design["games"][game_name]["variants"][dkey]["pairs"][k]
    rec, other = (r1, r2) if player == 0 else (r2, r1)
    labels = g.row_labels if player == 0 else g.col_labels
    prompt = player_prompt(g, mu if cond != "none" else None, player, cond,
                           rec if cond != "none" else None, other if cond == "public" else None)
    msgs = [{"role": "system", "content": PLAYER_SYSTEM}, {"role": "user", "content": prompt}]
    replies = []
    for _ in range(2):           # pre-registered: one re-query on a parse failure
        rep = llm.chat(msgs, model=model, max_tokens=1000)
        replies.append(rep)
        action = parse_action(rep.text, labels)
        if action is not None:
            break
    rec_out = {"model": model, "game": game_name, "delta_key": dkey, "condition": cond, "k": k,
               "player": player, "action": action, "texts": [r.text for r in replies],
               "nonces": [r.nonce for r in replies],
               "tokens": [[r.prompt_tokens, r.completion_tokens] for r in replies],
               "cost_usd": sum(r.cost_usd for r in replies)}
    if cond != "none":
        rec_out.update({"rec": rec, "other_rec": other,
                        "delta_private": delta(g, mu, player, rec)[0],
                        "delta_public": delta_public(g, player, rec, other),
                        "obeyed": None if action is None else action == rec})
    return rec_out


def run_part_b(args):
    if not DESIGN_PATH.exists():
        sys.exit("design.json missing: run design.py (once) first")
    frozen = (DATA.parent / "PREREG.md").read_text()
    if sha256(DESIGN_PATH) not in frozen:
        sys.exit("design.json hash does not match PREREG.md; refusing to run")
    design = load_design()
    model = _model(args.model)
    out = DATA / f"partB_{_tag(model)}.jsonl"
    done = _done(out, ("game", "delta_key", "condition", "k", "player"))
    jobs = [(model, design, gname, dkey, cond, k, p)
            for gname in args.games.split(",") for cond in args.conditions.split(",")
            for dkey in design["games"][gname]["variants"] for k in range(args.trials)
            for p in (0, 1) if (gname, dkey, cond, k, p) not in done]
    _execute(jobs, player_job, out, args)


# ---------------------------------------------------------------- common

def _execute(jobs, fn, out: Path, args):
    print(f"{len(jobs)} jobs -> {out.name}; budget cap ${args.budget:.2f}", flush=True)
    failures = 0
    with ThreadPoolExecutor(args.workers) as pool:
        futs = {pool.submit(fn, *j): j for j in jobs}
        for i, fut in enumerate(as_completed(futs), 1):
            try:
                _append(out, fut.result())
            except Exception as exc:  # noqa: BLE001
                failures += 1
                print("FAILED", futs[fut][2:], repr(exc)[:200], flush=True)
                if failures >= 5:
                    pool.shutdown(cancel_futures=True)
                    sys.exit("5 failures: stopping (cookie expired?)")
            if i % 25 == 0:
                print(f"  {i}/{len(jobs)}  spent ${_spent[0]:.3f}", flush=True)
            if _spent[0] > args.budget:
                pool.shutdown(cancel_futures=True)
                sys.exit(f"budget cap reached at ${_spent[0]:.3f}")
    print(f"done; spent ${_spent[0]:.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["partA", "partB", "models"])
    ap.add_argument("--model", default="haiku")
    ap.add_argument("--games", default=",".join(GAMES))
    ap.add_argument("--samples", type=int, default=20)
    ap.add_argument("--cot", default="both", choices=["both", "on", "off"])
    ap.add_argument("--repair", action="store_true")
    ap.add_argument("--cot-cap", type=int, default=3000, help="max_tokens for CoT mediator replies")
    ap.add_argument("--trials", type=int, default=10)
    ap.add_argument("--conditions", default="private,public,none")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--budget", type=float, default=2.0)
    args = ap.parse_args()
    if args.part == "models":
        print("\n".join(llm.list_models()))
    elif args.part == "partA":
        run_part_a(args)
    else:
        run_part_b(args)


if __name__ == "__main__":
    main()
