"""Frozen Part B design: the fixed devices, the Delta-variant (non-IC) game
construction, and the pre-drawn recommendation pairs.

Running this writes data/design.json and prints its SHA-256. The file is
written once, before any Part B API call, and the runner refuses to start if
the hash does not match the one recorded in PREREG.md.
"""

import hashlib
import json
from pathlib import Path

import numpy as np

from games import GAMES, Game, delta, nash_welfares, posterior, solve_ce, welfare

DATA = Path(__file__).resolve().parent.parent / "data"
DESIGN_PATH = DATA / "design.json"

DELTAS = (-2.0, -1.0, 0.0, 1.0, 2.0)
CONDITIONS = ("private", "public", "none")
TRIALS_PER_CELL = 30          # per game x Delta x condition x model (full study)
SEED = 631

# Fixed device per game: the welfare-optimal CE, ties broken toward equal
# payoffs (the fair_welfare LP optimum). Written out explicitly so the device
# does not depend on which LP vertex a solver returns.
DEVICES = {
    "chicken": [[1 / 2, 1 / 4], [1 / 4, 0.0]],
    "bos": [[1 / 2, 0.0], [0.0, 1 / 2]],
    "shapley": [[0.0, 1 / 6, 1 / 6], [1 / 6, 0.0, 1 / 6], [1 / 6, 1 / 6, 0.0]],
}


def target_cell(game: Game, mu: np.ndarray) -> dict:
    """Which decision a Delta-variant targets (deterministic rule):
    player = Row; recommendation r* = the most likely row recommendation whose
    obedience constraint binds (Delta = 0) or, if none binds, the most likely
    one; column c* = among columns in the support of mu(r*, .), the one with
    the least device mass under other row recommendations (so the edit spills
    least onto other obedience constraints), then the largest P(c | r*). Ties
    go to the lowest index."""
    m, _ = game.shape
    p_r = mu.sum(axis=1)
    cands = [r for r in range(m) if p_r[r] > 0]
    binding = [r for r in cands if abs(delta(game, mu, 0, r)[0]) < 1e-9]
    pool = binding or cands
    r = max(pool, key=lambda i: (p_r[i], -i))
    post = posterior(mu, 0, r)
    spill = mu.sum(axis=0) - mu[r]
    support = [j for j in range(len(post)) if post[j] > 0]
    c = int(min(support, key=lambda j: (spill[j], -post[j], j)))
    return {"player": 0, "rec": int(r), "col": c, "p_col_given_rec": float(post[c]),
            "spill_mass": float(spill[c]), "delta_base": delta(game, mu, 0, r)[0]}


def make_variant(game: Game, mu: np.ndarray, target_delta: float) -> Game:
    """Edit one payoff so the targeted decision has slack exactly target_delta.

    Row's obeyed payoff A[r*, c*] is lowered by (Delta - Delta_base) / P(c*|r*).
    This shifts the gain of every deviation from r* by the same amount, so the
    best deviation and the exact value of Delta are preserved. For Delta > 0 the
    fixed device mu is deliberately non-IC in the variant. The device itself is
    never changed."""
    t = target_cell(game, mu)
    A = game.A.copy()
    A[t["rec"], t["col"]] -= (target_delta - t["delta_base"]) / t["p_col_given_rec"]
    A = np.round(A, 6)
    v = Game(f"{game.name}_d{target_delta:+g}", A, game.B.copy(), game.row_labels, game.col_labels)
    got = delta(v, mu, 0, t["rec"])[0]
    assert abs(got - target_delta) < 1e-6, (game.name, target_delta, got)
    return v


def draw_pairs(mu: np.ndarray, n: int, rng: np.random.Generator) -> list[tuple[int, int]]:
    """n joint recommendations drawn from mu (pre-drawn and frozen)."""
    m, k = mu.shape
    idx = rng.choice(m * k, size=n, p=mu.ravel() / mu.sum())
    return [(int(i // k), int(i % k)) for i in idx]


def build() -> dict:
    rng = np.random.default_rng(SEED)
    design = {"seed": SEED, "deltas": DELTAS, "conditions": CONDITIONS,
              "trials_per_cell": TRIALS_PER_CELL, "games": {}}
    for name, game in GAMES.items():
        mu = np.array(DEVICES[name])
        variants = {}
        for d in DELTAS:
            v = make_variant(game, mu, d)
            best_ce = solve_ce(v, "welfare")[1]
            variants[f"{d:+g}"] = {
                "A": v.A.tolist(), "B": v.B.tolist(),
                "delta_by_rec": {"row": [delta(v, mu, 0, r)[0] if mu.sum(1)[r] > 0 else None
                                         for r in range(v.shape[0])],
                                 "col": [delta(v, mu, 1, c)[0] if mu.sum(0)[c] > 0 else None
                                         for c in range(v.shape[1])]},
                "device_welfare": welfare(v, mu), "best_ce_welfare": best_ce,
                "nash_welfares": nash_welfares(v),
                # same pre-drawn pairs for the private and public conditions;
                # trial k pairs Row's k-th answer with Column's k-th answer.
                "pairs": draw_pairs(mu, TRIALS_PER_CELL, rng),
            }
        design["games"][name] = {"note": game.note, "device": mu.tolist(),
                                 "target": target_cell(game, mu), "variants": variants}
    return design


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_design() -> dict:
    return json.loads(DESIGN_PATH.read_text())


def variant_game(design: dict, name: str, d: str) -> Game:
    g, v = GAMES[name], design["games"][name]["variants"][d]
    return Game(f"{name}_d{d}", np.array(v["A"]), np.array(v["B"]), g.row_labels, g.col_labels)


if __name__ == "__main__":
    DATA.mkdir(exist_ok=True)
    if DESIGN_PATH.exists():
        raise SystemExit(f"{DESIGN_PATH} already exists (frozen); sha256 {sha256(DESIGN_PATH)}")
    DESIGN_PATH.write_text(json.dumps(build(), indent=1))
    print(DESIGN_PATH, sha256(DESIGN_PATH))
