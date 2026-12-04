"""Non-LLM baselines: the LP-optimal CE (oracle), the uniform device over pure
NE, and the empirical joint distribution of no-internal-regret self-play.

Self-play uses internal-regret matching (Blum-Mansour form of Hart and
Mas-Colell's dynamics) with full-information expected payoffs: the time-averaged
joint distribution of play converges to the CE set.
"""

import numpy as np

from games import GAMES, Game, check_device, solve_ce, welfare


def _stationary(R: np.ndarray) -> np.ndarray:
    k = len(R)
    Rp = np.clip(R, 0, None)
    np.fill_diagonal(Rp, 0)
    z = Rp.sum(axis=1).max()
    if z <= 0:
        return np.full(k, 1 / k)
    P = Rp / z
    P[np.arange(k), np.arange(k)] = 1 - P.sum(axis=1)
    w, v = np.linalg.eig(P.T)
    s = np.real(v[:, np.argmin(abs(w - 1))])
    return s / s.sum()


def internal_regret_selfplay(game: Game, T: int = 20000, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    m, n = game.shape
    R1, R2 = np.zeros((m, m)), np.zeros((n, n))
    joint = np.zeros((m, n))
    p, q = rng.dirichlet(np.ones(m)), rng.dirichlet(np.ones(n))
    for _ in range(T):
        joint += np.outer(p, q)
        u1, u2 = game.A @ q, p @ game.B
        R1 += p[:, None] * (u1[None, :] - u1[:, None])
        R2 += q[:, None] * (u2[None, :] - u2[:, None])
        p, q = _stationary(R1), _stationary(R2)
    return joint / T


def pure_ne_uniform(game: Game) -> np.ndarray | None:
    m, n = game.shape
    mu = np.zeros((m, n))
    for i in range(m):
        for j in range(n):
            if game.A[i, j] >= game.A[:, j].max() and game.B[i, j] >= game.B[i, :].max():
                mu[i, j] = 1
    return mu / mu.sum() if mu.sum() else None


def baseline_table() -> list[dict]:
    rows = []
    for name, g in GAMES.items():
        for label, mu in [("LP-optimal CE", solve_ce(g, "welfare")[0]),
                          ("uniform pure NE", pure_ne_uniform(g)),
                          ("internal-regret self-play", internal_regret_selfplay(g))]:
            if mu is None:
                rows.append({"game": name, "baseline": label, "welfare": None, "ic": None})
                continue
            rep = check_device(g, mu)
            rows.append({"game": name, "baseline": label, "welfare": welfare(g, mu),
                         "ic": rep.ic, "max_violation": rep.max_violation})
    return rows


if __name__ == "__main__":
    for r in baseline_table():
        print(r)
