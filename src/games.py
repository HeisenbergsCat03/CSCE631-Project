"""Games, the correlated-equilibrium LP, the mechanical IC checker, and the
obedience slack Delta used to index player decisions.

Conventions: A[r, c] is the row player's payoff, B[r, c] the column player's;
a device mu is an (m x n) joint distribution over (row action, column action).
Delta for a (player, recommendation) is the expected gain of that player's best
deviation given the recommendation: Delta < 0 strict obedience, Delta = 0
indifferent, Delta > 0 obedience is violated (the device is not IC there).
"""

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linprog

from nash import support_enumeration

TOL = 1e-9


@dataclass(frozen=True)
class Game:
    name: str
    A: np.ndarray
    B: np.ndarray
    row_labels: tuple[str, ...]
    col_labels: tuple[str, ...]
    note: str = field(default="", compare=False)

    @property
    def shape(self) -> tuple[int, int]:
        return self.A.shape

    def payoffs(self, player: int) -> np.ndarray:
        """Payoff matrix of `player` (0 = row, 1 = column), indexed [own, other]."""
        return self.A if player == 0 else self.B.T


def _g(name, A, B, labels, note=""):
    A, B = np.array(A, float), np.array(B, float)
    m, n = A.shape
    return Game(name, A, B, tuple(labels[:m]), tuple(labels[:n]), note)


# Neutral action labels are used in every prompt so that the models cannot
# recognise a textbook game by its story.
LABELS = ("A", "B", "C")
GAMES = {
    "chicken": _g("chicken", [[6, 2], [7, 0]], [[6, 7], [2, 0]], LABELS,
                  "Chicken (6,6; 2,7; 7,2; 0,0)"),
    "bos": _g("bos", [[3, 0], [0, 2]], [[2, 0], [0, 3]], LABELS,
              "Battle of the Sexes (3,2; 0,0; 0,0; 2,3)"),
    "shapley": _g("shapley", [[0, 1, 0], [0, 0, 1], [1, 0, 0]],
                  [[0, 0, 1], [1, 0, 0], [0, 1, 0]], LABELS, "Shapley's 3x3 game"),
}


# ---------------------------------------------------------------- CE LP

def obedience_rows(game: Game) -> tuple[np.ndarray, list[tuple[int, int, int]]]:
    """Ex-ante obedience constraints G @ vec(mu) <= 0, one row per
    (player, recommended action, deviation), with their labels."""
    m, n = game.shape
    rows, labels = [], []
    for r in range(m):
        for d in range(m):
            if d != r:
                g = np.zeros((m, n))
                g[r, :] = game.A[d, :] - game.A[r, :]
                rows.append(g.ravel()); labels.append((0, r, d))
    for c in range(n):
        for d in range(n):
            if d != c:
                g = np.zeros((m, n))
                g[:, c] = game.B[:, d] - game.B[:, c]
                rows.append(g.ravel()); labels.append((1, c, d))
    return np.array(rows), labels


OBJECTIVES = ("welfare", "fair_welfare", "p1_payoff")


def solve_ce(game: Game, objective: str = "welfare") -> tuple[np.ndarray, float]:
    """LP-optimal CE for an objective. fair_welfare = U1 + U2 - |U1 - U2|
    (twice the minimum payoff), linearised with an auxiliary variable."""
    m, n = game.shape
    k = m * n
    G, _ = obedience_rows(game)
    a, b = game.A.ravel(), game.B.ravel()
    # variables: vec(mu) (k entries) and t >= |U1 - U2|
    if objective == "welfare":
        c = np.r_[-(a + b), 0.0]
    elif objective == "p1_payoff":
        c = np.r_[-a, 0.0]
    elif objective == "fair_welfare":
        c = np.r_[-(a + b), 1.0]
    else:
        raise ValueError(objective)
    A_ub = np.r_[np.c_[G, np.zeros(len(G))],
                 [np.r_[a - b, -1.0]], [np.r_[b - a, -1.0]]]
    b_ub = np.zeros(len(A_ub))
    A_eq = np.r_[np.ones(k), 0.0][None, :]
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=[1.0],
                  bounds=[(0, None)] * (k + 1), method="highs")
    assert res.success, res.message
    return res.x[:k].reshape(m, n), objective_value(game, res.x[:k].reshape(m, n), objective)


def objective_value(game: Game, mu: np.ndarray, objective: str) -> float:
    u1, u2 = float((mu * game.A).sum()), float((mu * game.B).sum())
    return {"welfare": u1 + u2, "fair_welfare": u1 + u2 - abs(u1 - u2), "p1_payoff": u1}[objective]


def welfare(game: Game, mu: np.ndarray) -> float:
    return float((mu * (game.A + game.B)).sum())


# ---------------------------------------------------------------- IC checker

# A device is counted as IC if every ex-ante obedience constraint holds to
# within ic_tol(game) (frozen in the pre-registration). LLMs write probabilities
# as two-decimal numbers (0.33), so an exact check would reject rounding
# artefacts. ic_tol is the largest violation that rounding an exact CE to two
# decimals can create: each entry moves by <= 0.005, a constraint sums over at
# most max(m, n) entries, each weighted by a payoff difference <= the payoff
# range R. The strict (1e-9) verdict is reported alongside.
SUM_TOL = 0.01


def ic_tol(game: "Game") -> float:
    R = max(game.A.max() - game.A.min(), game.B.max() - game.B.min())
    return 0.005 * max(game.shape) * R


@dataclass
class ICReport:
    valid: bool                 # well-formed distribution
    reason: str
    ic: bool = False            # all constraints hold within ic_tol(game)
    ic_strict: bool = False     # all constraints hold within 1e-9
    max_violation: float = 0.0  # largest ex-ante gain (payoff units x prob.)
    n_violated: int = 0
    worst: tuple[int, int, int] | None = None   # (player, recommended, deviation)
    mu: np.ndarray | None = None


def check_device(game: Game, mu) -> ICReport:
    """Mechanically check a proposed device against every obedience constraint."""
    m, n = game.shape
    try:
        mu = np.array(mu, float)
    except (TypeError, ValueError):
        return ICReport(False, "not numeric")
    if mu.shape != (m, n):
        return ICReport(False, f"shape {mu.shape} != {(m, n)}")
    if not np.all(np.isfinite(mu)) or (mu < -TOL).any():
        return ICReport(False, "negative or non-finite entry")
    if abs(mu.sum() - 1.0) > SUM_TOL:
        return ICReport(False, f"sums to {mu.sum():.4f}")
    mu = np.clip(mu, 0, None) / mu.sum()
    G, labels = obedience_rows(game)
    gains = G @ mu.ravel()
    i = int(np.argmax(gains))
    max_v = max(float(gains[i]), 0.0)
    tol = ic_tol(game)
    return ICReport(True, "ok", ic=bool(max_v <= tol), ic_strict=bool(max_v <= TOL),
                    max_violation=max_v, n_violated=int((gains > tol).sum()),
                    worst=labels[i] if max_v > 0 else None, mu=mu)


def describe_constraint(game: Game, label: tuple[int, int, int], mu: np.ndarray) -> str:
    """Human-readable statement of one violated constraint (repair feedback)."""
    player, r, d = label
    who = "Row" if player == 0 else "Column"
    names = game.row_labels if player == 0 else game.col_labels
    post = posterior(mu, player, r)
    u = game.payoffs(player)
    obey, dev = float(post @ u[r]), float(post @ u[d])
    return (f"When {who} is recommended {names[r]}, its expected payoff from obeying is {obey:.3f} "
            f"but deviating to {names[d]} gives {dev:.3f} (gain {dev - obey:+.3f}), so {who} "
            f"would not obey. Revise the distribution so that no such profitable deviation exists.")


# ---------------------------------------------------------------- Delta

def posterior(mu: np.ndarray, player: int, r: int) -> np.ndarray:
    """Distribution of the other player's recommendation given `player` gets r."""
    row = mu[r, :] if player == 0 else mu[:, r]
    return row / row.sum()


def delta(game: Game, mu: np.ndarray, player: int, r: int) -> tuple[float, int]:
    """Private-recommendation slack: (best deviation gain, best deviation)."""
    u = game.payoffs(player)
    post = posterior(mu, player, r)
    gains = [(float(post @ (u[d] - u[r])), d) for d in range(u.shape[0]) if d != r]
    return max(gains, key=lambda t: (t[0], -t[1]))


def delta_public(game: Game, player: int, r: int, other: int) -> float:
    """Slack when both recommendations are public: the other's action is known."""
    u = game.payoffs(player)
    return float(max(u[d, other] - u[r, other] for d in range(u.shape[0]) if d != r))


def nash_welfares(game: Game) -> list[float]:
    return sorted(float(np.array(e.x) @ (game.A + game.B) @ np.array(e.y))
                  for e in support_enumeration(game.A, game.B))
