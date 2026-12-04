"""Equilibrium tools: Nash equilibria via support enumeration (reused from
PA1) and the correlated-equilibrium gap of a joint distribution."""

import itertools
from dataclasses import dataclass

import numpy as np

TOL = 1e-8


@dataclass(frozen=True)
class Equilibrium:
    x: tuple[float, ...]
    y: tuple[float, ...]

    def close_to(self, other: "Equilibrium", tol: float = 1e-6) -> bool:
        return np.allclose(self.x, other.x, atol=tol) and np.allclose(self.y, other.y, atol=tol)


def _solve_indifference(payoff_matrix: np.ndarray, fixed_support: tuple[int, ...],
                        solve_support: tuple[int, ...], n_full: int) -> np.ndarray | None:
    """Mixed strategy over solve_support that makes the fixed player
    indifferent across fixed_support; payoff_matrix is indexed
    [fixed_action, solve_action]. Returns None if infeasible or singular."""
    k = len(fixed_support)
    system = np.zeros((k + 1, k + 1))
    rhs = np.zeros(k + 1)
    system[:k, :k] = payoff_matrix[np.ix_(fixed_support, solve_support)]
    system[:k, k] = -1.0
    system[k, :k] = 1.0
    rhs[k] = 1.0
    try:
        solution = np.linalg.solve(system, rhs)
    except np.linalg.LinAlgError:
        return None
    p_sub = solution[:k]
    if np.any(p_sub < -TOL):
        return None
    p_full = np.zeros(n_full)
    p_full[list(solve_support)] = np.clip(p_sub, 0.0, None)
    return p_full


def support_enumeration(A: np.ndarray, B: np.ndarray) -> list[Equilibrium]:
    """All Nash equilibria of a nondegenerate bimatrix game (A, B)."""
    m, n = A.shape
    found: list[Equilibrium] = []
    for k in range(1, min(m, n) + 1):
        for support_x in itertools.combinations(range(m), k):
            for support_y in itertools.combinations(range(n), k):
                y = _solve_indifference(A, support_x, support_y, n)
                x = _solve_indifference(B.T, support_y, support_x, m)
                if y is None or x is None:
                    continue
                u1, u2 = A @ y, x @ B
                if np.any(u1 > u1[support_x[0]] + TOL) or np.any(u2 > u2[support_y[0]] + TOL):
                    continue
                eq = Equilibrium(x=tuple(x.tolist()), y=tuple(y.tolist()))
                if not any(eq.close_to(other) for other in found):
                    found.append(eq)
    return found


def ce_gap(mu: np.ndarray, A: np.ndarray, B: np.ndarray) -> float:
    """Maximum correlated-equilibrium violation of joint distribution mu.

    For each player i and each pair (recommended a, deviation a'), the gain
    sum_{a_-i} mu(a, a_-i) [u_i(a', a_-i) - u_i(a, a_-i)]; returns the max
    over all such pairs, floored at 0. Zero iff mu is a CE.
    """
    # gain_1[a, a'] = sum_b mu[a, b] * (A[a', b] - A[a, b])
    gain_1 = mu @ A.T - (mu * A).sum(axis=1, keepdims=True)
    # gain_2[b, b'] = sum_a mu[a, b] * (B[a, b'] - B[a, b])
    gain_2 = mu.T @ B - (mu * B).sum(axis=0)[:, None]
    return float(max(gain_1.max(), gain_2.max(), 0.0))


def cce_gap_of(mu: np.ndarray, A: np.ndarray, B: np.ndarray) -> float:
    """Maximum CCE violation of a single joint distribution mu."""
    gap_1 = (A @ mu.sum(axis=0)).max() - (mu * A).sum()
    gap_2 = (mu.sum(axis=1) @ B).max() - (mu * B).sum()
    return float(max(gap_1, gap_2, 0.0))


def nash_gap(x: np.ndarray, y: np.ndarray, A: np.ndarray, B: np.ndarray) -> float:
    """Maximum unilateral improvement against the product profile (x, y)."""
    return float(max((A @ y).max() - x @ A @ y, (x @ B).max() - x @ B @ y, 0.0))
