"""Closed-form and exact certificate quantities.

All accuracies are the best population accuracy of an observer choosing between two
equally likely worlds that differ only in which of the focal user's two slots is the high
one. The companion functions compute the utility floor and the attainable benchmark for a
matched two-world instance.
"""
from __future__ import annotations

import math
from collections import defaultdict
from itertools import product
from math import comb, exp, log

import numpy as np

from . import config as C


# ----------------------------------------------------------------------------- ceilings
def card_ceiling(p: float, draws: int) -> float:
    """Best accuracy from `draws` independent randomised versions of the focal pair under
    ternary randomised response with keep probability p (exact dynamic programme)."""
    assert 1 / 3 <= p < 1 and draws >= 0
    r = (1 - p) / 2
    masses = {0: 1.0}
    for _ in range(2 * draws):
        new = defaultdict(float)
        for z, m in masses.items():
            for step, prob in ((1, p), (-1, r), (0, r)):
                new[z + step] += m * prob
        masses = new
    return sum(v for k, v in masses.items() if k > 0) + masses.get(0, 0.0) / 2


def card_ceiling_bruteforce(p: float, draws: int) -> float:
    """Same quantity by enumerating every sequence of reported pairs (small draws only)."""
    def prob(x, t):
        return p if x == t else (1 - p) / 2
    tiers = C.TIERS
    obs = list(product(tiers, tiers))
    P = {o: prob(o[0], 3) * prob(o[1], 1) for o in obs}
    Q = {o: prob(o[0], 1) * prob(o[1], 3) for o in obs}
    total = 0.0
    for seq in product(obs, repeat=draws):
        p0 = math.prod(P[o] for o in seq)
        p1 = math.prod(Q[o] for o in seq)
        total += max(p0, p1)
    return total / 2


def level_ceiling(a: float, draws: int) -> float:
    """Best accuracy against FlipBook-D over `draws` independent epochs: each epoch is
    uninformative with probability 2(1 - a) and fully revealing otherwise."""
    c = 2 * (1 - a)
    return 1 - 0.5 * c ** draws


def binom_majority(n: int, q: float) -> float:
    """Majority-vote accuracy after n draws that each favour the truth with prob 1 - q."""
    correct = 1 - q
    return sum(comb(n, k) * correct ** k * (1 - correct) ** (n - k) * (0.5 if 2 * k == n else 1)
               for k in range((n + 1) // 2, n + 1))


def horizon(acc_fn, target: float, max_n: int = 2000):
    """Smallest n with acc_fn(n) >= target, or None."""
    for n in range(1, max_n + 1):
        if acc_fn(n) >= target - 1e-12:
            return n
    return None


def epochs_touched(n: int, E: int, start: int = 1) -> int:
    return (start + n - 2) // E - (start - 1) // E + 1


def bhattacharyya_bound(P1: dict, Q1: dict, draws: int) -> float:
    bc = sum(math.sqrt(P1.get(x, 0) * Q1.get(x, 0)) for x in set(P1) | set(Q1))
    return 0.5 * (1 + math.sqrt(max(0.0, 1 - bc ** (2 * draws))))


def bretagnolle_huber_bound(P1: dict, Q1: dict, draws: int) -> float:
    kl = sum(P1[x] * log(P1[x] / Q1[x]) for x in P1 if P1[x] > 0 and Q1.get(x, 0) > 0)
    return 1 - 0.25 * exp(-draws * kl)


def central_two_slot_cheap_prob(eps: float, gap: int = 2) -> float:
    """FlipBook-C on a two-slot shortlist whose totals differ by `gap` with Delta = 3."""
    return 1 / (1 + exp(-eps * gap / (2 * C.DELTA)))


# ----------------------------------------------------------------------------- floor
def regrets(costs: np.ndarray) -> np.ndarray:
    arr = np.asarray(costs, dtype=float)
    return arr - arr.min(axis=1, keepdims=True)


def floor_D(r0: np.ndarray, r1: np.ndarray) -> float:
    """Least combined regret of one common choice over the two worlds."""
    return float(np.min(np.asarray(r0) + np.asarray(r1)))


def floor_regret(a: float, r0, r1) -> float:
    return (1 - a) * floor_D(r0, r1)


def benchmark_regret(r0, r1, a: float, eps: float | None = None) -> float:
    """Least mean regret attainable under an accuracy ceiling a and, optionally, a pure
    privacy budget eps for the pair (Ghazi and Issa's binary mechanism with erasure)."""
    r0, r1 = np.asarray(r0, float), np.asarray(r1, float)
    if eps is None:
        return float((1 - a) * np.min(r0 + r1))
    g = lambda z: float(np.min(z * r0 + (1 - z) * r1))
    if eps == 0:
        return g(0.5)
    u = 1 / (1 + exp(-eps))
    lam = min(1.0, (a - 0.5) / (u - 0.5))
    return (1 - lam) * g(0.5) + lam * (g(u) + g(1 - u)) / 2


def two_slot_regrets(d: int) -> np.ndarray:
    """Regret table of the two-slot example: focal tiers (1, 3) swapped between worlds,
    other participants' cost difference d (cost at A minus cost at B)."""
    bg = np.array([max(d, 0), max(-d, 0)], dtype=float)
    return regrets(np.array([[1, 3], [3, 1]], dtype=float) + bg)


def decision_floor(dec_true_values_H0: dict, dec_true_values_H1: dict, S) -> float:
    """D for one decision given the participants' true values on S in the two worlds."""
    S = list(S)
    t0 = np.array([[sum(v[s] for v in dec_true_values_H0.values()) for s in S]])
    t1 = np.array([[sum(v[s] for v in dec_true_values_H1.values()) for s in S]])
    return floor_D(regrets(t0)[0], regrets(t1)[0])
