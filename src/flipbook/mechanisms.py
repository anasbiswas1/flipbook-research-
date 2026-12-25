"""FlipBook mechanisms and the baseline choosers, as policies.

A policy has two parts. The card part says what cost values a participant brings to a
decision (true tiers, an indicator, a randomised card, a levelled card). The rule part
says how the booked slot is chosen from the participants' card totals (argmin, uniform,
softmax, exponential mechanism). Randomised cards are drawn once per (user, epoch, slot)
from a seeded generator, so a stored card is reused inside an epoch and a fresh card is
the special case of an epoch of one week.

The latent_options method is what the exact observer integrates over: the focal user's
possible pair values on the card and their prior probability under a given world.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass

import numpy as np

from . import config as C


def _rng(*parts) -> np.random.Generator:
    key = ":".join(str(p) for p in parts).encode()
    return np.random.default_rng(int.from_bytes(hashlib.sha256(key).digest()[:8], "little"))


def epsilon_L(p: float, k: int = 3) -> float:
    """Per-slot, per-draw privacy loss of k-ary randomised response with keep probability p."""
    return math.log(p * (k - 1) / (1 - p))


def krr_draw(tier: int, p: float, rng: np.random.Generator) -> int:
    """Keep the tier with probability p, otherwise one of the other two tiers uniformly."""
    if rng.random() < p:
        return int(tier)
    others = [t for t in C.TIERS if t != tier]
    return int(others[int(rng.integers(len(others)))])


def krr_prob(reported: int, true: int, p: float) -> float:
    return p if reported == true else (1 - p) / (len(C.TIERS) - 1)


# ----------------------------------------------------------------------------- rules
def rule_probs(rule: str, S, totals: dict, param: float | None = None) -> dict:
    """Probability of booking each slot of the shortlist S given card totals."""
    S = list(S)
    if not S:
        return {}
    if rule == "uniform":
        return {s: 1.0 / len(S) for s in S}
    vals = np.array([totals[s] for s in S], dtype=float)
    if rule == "argmin":
        m = vals.min()
        win = [s for s, v in zip(S, vals) if v == m]
        return {s: (1.0 / len(win) if s in win else 0.0) for s in S}
    if rule == "softmax":
        z = -param * vals
    elif rule == "expmech":
        z = -param * vals / (2.0 * C.DELTA)
    else:
        raise ValueError(rule)
    z = z - z.max()
    w = np.exp(z)
    w = w / w.sum()
    return {s: float(x) for s, x in zip(S, w)}


# ----------------------------------------------------------------------------- policies
@dataclass(frozen=True)
class Policy:
    name: str
    card: str            # "true" | "indicator" | "krr" | "level"
    rule: str            # "argmin" | "uniform" | "softmax" | "expmech"
    p: float = 1.0       # keep probability for krr
    a: float = 1.0       # accuracy ceiling for level
    E: int = 1           # epoch length in weeks for krr / level
    param: float | None = None   # softmax beta or expmech epsilon
    offers: str = "common"       # "common" | "random3" (offers randomised before negotiation) | "cheapest6" (narrowed offers)
    talk: str = "card"           # "card": proposals ordered by, and labels disclosed from, the card; "availability": neither

    def epoch(self, week: int) -> int:
        return week // self.E

    # ---- the card a user brings in a week (values for recurring slots only)
    def user_card(self, true_rec: dict, pair, u: int, week: int, sim_seed, group_tag) -> dict:
        if self.card == "true":
            return {s: int(t) for s, t in true_rec.items()}
        if self.card == "indicator":
            return {s: 1 for s in true_rec}
        e = self.epoch(week)
        if self.card == "krr":
            return {s: krr_draw(t, self.p, _rng(sim_seed, group_tag, self.name, u, e, s))
                    for s, t in true_rec.items()}
        if self.card == "level":
            out = {s: int(t) for s, t in true_rec.items()}
            if pair is not None:
                cover = _rng(sim_seed, group_tag, self.name, u, e, "mode").random() < 2 * (1 - self.a)
                if cover:
                    out[pair[0]] = 2
                    out[pair[1]] = 2
            return out
        raise ValueError(self.card)

    # ---- what the observer integrates over for the focal user's pair
    def latent_options(self, realised_card: dict, pair, world_tiers: dict):
        """List of (card, prior) pairs: the focal card with its pair entries replaced by
        each possible latent value, holding every other entry at its realised value."""
        h, l = pair
        th, tl = world_tiers[h], world_tiers[l]
        base = dict(realised_card)
        if self.card in ("true", "indicator"):
            card = dict(base)
            card[h] = th if self.card == "true" else 1
            card[l] = tl if self.card == "true" else 1
            return [(card, 1.0)]
        if self.card == "krr":
            opts = []
            for a in C.TIERS:
                for b in C.TIERS:
                    card = dict(base)
                    card[h], card[l] = a, b
                    opts.append((card, krr_prob(a, th, self.p) * krr_prob(b, tl, self.p)))
            return opts
        if self.card == "level":
            cover = dict(base)
            cover[h], cover[l] = 2, 2
            true = dict(base)
            true[h], true[l] = th, tl
            c = 2 * (1 - self.a)
            return [(cover, c), (true, 1 - c)]
        raise ValueError(self.card)

    def choose_probs(self, S, totals: dict) -> dict:
        return rule_probs(self.rule, S, totals, self.param)


# ----------------------------------------------------------------------------- catalogue
def B0() -> Policy:
    return Policy("B0", "true", "argmin")


def B0s(beta: float) -> Policy:
    return Policy(f"B0s_b{beta:g}", "true", "softmax", param=beta)


def B1() -> Policy:
    return Policy("B1", "true", "uniform", talk="availability")


def B6() -> Policy:
    return Policy("B6", "indicator", "argmin")


def Cf(p: float) -> Policy:
    return Policy(f"Cf_p{p:g}", "krr", "argmin", p=p, E=1)


def Cm(p: float, E: int) -> Policy:
    return Policy(f"Cm_p{p:g}_E{E}", "krr", "argmin", p=p, E=E)


def Cexp(eps: float) -> Policy:
    return Policy(f"C_eps{eps:g}", "true", "expmech", param=eps, talk="availability")


def D(a: float, E: int) -> Policy:
    return Policy(f"D_a{a:g}_E{E}", "level", "argmin", a=a, E=E)


def B4n() -> Policy:
    """Offer noise before negotiation: a random subset of at most three common slots is
    offered, the booking is the argmin of true totals within it."""
    return Policy("B4n", "true", "argmin", offers="random3")


def B5(k: int = 6) -> Policy:
    """Narrowed offers in the DSM spirit: each participant offers only its k cheapest
    feasible slots (ties by slot index); the shortlist is the intersection."""
    return Policy(f"B5_k{k}", "true", "argmin", offers=f"cheapest{k}")


def L_control() -> Policy:
    """Recurring-status-only card: every positive tier uniformly random (p = 1/3)."""
    return Policy("Lctrl_p0.333", "krr", "argmin", p=1 / 3, E=1)


def offer_set(policy: Policy, card: dict, feasible, k_default: int = 6):
    """The slots a participant offers under a narrowed-offer policy; None means all."""
    if not policy.offers.startswith("cheapest"):
        return None
    k = int(policy.offers[len("cheapest"):] or k_default)
    ranked = sorted(feasible, key=lambda s: (card.get(s, 0), s))
    return set(ranked[:k])


def softmax_beta_for_target(target: float = C.SOFTMAX_TARGET, gap: int = 2) -> float:
    """Beta such that the cheaper of two slots whose totals differ by `gap` wins with the
    target probability: 1 / (1 + exp(-beta * gap)) = target."""
    return math.log(target / (1 - target)) / gap
