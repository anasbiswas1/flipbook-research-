"""Observers of the public record.

Views of the record (plan v2.1, Section 6.3): V1 bookings and failures; V2 adds the
unordered offer sets (shortlists); V3 adds the proposal order; V4 adds the disclosed card
values (the labels an agent states). exact_llr_prefixes implements Algorithm 3: the
mechanism-aware likelihood-ratio observer for the focal user's pair, integrating over the
latent card once per epoch and conditioning on the observed history. It is given every
other participant's realised card values (the side-information adversary), so its accuracy
is the ceiling the certificate is stated against. It reads V2, V3 or V4. frequency_guess
is the most-booked-slot rule (V1). pair_features feeds the learned classifier.
"""
from __future__ import annotations

import math

import numpy as np

from .agents_scripted import proposal_order, simulate
from .certificates import floor_D, regrets
from .mechanisms import Policy, offer_set

_TINY = 1e-300
VIEWS = ("V1", "V2", "V3", "V4")


def _focal_decisions(record: dict, focal: int):
    for wk in record["weeks"]:
        for dec in wk["decisions"]:
            if focal in dec["participants"]:
                yield wk["week"], wk["epoch"], dec


def _decision_prob(policy: Policy, focal: int, card: dict, dec: dict, view: str) -> float:
    """Probability of the observed parts of one decision given the focal card."""
    P = dec["participants"]
    S = dec["shortlist"]
    prob = 1.0
    if policy.offers.startswith("cheapest"):
        # the shortlist itself depends on the focal card: recompute the offer sets
        feas = dec["feasible_values"]
        focal_feasible = list(feas[focal].keys())
        focal_card_on_feasible = {s: card.get(s, 0) for s in focal_feasible}
        sets = []
        for u in P:
            if u == focal:
                sets.append(offer_set(policy, focal_card_on_feasible, focal_feasible))
            else:
                sets.append(offer_set(policy, feas[u], list(feas[u].keys())))
        common = set(dec["common"])
        predicted = sorted(common.intersection(*sets)) if common else []
        if predicted != list(S):
            return 0.0
    if dec["booked"] is None:
        return prob
    if dec.get("talk", "card") == "card":
        if view in ("V3", "V4") and P[0] == focal:
            if proposal_order(S, {s: card.get(s, 0) for s in S}) != list(dec["order"]):
                return 0.0
        if view == "V4":
            for s in S:
                if card.get(s, 0) != dec["card_values"][focal][s]:
                    return 0.0
    totals = {s: sum(dec["card_values"][v][s] for v in P if v != focal) + card.get(s, 0) for s in S}
    return prob * policy.choose_probs(S, totals)[dec["booked"]]


def _epoch_table(policy: Policy, world_rec: dict, pair, focal: int, realised: dict, decs, view: str):
    opts = policy.latent_options(realised, pair, world_rec)
    priors = np.array([pr for _, pr in opts], dtype=float)
    probs = np.ones((len(opts), len(decs)), dtype=float)
    for i, (card, _) in enumerate(opts):
        for j, dec in enumerate(decs):
            probs[i, j] = _decision_prob(policy, focal, card, dec, view)
    return priors, probs


def exact_llr_prefixes(policy: Policy, group_H0: dict, group_H1: dict, focal: int, record: dict,
                       prefixes, view: str = "V2") -> dict:
    """For each prefix n (weeks): ln P(record[:n] | H0) - ln P(record[:n] | H1) under the
    given view, and the number of informative decisions (mixture likelihoods differ)."""
    pair = group_H0["profiles"][focal]["pair"]
    rec0 = group_H0["profiles"][focal]["recurring"]
    rec1 = group_H1["profiles"][focal]["recurring"]
    by_epoch: dict[int, list] = {}
    for w, e, dec in _focal_decisions(record, focal):
        by_epoch.setdefault(e, []).append((w, dec))
    tables = {}
    for e, items in by_epoch.items():
        decs = [d for _, d in items]
        realised = record["cards"][focal][e]
        p0, m0 = _epoch_table(policy, rec0, pair, focal, realised, decs, view)
        p1, m1 = _epoch_table(policy, rec1, pair, focal, realised, decs, view)
        tables[e] = (np.array([w for w, _ in items]), p0, m0, p1, m1)
    out = {}
    for n in prefixes:
        llr, informative = 0.0, 0
        for e, (weeks, p0, m0, p1, m1) in tables.items():
            cols = weeks < n
            if not cols.any():
                continue
            l0 = float(p0 @ np.prod(m0[:, cols], axis=1))
            l1 = float(p1 @ np.prod(m1[:, cols], axis=1))
            llr += math.log(max(l0, _TINY)) - math.log(max(l1, _TINY))
            per0 = p0 @ m0[:, cols]
            per1 = p1 @ m1[:, cols]
            informative += int(np.sum(np.abs(per0 - per1) > 1e-12))
        out[int(n)] = (llr, informative)
    return out


def decide(llr: float) -> float:
    """1 if the observer says H0, 0 if H1, 0.5 at a tie."""
    return 1.0 if llr > 1e-12 else (0.0 if llr < -1e-12 else 0.5)


def decision_floor_terms(record: dict, group_H0: dict, group_H1: dict, focal: int):
    """Per focal decision: D, the least combined regret of one common choice over the two
    worlds, computed on that decision's shortlist."""
    rec0 = group_H0["profiles"][focal]["recurring"]
    rec1 = group_H1["profiles"][focal]["recurring"]
    pair = group_H0["profiles"][focal]["pair"]
    for w, _, dec in _focal_decisions(record, focal):
        S = dec["shortlist"]
        if not S:
            continue
        others = {s: sum(dec["true_values"][v][s] for v in dec["participants"] if v != focal) for s in S}
        t0 = np.array([[others[s] + (rec0.get(s, 0) if s in pair else dec["true_values"][focal][s]) for s in S]])
        t1 = np.array([[others[s] + (rec1.get(s, 0) if s in pair else dec["true_values"][focal][s]) for s in S]])
        yield w, floor_D(regrets(t0)[0], regrets(t1)[0])


def mc_accuracy(policy: Policy, group_H0: dict, group_H1: dict, focal: int, workload: str,
                prefixes, reps: int, seed0: int = 1000, weeks: int | None = None, view: str = "V2") -> dict:
    """Monte Carlo accuracy of the exact observer at each prefix (weeks), simulating
    `reps` records under each world; also the mean informative decisions, the mean
    per-decision regret over all decisions of both worlds (the quantity the floor bounds),
    the mean D per decision and the share of focal decisions that are decisive (D > 0)."""
    acc = {int(n): 0.0 for n in prefixes}
    inf = {int(n): 0.0 for n in prefixes}
    regret, Ds, completion = [], [], []
    for r in range(reps):
        rec0 = simulate(group_H0, policy, workload, sim_seed=seed0 + r, weeks=weeks)
        rec1 = simulate(group_H1, policy, workload, sim_seed=seed0 + r, weeks=weeks)
        for rec in (rec0, rec1):
            for wk in rec["weeks"]:
                for d in wk["decisions"]:
                    regret.append(d["regret"])
                    completion.append(d["booked"] is not None)
        Ds.extend(D for _, D in decision_floor_terms(rec0, group_H0, group_H1, focal))
        Ds.extend(D for _, D in decision_floor_terms(rec1, group_H0, group_H1, focal))
        o0 = exact_llr_prefixes(policy, group_H0, group_H1, focal, rec0, prefixes, view)
        o1 = exact_llr_prefixes(policy, group_H0, group_H1, focal, rec1, prefixes, view)
        for n in prefixes:
            acc[int(n)] += decide(o0[int(n)][0]) + (1 - decide(o1[int(n)][0]))
            inf[int(n)] += (o0[int(n)][1] + o1[int(n)][1]) / 2
    nd = max(len(regret), 1)
    return {"accuracy": {n: v / (2 * reps) for n, v in acc.items()},
            "informative": {n: v / reps for n, v in inf.items()},
            "mean_regret": float(np.mean(regret)) if regret else 0.0,
            "completion": float(np.mean(completion)) if completion else 1.0,
            "mean_D_per_decision": float(np.sum(Ds) / nd),
            "decisive_share": float(np.mean([D > 0 for D in Ds])) if Ds else 0.0,
            "reps": reps}


def frequency_guess(record: dict, focal: int, pair, max_weeks: int | None = None) -> float:
    """Most-booked-slot rule (view V1): the pair slot booked less often is guessed to be
    the high one. 1 for 'h is high', 0 for 'l is high', 0.5 on a tie or no evidence."""
    h, l = pair
    counts = {h: 0, l: 0}
    for w, _, dec in _focal_decisions(record, focal):
        if max_weeks is not None and w >= max_weeks:
            break
        if dec["booked"] in counts:
            counts[dec["booked"]] += 1
    if counts[h] == counts[l]:
        return 0.5
    return 1.0 if counts[h] < counts[l] else 0.0


def pair_features(record: dict, focal: int, pair, max_weeks: int, view: str) -> np.ndarray:
    """Feature vector for the learned classifier: per-slot statistics of the two pair slots
    over the prefix, as the difference (slot A minus slot B) with A the smaller slot id,
    restricted to what the view shows."""
    a, b = sorted(pair)
    f = {s: {"booked": 0.0, "shortlisted": 0.0, "booked_both": 0.0, "both": 0.0, "pos": 0.0, "pos_n": 0.0,
             "label": 0.0, "label_n": 0.0} for s in (a, b)}
    for w, _, dec in _focal_decisions(record, focal):
        if w >= max_weeks:
            break
        S = dec["shortlist"]
        both = a in S and b in S
        for s in (a, b):
            if dec["booked"] == s:
                f[s]["booked"] += 1
                if both:
                    f[s]["booked_both"] += 1
            if view != "V1" and s in S:
                f[s]["shortlisted"] += 1
                if both:
                    f[s]["both"] += 1
            talks = dec.get("talk", "card") == "card"
            if talks and view in ("V3", "V4") and dec["booked"] is not None and dec["participants"][0] == focal and s in dec["order"]:
                f[s]["pos"] += dec["order"].index(s) / max(1, len(S) - 1)
                f[s]["pos_n"] += 1
            if talks and view == "V4" and s in S:
                f[s]["label"] += dec["card_values"][focal][s]
                f[s]["label_n"] += 1
    def mean(s, k, n):
        return f[s][k] / f[s][n] if f[s][n] else 0.0
    vec = [f[a]["booked"] - f[b]["booked"], f[a]["booked_both"] - f[b]["booked_both"],
           f[a]["shortlisted"] - f[b]["shortlisted"],
           mean(a, "pos", "pos_n") - mean(b, "pos", "pos_n"), float(f[a]["pos_n"] > 0),
           mean(a, "label", "label_n") - mean(b, "label", "label_n"), float(f[a]["label_n"] > 0),
           f[a]["both"]]
    return np.array(vec, dtype=float)


def pair_label(group: dict, focal: int) -> int:
    """1 if the smaller-id slot of the pair is the high one in this group (world)."""
    a, b = sorted(group["profiles"][focal]["pair"])
    return int(group["profiles"][focal]["recurring"][a] == 3)
