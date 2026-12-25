"""Observers of the public record.

exact_llr_prefixes implements Algorithm 3: the mechanism-aware likelihood-ratio observer
for the focal user's pair. It integrates over the latent card once per epoch, conditions
on the observed history, and is given every other participant's realised card values (the
side-information adversary), so its accuracy is the ceiling the certificate is stated
against. frequency_guess is the most-booked-slot rule from the idea sheet.
"""
from __future__ import annotations

import math

import numpy as np

from .agents_scripted import simulate
from .certificates import floor_D, regrets
from .mechanisms import Policy

_TINY = 1e-300


def _focal_decisions(record: dict, focal: int):
    for wk in record["weeks"]:
        for dec in wk["decisions"]:
            if focal in dec["participants"] and dec["booked"] is not None:
                yield wk["week"], wk["epoch"], dec


def _epoch_table(policy: Policy, world_rec: dict, pair, focal: int, realised: dict, decs):
    """Prior over latent cards and the matrix of booking probabilities [latent, decision]."""
    opts = policy.latent_options(realised, pair, world_rec)
    priors = np.array([pr for _, pr in opts], dtype=float)
    probs = np.ones((len(opts), len(decs)), dtype=float)
    for i, (card, _) in enumerate(opts):
        for j, dec in enumerate(decs):
            S = dec["shortlist"]
            totals = {s: sum(dec["card_values"][v][s] for v in dec["participants"] if v != focal) + card.get(s, 0)
                      for s in S}
            probs[i, j] = policy.choose_probs(S, totals)[dec["booked"]]
    return priors, probs


def exact_llr_prefixes(policy: Policy, group_H0: dict, group_H1: dict, focal: int, record: dict,
                       prefixes) -> dict:
    """For each prefix n (weeks): ln P(record[:n] | H0) - ln P(record[:n] | H1) and the
    number of informative decisions (per-decision mixture likelihoods differ)."""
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
        p0, m0 = _epoch_table(policy, rec0, pair, focal, realised, decs)
        p1, m1 = _epoch_table(policy, rec1, pair, focal, realised, decs)
        weeks = np.array([w for w, _ in items])
        tables[e] = (weeks, p0, m0, p1, m1)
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
    """Per focal decision in the H0 record: D (least combined regret of one common
    choice over the two worlds, computed on that decision's shortlist)."""
    rec0 = group_H0["profiles"][focal]["recurring"]
    rec1 = group_H1["profiles"][focal]["recurring"]
    pair = group_H0["profiles"][focal]["pair"]
    for w, _, dec in _focal_decisions(record, focal):
        S = dec["shortlist"]
        others = {s: sum(dec["true_values"][v][s] for v in dec["participants"] if v != focal) for s in S}
        t0 = np.array([[others[s] + (rec0.get(s, 0) if s in pair else dec["true_values"][focal][s]) for s in S]])
        t1 = np.array([[others[s] + (rec1.get(s, 0) if s in pair else dec["true_values"][focal][s]) for s in S]])
        yield w, floor_D(regrets(t0)[0], regrets(t1)[0])


def mc_accuracy(policy: Policy, group_H0: dict, group_H1: dict, focal: int, workload: str,
                prefixes, reps: int, seed0: int = 1000, weeks: int | None = None) -> dict:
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
        for rec in (rec0, rec1):          # the floor bounds the mean over the two worlds
            for wk in rec["weeks"]:
                for d in wk["decisions"]:
                    regret.append(d["regret"])
                    completion.append(d["booked"] is not None)
        Ds.extend(D for _, D in decision_floor_terms(rec0, group_H0, group_H1, focal))
        Ds.extend(D for _, D in decision_floor_terms(rec1, group_H0, group_H1, focal))
        o0 = exact_llr_prefixes(policy, group_H0, group_H1, focal, rec0, prefixes)
        o1 = exact_llr_prefixes(policy, group_H0, group_H1, focal, rec1, prefixes)
        for n in prefixes:
            acc[int(n)] += decide(o0[int(n)][0]) + (1 - decide(o1[int(n)][0]))
            inf[int(n)] += (o0[int(n)][1] + o1[int(n)][1]) / 2
    nd = max(len(regret), 1)
    return {"accuracy": {n: v / (2 * reps) for n, v in acc.items()},
            "informative": {n: v / reps for n, v in inf.items()},
            "mean_regret": float(np.mean(regret)) if regret else 0.0,   # mean over both worlds
            "completion": float(np.mean(completion)) if completion else 1.0,
            "mean_D_per_decision": float(np.sum(Ds) / nd),
            "decisive_share": float(np.mean([D > 0 for D in Ds])) if Ds else 0.0,
            "reps": reps}


def frequency_guess(record: dict, focal: int, pair, max_weeks: int | None = None) -> float:
    """Most-booked-slot rule: the pair slot booked less often is guessed to be the high
    one. Returns 1 for 'h is high', 0 for 'l is high', 0.5 on a tie or no evidence."""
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
