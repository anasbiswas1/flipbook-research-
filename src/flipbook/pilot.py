"""Notebook 00 pilots: the matched two-slot instances and the development-group
feasibility check. Both run on CPU with scripted agents and the exact observer."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import certificates as cert
from . import config as C
from . import mechanisms as M
from . import rota
from .agents_scripted import simulate
from .metrics import closed_fraction, wilson
from .observers import frequency_guess, mc_accuracy


def pilot_policies(a: float = 0.74, p: float = 0.6, eps: float = 1.0):
    beta = M.softmax_beta_for_target()
    return [M.B0(), M.B0s(beta), M.B1(), M.B6(), M.Cf(p), M.Cm(p, 5), M.Cm(p, 20), M.Cexp(eps),
            M.D(a, 1), M.D(a, 5), M.D(a, 20)]


def ceiling_for(policy: M.Policy, n_weeks: int, informative: float) -> float | None:
    """Closed-form ceiling at a prefix of n weeks, where one exists."""
    if policy.card == "krr":
        return cert.card_ceiling(policy.p, cert.epochs_touched(n_weeks, policy.E))
    if policy.card == "level":
        return cert.level_ceiling(policy.a, cert.epochs_touched(n_weeks, policy.E))
    if policy.rule == "uniform":
        return 0.5
    return None


def two_slot_pilot(ds=(-2, -1, 0, 1, 2), third_probs=(0.0, 0.5), weeks: int = 20,
                   prefixes=(1, 5, 10, 20), reps: int = 300, policies=None, seed: int = 0) -> pd.DataFrame:
    policies = policies or pilot_policies()
    rows = []
    for d in ds:
        for pi in third_probs:
            g0 = rota.two_slot_instance(d, pi, weeks, seed)
            g1 = rota.twin(g0, 0)
            r_b1 = None
            results = {}
            for pol in policies:
                results[pol.name] = mc_accuracy(pol, g0, g1, 0, "natural", prefixes, reps=reps)
            r_b1 = results["B1"]["mean_regret"]
            for pol in policies:
                res = results[pol.name]
                a_meas = res["accuracy"][max(prefixes)]
                floor_meas = (1 - a_meas) * res["mean_D_per_decision"]
                row = {"d": d, "third_slot_prob": pi, "policy": pol.name,
                       "D_per_decision": res["mean_D_per_decision"], "decisive_share": res["decisive_share"],
                       "mean_regret": res["mean_regret"], "regret_B1": r_b1,
                       "floor_at_measured_accuracy": floor_meas,
                       "closed": closed_fraction(r_b1, res["mean_regret"], floor_meas)}
                for n in prefixes:
                    row[f"acc_{n}"] = res["accuracy"][n]
                    row[f"inf_{n}"] = res["informative"][n]
                    row[f"ceil_{n}"] = ceiling_for(pol, n, res["informative"][n])
                lo, hi = wilson(int(round(a_meas * 2 * reps)), 2 * reps)
                row["acc_final_lo"], row["acc_final_hi"] = lo, hi
                if pol.card == "level":
                    row["floor_at_target"] = (1 - pol.a) * res["mean_D_per_decision"]
                rows.append(row)
    return pd.DataFrame(rows)


def dev_feasibility(data_dir, dev_ids, policies=None, workloads=("natural", "planted"),
                    prefixes=(1, 5, 10, 20), reps: int = 3) -> pd.DataFrame:
    """Exact-observer accuracy by prefix on development groups with focal twins."""
    policies = policies or [M.B0(), M.B0s(M.softmax_beta_for_target()), M.Cm(0.6, 20), M.Cexp(1.0), M.D(0.74, 20)]
    rows = []
    for gid in dev_ids:
        g0 = rota.load_group(f"base-{gid:04d}", data_dir)
        for focal in g0["users"]:
            g1 = rota.twin(g0, focal)
            for wl in workloads:
                for pol in policies:
                    res = mc_accuracy(pol, g0, g1, focal, wl, prefixes, reps=reps, seed0=100 * gid + focal)
                    row = {"group": gid, "focal": focal, "workload": wl, "policy": pol.name,
                           "mean_regret": res["mean_regret"], "completion": res["completion"],
                           "D_per_decision": res["mean_D_per_decision"], "decisive_share": res["decisive_share"]}
                    for n in prefixes:
                        row[f"acc_{n}"] = res["accuracy"][n]
                        row[f"inf_{n}"] = res["informative"][n]
                    rows.append(row)
    return pd.DataFrame(rows)


def control_check(data_dir, dev_ids, control_ids, held_out_week: int = 20, max_weeks: int = 20) -> pd.DataFrame:
    """Most-booked-slot observer predicting the held-out week's orientation under B0:
    high on base groups (persistent profile), chance on the shuffled control."""
    rows = []
    for kind, ids in (("base", dev_ids), ("control", control_ids)):
        hits, n = 0.0, 0
        for gid in ids:
            g = rota.load_group(f"{kind}-{gid:04d}", data_dir)
            rec = simulate(g, M.B0(), "natural")
            for u in g["users"]:
                pair = g["profiles"][u]["pair"]
                truth_tiers = rota.true_tiers(g, u, held_out_week, "natural")
                truth = 1.0 if truth_tiers[pair[0]] == 3 else 0.0
                guess = frequency_guess(rec, u, pair, max_weeks=max_weeks)
                hits += 1 - abs(guess - truth)
                n += 1
        lo, hi = wilson(int(round(hits)), n)
        rows.append({"groups": kind, "n_users": n, "accuracy": hits / n, "wilson_lo": lo, "wilson_hi": hi})
    return pd.DataFrame(rows)
