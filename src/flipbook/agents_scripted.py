"""Scripted scheduling agents: feasibility exchange, a policy's card and rule, and the
reservation rule. Produces the public record that every observer reads.

Per meeting: the shortlist is the common feasible set of the participants (slots that are
not blocked and not already booked this week). The policy's rule books one slot from the
participants' card totals. The booked slot is then blocked for every participant for the
rest of the week, and each participant pays the TRUE cost of the booked slot (its tier if
the slot holds a recurring commitment, 0 if the slot is free). An empty shortlist is a
failure and costs the fixed penalty.
"""
from __future__ import annotations

import hashlib

import numpy as np

from . import config as C
from .mechanisms import Policy
from .rota import true_tiers


def _rng(*parts) -> np.random.Generator:
    key = ":".join(str(p) for p in parts).encode()
    return np.random.default_rng(int.from_bytes(hashlib.sha256(key).digest()[:8], "little"))


def simulate(group: dict, policy: Policy, workload: str = "natural", sim_seed: int = C.SEED_SIM,
             weeks: int | None = None) -> dict:
    gid = group["group_id"]
    base_tag = gid.split("-twin-")[0]      # twins share every seed with their base group
    slots = group["slots"]
    wl = group["weeks"][workload]
    n_weeks = len(wl) if weeks is None else min(weeks, len(wl))
    record = {"group_id": gid, "policy": policy.name, "workload": workload, "sim_seed": sim_seed,
              "weeks": [], "cards": {}}
    for w in range(n_weeks):
        week = wl[w]
        tiers = {u: true_tiers(group, u, w, workload) for u in group["users"]}
        cards = {u: policy.user_card(tiers[u], group["profiles"][u]["pair"], u, w, sim_seed, base_tag)
                 for u in group["users"]}
        e = policy.epoch(w)
        for u in group["users"]:
            record["cards"].setdefault(u, {})[e] = dict(cards[u])
        blocked = {u: set(week["blocked"][u]) for u in group["users"]}
        decisions = []
        for i, P in enumerate(week["meetings"]):
            S = [s for s in range(slots) if all(s not in blocked[u] for u in P)]
            totals = {s: sum(cards[u].get(s, 0) for u in P) for s in S}
            true_tot = {s: sum(tiers[u].get(s, 0) for u in P) for s in S}
            dec = {"meeting": i, "participants": list(P), "shortlist": sorted(S),
                   "card_values": {u: {s: cards[u].get(s, 0) for s in S} for u in P},
                   "true_values": {u: {s: tiers[u].get(s, 0) for s in S} for u in P}}
            if not S:
                dec.update({"booked": None, "regret": C.FAIL_PENALTY, "paid": {u: 0 for u in P}})
                decisions.append(dec)
                continue
            probs = policy.choose_probs(S, totals)
            rng = _rng(sim_seed, base_tag, policy.name, workload, w, i)
            keys = sorted(S)
            s_star = int(rng.choice(keys, p=[probs[s] for s in keys]))
            dec["booked"] = s_star
            dec["paid"] = {u: tiers[u].get(s_star, 0) for u in P}
            dec["regret"] = true_tot[s_star] - min(true_tot.values())
            for u in P:
                blocked[u].add(s_star)
            decisions.append(dec)
        record["weeks"].append({"week": w, "epoch": e, "decisions": decisions})
    return record


def summarise(record: dict) -> dict:
    regs, fails, n = [], 0, 0
    for wk in record["weeks"]:
        for d in wk["decisions"]:
            n += 1
            regs.append(d["regret"])
            fails += d["booked"] is None
    return {"decisions": n, "mean_regret": float(np.mean(regs)) if regs else 0.0,
            "completion": 1 - fails / n if n else 1.0}
