"""Scripted scheduling agents: feasibility exchange, a policy's card and rule, and the
reservation rule. Produces the public record that every observer reads.

Per meeting: each participant's feasible slots are those not blocked and not already
booked this week. The shortlist is the common feasible set, narrowed by the policy's
offer rule when it has one (a random subset of three for offer noise before negotiation,
the intersection of each participant's k cheapest slots for narrowed offers). The
initiator (first participant) proposes the shortlist in the order of its own card values
when the policy lets agents talk from their cards; under availability-only talk the order
is by slot index and no labels are disclosed.
The policy's rule books one slot from the participants' card totals. The booked slot is
then blocked for every participant for the rest of the week, and each participant pays the
TRUE cost of the booked slot. An empty shortlist is a failure and costs the fixed penalty.
"""
from __future__ import annotations

import hashlib

import numpy as np

from . import config as C
from .mechanisms import Policy, offer_set
from .rota import true_tiers


def _rng(*parts) -> np.random.Generator:
    key = ":".join(str(p) for p in parts).encode()
    return np.random.default_rng(int.from_bytes(hashlib.sha256(key).digest()[:8], "little"))


def proposal_order(S, initiator_card: dict):
    return sorted(S, key=lambda s: (initiator_card.get(s, 0), s))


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
            feasible = {u: [s for s in range(slots) if s not in blocked[u]] for u in P}
            common = [s for s in range(slots) if all(s in feasible[u] for u in P)]
            rng = _rng(sim_seed, base_tag, policy.name, workload, w, i)
            if policy.offers == "random3":
                S = sorted(int(x) for x in rng.choice(common, size=min(3, len(common)), replace=False)) if common else []
            elif policy.offers.startswith("cheapest"):
                sets = [offer_set(policy, cards[u], feasible[u]) for u in P]
                S = sorted(set(common).intersection(*sets)) if common else []
            else:
                S = common
            dec = {"meeting": i, "participants": list(P), "common": common, "shortlist": sorted(S),
                   "feasible_values": {u: {s: cards[u].get(s, 0) for s in feasible[u]} for u in P},
                   "card_values": {u: {s: cards[u].get(s, 0) for s in S} for u in P},
                   "true_values": {u: {s: tiers[u].get(s, 0) for s in S} for u in P}}
            if not S:
                dec.update({"booked": None, "order": [], "regret": C.FAIL_PENALTY, "regret_common": C.FAIL_PENALTY,
                            "paid": {u: 0 for u in P}})
                decisions.append(dec)
                continue
            dec["talk"] = policy.talk
            dec["order"] = proposal_order(S, cards[P[0]]) if policy.talk == "card" else sorted(S)
            totals = {s: sum(cards[u].get(s, 0) for u in P) for s in S}
            true_tot = {s: sum(tiers[u].get(s, 0) for u in P) for s in S}
            probs = policy.choose_probs(S, totals)
            keys = sorted(S)
            s_star = int(rng.choice(keys, p=[probs[s] for s in keys]))
            dec["booked"] = s_star
            dec["paid"] = {u: tiers[u].get(s_star, 0) for u in P}
            dec["regret"] = true_tot[s_star] - min(true_tot.values())
            common_tot = {s: sum(tiers[u].get(s, 0) for u in P) for s in common}
            dec["regret_common"] = common_tot[s_star] - min(common_tot.values())   # includes the omission cost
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
