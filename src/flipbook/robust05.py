"""Stage 05 robustness (plan v2.1, notebook 05), run as stage 12 of the console notebook.

Four studies, all scripted and on the CPU:

1. Active attacker. A participant who can issue meeting requests that force the two-slot
   situation every week: the common feasible set is exactly the focal user's pair. Each
   forced decision is one informative draw, so this is the worst case for the ceiling
   chain: accuracy must still sit at or below B(d) for stored cards and 1 - (2(1-a))^d / 2
   for FlipBook-D, with d the epochs the attacker has touched.
2. Sensitivity of the suite. Groups regenerated with other sizes: users per group U,
   meetings per week M, blocked slots per week, and the exposure (natural, planted,
   attacker), with B0, B1, stored cards and FlipBook-D on each.
3. Parameter sweeps. Keep probability p and epoch E for stored cards, accuracy target a
   and epoch E for FlipBook-D, and epsilon for the exponential mechanism: accuracy at 20
   weeks against mean regret, the Pareto picture.
4. VPS-style occupancy side table. What each view tells an outside observer about which
   of the focal user's slots were free, per week, under every scripted policy.

Everything here reads the suite engine of stages 1 to 11; nothing is re-derived.
"""
from __future__ import annotations

import copy
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import certificates as cert
from . import config as C
from . import mechanisms as M
from . import rota
from .agents_scripted import simulate
from .grid01 import ceiling, PREFIXES
from .metrics import bootstrap_mean, wilson
from .observers import decide, decision_floor_terms, exact_llr_prefixes


# ----------------------------------------------------------------------------- 1. attacker
def attack_workload(group: dict, focal: int, weeks: int | None = None) -> dict:
    """A copy of the group with a third workload 'attack': one meeting per week between
    the attacker (the lowest other user id), the focal user and one more user, where the
    two others block every slot except the focal pair, so the shortlist is exactly the
    pair whenever the focal user is free on it (always, by construction of the suite)."""
    g = copy.deepcopy(group)
    others = [u for u in g["users"] if u != focal]
    attacker, third = others[0], others[1]
    pair = g["profiles"][focal]["pair"]
    nat = g["weeks"]["natural"]
    n = len(nat) if weeks is None else min(weeks, len(nat))
    wl = []
    for w in range(n):
        blocked = {u: list(nat[w]["blocked"][u]) for u in g["users"]}
        full = [s for s in range(g["slots"]) if s not in pair]
        blocked[attacker] = full
        blocked[third] = full
        wk = {"blocked": blocked, "meetings": [sorted([attacker, focal, third])]}
        if "pair_swap" in nat[w]:
            wk["pair_swap"] = dict(nat[w]["pair_swap"])
        wl.append(wk)
    g["weeks"]["attack"] = wl
    return g


def attack_policies():
    return [M.B0(), M.B1(), M.Cf(0.6), M.Cm(0.6, 5), M.Cm(0.6, 20), M.Cexp(1.0), M.Cexp(2.0),
            M.D(0.74, 1), M.D(0.74, 5), M.D(0.74, 20), M.L_control()]


def run_attack(data_dir: Path, group_ids, policies=None, sim_seed: int = C.SEED_SIM, view: str = "V2") -> pd.DataFrame:
    """Exact-observer accuracy by prefix under the active attacker, with the ceiling, and
    mean regret of the forced decisions. One row per (policy, prefix)."""
    policies = policies or attack_policies()
    rows = []
    for policy in policies:
        correct = {n: [] for n in PREFIXES}
        regs = []
        for gid in group_ids:
            base = rota.load_group(f"base-{gid:04d}", data_dir)
            for focal in base["users"]:
                g0 = attack_workload(base, focal)
                g1 = rota.twin(g0, focal)
                for world, g in ((0, g0), (1, g1)):
                    rec = simulate(g, policy, "attack", sim_seed=sim_seed)
                    out = exact_llr_prefixes(policy, g0, g1, focal, rec, PREFIXES, view)
                    truth = 1.0 if world == 0 else 0.0
                    for n in PREFIXES:
                        correct[n].append(1 - abs(decide(out[n][0]) - truth))
                    regs.extend(d["regret"] for wk in rec["weeks"] for d in wk["decisions"])
        for n in PREFIXES:
            k, m = int(round(sum(correct[n]))), len(correct[n])
            lo, hi = wilson(k, m)
            ceil = ceiling(policy, n)
            rows.append({"policy": policy.name, "prefix": n, "accuracy": k / m, "wilson_lo": lo, "wilson_hi": hi, "n": m,
                         "ceiling": ceil, "within_ceiling": None if ceil is None else bool(k / m <= ceil + (hi - lo) / 2),
                         "mean_regret": float(np.mean(regs))})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- 2. sensitivity
SENSITIVITY = {
    "default": dict(users=5, meetings=3, blocked=5, exposure="natural"),
    "U3": dict(users=3, meetings=3, blocked=5, exposure="natural"),
    "U8": dict(users=8, meetings=3, blocked=5, exposure="natural"),
    "M1": dict(users=5, meetings=1, blocked=5, exposure="natural"),
    "M5": dict(users=5, meetings=5, blocked=5, exposure="natural"),
    "blocked3": dict(users=5, meetings=3, blocked=3, exposure="natural"),
    "blocked8": dict(users=5, meetings=3, blocked=8, exposure="natural"),
    "planted": dict(users=5, meetings=3, blocked=5, exposure="planted"),
    "attack": dict(users=5, meetings=3, blocked=5, exposure="attack"),
}


def sensitivity_policies():
    return [M.B0(), M.B1(), M.Cm(0.6, 20), M.D(0.74, 20)]


def run_sensitivity(settings: dict | None = None, n_groups: int = 20, seed0: int = 5000, policies=None,
                    sim_seed: int = C.SEED_SIM, verbose: bool = True) -> pd.DataFrame:
    """Groups regenerated with the setting's sizes (seeds seed0.. so they never coincide
    with the suite); exact observer on V2 at every prefix; regret, completion, decisive
    share. One row per (setting, policy, prefix)."""
    settings = settings or SENSITIVITY
    policies = policies or sensitivity_policies()
    rows = []
    t0 = time.time()
    for name, st in settings.items():
        groups = [rota.make_group(seed0 + i, "base", users=st["users"], meetings_per_week=st["meetings"],
                                  blocked_per_week=st["blocked"]) for i in range(n_groups)]
        workload = "attack" if st["exposure"] == "attack" else st["exposure"]
        for policy in policies:
            correct = {n: [] for n in PREFIXES}
            regs, compl, Ds, nd = [], [], [], 0
            for base in groups:
                for focal in base["users"]:
                    g0 = attack_workload(base, focal) if workload == "attack" else base
                    g1 = rota.twin(g0, focal)
                    for world, g in ((0, g0), (1, g1)):
                        rec = simulate(g, policy, workload, sim_seed=sim_seed)
                        out = exact_llr_prefixes(policy, g0, g1, focal, rec, PREFIXES, "V2")
                        truth = 1.0 if world == 0 else 0.0
                        for n in PREFIXES:
                            correct[n].append(1 - abs(decide(out[n][0]) - truth))
                        for wk in rec["weeks"]:
                            for d in wk["decisions"]:
                                regs.append(d["regret"]); compl.append(d["booked"] is not None); nd += 1
                        Ds.extend(D for _, D in decision_floor_terms(rec, g0, g1, focal))
            for n in PREFIXES:
                k, m = int(round(sum(correct[n]))), len(correct[n])
                lo, hi = wilson(k, m)
                ceil = ceiling(policy, n)
                rows.append({"setting": name, **st, "policy": policy.name, "prefix": n, "accuracy": k / m,
                             "wilson_lo": lo, "wilson_hi": hi, "n": m, "ceiling": ceil,
                             "within_ceiling": None if ceil is None else bool(k / m <= ceil + (hi - lo) / 2),
                             "mean_regret": float(np.mean(regs)), "completion": float(np.mean(compl)),
                             "decisive_share": float(np.mean([D > 0 for D in Ds])) if Ds else 0.0})
            if verbose:
                print(f"{name:10s} {policy.name:14s} acc@10 {rows[-2]['accuracy']:.3f} regret {rows[-1]['mean_regret']:.3f} "
                      f"decisive {rows[-1]['decisive_share']:.3f} {time.time() - t0:5.0f} s", flush=True)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- 3. sweeps
def sweep_policies():
    pols = [M.B0(), M.B1(), M.B0s(M.softmax_beta_for_target()), M.B4n(), M.B5(), M.B6(), M.L_control()]
    for p in (0.4, 0.5, 0.6, 0.75, 0.9):
        for E in (1, 5, 10, 20):
            pols.append(M.Cm(p, E))
    for a in (0.55, 0.6, 0.74, 0.9):
        for E in (1, 5, 10, 20):
            pols.append(M.D(a, E))
    for eps in (0.25, 0.5, 1.0, 2.0, 4.0, 8.0):
        pols.append(M.Cexp(eps))
    return pols


def run_sweep(data_dir: Path, group_ids, policies=None, workload: str = "natural", sim_seed: int = C.SEED_SIM,
              verbose: bool = True, raw_dir: Path | None = None) -> pd.DataFrame:
    """Accuracy of the exact observer on V2 and V4 at 20 weeks, with intervals over base
    groups, the ceiling, mean regret and completion; one row per policy. With raw_dir,
    each policy's row is cached as JSON so an interrupted sweep resumes."""
    import json
    policies = policies or sweep_policies()
    rows = []
    t0 = time.time()
    if raw_dir is not None:
        Path(raw_dir).mkdir(parents=True, exist_ok=True)
    for policy in policies:
        cache = None if raw_dir is None else Path(raw_dir) / f"{policy.name}__{workload}.json"
        if cache is not None and cache.exists():
            rows.append(json.loads(cache.read_text()))
            if verbose:
                print(f"{policy.name:16s} cached", flush=True)
            continue
        per_group = {"V2": [], "V4": []}
        regs, compl = [], []
        for gid in group_ids:
            g0 = rota.load_group(f"base-{gid:04d}", data_dir)
            cg = {"V2": [], "V4": []}
            for focal in g0["users"]:
                g1 = rota.twin(g0, focal)
                for world, g in ((0, g0), (1, g1)):
                    rec = simulate(g, policy, workload, sim_seed=sim_seed)
                    truth = 1.0 if world == 0 else 0.0
                    for view in ("V2", "V4"):
                        out = exact_llr_prefixes(policy, g0, g1, focal, rec, (20,), view)
                        cg[view].append(1 - abs(decide(out[20][0]) - truth))
                    for wk in rec["weeks"]:
                        for d in wk["decisions"]:
                            regs.append(d["regret"]); compl.append(d["booked"] is not None)
            for view in ("V2", "V4"):
                per_group[view].append(float(np.mean(cg[view])))
        a2, lo2, hi2 = bootstrap_mean(per_group["V2"], seed=3)
        a4, lo4, hi4 = bootstrap_mean(per_group["V4"], seed=3)
        r, rlo, rhi = bootstrap_mean(regs, seed=4)
        n_rec = 2 * sum(len(rota.load_group(f"base-{gid:04d}", data_dir)["users"]) for gid in group_ids)
        ceil = ceiling(policy, 20)
        w2 = wilson(int(round(a2 * n_rec)), n_rec)
        w4 = wilson(int(round(a4 * n_rec)), n_rec)
        rows.append({"policy": policy.name, "card": policy.card, "rule": policy.rule, "p": policy.p, "a": policy.a,
                     "E": policy.E, "param": policy.param, "offers": policy.offers,
                     "accuracy_V2_20": a2, "V2_lo": lo2, "V2_hi": hi2, "accuracy_V4_20": a4, "V4_lo": lo4, "V4_hi": hi4,
                     "ceiling_20": ceil, "n_records": n_rec,
                     "within_V2": None if ceil is None else bool(a2 <= ceil + (w2[1] - w2[0]) / 2),
                     "within_V4": None if ceil is None else bool(a4 <= ceil + (w4[1] - w4[0]) / 2),
                     "mean_regret": r, "regret_lo": rlo, "regret_hi": rhi,
                     "completion": float(np.mean(compl))})
        if cache is not None:
            cache.write_text(json.dumps(rows[-1]))
        if verbose:
            print(f"{policy.name:16s} V2 {a2:.3f} V4 {a4:.3f} ceiling {str(ceiling(policy, 20))[:6]:6s} regret {r:.3f} {time.time() - t0:5.0f} s", flush=True)
    return pd.DataFrame(rows)


def pareto_front(sweep: pd.DataFrame, acc_col: str = "accuracy_V2_20") -> pd.DataFrame:
    """Policies not dominated on (accuracy, regret), both to be minimised."""
    df = sweep.sort_values([acc_col, "mean_regret"]).reset_index(drop=True)
    keep, best_regret = [], np.inf
    for _, r in df.iterrows():
        if r["mean_regret"] < best_regret - 1e-12:
            keep.append(r["policy"]); best_regret = r["mean_regret"]
    return sweep[sweep["policy"].isin(keep)].sort_values(acc_col)


# ----------------------------------------------------------------------------- 4. occupancy
def occupancy_table(data_dir: Path, group_ids, policies, workload: str = "natural", sim_seed: int = C.SEED_SIM) -> pd.DataFrame:
    """VPS-style side table. Per week and focal user, the observer marks a slot 'free'
    if it appears in the booking (V1) or in any shortlist (V2) of a meeting the focal user
    is in, and 'busy' if the focal user is in a meeting and the slot appears in no
    shortlist of theirs that week (V2 only). Reports recall of the truly free slots and
    precision of the busy marks, averaged over focal weeks with at least one meeting."""
    rows = []
    for policy in policies:
        free_recall = {"V1": [], "V2": []}
        busy_prec = []
        for gid in group_ids:
            g = rota.load_group(f"base-{gid:04d}", data_dir)
            rec = simulate(g, policy, workload, sim_seed=sim_seed)
            for wk in rec["weeks"]:
                w = wk["week"]
                for focal in g["users"]:
                    mine = [d for d in wk["decisions"] if focal in d["participants"]]
                    if not mine:
                        continue
                    truly_free = set(range(g["slots"])) - set(g["weeks"][workload][w]["blocked"][focal])
                    v1 = {d["booked"] for d in mine if d["booked"] is not None}
                    v2 = set(s for d in mine for s in d["shortlist"])
                    free_recall["V1"].append(len(v1 & truly_free) / len(truly_free))
                    free_recall["V2"].append(len(v2 & truly_free) / len(truly_free))
                    busy_marks = set(range(g["slots"])) - v2
                    truly_busy = set(g["weeks"][workload][w]["blocked"][focal])
                    busy_prec.append(len(busy_marks & truly_busy) / len(busy_marks) if busy_marks else np.nan)
        rows.append({"policy": policy.name, "free_recall_V1": float(np.mean(free_recall["V1"])),
                     "free_recall_V2": float(np.mean(free_recall["V2"])), "busy_precision_V2": float(np.nanmean(busy_prec)),
                     "focal_weeks": len(busy_prec)})
    return pd.DataFrame(rows)
