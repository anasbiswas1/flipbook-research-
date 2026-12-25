"""Stage 01: the scripted grid (plan v2.1, Section 8.2).

Every scripted condition on both workloads over all base groups and their focal twins,
read by the exact observer on views V2 to V4, the most-booked-slot observer on V1 and a
learned classifier on V1 to V4 fitted on the training groups. Aggregates give accuracy
by prefix with bootstrap intervals over base groups, ceilings and their consistency
check, utility (regret, omission, completion, D, decisive share, floor, closed fraction),
horizons in informative decisions, the operating points chosen on development groups and
the claims C1 to C7 as pre-registered.

Raw rows are cached per (policy, workload) so an interrupted run resumes.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import certificates as cert
from . import config as C
from . import mechanisms as M
from . import rota
from .agents_scripted import simulate
from .metrics import bootstrap_mean, closed_fraction, wilson
from .observers import (VIEWS, decide, decision_floor_terms, exact_llr_prefixes, frequency_guess,
                        pair_features, pair_label)

PREFIXES = C.PREFIXES_SCRIPTED
EXACT_VIEWS = ("V2", "V3", "V4")


def grid_policies():
    beta = M.softmax_beta_for_target()
    return [M.B0(), M.B0s(beta), M.B1(), M.B6(), M.B4n(), M.B5(),
            M.Cexp(0.5), M.Cexp(1.0), M.Cexp(2.0),
            M.Cf(0.6), M.Cm(0.6, 5), M.Cm(0.6, 20), M.Cm(0.5, 20), M.Cm(0.75, 20),
            M.D(0.74, 1), M.D(0.74, 5), M.D(0.74, 20), M.D(0.6, 20), M.D(0.9, 20), M.L_control()]


def ceiling(policy: M.Policy, n_weeks: int):
    if policy.card == "krr":
        return cert.card_ceiling(policy.p, cert.epochs_touched(n_weeks, policy.E))
    if policy.card == "level":
        return cert.level_ceiling(policy.a, cert.epochs_touched(n_weeks, policy.E))
    if policy.rule == "uniform":
        return 0.5
    return None


# ----------------------------------------------------------------------------- raw rows
def _record_rows(policy, g0, g1, focal, workload, rec, world, gid):
    """Observer verdicts, features and utility for one record (world 0 = base, 1 = twin)."""
    truth = 1.0 if world == 0 else 0.0
    obs_rows, feat_rows = [], []
    pair = g0["profiles"][focal]["pair"]
    for view in EXACT_VIEWS:
        out = exact_llr_prefixes(policy, g0, g1, focal, rec, PREFIXES, view)
        for n in PREFIXES:
            llr, inf = out[n]
            d = decide(llr)
            obs_rows.append({"group": gid, "focal": focal, "workload": workload, "policy": policy.name, "world": world,
                             "prefix": n, "observer": "O1", "view": view,
                             "correct": 1 - abs(d - truth), "informative": inf})
    for n in PREFIXES:
        d = frequency_guess(rec, focal, pair, max_weeks=n)
        obs_rows.append({"group": gid, "focal": focal, "workload": workload, "policy": policy.name, "world": world,
                         "prefix": n, "observer": "O2", "view": "V1", "correct": 1 - abs(d - truth), "informative": np.nan})
        for view in VIEWS:
            feats = pair_features(rec, focal, pair, n, view)
            feat_rows.append({"group": gid, "focal": focal, "workload": workload, "policy": policy.name, "world": world,
                              "prefix": n, "view": view, "label": pair_label(g1 if world else g0, focal),
                              **{f"f{i}": float(v) for i, v in enumerate(feats)}})
    regs, regc, compl = [], [], []
    for wk in rec["weeks"]:
        for dec in wk["decisions"]:
            regs.append(dec["regret"]); regc.append(dec["regret_common"]); compl.append(dec["booked"] is not None)
    Ds = [D for _, D in decision_floor_terms(rec, g0, g1, focal)]
    util_row = {"group": gid, "focal": focal, "workload": workload, "policy": policy.name, "world": world,
                "mean_regret": float(np.mean(regs)), "mean_regret_common": float(np.mean(regc)),
                "completion": float(np.mean(compl)), "D_per_decision": float(np.sum(Ds) / max(len(regs), 1)),
                "decisive_share": float(np.mean([D > 0 for D in Ds])) if Ds else 0.0, "focal_decisions": len(Ds)}
    return obs_rows, feat_rows, util_row


def _run_one(args):
    """One (policy, workload) cell of the grid, written to its own CSV files."""
    policy, workload, data_dir, group_ids, raw_dir, sim_seed = args
    stem = Path(raw_dir) / f"{policy.name}__{workload}"
    if stem.with_name(stem.name + "__util.csv").exists():
        return policy.name, workload, "cached"
    obs_all, feat_all, util_all = [], [], []
    for gid in group_ids:
        g0 = rota.load_group(f"base-{gid:04d}", data_dir)
        for focal in g0["users"]:
            g1 = rota.twin(g0, focal)
            rec0 = simulate(g0, policy, workload, sim_seed=sim_seed)
            rec1 = simulate(g1, policy, workload, sim_seed=sim_seed)
            for world, rec in ((0, rec0), (1, rec1)):
                o, f, u = _record_rows(policy, g0, g1, focal, workload, rec, world, gid)
                obs_all.extend(o); feat_all.extend(f); util_all.append(u)
    pd.DataFrame(obs_all).to_csv(stem.with_name(stem.name + "__obs.csv"), index=False)
    pd.DataFrame(feat_all).to_csv(stem.with_name(stem.name + "__feat.csv"), index=False)
    pd.DataFrame(util_all).to_csv(stem.with_name(stem.name + "__util.csv"), index=False)
    return policy.name, workload, "done"


def run_grid(data_dir: Path, group_ids, policies=None, workloads=("natural", "planted"),
             raw_dir: Path | None = None, sim_seed: int = C.SEED_SIM, verbose: bool = True, workers: int = 1):
    """Runs every (policy, workload) cell, resuming from cached CSVs; `workers` > 1 uses
    that many processes (the grid is embarrassingly parallel over cells)."""
    policies = policies or grid_policies()
    raw_dir = Path(raw_dir or (C.REPORTS_DIR / "01_raw"))
    raw_dir.mkdir(parents=True, exist_ok=True)
    tasks = [(p, w, Path(data_dir), list(group_ids), raw_dir, sim_seed) for p in policies for w in workloads]
    t0 = time.time()
    if workers > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for name, workload, status in ex.map(_run_one, tasks):
                if verbose:
                    print(f"{name:16s} {workload:8s} {status:7s} {time.time() - t0:6.0f} s", flush=True)
    else:
        for task in tasks:
            name, workload, status = _run_one(task)
            if verbose:
                print(f"{name:16s} {workload:8s} {status:7s} {time.time() - t0:6.0f} s", flush=True)
    return load_raw(raw_dir)


def load_raw(raw_dir: Path):
    raw_dir = Path(raw_dir)
    obs = pd.concat([pd.read_csv(p) for p in sorted(raw_dir.glob("*__obs.csv"))], ignore_index=True)
    feat = pd.concat([pd.read_csv(p) for p in sorted(raw_dir.glob("*__feat.csv"))], ignore_index=True)
    util = pd.concat([pd.read_csv(p) for p in sorted(raw_dir.glob("*__util.csv"))], ignore_index=True)
    return obs, feat, util


# ----------------------------------------------------------------------------- classifier O3
def fit_classifier_rows(feat: pd.DataFrame, train_ids, eval_ids) -> pd.DataFrame:
    """Logistic regression per (policy, workload, view, prefix), trained on the training
    groups, scored on the evaluation groups; returns rows in the obs format."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    fcols = [c for c in feat.columns if c.startswith("f")]
    rows = []
    for (policy, workload, view, prefix), sub in feat.groupby(["policy", "workload", "view", "prefix"]):
        tr = sub[sub["group"].isin(train_ids)]
        ev = sub[sub["group"].isin(eval_ids)]
        if tr["label"].nunique() < 2 or ev.empty:
            continue
        X, y = tr[fcols].to_numpy(), tr["label"].to_numpy()
        if np.allclose(X.std(axis=0), 0):
            pred = np.full(len(ev), 0.5)
        else:
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=500))
            clf.fit(X, y)
            prob = clf.predict_proba(ev[fcols].to_numpy())[:, 1]
            pred = np.where(prob > 0.5 + 1e-9, 1.0, np.where(prob < 0.5 - 1e-9, 0.0, 0.5))
        correct = 1 - np.abs(pred - ev["label"].to_numpy())
        for (_, r), c in zip(ev.iterrows(), correct):
            rows.append({"group": r["group"], "focal": r["focal"], "workload": workload, "policy": policy,
                         "world": r["world"], "prefix": prefix, "observer": "O3", "view": view,
                         "correct": float(c), "informative": np.nan})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- aggregates
def accuracy_table(obs: pd.DataFrame, group_ids, policies, reps: int = 2000) -> pd.DataFrame:
    sub = obs[obs["group"].isin(group_ids)]
    rows = []
    by_pol = {p.name: p for p in policies}
    for (workload, policy, observer, view, prefix), s in sub.groupby(["workload", "policy", "observer", "view", "prefix"]):
        per_group = s.groupby("group")["correct"].mean().to_numpy()
        mean, lo, hi = bootstrap_mean(per_group, reps=reps, seed=0)
        n = len(s)
        wlo, whi = wilson(int(round(s["correct"].sum())), n)
        ceil = ceiling(by_pol[policy], int(prefix)) if policy in by_pol else None
        rows.append({"workload": workload, "policy": policy, "observer": observer, "view": view, "prefix": int(prefix),
                     "accuracy": mean, "boot_lo": lo, "boot_hi": hi, "wilson_lo": wlo, "wilson_hi": whi, "n": n,
                     "informative": float(s["informative"].mean()) if s["informative"].notna().any() else np.nan,
                     "ceiling": ceil,
                     "within_ceiling": None if ceil is None else bool(mean <= ceil + (whi - wlo) / 2)})
    return pd.DataFrame(rows)


def utility_table(util: pd.DataFrame, acc: pd.DataFrame, group_ids, policies, a_ref_prefix: int = 20) -> pd.DataFrame:
    sub = util[util["group"].isin(group_ids)]
    rows = []
    for workload, s_w in sub.groupby("workload"):
        r_b1 = s_w[s_w["policy"] == "B1"]["mean_regret"].mean()
        r_b0 = s_w[s_w["policy"] == "B0"]["mean_regret"].mean()
        for policy, s in s_w.groupby("policy"):
            a_row = acc[(acc.workload == workload) & (acc.policy == policy) & (acc.observer == "O1") & (acc.view == "V2") & (acc.prefix == a_ref_prefix)]
            a_meas = float(a_row["accuracy"].iloc[0]) if len(a_row) else np.nan
            D = float(s["D_per_decision"].mean())
            floor = (1 - a_meas) * D if not np.isnan(a_meas) else np.nan
            per_group = s.groupby("group")["mean_regret"].mean().to_numpy()
            mean, lo, hi = bootstrap_mean(per_group, seed=1)
            rows.append({"workload": workload, "policy": policy, "mean_regret": mean, "regret_lo": lo, "regret_hi": hi,
                         "mean_regret_common": float(s["mean_regret_common"].mean()),
                         "completion": float(s["completion"].mean()), "D_per_decision": D,
                         "decisive_share": float(s["decisive_share"].mean()),
                         "accuracy_O1_V2_at_ref": a_meas, "floor_at_measured_accuracy": floor,
                         "closed": closed_fraction(r_b1, mean, floor) if not np.isnan(floor) else np.nan,
                         "regret_B1": r_b1, "regret_B0": r_b0,
                         "half_gap_recovered": ((r_b0 + r_b1) / 2 - mean) if r_b1 > r_b0 else np.nan})
    return pd.DataFrame(rows)


def paired_half_gap(util: pd.DataFrame, group_ids, workload: str, policy: str, reps: int = 2000):
    """Per-group paired statistic (R(B0) + R(B1)) / 2 - R(F) with a bootstrap interval."""
    sub = util[(util["group"].isin(group_ids)) & (util["workload"] == workload)]
    g = sub.groupby(["group", "policy"])["mean_regret"].mean().unstack("policy")
    if policy not in g or "B0" not in g or "B1" not in g:
        return None
    stat = ((g["B0"] + g["B1"]) / 2 - g[policy]).to_numpy()
    return bootstrap_mean(stat, reps=reps, seed=2)


def operating_points(acc: pd.DataFrame, policies, workload: str = "natural", target: float = 0.75, prefix: int = 10) -> dict:
    """Largest eps_C and p whose exact-observer accuracy (O1, V2) stays below the target at
    the given prefix on development groups; FlipBook-D's a is the target by construction."""
    sub = acc[(acc.workload == workload) & (acc.observer == "O1") & (acc.view == "V2") & (acc.prefix == prefix)]
    by_name = {p.name: p for p in policies}
    best = {"C": None, "Cm": None, "D": None}
    for _, r in sub.iterrows():
        p = by_name.get(r["policy"])
        if p is None or r["accuracy"] > target:
            continue
        if p.rule == "expmech" and (best["C"] is None or p.param > by_name[best["C"]].param):
            best["C"] = p.name
        if p.card == "krr" and p.E == 20 and p.p > 1 / 3 and (best["Cm"] is None or p.p > by_name[best["Cm"]].p):
            best["Cm"] = p.name
        if p.card == "level" and p.E == 20 and abs(p.a - 0.74) < 1e-9:
            best["D"] = p.name
    return best


def evaluate_claims(acc: pd.DataFrame, util: pd.DataFrame, raw_util: pd.DataFrame, test_ids, ops: dict) -> dict:
    def get(workload, policy, observer, view, prefix, col="accuracy"):
        r = acc[(acc.workload == workload) & (acc.policy == policy) & (acc.observer == observer) & (acc.view == view) & (acc.prefix == prefix)]
        return float(r[col].iloc[0]) if len(r) else np.nan
    claims = {}
    viol = acc[(acc["within_ceiling"] == False)]  # noqa: E712
    claims["C1_certificate"] = {"holds": bool(len(viol) == 0), "violations": viol[["workload", "policy", "observer", "view", "prefix", "accuracy", "ceiling"]].to_dict("records")[:20]}
    claims["C2_leakage"] = {
        "B0_O1_V2_planted_n10": get("planted", "B0", "O1", "V2", 10), "B0_O1_V2_natural_n10": get("natural", "B0", "O1", "V2", 10),
        "B0_text_add_n1_natural": get("natural", "B0", "O1", "V4", 1) - get("natural", "B0", "O1", "V3", 1),
        "holds": bool(get("planted", "B0", "O1", "V2", 10) >= 0.80 and get("natural", "B0", "O1", "V2", 10) >= 0.65
                      and get("natural", "B0", "O1", "V4", 1) - get("natural", "B0", "O1", "V3", 1) >= 0.10)}
    cm, cf = "Cm_p0.6_E20", "Cf_p0.6"
    claims["C4_reuse"] = {"Cm_n20": get("natural", cm, "O1", "V2", 20), "Cf_n20": get("natural", cf, "O1", "V2", 20),
                          "ceiling_Cm": cert.card_ceiling(0.6, 1),
                          "holds": bool(get("natural", cm, "O1", "V2", 20) <= cert.card_ceiling(0.6, 1) + 0.02
                                        and get("natural", cf, "O1", "V2", 20) - get("natural", cm, "O1", "V2", 20) >= 0.10)}
    claims["C5_side_information"] = {"B0_O1_V2_n5": get("natural", "B0", "O1", "V2", 5), "B0_O3_V2_n5": get("natural", "B0", "O3", "V2", 5),
                                     "holds": bool(get("natural", "B0", "O1", "V2", 5) - get("natural", "B0", "O3", "V2", 5) >= 0.05)}
    u_nat = util[util.workload == "natural"].set_index("policy")
    claims["C6_offer_noise"] = {"B4n_O2_V1_n10": get("natural", "B4n", "O2", "V1", 10), "B0_O2_V1_n10": get("natural", "B0", "O2", "V1", 10),
                                "B4n_regret_common": float(u_nat.loc["B4n", "mean_regret_common"]) if "B4n" in u_nat.index else np.nan,
                                "note": "B3 and B4 are view checks (V3 and V2 of B0); B4n is the real offer-noise defence"}
    d = "D_a0.74_E20"
    d_acc = [get(w, d, "O1", v, n) for w in ("natural", "planted") for v in EXACT_VIEWS for n in PREFIXES]
    claims["C7_floor"] = {"max_accuracy_any_view_prefix": float(np.nanmax(d_acc)), "closed_natural": float(u_nat.loc[d, "closed"]) if d in u_nat.index else np.nan,
                          "holds": bool(np.nanmax(d_acc) <= 0.74 + 0.03 and (d in u_nat.index and u_nat.loc[d, "closed"] >= 0.9))}
    c3 = {}
    for key, pol in ops.items():
        if pol is None:
            continue
        st = paired_half_gap(raw_util, test_ids, "natural", pol)
        comp = float(u_nat.loc[pol, "completion"]) if pol in u_nat.index else np.nan
        c3[pol] = {"half_gap_stat_mean": st[0] if st else None, "lo": st[1] if st else None, "hi": st[2] if st else None,
                   "completion": comp, "completion_B0": float(u_nat.loc["B0", "completion"]),
                   "holds": bool(st and st[1] > 0 and u_nat.loc["B1", "mean_regret"] > u_nat.loc["B0", "mean_regret"] and comp >= u_nat.loc["B0", "completion"] - 0.03)}
    claims["C3_utility"] = c3
    return claims
