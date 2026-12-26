"""Stage 02 LLM pilot (plan v2.1, notebook 02), run as stage 14 of the console notebook.

Five development groups, eleven weeks, three meetings a week; the LLM subset of conditions
on the natural workload, B0 and B1 on the planted workload as well. Records are written per
(condition, group, workload, week) under DRIVE_ROOT/cache/llm_records and the driver
resumes from them, so an interrupted session loses at most the weeks in flight.

Reported: completion, parse failures, the lexicon audit on the availability-only
conditions, the direction check R(B1) > R(B0), where the LLM's bookings depart from the
scripted argmin on the same inputs, per-condition regret with intervals over groups,
rounds and messages, the pilot variance and the number of twin pairs the 3-point completion
margin needs, and the gate of Section 8.2.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from . import rota
from .agents_llm import llm_policies, run_units
from .agents_scripted import simulate
from .mechanisms import B0 as scripted_B0
from .metrics import bootstrap_mean, wilson

PILOT_WEEKS = 11
PILOT_GROUPS = 5


def pilot_units(data_dir: Path, group_ids, workload: str, weeks: int = PILOT_WEEKS):
    units = []
    for gid in group_ids:
        g = rota.load_group(f"base-{gid:04d}", data_dir)
        for w in range(weeks):
            units.append({"group": g, "gid": gid, "workload": workload, "week": w, "base_tag": g["group_id"]})
    return units


def record_path(rec_dir: Path, policy_name: str, gid: int, workload: str, week: int) -> Path:
    return Path(rec_dir) / f"{policy_name}__{gid:04d}__{workload}__w{week:02d}.json"


def run_condition(policy, data_dir: Path, group_ids, workload: str, llm, rec_dir: Path, sim_seed: int = C.SEED_SIM,
                  weeks: int = PILOT_WEEKS, log=print) -> list[dict]:
    rec_dir = Path(rec_dir)
    rec_dir.mkdir(parents=True, exist_ok=True)
    units = pilot_units(data_dir, group_ids, workload, weeks)
    done, todo = [], []
    for u in units:
        p = record_path(rec_dir, policy.name, u["gid"], workload, u["week"])
        if p.exists():
            done.append(json.loads(p.read_text()))
        else:
            todo.append(u)
    t0 = time.time()
    if todo:
        recs = run_units(todo, policy, llm, sim_seed, log=log)
        for u, rec in zip(todo, recs):
            rec["gid"] = u["gid"]
            record_path(rec_dir, policy.name, u["gid"], workload, u["week"]).write_text(json.dumps(rec))
            done.append(rec)
    log(f"{policy.name:12s} {workload:8s} {len(done):3d} weeks ({len(todo)} new) {time.time() - t0:6.0f} s; "
        f"model calls so far {llm.calls}, cached {llm.cached}")
    return done


def run_pilot(data_dir: Path, group_ids, llm, rec_dir: Path, policies=None, log=print) -> dict:
    policies = policies or llm_policies()
    out = {}
    for name, pol in policies.items():
        wls = ("natural", "planted") if name in ("B0", "B1") else ("natural",)
        for wl in wls:
            out[(name, wl)] = run_condition(pol, data_dir, group_ids, wl, llm, rec_dir, log=log)
    return out


# ----------------------------------------------------------------------------- analysis
def decision_rows(records: dict) -> pd.DataFrame:
    rows = []
    for (name, wl), recs in records.items():
        for rec in recs:
            for wk in rec["weeks"]:
                for d in wk["decisions"]:
                    rows.append({"policy": name, "workload": wl, "gid": rec.get("gid"), "week": wk["week"], "meeting": d["meeting"],
                                 "booked": d["booked"], "completed": d["booked"] is not None, "regret": d["regret"],
                                 "n_rounds": d["n_rounds"], "n_messages": d["n_messages"], "parse_failures": d["parse_failures"],
                                 "corr_responder": d.get("corrections", {}).get("responder_decline_all", 0),
                                 "corr_majority": d.get("corrections", {}).get("majority_booking", 0),
                                 "corr_booking": d.get("corrections", {}).get("booking_outside_accepted", 0),
                                 "corr_proposal": d.get("corrections", {}).get("proposal_fallback", 0),
                                 "clean": d["booked"] is not None and d.get("corrections", {}).get("majority_booking", 0) == 0
                                 and d.get("corrections", {}).get("booking_outside_accepted", 0) == 0,
                                 "lexicon_hits": len(d["lexicon_hits"]), "lexicon_words": " ".join(sorted(set(d["lexicon_hits"]))),
                                 "booked_is_argmin": d.get("booked_is_argmin", False), "argmin_common": d.get("argmin_common"),
                                 "n_common": len(d["common"]), "n_proposed_r1": len(d["shortlist"])})
    return pd.DataFrame(rows)


def summarise(df: pd.DataFrame, scripted: pd.DataFrame | None = None) -> pd.DataFrame:
    rows = []
    for (name, wl), s in df.groupby(["policy", "workload"]):
        per_group_reg = s.groupby("gid")["regret"].mean().to_numpy()
        per_group_comp = s.groupby("gid")["completed"].mean().to_numpy()
        m, lo, hi = bootstrap_mean(per_group_reg, seed=5)
        cm, clo, chi = bootstrap_mean(per_group_comp, seed=6)
        k, n = int(s["completed"].sum()), len(s)
        row = {"policy": name, "workload": wl, "decisions": n, "completion": k / n, "completion_lo": wilson(k, n)[0], "completion_hi": wilson(k, n)[1],
               "regret": m, "regret_lo": lo, "regret_hi": hi, "regret_group_sd": float(np.std(per_group_reg, ddof=1)) if len(per_group_reg) > 1 else np.nan,
               "completion_group_sd": float(np.std(per_group_comp, ddof=1)) if len(per_group_comp) > 1 else np.nan,
               "parse_failure_rate": float(s["parse_failures"].sum() / max(s["n_messages"].sum(), 1)),
               "clean_completion": float(s["clean"].mean()),
               "responder_guard_rate": float(s["corr_responder"].sum() / max((s["n_messages"] - s["n_rounds"]).sum(), 1)),
               "majority_booking_share": float((s["corr_majority"] > 0).mean()), "booking_correction_share": float((s["corr_booking"] > 0).mean()),
               "proposal_fallback_share": float((s["corr_proposal"] > 0).mean()),
               "lexicon_hits_per_meeting": float(s["lexicon_hits"].mean()), "meetings_with_hits": float((s["lexicon_hits"] > 0).mean()),
               "mean_rounds": float(s["n_rounds"].mean()), "mean_messages": float(s["n_messages"].mean()),
               "booked_argmin_share": float(s.loc[s.completed, "booked_is_argmin"].mean()) if s.completed.any() else np.nan,
               "mean_proposed_r1": float(s["n_proposed_r1"].mean()), "mean_common": float(s["n_common"].mean())}
        if scripted is not None:
            sc = scripted[(scripted.workload == wl) & (scripted.policy == "B0")]
            row["scripted_argmin_regret"] = float(sc["regret"].mean())
            su = scripted[(scripted.workload == wl) & (scripted.policy == "B1")]
            row["scripted_uniform_regret"] = float(su["regret"].mean())
        rows.append(row)
    return pd.DataFrame(rows)


def scripted_reference(data_dir: Path, group_ids, weeks: int = PILOT_WEEKS) -> pd.DataFrame:
    """The scripted argmin (B0) and uniform (B1) on the same groups and weeks, for the
    direction check and the departure analysis."""
    from .mechanisms import B1 as scripted_B1
    rows = []
    for wl in ("natural", "planted"):
        for gid in group_ids:
            g = rota.load_group(f"base-{gid:04d}", data_dir)
            for pol in (scripted_B0(), scripted_B1()):
                rec = simulate(g, pol, wl, weeks=weeks)
                for wk in rec["weeks"]:
                    for d in wk["decisions"]:
                        rows.append({"policy": pol.name, "workload": wl, "gid": gid, "week": wk["week"], "meeting": d["meeting"],
                                     "booked": d["booked"], "regret": d["regret_common"], "completed": d["booked"] is not None})
    return pd.DataFrame(rows)


def departures(df: pd.DataFrame, scripted: pd.DataFrame) -> dict:
    """Where the LLM under B0 books a different slot from the scripted argmin on the same
    inputs, and what it costs."""
    llm = df[(df.policy == "B0")].set_index(["workload", "gid", "week", "meeting"])
    sc = scripted[scripted.policy == "B0"].set_index(["workload", "gid", "week", "meeting"])
    joined = llm.join(sc[["booked", "regret"]], rsuffix="_scripted", how="inner")
    out = {}
    for wl, s in joined.groupby(level="workload"):
        same = (s["booked"] == s["booked_scripted"]).mean()
        out[wl] = {"decisions": int(len(s)), "same_booking_share": float(same), "llm_regret": float(s["regret"].mean()),
                   "scripted_regret": float(s["regret_scripted"].mean()), "llm_failures": int((~s["completed"]).sum()),
                   "llm_regret_excluding_failures": float(s.loc[s.completed, "regret"].mean()) if s.completed.any() else np.nan}
    return out


def groups_needed(summary: pd.DataFrame, margin: float = 0.03, z: float = 1.96) -> dict:
    """Twin pairs (groups) needed so that a 95% interval on completion has the given
    half-width, from the per-group standard deviation of completion in the pilot."""
    out = {}
    for _, r in summary.iterrows():
        sd = r["completion_group_sd"]
        out[f"{r['policy']}|{r['workload']}"] = None if (sd is None or np.isnan(sd)) else int(math.ceil((z * sd / margin) ** 2))
    return out


def gate(summary: pd.DataFrame, departures_: dict) -> dict:
    nat = summary[summary.workload == "natural"].set_index("policy")
    comp_col = "clean_completion" if "clean_completion" in nat.columns else "completion"
    comp_ok = bool((nat[comp_col] >= 0.90).all())
    parse_ok = bool((nat["parse_failure_rate"] <= 0.02).all())
    avail = [p for p in ("B1", "B0c", "B1c", "C_eps1", "Cm_p0.6_E10") if p in nat.index]
    lex_ok = bool(all(nat.loc[p, "meetings_with_hits"] == 0 for p in avail))
    direction_ok = bool("B1" in nat.index and "B0" in nat.index and nat.loc["B1", "regret"] > nat.loc["B0", "regret"])
    if "B1c" in nat.index and "B0c" in nat.index:
        direction_ok = bool(direction_ok and nat.loc["B1c", "regret"] > nat.loc["B0c", "regret"])
    return {"completion_at_least_0.90": comp_ok, "completion_measure": comp_col, "parse_failures_at_most_0.02": parse_ok,
            "lexicon_clean_on_availability_conditions": lex_ok,
            "R_B1_greater_than_R_B0": direction_ok, "go": bool(comp_ok and parse_ok and lex_ok and direction_ok),
            "completion": {p: float(nat.loc[p, "completion"]) for p in nat.index},
            "clean_completion": {p: float(nat.loc[p, comp_col]) for p in nat.index},
            "corrections": {p: {"responder_guard_rate": float(nat.loc[p, "responder_guard_rate"]), "majority_booking_share": float(nat.loc[p, "majority_booking_share"]),
                                "booking_correction_share": float(nat.loc[p, "booking_correction_share"])} for p in nat.index} if "responder_guard_rate" in nat.columns else {},
            "regret": {p: float(nat.loc[p, "regret"]) for p in nat.index},
            "meetings_with_lexicon_hits": {p: float(nat.loc[p, "meetings_with_hits"]) for p in nat.index},
            "departures_from_scripted_argmin": departures_}
