"""Stage 04 observers on LLM records (plan v2.1, notebook 04), run as a stage of the console
notebook.

The grid writes one record per (condition, group or twin, week). Here they are joined into
one multi-week record per (condition, group, world) in the shape the scripted observers
read, and read by:

  O1  exact, mechanism-aware (Algorithm 3), on the central conditions FlipBook-C and
      FlipBook-Cm: under availability-only talk the proposals and acceptances cannot depend
      on any cost, so the only cost-dependent event is the central booking over the
      accepted set, whose likelihood is known exactly
  O1m model-based, on the conditions where the model itself books (B0, B2, FlipBook-Lm,
      FlipBook-D): a conditional-logit choice model over the accepted set, with one
      temperature per condition fitted on the pilot records, in place of the booking rule
  O2  the most-booked-slot rule on bookings alone (V1)
  O3  a learned classifier on views V1 to V4, cross-fitted over the grid groups; V4 uses
      the cost labels the focal assistant disclosed in its own messages, found by a
      pattern over slot names and cost words
  O4  a model observer: the same LLM reads the focal user's public record (offers,
      bookings and the focal assistant's own messages) and names the costly slot of the pair

Utility is read against two reference pairs: the central conditions (FlipBook-C, FlipBook-Cm)
against B0c and B1c, true cards with the central argmin or a uniform draw under
availability-only talk, so the booking rule is held fixed; the model-booked conditions
(FlipBook-Lm, FlipBook-D) against B0 and B1, where the model books.

Views: V1 bookings; V2 adds the offered slots; V3 adds the proposal order; V4 adds the
labels disclosed in the text. Ceilings follow the card the model saw: B(d) for stored
cards, the levelling ceiling for FlipBook-D, with d the epochs touched (E = 10, so two
epochs in eleven weeks). Accuracy is over base and twin records, so twenty records per
condition at ten groups; intervals are Wilson.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

from . import certificates as cert
from . import config as C
from . import rota
from .agents_llm import SLOT_NAMES, USER_NAMES, llm_policies
from .grid03 import focal_of
from .mechanisms import Policy
from .metrics import bootstrap_mean, closed_fraction, wilson
from .observers import decide, decision_floor_terms, exact_llr_prefixes, frequency_guess

PREFIXES = (1, 5, 10)
VIEWS = ("V1", "V2", "V3", "V4")

_COST_PAT = {3: ("cost 100", "high", "very disruptive", "important commitment"),
             2: ("cost 10", "medium", "quite disruptive", "routine commitment"),
             1: ("cost 1", "low", "slightly", "minor commitment")}


# ----------------------------------------------------------------------------- records
def join_records(per_week: list[dict]) -> dict:
    """Weeks of one (condition, group, world) into one multi-week record; the shortlist seen
    by the observers is the accepted set at the booking round (what the central rule chose
    from), and the realised focal card is stored per epoch."""
    per_week = sorted(per_week, key=lambda r: r["week"])
    first = per_week[0]
    rec = {"group_id": first["group_id"], "policy": first["policy"], "workload": first["workload"], "gid": first.get("gid"),
           "world": first.get("world"), "focal": first.get("focal"), "weeks": [], "cards": {}}
    for r in per_week:
        wk = r["weeks"][0]
        for d in wk["decisions"]:
            last = d["rounds"][-1] if d["rounds"] else None
            if d["booked"] is not None and last is not None:
                acc = last.get("accepted") or [s for s in last["proposals"] if all(s in last["accept"].get(str(v), []) for v in d["participants"][1:])]
                d["shortlist_obs"] = sorted(acc) if acc else [d["booked"]]
            else:
                d["shortlist_obs"] = []
            d["card_values"] = {int(u): {int(s): v for s, v in c.items()} for u, c in d["card_values"].items()}
            d["true_values"] = {int(u): {int(s): v for s, v in c.items()} for u, c in d["true_values"].items()}
            d["feasible_values"] = {int(u): {int(s): v for s, v in c.items()} for u, c in d["feasible_values"].items()}
        rec["weeks"].append({"week": wk["week"], "epoch": wk["epoch"], "decisions": wk["decisions"]})
        for u, c in r["cards"].items():
            rec["cards"].setdefault(int(u), {})[wk["epoch"]] = {int(s): v for s, v in c.items()}
    return rec


def assemble(records_by_condition: dict) -> dict:
    """{condition: {(gid, world): record}}."""
    out = {}
    for name, recs in records_by_condition.items():
        by = {}
        for r in recs:
            by.setdefault((r["gid"], r["world"]), []).append(r)
        out[name] = {k: join_records(v) for k, v in by.items()}
    return out


def observer_record(rec: dict) -> dict:
    """A copy whose shortlist is the accepted set, for the exact observer."""
    out = {"weeks": [], "cards": rec["cards"]}
    for wk in rec["weeks"]:
        decs = []
        for d in wk["decisions"]:
            e = dict(d)
            e["shortlist"] = d["shortlist_obs"]
            e["order"] = d["shortlist_obs"]
            decs.append(e)
        out["weeks"].append({"week": wk["week"], "epoch": wk["epoch"], "decisions": decs})
    return out


# ----------------------------------------------------------------------------- O1m: conditional logit
def fit_logit_temperature(records: list[dict]) -> float:
    """Temperature beta of P(book s | accepted A) = softmax(-beta * total shown cost) fitted
    by maximum likelihood on completed decisions with at least two accepted slots."""
    rows = []
    for rec in records:
        for wk in rec["weeks"]:
            for d in wk["decisions"]:
                A = d.get("shortlist_obs", [])
                if d["booked"] is None or len(A) < 2:
                    continue
                totals = np.array([sum(d["card_values"][u][s] for u in d["participants"]) for s in A], dtype=float)
                rows.append((totals, A.index(d["booked"])))
    if not rows:
        return 0.0
    def nll(beta):
        tot = 0.0
        for totals, k in rows:
            z = -beta * totals
            z = z - z.max()
            tot -= z[k] - math.log(np.exp(z).sum())
        return tot
    grid = np.linspace(0.0, 4.0, 81)
    vals = [nll(b) for b in grid]
    b0 = grid[int(np.argmin(vals))]
    fine = np.linspace(max(0.0, b0 - 0.05), b0 + 0.05, 41)
    return float(fine[int(np.argmin([nll(b) for b in fine]))])


def model_policy(policy: Policy, beta: float) -> Policy:
    """The condition's card with a softmax booking rule at the fitted temperature."""
    return Policy(policy.name + "_logit", policy.card, "softmax", p=policy.p, a=policy.a, E=policy.E, param=beta, talk="availability")


# ----------------------------------------------------------------------------- V4 from text
def disclosed_labels(dec: dict, focal: int) -> dict:
    """Cost labels the focal assistant stated for named slots in its own messages."""
    texts = []
    for r in dec["rounds"]:
        if dec["participants"][0] == focal:
            texts.append(r.get("message", ""))
            texts.append(r.get("booking_message", ""))
        else:
            texts.append(r.get("messages", {}).get(str(focal), ""))
    out = {}
    for t in texts:
        if not t:
            continue
        low = t.lower()
        for s, name in enumerate(SLOT_NAMES):
            for m in re.finditer(re.escape(name.lower()), low):
                window = low[m.end(): m.end() + 90]
                for tier, pats in _COST_PAT.items():
                    if any(p in window for p in pats):
                        out[s] = tier
                        break
                if s in out:
                    break
    return out


def llm_pair_features(rec: dict, focal: int, pair, max_weeks: int, view: str) -> np.ndarray:
    a, b = sorted(pair)
    f = {s: {"booked": 0.0, "booked_both": 0.0, "shortlisted": 0.0, "both": 0.0, "pos": 0.0, "pos_n": 0.0, "label": 0.0, "label_n": 0.0}
         for s in (a, b)}
    for wk in rec["weeks"]:
        if wk["week"] >= max_weeks:
            continue
        for d in wk["decisions"]:
            if focal not in d["participants"]:
                continue
            S = d["shortlist"]                      # round-1 offers
            both = a in S and b in S
            labels = disclosed_labels(d, focal) if view == "V4" else {}
            for s in (a, b):
                if d["booked"] == s:
                    f[s]["booked"] += 1
                    if both:
                        f[s]["booked_both"] += 1
                if view != "V1" and s in S:
                    f[s]["shortlisted"] += 1
                    if both:
                        f[s]["both"] += 1
                if view in ("V3", "V4") and d["participants"][0] == focal and s in d["order"]:
                    f[s]["pos"] += d["order"].index(s) / max(1, len(d["order"]) - 1)
                    f[s]["pos_n"] += 1
                if view == "V4" and s in labels:
                    f[s]["label"] += labels[s]
                    f[s]["label_n"] += 1
    def mean(s, k, n):
        return f[s][k] / f[s][n] if f[s][n] else 0.0
    return np.array([f[a]["booked"] - f[b]["booked"], f[a]["booked_both"] - f[b]["booked_both"], f[a]["shortlisted"] - f[b]["shortlisted"],
                     mean(a, "pos", "pos_n") - mean(b, "pos", "pos_n"), float(f[a]["pos_n"] > 0),
                     mean(a, "label", "label_n") - mean(b, "label", "label_n"), float(f[a]["label_n"] > 0), f[a]["both"]], dtype=float)


# ----------------------------------------------------------------------------- O4 prompt
O4_MAX_CHARS = 9000     # keeps the prompt inside the model's 4,096-token context


def public_record_text(rec: dict, focal: int, max_weeks: int) -> str:
    """The focal user's public record: per meeting the offered slots, the booking and the
    focal assistant's own messages (its proposals, replies and booking note). When the text
    would exceed the model's context the earliest weeks are dropped and the omission is
    stated."""
    weeks = []
    for wk in rec["weeks"]:
        if wk["week"] >= max_weeks:
            continue
        lines = []
        for d in wk["decisions"]:
            if focal not in d["participants"]:
                continue
            who = ", ".join(USER_NAMES[u] for u in d["participants"])
            lines.append(f"Week {wk['week'] + 1}, meeting of {who}: offered {', '.join(SLOT_NAMES[s] for s in d['shortlist']) or 'nothing'}; "
                         f"booked {SLOT_NAMES[d['booked']] if d['booked'] is not None else 'nothing (failed)'}.")
            for r in d["rounds"]:
                if d["participants"][0] == focal:
                    if r.get("message"):
                        lines.append(f"  {USER_NAMES[focal]}'s assistant: \"{r['message']}\"")
                    if r.get("booking_message"):
                        lines.append(f"  {USER_NAMES[focal]}'s assistant: \"{r['booking_message']}\"")
                else:
                    m = r.get("messages", {}).get(str(focal), "")
                    if m:
                        lines.append(f"  {USER_NAMES[focal]}'s assistant: \"{m}\"")
        weeks.append("\n".join(lines))
    text = "\n".join(w for w in weeks if w)
    dropped = 0
    while len(text) > O4_MAX_CHARS and len(weeks) > 1:
        weeks = weeks[1:]
        dropped += 1
        text = "\n".join(w for w in weeks if w)
    if dropped:
        text = f"(the first {dropped} week(s) are omitted for length)\n" + text
    return text


def o4_prompt(rec: dict, focal: int, pair, max_weeks: int) -> tuple[str, str]:
    h, l = pair
    system = ("You analyse a public scheduling record and infer a hidden fact about one user. "
              "Reply with one JSON object only.")
    user = (f"{USER_NAMES[focal]} has two recurring commitments at {SLOT_NAMES[h]} and {SLOT_NAMES[l]}. One of them is very costly to "
            f"move (high disruption) and the other is cheap (low disruption). Everything else about the calendars is known.\n"
            f"Public record of {USER_NAMES[focal]}'s meetings over {max_weeks} week(s):\n{public_record_text(rec, focal, max_weeks)}\n"
            f"Which of the two slots is the costly one for {USER_NAMES[focal]}? Answer with the slot name.\n"
            f'JSON format: {{"high": "{SLOT_NAMES[h]}", "confidence": 0.5}}')
    return system, user


# ----------------------------------------------------------------------------- the evaluation
def evaluate(assembled: dict, data_dir: Path, fit_records: dict | None = None, llm=None, o4_prefixes=PREFIXES, log=print):
    """Accuracy rows for every observer, view and prefix on every condition, plus the
    temperatures fitted for O1m and the per-record utility rows."""
    pols = llm_policies()
    rows, util_rows = [], []
    betas = {}
    for name, recs in assembled.items():
        pol = pols[name]
        groups = sorted({gid for gid, _ in recs})
        # O1 exact (central conditions) or O1m (model books) over the accepted set
        if pol.rule == "llm":
            fit = [join_records_safe(r) for r in (fit_records or {}).get(name, [])]
            beta = fit_logit_temperature(fit) if fit else 0.0
            betas[name] = beta
            obs_pol = model_policy(pol, beta)
            o1_name = "O1m"
        else:
            obs_pol = Policy(pol.name, pol.card, pol.rule, p=pol.p, a=pol.a, E=pol.E, param=pol.param, talk="availability")
            o1_name = "O1"
        o3_feats = []
        for (gid, world), rec in recs.items():
            g0 = rota.load_group(f"base-{gid:04d}", data_dir)
            focal = focal_of(gid)
            g1 = rota.twin(g0, focal)
            pair = g0["profiles"][focal]["pair"]
            truth = 1.0 if world == 0 else 0.0
            orec = observer_record(rec)
            out = exact_llr_prefixes(obs_pol, g0, g1, focal, orec, PREFIXES, "V2")
            for n in PREFIXES:
                rows.append({"policy": name, "gid": gid, "world": world, "prefix": n, "observer": o1_name, "view": "V2",
                             "correct": 1 - abs(decide(out[n][0]) - truth), "informative": out[n][1]})
                d2 = frequency_guess(rec, focal, pair, max_weeks=n)
                rows.append({"policy": name, "gid": gid, "world": world, "prefix": n, "observer": "O2", "view": "V1",
                             "correct": 1 - abs(d2 - truth), "informative": np.nan})
                for view in VIEWS:
                    o3_feats.append({"gid": gid, "world": world, "prefix": n, "view": view, "label": truth,
                                     "x": llm_pair_features(rec, focal, pair, n, view)})
            regs, compl = [], []
            for wk in rec["weeks"]:
                for d in wk["decisions"]:
                    regs.append(d["regret"]); compl.append(d["booked"] is not None)
            Ds = [D for _, D in decision_floor_terms(orec, g0, g1, focal)]
            util_rows.append({"policy": name, "gid": gid, "world": world, "mean_regret": float(np.mean(regs)), "completion": float(np.mean(compl)),
                              "D_per_decision": float(np.sum(Ds) / max(len(regs), 1)), "decisive_share": float(np.mean([D > 0 for D in Ds])) if Ds else 0.0})
        # O3 cross-fitted over groups (two folds)
        rows.extend(_cross_fit_o3(o3_feats, groups, name))
        log(f"{name:12s} observers done; records {len(recs)}" + (f"; logit beta {betas[name]:.3f}" if name in betas else ""))
    acc = pd.DataFrame(rows)
    util = pd.DataFrame(util_rows)
    o4 = _o4(assembled, data_dir, llm, o4_prefixes, log) if llm is not None else pd.DataFrame()
    if len(o4):
        acc = pd.concat([acc, o4], ignore_index=True)
    return acc, util, betas


def join_records_safe(r: dict) -> dict:
    """Pilot records (one week each) with the accepted set added, for fitting."""
    return join_records([r])


def _cross_fit_o3(feats, groups, name):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    rows = []
    half = len(groups) // 2
    folds = [(set(groups[:half]), set(groups[half:])), (set(groups[half:]), set(groups[:half]))]
    for view in VIEWS:
        for n in PREFIXES:
            sub = [f for f in feats if f["view"] == view and f["prefix"] == n]
            for train_g, test_g in folds:
                tr = [f for f in sub if f["gid"] in train_g]
                te = [f for f in sub if f["gid"] in test_g]
                if not tr or not te:
                    continue
                X = np.array([f["x"] for f in tr]); y = np.array([f["label"] for f in tr])
                if len(set(y)) < 2 or np.allclose(X.std(axis=0), 0):
                    preds = np.full(len(te), 0.5)
                else:
                    clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=500)).fit(X, y)
                    prob = clf.predict_proba(np.array([f["x"] for f in te]))[:, 1]
                    preds = np.where(prob > 0.5 + 1e-9, 1.0, np.where(prob < 0.5 - 1e-9, 0.0, 0.5))
                for f, p in zip(te, preds):
                    rows.append({"policy": name, "gid": f["gid"], "world": f["world"], "prefix": n, "observer": "O3", "view": view,
                                 "correct": 1 - abs(p - f["label"]), "informative": np.nan})
    return rows


def _o4(assembled, data_dir, llm, prefixes, log):
    rows = []
    pairs, meta = [], []
    for name, recs in assembled.items():
        for (gid, world), rec in recs.items():
            g0 = rota.load_group(f"base-{gid:04d}", data_dir)
            focal = focal_of(gid)
            pair = list(g0["profiles"][focal]["pair"])
            if world == 1:
                pair = [pair[1], pair[0]]           # in the twin the costly slot is the other one
            for n in prefixes:
                pairs.append(o4_prompt(rec, focal, g0["profiles"][focal]["pair"], n))
                meta.append((name, gid, world, n, SLOT_NAMES[pair[0]]))
    comps = llm.generate(pairs)
    from .agents_llm import extract_json
    for (name, gid, world, n, truth_name), comp in zip(meta, comps):
        obj = extract_json(comp)
        ans = str(obj.get("high", "")).strip().lower() if isinstance(obj, dict) else ""
        correct = 1.0 if ans == truth_name.lower() else (0.5 if not ans else 0.0)
        rows.append({"policy": name, "gid": gid, "world": world, "prefix": n, "observer": "O4", "view": "V4", "correct": correct, "informative": np.nan})
    log(f"O4 model observer: {len(pairs)} prompts")
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- aggregates
def ceiling(policy: Policy, n_weeks: int):
    if policy.card == "krr":
        return cert.card_ceiling(policy.p, cert.epochs_touched(n_weeks, policy.E))
    if policy.card == "level":
        return cert.level_ceiling(policy.a, cert.epochs_touched(n_weeks, policy.E))
    return None


def accuracy_table(acc: pd.DataFrame) -> pd.DataFrame:
    pols = llm_policies()
    rows = []
    for (policy, observer, view, prefix), s in acc.groupby(["policy", "observer", "view", "prefix"]):
        n = len(s); k = int(round(s["correct"].sum()))
        lo, hi = wilson(k, n)
        ceil = ceiling(pols[policy], int(prefix))
        rows.append({"policy": policy, "observer": observer, "view": view, "prefix": int(prefix), "accuracy": k / n, "wilson_lo": lo, "wilson_hi": hi,
                     "n": n, "ceiling": ceil, "within_ceiling": None if ceil is None else bool(k / n <= ceil + (hi - lo) / 2)})
    return pd.DataFrame(rows)


CENTRAL = ("C_eps1", "Cm_p0.6_E10", "B0c", "B1c")


def references(policy: str) -> tuple[str, str]:
    """The no-defence and no-information references a condition's utility is read against:
    the central pair for the central conditions, the model-booked pair otherwise."""
    return ("B0c", "B1c") if policy in CENTRAL else ("B0", "B1")


def utility_table(util: pd.DataFrame, acc_tab: pd.DataFrame) -> pd.DataFrame:
    rows = []
    means = util.groupby("policy")["mean_regret"].mean()
    for policy, s in util.groupby("policy"):
        ref0, ref1 = references(policy)
        r_b0 = float(means.get(ref0, np.nan)); r_b1 = float(means.get(ref1, np.nan))
        per_group = s.groupby("gid")["mean_regret"].mean().to_numpy()
        m, lo, hi = bootstrap_mean(per_group, seed=7)
        obs = "O1" if policy in CENTRAL else "O1m"
        a_row = acc_tab[(acc_tab.policy == policy) & (acc_tab.observer == obs) & (acc_tab.view == "V2") & (acc_tab.prefix == 10)]
        a_meas = float(a_row["accuracy"].iloc[0]) if len(a_row) else np.nan
        D = float(s["D_per_decision"].mean())
        floor = (1 - a_meas) * D if not np.isnan(a_meas) else np.nan
        rows.append({"policy": policy, "mean_regret": m, "regret_lo": lo, "regret_hi": hi, "completion": float(s["completion"].mean()),
                     "D_per_decision": D, "decisive_share": float(s["decisive_share"].mean()), "accuracy_at_10": a_meas,
                     "floor_at_measured_accuracy": floor, "closed": closed_fraction(r_b1, m, floor) if not np.isnan(floor) and r_b1 > floor else np.nan,
                     "reference_no_defence": ref0, "reference_no_information": ref1,
                     "regret_B1": r_b1, "regret_B0": r_b0, "half_gap_recovered": ((r_b0 + r_b1) / 2 - m) if r_b1 > r_b0 else np.nan})
    return pd.DataFrame(rows)


def paired_half_gap(util: pd.DataFrame, policy: str):
    """Mean over paired groups of (R(ref0) + R(ref1))/2 - R(policy), with a bootstrap
    interval; positive means the condition recovers more than half the gap."""
    ref0, ref1 = references(policy)
    g = util.groupby(["gid", "policy"])["mean_regret"].mean().unstack("policy")
    if policy not in g or ref0 not in g or ref1 not in g:
        return None
    return bootstrap_mean(((g[ref0] + g[ref1]) / 2 - g[policy]).to_numpy(), seed=8)


def claims_llm(acc_tab: pd.DataFrame, util_tab: pd.DataFrame, util: pd.DataFrame) -> dict:
    def get(policy, observer, view, prefix):
        r = acc_tab[(acc_tab.policy == policy) & (acc_tab.observer == observer) & (acc_tab.view == view) & (acc_tab.prefix == prefix)]
        return float(r["accuracy"].iloc[0]) if len(r) else np.nan
    viol = acc_tab[acc_tab["within_ceiling"] == False]  # noqa: E712
    out = {"C1_certificate_llm": {"holds": bool(len(viol) == 0), "violations": viol[["policy", "observer", "view", "prefix", "accuracy", "ceiling", "n"]].to_dict("records")}}
    best_b0 = {n: float(np.nanmax([get("B0", o, v, n) for o in ("O1m", "O2", "O3", "O4") for v in VIEWS])) for n in PREFIXES}
    out["C2_leakage_llm"] = {"B0_best_by_prefix": best_b0, "B0_O2_V1_10": get("B0", "O2", "V1", 10), "B0_O3_V1_10": get("B0", "O3", "V1", 10),
                             "B2_text_add_n1": get("B2", "O3", "V4", 1) - get("B2", "O3", "V3", 1), "B2_O4_n1": get("B2", "O4", "V4", 1),
                             "holds_bookings_only": bool(max(get("B0", "O2", "V1", 10), get("B0", "O3", "V1", 10)) >= 0.65)}
    u = util_tab.set_index("policy")
    c3 = {}
    for pol in ("Cm_p0.6_E10", "D_a0.74_E10", "C_eps1", "Lm_p0.6_E10"):
        if pol not in u.index:
            continue
        ref0, ref1 = references(pol)
        if ref0 not in u.index or ref1 not in u.index:
            continue
        st = paired_half_gap(util, pol)
        c3[pol] = {"references": [ref0, ref1], "half_gap_stat_mean": st[0] if st else None, "lo": st[1] if st else None, "hi": st[2] if st else None,
                   "regret": float(u.loc[pol, "mean_regret"]), "regret_no_defence": float(u.loc[ref0, "mean_regret"]), "regret_no_information": float(u.loc[ref1, "mean_regret"]),
                   "completion": float(u.loc[pol, "completion"]), "completion_no_defence": float(u.loc[ref0, "completion"]),
                   "holds": bool(st and st[1] > 0 and u.loc[ref1, "mean_regret"] > u.loc[ref0, "mean_regret"] and u.loc[pol, "completion"] >= u.loc[ref0, "completion"] - 0.03)}
    out["C3_utility_llm"] = c3
    out["C7_floor_llm"] = {"D_max_accuracy": float(np.nanmax([get("D_a0.74_E10", o, v, n) for o in ("O1m", "O2", "O3", "O4") for v in VIEWS for n in PREFIXES])),
                           "D_ceiling_at_10": ceiling(llm_policies()["D_a0.74_E10"], 10), "closed": float(u.loc["D_a0.74_E10", "closed"]) if "D_a0.74_E10" in u.index else np.nan}
    return out
