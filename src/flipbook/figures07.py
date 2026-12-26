"""LLM-side figures and tables (plan v2.1, notebook 06, LLM panels), run as a stage of the
console notebook. Everything is read from reports/ (02_pilot, 03_grid_summary,
04_llm_observers and its CSVs); nothing is recomputed from records. Figures at 600 dpi as
PNG and PDF with the paper's names; tables as CSV and Markdown; the numbers the manuscript
may quote go to reports/07_llm_numbers.json.

Paper names of the LLM conditions:
  B0   LLM agents, true card, model books      B0c  true card, central argmin
  B1   availability only, model books          B1c  availability only, central uniform draw
  B2   true costs in words                     C    FlipBook exponential mechanism (central)
  Cm   FlipBook stored card (central)          Lm   FlipBook stored card, model books
  D    FlipBook-D levelled pair, model books
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .figures06 import COL, DPI, GRID, TEXT, _md, _save, _style

PREFIXES = (1, 5, 10)
LLM_NAME = {"B0": "LLM, true card (B0)", "B0c": "True card, central argmin (B0c)", "B1": "Availability only, LLM books (B1)",
            "B1c": "Availability only, central draw (B1c)", "B2": "True costs in words (B2)", "C_eps1": "FlipBook exp. mechanism, eps = 1",
            "Cm_p0.6_E10": "FlipBook stored card, p = 0.6, E = 10", "Lm_p0.6_E10": "FlipBook stored card, LLM books (Lm)",
            "D_a0.74_E10": "FlipBook-D, a = 0.74, E = 10"}
LCOL = {"B0": COL["B0"], "B0c": "#8c2a2e", "B1": COL["B1"], "B1c": "#9a9a9a", "B2": COL["B0s"], "C_eps1": COL["C"],
        "Cm_p0.6_E10": COL["Cm"], "Lm_p0.6_E10": "#008a17", "D_a0.74_E10": COL["D"]}
LMARK = {"B0": "X", "B0c": "P", "B1": "v", "B1c": "v", "B2": "h", "C_eps1": "^", "Cm_p0.6_E10": "s", "Lm_p0.6_E10": "D", "D_a0.74_E10": "o"}
SHORT = {"B0": "B0\nLLM, true card", "B0c": "B0c\ntrue card,\ncentral argmin", "B1": "B1\navailability\nonly, LLM books", "B1c": "B1c\navailability\nonly, central draw",
         "B2": "B2\ncosts in words", "C_eps1": "C\nexp. mechanism\neps = 1", "Cm_p0.6_E10": "Cm\nstored card\np = 0.6, E = 10", "Lm_p0.6_E10": "Lm\nstored card,\nLLM books",
         "D_a0.74_E10": "D\nlevelled pair\na = 0.74, E = 10"}
OBS_NAME = {"O1": "exact observer (O1)", "O1b": "behavioural observer (O1b)", "O2": "most-booked slot (O2)", "O3": "learned classifier (O3)", "O4": "LLM observer (O4)"}
ORDER = ["B0", "B0c", "B2", "B1", "B1c", "C_eps1", "Cm_p0.6_E10", "Lm_p0.6_E10", "D_a0.74_E10"]


def _row(acc, policy, observer, view, prefix):
    r = acc[(acc.policy == policy) & (acc.observer == observer) & (acc.view == view) & (acc.prefix == prefix)]
    return r.iloc[0] if len(r) else None


def _best_o3(acc, policy, prefix):
    r = acc[(acc.policy == policy) & (acc.observer == "O3") & (acc.prefix == prefix)]
    return r.sort_values("accuracy", ascending=False).iloc[0] if len(r) else None


def _primary(policy: str) -> str:
    return "O1" if policy in ("B0c", "B1c", "C_eps1", "Cm_p0.6_E10") else "O1b"


# ----------------------------------------------------------------------------- Fig. 8 LLM accuracy with ceilings
def fig_llm_accuracy(acc: pd.DataFrame, out_dir: Path):
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.3), sharey=True)
    panels = [("No defence", ["B0", "B0c", "B2"]), ("Central FlipBook", ["Cm_p0.6_E10", "C_eps1", "B1c"]), ("Model-booked FlipBook", ["D_a0.74_E10", "Lm_p0.6_E10", "B1"])]
    for ax, (title, pols) in zip(axes, panels):
        for i, pol in enumerate(pols):
            obs = _primary(pol)
            xs, ys, lo, hi = [], [], [], []
            for n in PREFIXES:
                r = _row(acc, pol, obs, "V2", n)
                if r is None:
                    continue
                xs.append(n); ys.append(r["accuracy"]); lo.append(r["accuracy"] - r["wilson_lo"]); hi.append(r["wilson_hi"] - r["accuracy"])
            off = (i - 1) * 0.18
            ax.errorbar(np.array(xs) + off, ys, yerr=[lo, hi], color=LCOL[pol], marker=LMARK[pol], markersize=5, linewidth=1.8, capsize=2, label=LLM_NAME[pol])
        ceilings = {}
        for pol in pols:
            c = [acc[(acc.policy == pol) & (acc.prefix == n)]["ceiling"].dropna() for n in PREFIXES]
            if all(len(x) for x in c):
                ceilings[pol] = [float(x.iloc[0]) for x in c]
        if ceilings:
            vals = list(ceilings.values())
            if all(v == vals[0] for v in vals):
                ax.plot(PREFIXES, vals[0], color=TEXT, linestyle="--", linewidth=1.2, label=f"certificate ceiling ({vals[0][-1]:.2f}, one epoch)")
            else:
                for pol, v in ceilings.items():
                    ax.plot(PREFIXES, v, color=LCOL[pol], linestyle="--", linewidth=1.2, label=f"ceiling, {LLM_NAME[pol]}")
        ax.axhline(0.5, color=GRID, linewidth=1)
        ax.set_xticks(PREFIXES); ax.set_ylim(0.3, 1.0)
        _style(ax, "weeks observed", "observer accuracy" if ax is axes[0] else None, title)
        ax.legend(fontsize=6.5, frameon=False, loc="lower right")
    fig.tight_layout()
    return _save(fig, out_dir, "fig8_llm_accuracy")


# ----------------------------------------------------------------------------- Fig. 9 LLM utility against the reference pairs
def fig_llm_utility(util: pd.DataFrame, out_dir: Path):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.4), sharey=True, gridspec_kw={"width_ratios": [4, 5]})
    groups = [("Central booking", ["B0c", "Cm_p0.6_E10", "C_eps1", "B1c"]), ("The model books", ["B0", "D_a0.74_E10", "Lm_p0.6_E10", "B2", "B1"])]
    u = util.set_index("policy")
    for ax, (title, pols) in zip(axes, groups):
        xs = np.arange(len(pols))
        ys = [u.loc[p, "mean_regret"] for p in pols]
        err = [[u.loc[p, "mean_regret"] - u.loc[p, "regret_lo"] for p in pols], [u.loc[p, "regret_hi"] - u.loc[p, "mean_regret"] for p in pols]]
        ax.bar(xs, ys, color=[LCOL[p] for p in pols], width=0.62, yerr=err, capsize=3, error_kw={"elinewidth": 1, "ecolor": TEXT})
        ref0, ref1 = pols[0], pols[-1]
        mid = (u.loc[ref0, "mean_regret"] + u.loc[ref1, "mean_regret"]) / 2
        ax.axhline(mid, color=TEXT, linestyle="--", linewidth=1)
        ax.text(-0.45, mid, "half-gap line", fontsize=7, color=TEXT, va="bottom", ha="left")
        ax.set_xticks(xs); ax.set_xticklabels([SHORT[p] for p in pols], fontsize=7)
        _style(ax, None, "mean regret per decision" if ax is axes[0] else None, title)
    fig.tight_layout()
    return _save(fig, out_dir, "fig9_llm_utility")


# ----------------------------------------------------------------------------- Fig. 10 the leak channel: behaviour by shown tier
def fig_llm_behaviour(behaviour: dict, out_dir: Path):
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.0))
    tiers = ["free", "low", "medium", "high"]
    pols = [p for p in ("B0", "B2", "Lm_p0.6_E10", "D_a0.74_E10", "B1") if p in behaviour]
    for ax, key, title in zip(axes, ("decline", "propose"), ("Responder declines a proposed slot", "Initiator proposes a free-for-all slot")):
        for pol in pols:
            ax.plot(tiers, behaviour[pol][key], color=LCOL[pol], marker=LMARK[pol], markersize=5, linewidth=1.8, label=LLM_NAME[pol])
        ax.set_ylim(0, 1)
        _style(ax, "cost shown on the card for the slot", "rate", title)
        ax.legend(fontsize=6.5, frameon=False)
    fig.tight_layout()
    return _save(fig, out_dir, "fig10_llm_behaviour")


# ----------------------------------------------------------------------------- tables
def write_tables(acc: pd.DataFrame, util: pd.DataFrame, grid_summary: pd.DataFrame, pilot: dict, tab_dir: Path) -> dict:
    tab_dir.mkdir(parents=True, exist_ok=True)
    out = {}
    rows = []
    for pol in ORDER:
        for n in PREFIXES:
            r1 = _row(acc, pol, _primary(pol), "V2", n); r2 = _row(acc, pol, "O2", "V1", n); r3 = _best_o3(acc, pol, n); r4 = _row(acc, pol, "O4", "V4", n)
            rows.append({"condition": LLM_NAME[pol], "weeks": n, "primary observer": OBS_NAME[_primary(pol)],
                         "primary accuracy": r1["accuracy"] if r1 is not None else np.nan, "95% low": r1["wilson_lo"] if r1 is not None else np.nan,
                         "95% high": r1["wilson_hi"] if r1 is not None else np.nan, "O2 bookings": r2["accuracy"] if r2 is not None else np.nan,
                         "O3 best view": f"{r3['accuracy']:.2f} ({r3['view']})" if r3 is not None else "", "O4 LLM": r4["accuracy"] if r4 is not None else np.nan,
                         "ceiling": r1["ceiling"] if r1 is not None and not pd.isna(r1["ceiling"]) else np.nan})
    t10 = pd.DataFrame(rows)
    t10.to_csv(tab_dir / "table10_llm_accuracy.csv", index=False); (tab_dir / "table10_llm_accuracy.md").write_text(_md(t10))
    u = util.set_index("policy")
    t11 = pd.DataFrame([{"condition": LLM_NAME[p], "mean regret": u.loc[p, "mean_regret"], "95% low": u.loc[p, "regret_lo"], "95% high": u.loc[p, "regret_hi"],
                         "completion": u.loc[p, "completion"], "no-defence reference": LLM_NAME[u.loc[p, "reference_no_defence"]],
                         "no-information reference": LLM_NAME[u.loc[p, "reference_no_information"]], "half-gap recovered": u.loc[p, "half_gap_recovered"],
                         "accuracy at 10 weeks": u.loc[p, "accuracy_at_10"], "floor at that accuracy": u.loc[p, "floor_at_measured_accuracy"], "closed fraction": u.loc[p, "closed"]}
                        for p in ORDER if p in u.index])
    t11.to_csv(tab_dir / "table11_llm_utility.csv", index=False); (tab_dir / "table11_llm_utility.md").write_text(_md(t11))
    g = grid_summary.set_index("policy")
    corr = pilot["gate"].get("corrections", {})
    t12 = pd.DataFrame([{"condition": LLM_NAME[p], "grid completion": g.loc[p, "completion"], "grid clean completion": g.loc[p, "clean_completion"],
                         "grid majority bookings": g.loc[p, "majority_booking_share"], "grid meetings with cost words": g.loc[p, "meetings_with_hits"],
                         "pilot responder guard rate": corr.get(p, {}).get("responder_guard_rate", np.nan), "pilot booking corrections": corr.get(p, {}).get("booking_correction_share", np.nan),
                         "pilot clean completion": pilot["gate"]["clean_completion"].get(p, np.nan)} for p in ORDER if p in g.index])
    t12.to_csv(tab_dir / "table12_llm_protocol_health.csv", index=False); (tab_dir / "table12_llm_protocol_health.md").write_text(_md(t12))
    out["tables"] = ["table10_llm_accuracy", "table11_llm_utility", "table12_llm_protocol_health"]
    return out


def numbers(acc: pd.DataFrame, util: pd.DataFrame, obs_report: dict, grid_summary: pd.DataFrame, pilot: dict) -> dict:
    u = util.set_index("policy"); g = grid_summary.set_index("policy")
    def a(pol, obs, view, n, col="accuracy"):
        r = _row(acc, pol, obs, view, n); return float(r[col]) if r is not None else None
    num = {"model": obs_report.get("model"), "backend": obs_report.get("backend"), "grid_groups": obs_report.get("grid_groups"), "records_per_condition": 20,
           "accuracy": {pol: {str(n): {"primary": a(pol, _primary(pol), "V2", n), "lo": a(pol, _primary(pol), "V2", n, "wilson_lo"), "hi": a(pol, _primary(pol), "V2", n, "wilson_hi"),
                                        "O2": a(pol, "O2", "V1", n), "O4": a(pol, "O4", "V4", n), "ceiling": a(pol, _primary(pol), "V2", n, "ceiling")} for n in PREFIXES} for pol in ORDER},
           "utility": {pol: {"mean_regret": float(u.loc[pol, "mean_regret"]), "lo": float(u.loc[pol, "regret_lo"]), "hi": float(u.loc[pol, "regret_hi"]),
                             "half_gap_recovered": float(u.loc[pol, "half_gap_recovered"]) if not pd.isna(u.loc[pol, "half_gap_recovered"]) else None} for pol in ORDER if pol in u.index},
           "claims": obs_report.get("claims"), "behaviour": obs_report.get("behaviour_models"),
           "protocol": {pol: {"completion": float(g.loc[pol, "completion"]), "clean_completion": float(g.loc[pol, "clean_completion"]), "majority_booking_share": float(g.loc[pol, "majority_booking_share"]),
                              "meetings_with_cost_words": float(g.loc[pol, "meetings_with_hits"])} for pol in ORDER if pol in g.index},
           "pilot_gate": {k: pilot["gate"][k] for k in ("completion_at_least_0.90", "parse_failures_at_most_0.02", "lexicon_clean_on_availability_conditions", "R_B1_greater_than_R_B0", "go")},
           "pilot_corrections": pilot["gate"].get("corrections", {}), "model_calls_total": obs_report.get("model_calls_total")}
    return num


def run_all(reports: Path, fig_dir: Path, tab_dir: Path) -> dict:
    acc = pd.read_csv(reports / "04_llm_accuracy.csv")
    util = pd.read_csv(reports / "04_llm_utility.csv")
    obs_report = json.loads((reports / "04_llm_observers.json").read_text())
    grid_summary = pd.read_csv(reports / "03_grid_summary.csv")
    pilot = json.loads((reports / "02_pilot.json").read_text())
    files = []
    files += fig_llm_accuracy(acc, fig_dir)
    files += fig_llm_utility(util, fig_dir)
    files += fig_llm_behaviour(obs_report["behaviour_models"], fig_dir)
    tabs = write_tables(acc, util, grid_summary, pilot, tab_dir)
    num = numbers(acc, util, obs_report, grid_summary, pilot)
    (reports / "07_llm_numbers.json").write_text(json.dumps(num, indent=1, default=str))
    return {"figures": files, "tables": tabs["tables"], "numbers": str(reports / "07_llm_numbers.json")}
