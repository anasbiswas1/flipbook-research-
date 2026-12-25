"""Stage 06 figures and tables (plan v2.1, notebook 06), run as stage 13 of the console
notebook for the scripted side. Everything is read from reports/; nothing is recomputed
from records. Figures are written at 600 dpi as PNG and as PDF with the paper's names
in legends and axes; tables as CSV and Markdown; every number the manuscript may quote
goes to reports/06_numbers.json.

Paper names of the conditions (Table 1 of the manuscript):
  B0   Undefended argmin           B0s  Undefended softmax        B1  Availability only
  B4n  Offer noise                 B5   Narrowed offers           B6  Indicator card
  Cf   FlipBook fresh card         Cm   FlipBook stored card      C   FlipBook exponential mechanism
  D    FlipBook-D levelled pair    Lctrl Status-only card (control)
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import certificates as cert
from . import config as C

DPI = 600
PREFIXES = (1, 5, 10, 20)

# validated categorical palette (dataviz reference slots; no pink)
COL = {"D": "#257de0", "Cm": "#e76624", "C": "#6a4ce2", "Cf": "#008a17", "B0": "#ec4647", "B0s": "#f2a600",
       "B1": "#6b6b6b", "ctrl": "#9a9a9a", "B4n": "#008a17", "B5": "#8c6d1f", "B6": "#6b6b6b", "O3": "#6a4ce2"}
MARK = {"D": "o", "Cm": "s", "C": "^", "Cf": "D", "B0": "X", "B0s": "P", "B1": "v", "ctrl": "x", "B4n": "<", "B5": ">", "B6": "h"}
TEXT = "#191919"
GRID = "#d9d9d9"


def family(policy: str) -> str:
    if policy.startswith("D_"):
        return "D"
    if policy.startswith("Cm_"):
        return "Cm"
    if policy.startswith("Cf_"):
        return "Cf"
    if policy.startswith("C_eps"):
        return "C"
    if policy.startswith("B0s"):
        return "B0s"
    if policy.startswith("Lctrl"):
        return "ctrl"
    if policy.startswith("B5"):
        return "B5"
    return policy


FAMILY_NAME = {"D": "FlipBook-D (levelled pair)", "Cm": "FlipBook stored card", "Cf": "FlipBook fresh card",
               "C": "FlipBook exponential mechanism", "B0": "Undefended argmin (B0)", "B0s": "Undefended softmax (B0s)",
               "B1": "Availability only (B1)", "B4n": "Offer noise (B4n)", "B5": "Narrowed offers (B5)",
               "B6": "Indicator card (B6)", "ctrl": "Status-only card (control)"}


def paper_name(policy: str) -> str:
    f = family(policy)
    if f == "D":
        a, E = policy.split("_a")[1].split("_E")
        return f"FlipBook-D, a = {a}, E = {E}"
    if f == "Cm":
        p, E = policy.split("_p")[1].split("_E")
        return f"Stored card, p = {p}, E = {E}"
    if f == "Cf":
        return f"Fresh card, p = {policy.split('_p')[1]}"
    if f == "C":
        return f"Exponential mechanism, eps = {policy.split('eps')[1]}"
    if f == "B0s":
        return "Undefended softmax (B0s)"
    if f == "ctrl":
        return "Status-only card (control)"
    return FAMILY_NAME.get(f, policy)


def _style(ax, xlabel=None, ylabel=None, title=None):
    ax.set_facecolor("white")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.grid(True, color=GRID, linewidth=0.6, alpha=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=TEXT, labelsize=8)
    if xlabel:
        ax.set_xlabel(xlabel, color=TEXT, fontsize=9)
    if ylabel:
        ax.set_ylabel(ylabel, color=TEXT, fontsize=9)
    if title:
        ax.set_title(title, color=TEXT, fontsize=10, loc="left")


def _save(fig, out_dir: Path, name: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{name}.png", dpi=DPI, bbox_inches="tight", facecolor="white")
    fig.savefig(out_dir / f"{name}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return [str(out_dir / f"{name}.png"), str(out_dir / f"{name}.pdf")]


def _acc(acc: pd.DataFrame, workload, policy, observer, view, prefix, col="accuracy"):
    r = acc[(acc.workload == workload) & (acc.policy == policy) & (acc.observer == observer) & (acc.view == view) & (acc.prefix == prefix)]
    return float(r[col].iloc[0]) if len(r) else np.nan


# ----------------------------------------------------------------------------- Fig. 2 ceilings
def fig_ceilings(acc_test: pd.DataFrame, attack: pd.DataFrame, out_dir: Path):
    weeks = np.arange(1, 21)
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.6), sharex=True)
    for row, (src, label) in enumerate(((acc_test, "natural workload, test groups"), (attack, "active attacker, test groups"))):
        for col, (fam, p_or_a, ceil_fn, pols) in enumerate((
                ("Cm", 0.6, lambda d: cert.card_ceiling(0.6, d), {1: "Cf_p0.6", 5: "Cm_p0.6_E5", 20: "Cm_p0.6_E20"}),
                ("D", 0.74, lambda d: cert.level_ceiling(0.74, d), {1: "D_a0.74_E1", 5: "D_a0.74_E5", 20: "D_a0.74_E20"}))):
            ax = axes[row, col]
            styles = {1: (":", 1.2), 5: ("--", 1.4), 20: ("-", 1.8)}
            emark = {1: "^", 5: "s", 20: "o"}
            eoff = {1: -0.45, 5: 0.0, 20: 0.45}
            for E, pol in pols.items():
                ceil = [ceil_fn(cert.epochs_touched(int(n), E)) for n in weeks]
                ax.step(weeks, ceil, where="post", color=COL[fam], linestyle=styles[E][0], linewidth=styles[E][1],
                        label=f"ceiling, E = {E}")
                if src is acc_test:
                    xs = [n for n in PREFIXES]
                    ys = [_acc(acc_test, "natural", pol, "O1", "V2", n) for n in PREFIXES]
                    lo = [_acc(acc_test, "natural", pol, "O1", "V2", n, "wilson_lo") for n in PREFIXES]
                    hi = [_acc(acc_test, "natural", pol, "O1", "V2", n, "wilson_hi") for n in PREFIXES]
                else:
                    sub = attack[attack.policy == pol].sort_values("prefix")
                    xs, ys = sub["prefix"].tolist(), sub["accuracy"].tolist()
                    lo, hi = sub["wilson_lo"].tolist(), sub["wilson_hi"].tolist()
                xs = np.array(xs, dtype=float) + eoff[E]
                ax.errorbar(xs, ys, yerr=[np.array(ys) - np.array(lo), np.array(hi) - np.array(ys)], fmt=emark[E],
                            color=COL[fam], markersize=4.5, markerfacecolor="white", markeredgewidth=1.3, capsize=1.5,
                            linewidth=0.7, label=f"measured, E = {E}")
            ax.axhline(0.75, color=TEXT, linewidth=0.8, linestyle=(0, (4, 3)))
            ax.text(23.5, 0.765, "target 0.75", fontsize=6.5, color=TEXT, va="bottom", ha="right")
            ax.set_ylim(0.45, 1.02)
            ax.set_xlim(0.5, 24)
            ax.set_xticks([1, 5, 10, 15, 20])
            title = ("Stored card, p = 0.6" if fam == "Cm" else "FlipBook-D, a = 0.74") + f"; {label}"
            _style(ax, "weeks observed" if row == 1 else None, "observer accuracy" if col == 0 else None, title)
            if row == 0 and col == 0:
                ax.legend(fontsize=6.3, ncol=2, frameon=False, loc="lower right", handlelength=2.4)
    fig.tight_layout()
    return _save(fig, out_dir, "fig2_ceilings")


# ----------------------------------------------------------------------------- Fig. 3 floor and Pareto
def fig_pareto(sweep: pd.DataFrame, front: pd.DataFrame, util_test: pd.DataFrame, out_dir: Path):
    fig, ax = plt.subplots(figsize=(7.0, 4.4))
    sw = sweep.copy()
    sw["family"] = sw["policy"].map(family)
    for fam in ("C", "Cf", "Cm", "D", "B0", "B0s", "B1", "B4n", "B5", "B6", "ctrl"):
        s = sw[sw.family == fam]
        if s.empty:
            continue
        ax.scatter(s["accuracy_V2_20"], s["mean_regret"], marker=MARK[fam], s=34, color=COL[fam],
                   edgecolor="white", linewidth=0.6, label=FAMILY_NAME[fam], zorder=3)
    fr = front.sort_values("accuracy_V2_20")
    ax.plot(fr["accuracy_V2_20"], fr["mean_regret"], color=COL["D"], linewidth=1.2, alpha=0.6, zorder=2, label="Pareto front")
    u = util_test[util_test.workload == "natural"].set_index("policy")
    D_mean = float(u["D_per_decision"].mean())
    a_grid = np.linspace(0.5, 1.0, 50)
    ax.plot(a_grid, (1 - a_grid) * D_mean, color=TEXT, linewidth=1.0, linestyle=(0, (4, 3)), label=f"utility floor (1 - a) D, D = {D_mean:.3f}")
    offsets = {"B0": (-62, 8), "B1": (6, -4), "B0s_b0.549306": (6, 3), "B4n": (-30, -12), "B5_k6": (-70, 6), "B6": (6, 3),
               "D_a0.74_E20": (6, 5), "Cm_p0.6_E20": (6, 5), "C_eps2": (6, 4), "Cf_p0.6": (6, 5)}
    for pol in offsets:
        r = sw[sw.policy == pol]
        if r.empty:
            continue
        ax.annotate(paper_name(pol).replace("Undefended ", "").replace(" (B0s)", ""), (float(r["accuracy_V2_20"].iloc[0]), float(r["mean_regret"].iloc[0])),
                    textcoords="offset points", xytext=offsets[pol], fontsize=6.3, color=TEXT)
    _style(ax, "observer accuracy on offers and bookings after 20 weeks (natural workload)", "mean regret per decision (tier units)",
           "Leakage against price: every scripted condition, 40 development and test groups")
    ax.set_xlim(0.47, 1.02)
    ax.legend(fontsize=6.5, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.16))
    fig.tight_layout()
    return _save(fig, out_dir, "fig3_floor_pareto")


# ----------------------------------------------------------------------------- Fig. 4 view differences
def fig_views(acc_test: pd.DataFrame, out_dir: Path, prefix: int = 10):
    order = ["B0", "B0s_b0.549306", "B4n", "B5_k6", "B6", "Lctrl_p0.333", "C_eps2", "Cf_p0.6", "Cm_p0.6_E20", "D_a0.74_E20"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.8), sharey=True)
    for ax, workload in zip(axes, ("natural", "planted")):
        y = np.arange(len(order))
        v1 = np.array([_acc(acc_test, workload, p, "O3", "V1", prefix) for p in order])
        v2 = np.array([_acc(acc_test, workload, p, "O1", "V2", prefix) for p in order])
        v3 = np.array([_acc(acc_test, workload, p, "O1", "V3", prefix) for p in order])
        v4 = np.array([_acc(acc_test, workload, p, "O1", "V4", prefix) for p in order])
        ax.barh(y, np.maximum(v1 - 0.5, 0), left=0.5, color="#b9d4f3", edgecolor="white", height=0.62, label="bookings only (V1, learned observer)")
        ax.barh(y, np.maximum(v2 - v1, 0), left=np.maximum(v1, 0.5), color=COL["D"], edgecolor="white", height=0.62, label="+ offer sets (V2, exact observer)")
        ax.barh(y, np.maximum(v3 - v2, 0), left=np.maximum(v2, v1), color=COL["Cm"], edgecolor="white", height=0.62, label="+ proposal order (V3)")
        ax.barh(y, np.maximum(v4 - v3, 0), left=np.maximum(v3, v2), color=COL["C"], edgecolor="white", height=0.62, label="+ disclosed labels (V4)")
        for i, p in enumerate(order):
            ax.text(max(v4[i], v1[i]) + 0.01, i, f"{max(v4[i], v1[i]):.2f}", va="center", fontsize=6.5, color=TEXT)
        ax.set_yticks(y)
        ax.set_yticklabels([paper_name(p) for p in order], fontsize=7)
        ax.axvline(0.5, color=TEXT, linewidth=0.8)
        ax.set_xlim(0.45, 1.08)
        _style(ax, f"observer accuracy after {prefix} weeks", None, f"{workload} workload, test groups")
        ax.set_ylim(len(order) - 0.4, -0.6)
    axes[0].legend(fontsize=6.5, frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(1.0, -0.2))
    fig.tight_layout()
    return _save(fig, out_dir, "fig4_view_differences")


# ----------------------------------------------------------------------------- Fig. 5 consistency
def fig_consistency(acc_test: pd.DataFrame, sweep: pd.DataFrame, attack: pd.DataFrame, out_dir: Path):
    fig, ax = plt.subplots(figsize=(5.2, 5.0))
    m = acc_test[acc_test["ceiling"].notna() & (acc_test["ceiling"] < 0.999)].copy()
    m["family"] = m["policy"].map(family)
    for fam in ("Cm", "Cf", "D", "ctrl"):
        s = m[m.family == fam]
        if s.empty:
            continue
        ax.errorbar(s["ceiling"], s["accuracy"], yerr=[s["accuracy"] - s["wilson_lo"], s["wilson_hi"] - s["accuracy"]], fmt=MARK[fam],
                    color=COL[fam], markersize=3.5, markerfacecolor="white", markeredgewidth=0.9, linewidth=0.35, capsize=0, alpha=0.8,
                    label=FAMILY_NAME[fam] + " (grid: every observer, view, prefix, workload)")
    a = attack[attack["ceiling"].notna() & (attack["ceiling"] < 0.999)]
    ax.scatter(a["ceiling"], a["accuracy"], marker="*", s=40, color=TEXT, zorder=4, label="active attacker (exact observer)")
    sw = sweep[sweep["ceiling_20"].notna() & (sweep["ceiling_20"] < 0.999)]
    ax.scatter(sw["ceiling_20"], sw["accuracy_V4_20"], marker="+", s=30, color=COL["C"], zorder=4, label="parameter sweep, disclosed labels (V4), 20 weeks")
    ax.plot([0.45, 1.0], [0.45, 1.0], color=TEXT, linewidth=0.9, linestyle=(0, (4, 3)))
    ax.text(0.97, 0.955, "ceiling", fontsize=7, color=TEXT, rotation=45, ha="center")
    ax.set_xlim(0.45, 1.01)
    ax.set_ylim(0.45, 1.01)
    _style(ax, "certified ceiling for the prefix", "measured observer accuracy", "Every measurement sits at or below its certificate")
    ax.text(0.46, 0.455, "bars: 95% Wilson intervals; a point above the line by less than its half-width is within the certificate", fontsize=5.6, color=TEXT)
    ax.legend(fontsize=6.3, frameon=False, loc="upper left")
    fig.tight_layout()
    return _save(fig, out_dir, "fig5_consistency")


# ----------------------------------------------------------------------------- Fig. 6 side information
def fig_side_information(acc_test: pd.DataFrame, attack: pd.DataFrame, out_dir: Path):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.6))
    ax = axes[0]
    for workload, ls in (("natural", "-"), ("planted", "--")):
        for obs, view, col, mk, lab in (("O1", "V2", COL["B0"], MARK["B0"], "exact observer with every other card (O5)"),
                                        ("O3", "V2", COL["O3"], "o", "learned observer, public record only (O3)"),
                                        ("O2", "V1", COL["B1"], "v", "most-booked-slot rule, bookings only (O2)")):
            ys = [_acc(acc_test, workload, "B0", obs, view, n) for n in PREFIXES]
            ax.plot(PREFIXES, ys, color=col, marker=mk, markersize=5, markerfacecolor="white", linestyle=ls, linewidth=1.4,
                    label=f"{lab}, {workload}")
    ax.axhline(0.5, color=TEXT, linewidth=0.8)
    ax.set_ylim(0.45, 1.02)
    ax.set_xticks(PREFIXES)
    _style(ax, "weeks observed", "accuracy on the undefended record (B0)", "Side information: undefended record, test groups")
    ax.legend(fontsize=5.8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.26), ncol=1)
    ax = axes[1]
    for pol in ("B0", "Cf_p0.6", "Cm_p0.6_E5", "Cm_p0.6_E20", "D_a0.74_E1", "D_a0.74_E5", "D_a0.74_E20", "C_eps2"):
        s = attack[attack.policy == pol].sort_values("prefix")
        fam = family(pol)
        E = int(pol.split("_E")[1]) if "_E" in pol else (1 if fam == "Cf" else 0)
        ls = {0: "-", 1: ":", 5: "--", 20: "-"}[E]
        ax.plot(s["prefix"], s["accuracy"], color=COL[fam], marker=MARK[fam], markersize=4.5, markerfacecolor="white",
                linestyle=ls, linewidth=1.3, label=paper_name(pol))
    ax.axhline(0.74, color=TEXT, linewidth=0.8, linestyle=(0, (4, 3)))
    ax.text(11, 0.725, "one-epoch ceiling 0.74", fontsize=6.5, color=TEXT, va="top")
    ax.set_ylim(0.45, 1.02)
    ax.set_xlim(0.5, 21)
    ax.set_xticks(PREFIXES)
    _style(ax, "weeks of forced two-slot requests", "exact-observer accuracy", "Active attacker: the epoch is the defence")
    ax.legend(fontsize=5.8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.26), ncol=2)
    fig.tight_layout()
    return _save(fig, out_dir, "fig6_side_information_attacker")


# ----------------------------------------------------------------------------- Fig. 7 sensitivity
def fig_sensitivity(sens: pd.DataFrame, out_dir: Path, prefix: int = 10):
    order = ["default", "U3", "U8", "M1", "M5", "blocked3", "blocked8", "planted", "attack"]
    labels = {"default": "suite default", "U3": "3 users", "U8": "8 users", "M1": "1 meeting / week",
              "M5": "5 meetings / week", "blocked3": "3 blocked / week", "blocked8": "8 blocked / week", "planted": "planted exposure",
              "attack": "active attacker"}
    pols = [("B0", "Undefended argmin (B0)"), ("Cm_p0.6_E20", "Stored card, p = 0.6, E = 20"), ("D_a0.74_E20", "FlipBook-D, a = 0.74, E = 20")]
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.8))
    x = np.arange(len(order))
    w = 0.26
    for ax, col, ylabel, title in ((axes[0], "accuracy", f"observer accuracy after {prefix} weeks", "Leakage across suite sizes"),
                                   (axes[1], "mean_regret", "mean regret per decision (tier units)", "Price across suite sizes")):
        for j, (pol, name) in enumerate(pols):
            s = sens[(sens.policy == pol) & (sens.prefix == prefix)].set_index("setting").reindex(order)
            ax.bar(x + (j - 1) * w, s[col], width=w, color=COL[family(pol)], edgecolor="white", linewidth=0.6, label=name)
            if col == "accuracy":
                ax.errorbar(x + (j - 1) * w, s[col], yerr=[s[col] - s["wilson_lo"], s["wilson_hi"] - s[col]], fmt="none", ecolor=TEXT, elinewidth=0.6, capsize=1.5)
        if col == "accuracy":
            ax.axhline(0.5, color=TEXT, linewidth=0.8)
            ax.axhline(0.74, color=COL["D"], linewidth=0.8, linestyle=(0, (4, 3)))
            ax.set_ylim(0.4, 1.05)
        ax.set_xticks(x)
        ax.set_xticklabels([labels[o] for o in order], rotation=40, ha="right", fontsize=6.5)
        _style(ax, None, ylabel, title)
    axes[1].legend(fontsize=6.3, frameon=False, loc="upper left")
    fig.tight_layout()
    return _save(fig, out_dir, "fig7_sensitivity")


# ----------------------------------------------------------------------------- tables
def _md(df: pd.DataFrame, floatfmt: str = "{:.3f}") -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(str(c) for c in cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            cells.append(floatfmt.format(v) if isinstance(v, (float, np.floating)) and not pd.isna(v) else ("" if pd.isna(v) else str(v)))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_tables(acc_test, util_test, attack, sweep, front, sens, occ, claims01, claims05, ops, tab_dir: Path) -> dict:
    tab_dir.mkdir(parents=True, exist_ok=True)
    written = {}
    # Table 2: accuracy by prefix, exact observer on offers and bookings (V2), both workloads
    t2 = acc_test[(acc_test.observer == "O1") & (acc_test.view == "V2")].pivot_table(index=["workload", "policy"], columns="prefix", values="accuracy").reset_index()
    t2.columns = ["workload", "condition"] + [f"{n} weeks" for n in t2.columns[2:]]
    t2["condition"] = t2["condition"].map(paper_name)
    # Table 3: utility
    t3 = util_test[["workload", "policy", "mean_regret", "regret_lo", "regret_hi", "mean_regret_common", "completion", "accuracy_O1_V2_at_ref", "floor_at_measured_accuracy", "closed", "half_gap_recovered"]].copy()
    t3["policy"] = t3["policy"].map(paper_name)
    t3 = t3.rename(columns={"policy": "condition", "mean_regret": "regret", "regret_lo": "regret lo", "regret_hi": "regret hi", "mean_regret_common": "regret incl. omission",
                            "accuracy_O1_V2_at_ref": "accuracy at 20 weeks", "floor_at_measured_accuracy": "floor", "half_gap_recovered": "half-gap recovered"})
    # Table 4: views at 10 weeks, natural
    t4 = acc_test[(acc_test.prefix == 10) & (acc_test.workload == "natural")].pivot_table(index="policy", columns=["observer", "view"], values="accuracy")
    t4.columns = [f"{o} {v}" for o, v in t4.columns]
    t4 = t4.reset_index()
    t4["policy"] = t4["policy"].map(paper_name)
    t4 = t4.rename(columns={"policy": "condition"})
    # Table 5: attacker at 20 weeks
    t5 = attack[attack.prefix == 20][["policy", "accuracy", "wilson_lo", "wilson_hi", "ceiling", "mean_regret"]].copy()
    t5["policy"] = t5["policy"].map(paper_name)
    t5 = t5.rename(columns={"policy": "condition", "wilson_lo": "lo", "wilson_hi": "hi", "mean_regret": "regret"})
    # Table 6: sweep and front
    t6 = sweep[["policy", "accuracy_V2_20", "V2_lo", "V2_hi", "accuracy_V4_20", "ceiling_20", "mean_regret", "regret_lo", "regret_hi", "completion"]].copy()
    t6["on front"] = t6["policy"].isin(front["policy"])
    t6["policy"] = t6["policy"].map(paper_name)
    t6 = t6.rename(columns={"policy": "condition", "accuracy_V2_20": "accuracy V2", "accuracy_V4_20": "accuracy V4", "ceiling_20": "ceiling", "mean_regret": "regret"})
    # Table 7: sensitivity at 10 weeks
    t7 = sens[sens.prefix == 10][["setting", "users", "meetings", "blocked", "exposure", "policy", "accuracy", "ceiling", "mean_regret", "completion", "decisive_share"]].copy()
    t7["policy"] = t7["policy"].map(paper_name)
    t7 = t7.rename(columns={"policy": "condition", "mean_regret": "regret", "decisive_share": "decisive share"})
    # Table 8: occupancy
    t8 = occ.copy()
    t8["policy"] = t8["policy"].map(paper_name)
    t8 = t8.rename(columns={"policy": "condition", "free_recall_V1": "free slots revealed, bookings", "free_recall_V2": "free slots revealed, offers", "busy_precision_V2": "busy marks correct, offers", "focal_weeks": "user-weeks"})
    for name, df in (("table2_accuracy_by_prefix", t2), ("table3_utility", t3), ("table4_views_10_weeks", t4), ("table5_attacker_20_weeks", t5),
                     ("table6_sweep_pareto", t6), ("table7_sensitivity_10_weeks", t7), ("table8_occupancy", t8)):
        df.to_csv(tab_dir / f"{name}.csv", index=False)
        (tab_dir / f"{name}.md").write_text(_md(df))
        written[name] = [str(tab_dir / f"{name}.csv"), str(tab_dir / f"{name}.md")]
    (tab_dir / "table9_claims.md").write_text("```json\n" + json.dumps({"stage_11": claims01, "stage_12": claims05, "operating_points": ops}, indent=1, default=float) + "\n```")
    written["table9_claims"] = [str(tab_dir / "table9_claims.md")]
    return written


# ----------------------------------------------------------------------------- numbers
def numbers(acc_test, util_test, attack, sweep, front, sens, occ, claims01, claims05, ops) -> dict:
    u = util_test[util_test.workload == "natural"].set_index("policy")
    def g(w, p, o, v, n):
        return _acc(acc_test, w, p, o, v, n)
    out = {
        "operating_points": ops,
        "claims_stage_11": claims01, "claims_stage_12": claims05,
        "B0": {"natural_V2": {n: g("natural", "B0", "O1", "V2", n) for n in PREFIXES}, "planted_V2": {n: g("planted", "B0", "O1", "V2", n) for n in PREFIXES},
               "natural_V4_1week": g("natural", "B0", "O1", "V4", 1), "natural_V3_1week": g("natural", "B0", "O1", "V3", 1),
               "O3_V2_natural": {n: g("natural", "B0", "O3", "V2", n) for n in PREFIXES}, "O2_V1_natural": {n: g("natural", "B0", "O2", "V1", n) for n in PREFIXES},
               "regret": float(u.loc["B0", "mean_regret"])},
        "B1": {"regret": float(u.loc["B1", "mean_regret"]), "regret_lo": float(u.loc["B1", "regret_lo"]), "regret_hi": float(u.loc["B1", "regret_hi"])},
        "B0s": {"natural_V2": {n: g("natural", "B0s_b0.549306", "O1", "V2", n) for n in PREFIXES}, "regret": float(u.loc["B0s_b0.549306", "mean_regret"])},
        "B4n": {"natural_V2_10": g("natural", "B4n", "O1", "V2", 10), "O2_V1_10": g("natural", "B4n", "O2", "V1", 10), "regret_incl_omission": float(u.loc["B4n", "mean_regret_common"])},
        "B5": {"natural_V2_10": g("natural", "B5_k6", "O1", "V2", 10), "completion": float(u.loc["B5_k6", "completion"]), "regret": float(u.loc["B5_k6", "mean_regret"])},
        "D_a0.74_E20": {"natural_V2": {n: g("natural", "D_a0.74_E20", "O1", "V2", n) for n in PREFIXES}, "natural_V4_10": g("natural", "D_a0.74_E20", "O1", "V4", 10),
                        "planted_V2_20": g("planted", "D_a0.74_E20", "O1", "V2", 20), "regret": float(u.loc["D_a0.74_E20", "mean_regret"]),
                        "regret_lo": float(u.loc["D_a0.74_E20", "regret_lo"]), "regret_hi": float(u.loc["D_a0.74_E20", "regret_hi"]),
                        "closed": float(u.loc["D_a0.74_E20", "closed"]), "half_gap_recovered": float(u.loc["D_a0.74_E20", "half_gap_recovered"])},
        "Cm_p0.6_E20": {"natural_V2": {n: g("natural", "Cm_p0.6_E20", "O1", "V2", n) for n in PREFIXES}, "natural_V4_10": g("natural", "Cm_p0.6_E20", "O1", "V4", 10),
                        "regret": float(u.loc["Cm_p0.6_E20", "mean_regret"]), "closed": float(u.loc["Cm_p0.6_E20", "closed"])},
        "Cf_p0.6": {"natural_V2_20": g("natural", "Cf_p0.6", "O1", "V2", 20), "regret": float(u.loc["Cf_p0.6", "mean_regret"])},
        "C_eps2": {"natural_V2_20": g("natural", "C_eps2", "O1", "V2", 20), "regret": float(u.loc["C_eps2", "mean_regret"])},
        "C_eps1": {"natural_V2_20": g("natural", "C_eps1", "O1", "V2", 20), "regret": float(u.loc["C_eps1", "mean_regret"])},
        "control": {"natural_V2_20": g("natural", "Lctrl_p0.333", "O1", "V2", 20), "B6_V2_20": g("natural", "B6", "O1", "V2", 20)},
        "D_mean_per_decision_natural": float(u["D_per_decision"].mean()), "decisive_share_natural_B0": float(u.loc["B0", "decisive_share"]),
        "ceiling_violations_test": int((acc_test["within_ceiling"] == False).sum()),
        "attacker": {r["policy"]: {"accuracy_20": r["accuracy"], "ceiling_20": r["ceiling"], "regret": r["mean_regret"]} for _, r in attack[attack.prefix == 20].iterrows()},
        "pareto_front": front["policy"].tolist(),
        "sweep_best_under_0.6": sweep[sweep.accuracy_V2_20 <= 0.6].sort_values("mean_regret").head(3)[["policy", "accuracy_V2_20", "mean_regret"]].to_dict("records"),
        "sensitivity_10_weeks": {f"{r['setting']}|{r['policy']}": {"accuracy": r["accuracy"], "regret": r["mean_regret"], "completion": r["completion"], "decisive_share": r["decisive_share"]}
                                 for _, r in sens[sens.prefix == 10].iterrows()},
        "occupancy": {r["policy"]: {"free_V1": r["free_recall_V1"], "free_V2": r["free_recall_V2"], "busy_precision_V2": r["busy_precision_V2"]} for _, r in occ.iterrows()},
        "certificates": {"B_p0.6": {d: cert.card_ceiling(0.6, d) for d in (1, 2, 4, 20)}, "D_a0.74": {d: cert.level_ceiling(0.74, d) for d in (1, 2, 4, 20)}},
    }
    return out


def run_all(reports: Path, fig_dir: Path, tab_dir: Path) -> dict:
    acc_test = pd.read_csv(reports / "01_accuracy_test.csv")
    util_test = pd.read_csv(reports / "01_utility_test.csv")
    attack = pd.read_csv(reports / "05_attack.csv")
    sweep = pd.read_csv(reports / "05_sweep.csv")
    front = pd.read_csv(reports / "05_pareto.csv")
    sens = pd.read_csv(reports / "05_sensitivity.csv")
    occ = pd.read_csv(reports / "05_occupancy.csv")
    claims01 = json.loads((reports / "01_claims.json").read_text())
    claims05 = json.loads((reports / "05_claims.json").read_text())
    ops = json.loads((reports / "01_operating_points.json").read_text())
    files = {}
    files["fig2"] = fig_ceilings(acc_test, attack, fig_dir)
    files["fig3"] = fig_pareto(sweep, front, util_test, fig_dir)
    files["fig4"] = fig_views(acc_test, fig_dir)
    files["fig5"] = fig_consistency(acc_test, sweep, attack, fig_dir)
    files["fig6"] = fig_side_information(acc_test, attack, fig_dir)
    files["fig7"] = fig_sensitivity(sens, fig_dir)
    files["tables"] = write_tables(acc_test, util_test, attack, sweep, front, sens, occ, claims01, claims05, ops, tab_dir)
    nums = numbers(acc_test, util_test, attack, sweep, front, sens, occ, claims01, claims05, ops)
    nums["files"] = files
    (reports / "06_numbers.json").write_text(json.dumps(nums, indent=1, default=float))
    return nums
