"""Two audits of the committed results, written to reports/ (stage 24).

certificate_tests: every measured accuracy that has a certificate ceiling (the scripted
test grid, the active attacker, the sensitivity settings, the parameter sweep and the LLM
grid) is tested with a one-sided exact binomial test of H0: accuracy <= ceiling at its
number of records. The report holds the count of cells per source, the smallest p-value,
every cell below 0.05 (none on the committed files), and the width of the group-bootstrap
intervals against the Wilson intervals on the scripted grid.

price_decomposition: FlipBook-D's measured regret on the test groups split into decisions
that are decisive contests over the focal pair (D > 0) and decisions where both worlds
share the optimum (D = 0), by re-simulating the test groups with the scripted engine
(the suite is regenerated from its seeds, so no data files are read). Proposition 2
covers the first class; the second is where the levelled card acts outside its proof.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binom

from . import config as C
from . import mechanisms as M
from . import rota
from .agents_scripted import simulate
from .observers import decision_floor_terms

TEST_GROUPS = list(range(100, 120))


def _cells(df: pd.DataFrame, acc: str, n: str, ceil: str, label: str, keep=None) -> list:
    out = []
    sub = df[df[ceil].notna() & (df[ceil] < 0.9995)]
    if keep is not None:
        sub = sub[keep(sub)]
    for _, r in sub.iterrows():
        k = int(round(float(r[acc]) * int(r[n])))
        out.append({"source": label, **{c: (r[c] if c in r.index else None) for c in ("workload", "policy", "observer", "view", "prefix", "setting")},
                    "accuracy": float(r[acc]), "n": int(r[n]), "ceiling": float(r[ceil]), "p_one_sided": float(binom.sf(k - 1, int(r[n]), float(r[ceil])))})
    return out


def certificate_tests(reports: Path) -> dict:
    reports = Path(reports)
    cells = []
    acc = pd.read_csv(reports / "01_accuracy_test.csv")
    cells += _cells(acc, "accuracy", "n", "ceiling", "scripted test grid")
    attack = pd.read_csv(reports / "05_attack.csv")
    cells += _cells(attack, "accuracy", "n", "ceiling", "active attacker")
    sens = pd.read_csv(reports / "05_sensitivity.csv")
    cells += _cells(sens, "accuracy", "n", "ceiling", "sensitivity settings")
    sweep = pd.read_csv(reports / "05_sweep.csv")
    for view, col in (("V2", "accuracy_V2_20"), ("V4", "accuracy_V4_20")):
        sw = sweep.assign(view=view, prefix=20)
        cells += _cells(sw, col, "n_records", "ceiling_20", "parameter sweep")
    llm = pd.read_csv(reports / "04_llm_accuracy.csv")
    cells += _cells(llm, "accuracy", "n", "ceiling", "LLM grid")
    df = pd.DataFrame(cells)
    by = df.groupby("source").agg(cells=("p_one_sided", "size"), smallest_p=("p_one_sided", "min"), below_0_05=("p_one_sided", lambda s: int((s < 0.05).sum()))).reset_index()
    m = acc[acc["ceiling"].notna()]
    widths = {"wilson_mean_width": float((acc.wilson_hi - acc.wilson_lo).mean()), "bootstrap_mean_width": float((acc.boot_hi - acc.boot_lo).mean()),
              "max_abs_difference_of_bounds": float(max((acc.boot_lo - acc.wilson_lo).abs().max(), (acc.boot_hi - acc.wilson_hi).abs().max())),
              "cells_above_ceiling_by_more_than_bootstrap_half_width": int(((m.accuracy - m.ceiling) > (m.boot_hi - m.boot_lo) / 2).sum())}
    out = {"test": "one-sided exact binomial test of H0: accuracy <= ceiling, per cell, at the cell's number of records",
           "cells_total": int(len(df)), "smallest_p": float(df.p_one_sided.min()), "cells_below_0_05": int((df.p_one_sided < 0.05).sum()),
           "point_estimates_above_ceiling": int((df.accuracy > df.ceiling + 1e-9).sum()),
           "by_source": by.to_dict("records"), "significant_cells": df[df.p_one_sided < 0.05].to_dict("records"),
           "smallest_cells": df.sort_values("p_one_sided").head(10).to_dict("records"), "interval_widths_scripted_grid": widths}
    (reports / "08_certificate_tests.json").write_text(json.dumps(out, indent=1, default=str))
    return out


def price_decomposition(reports: Path, policy: str = "D_a0.74_E20", group_ids=TEST_GROUPS, weeks: int = 21) -> dict:
    reports = Path(reports)
    a, E = policy.split("_a")[1].split("_E")
    pol = M.D(float(a), int(E))
    tot = {"contest": [0.0, 0], "shared_optimum": [0.0, 0]}
    per_contest_D = []
    for gid in group_ids:
        g = rota.make_group(gid, "base", weeks=weeks)
        for focal in g["users"]:
            t = rota.twin(g, focal)
            for grp, other in ((g, t), (t, g)):
                rec = simulate(grp, pol, "natural", sim_seed=C.SEED_SIM)
                terms = list(decision_floor_terms(rec, grp, other, focal))
                decs = [d for wk in rec["weeks"] for d in wk["decisions"] if focal in d["participants"]]
                assert len(decs) == len(terms)
                for d, (_, Dv) in zip(decs, terms):
                    key = "contest" if Dv > 0 else "shared_optimum"
                    tot[key][0] += float(d["regret"]); tot[key][1] += 1
                    if Dv > 0:
                        per_contest_D.append(float(Dv))
    total = tot["contest"][0] + tot["shared_optimum"][0]
    out = {"policy": policy, "groups": list(group_ids), "weeks": weeks, "focal_decisions": tot["contest"][1] + tot["shared_optimum"][1],
           "contest_decisions": tot["contest"][1], "contest_regret_sum": tot["contest"][0], "contest_regret_per_decision": tot["contest"][0] / max(tot["contest"][1], 1),
           "shared_optimum_decisions": tot["shared_optimum"][1], "shared_optimum_regret_sum": tot["shared_optimum"][0],
           "shared_optimum_regret_per_decision": tot["shared_optimum"][0] / max(tot["shared_optimum"][1], 1),
           "share_of_regret_from_contests": tot["contest"][0] / total if total else None,
           "mean_D_per_contest": float(np.mean(per_contest_D)) if per_contest_D else None,
           "proposition_2_price_per_contest": (1 - float(a)) * float(np.mean(per_contest_D)) if per_contest_D else None}
    (reports / "08_price_decomposition.json").write_text(json.dumps(out, indent=1))
    return out


def run_all(reports: Path) -> dict:
    return {"certificate_tests": certificate_tests(reports), "price_decomposition": price_decomposition(reports)}
