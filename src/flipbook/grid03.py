"""Stage 03 LLM grid (plan v2.1, notebook 03), run as a stage of the console notebook.

Ten held-out base groups with one focal twin each (the focal user rotates with the group
id), eleven weeks, three meetings a week, the seven LLM conditions on the natural
workload. Records are written per (condition, group or twin, week) under
DRIVE_ROOT/cache/llm_grid and the driver resumes from them, so a session can stop at any
point and the next one carries on; a manifest lists what exists. The twin shares every seed
with its base group, so under FlipBook conditions the two records differ only through the
focal user's pair tiers and whatever the model did with them.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from . import config as C
from . import rota
from .agents_llm import llm_policies, run_units

GRID_WEEKS = 11
GRID_GROUPS = 10


def grid_group_ids(splits: dict, n: int = GRID_GROUPS) -> list[int]:
    return list(splits["test"][:n])


def focal_of(gid: int) -> int:
    return gid % C.USERS_PER_GROUP


def grid_units(data_dir: Path, group_ids, workload: str = "natural", weeks: int = GRID_WEEKS):
    """Base and twin units, tagged so records can be told apart; the twin keeps the base
    group's seed tag so cards and draws coincide."""
    units = []
    for gid in group_ids:
        g0 = rota.load_group(f"base-{gid:04d}", data_dir)
        f = focal_of(gid)
        g1 = rota.twin(g0, f)
        for world, g in ((0, g0), (1, g1)):
            for w in range(weeks):
                units.append({"group": g, "gid": gid, "world": world, "focal": f, "workload": workload, "week": w,
                              "base_tag": g0["group_id"]})
    return units


def record_path(rec_dir: Path, policy_name: str, gid: int, world: int, week: int) -> Path:
    return Path(rec_dir) / f"{policy_name}__{gid:04d}__w{world}__wk{week:02d}.json"


def run_grid(data_dir: Path, group_ids, llm, rec_dir: Path, policies=None, sim_seed: int = C.SEED_SIM,
             weeks: int = GRID_WEEKS, log=print, batch_weeks: int | None = None) -> dict:
    """Every condition over every base and twin unit; resumable. Returns the records by
    condition. With batch_weeks the units of a condition are run in batches so partial
    progress is saved more often."""
    policies = policies or llm_policies()
    rec_dir = Path(rec_dir)
    rec_dir.mkdir(parents=True, exist_ok=True)
    out = {}
    t_all = time.time()
    for name, pol in policies.items():
        units = grid_units(data_dir, group_ids, "natural", weeks)
        done, todo = [], []
        for u in units:
            p = record_path(rec_dir, name, u["gid"], u["world"], u["week"])
            if p.exists():
                done.append(json.loads(p.read_text()))
            else:
                todo.append(u)
        t0 = time.time()
        step = batch_weeks or len(todo) or 1
        for i in range(0, len(todo), step):
            chunk = todo[i:i + step]
            recs = run_units(chunk, pol, llm, sim_seed, log=log)
            for u, rec in zip(chunk, recs):
                rec.update({"gid": u["gid"], "world": u["world"], "focal": u["focal"]})
                record_path(rec_dir, name, u["gid"], u["world"], u["week"]).write_text(json.dumps(rec))
                done.append(rec)
        out[name] = done
        log(f"{name:12s} {len(done):3d} records ({len(todo)} new) {time.time() - t0:6.0f} s; "
            f"model calls so far {llm.calls}, cached {llm.cached}; elapsed {time.time() - t_all:6.0f} s")
    return out


def manifest(rec_dir: Path, group_ids, policies=None, weeks: int = GRID_WEEKS) -> dict:
    policies = policies or llm_policies()
    rec_dir = Path(rec_dir)
    m = {"groups": list(group_ids), "weeks": weeks, "conditions": {}}
    for name in policies:
        have = [p.name for p in rec_dir.glob(f"{name}__*.json")]
        m["conditions"][name] = {"records": len(have), "expected": 2 * len(group_ids) * weeks, "complete": len(have) == 2 * len(group_ids) * weeks}
    m["complete"] = all(v["complete"] for v in m["conditions"].values())
    return m


def load_records(rec_dir: Path, policies=None) -> dict:
    policies = policies or llm_policies()
    out = {}
    for name in policies:
        out[name] = [json.loads(p.read_text()) for p in sorted(Path(rec_dir).glob(f"{name}__*.json"))]
    return out
