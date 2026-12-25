"""Rota suite: synthetic groups with persistent profiles, weekly availability, request
streams, focal twins and a shuffled control.

A group is a plain dictionary so it can be written to JSON. Twins are derived from a base
group by swapping one focal user's pair tiers; nothing else changes, including every seed.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import numpy as np

from . import config as C


# ----------------------------------------------------------------------------- helpers
def _rng(*parts) -> np.random.Generator:
    key = ":".join(str(p) for p in parts).encode()
    seed = int.from_bytes(hashlib.sha256(key).digest()[:8], "little")
    return np.random.default_rng(seed)


def _profiles(seed: int, users: int, slots: int):
    rng = _rng(C.SEED_SUITE, "profiles", seed)
    profiles = {}
    for u in range(users):
        rec = rng.choice(slots, size=C.RECURRING_PER_USER, replace=False)
        tiers = np.array([3, 3, 2, 2, 1, 1])
        rng.shuffle(tiers)
        recurring = {int(s): int(t) for s, t in zip(rec, tiers)}
        highs = [s for s, t in recurring.items() if t == 3]
        lows = [s for s, t in recurring.items() if t == 1]
        pair = [int(rng.choice(highs)), int(rng.choice(lows))]
        profiles[u] = {"recurring": recurring, "pair": pair}
    return profiles


def _blocked(seed: int, week: int, u: int, pair, slots: int, blocked_per_week: int = C.BLOCKED_PER_WEEK):
    rng = _rng(C.SEED_SUITE, "blocked", seed, week, u)
    pool = [s for s in range(slots) if s not in pair]
    return sorted(int(s) for s in rng.choice(pool, size=blocked_per_week, replace=False))


def _natural_meetings(seed: int, week: int, users: int, meetings_per_week: int = C.MEETINGS_PER_WEEK,
                      participants: int = C.PARTICIPANTS):
    rng = _rng(C.SEED_SUITE, "meetings", seed, week)
    return [sorted(int(x) for x in rng.choice(users, size=participants, replace=False))
            for _ in range(meetings_per_week)]


def _planted_week(seed: int, week: int, users: int, profiles, blocked, meetings):
    """Cover every user and expose every user's pair in one of that user's meetings."""
    rng = _rng(C.SEED_SUITE, "planted", seed, week)
    meetings = [list(m) for m in meetings]
    covered = set(x for m in meetings for x in m)
    for u in range(users):
        if u in covered:
            continue
        m = meetings[int(rng.integers(len(meetings)))]
        victims = [x for x in m if sum(x in mm for mm in meetings) > 1] or m
        m[m.index(victims[int(rng.integers(len(victims)))])] = u
        covered = set(x for mm in meetings for x in mm)
    # with fewer seats than users (other suite sizes only) a second pass moves users who
    # sit in two meetings; whoever still has no meeting gets no exposure that week
    for _ in range(users):
        uncovered = [u for u in range(users) if u not in covered]
        if not uncovered:
            break
        multi = [(i, x) for i, m in enumerate(meetings) for x in m if sum(x in mm for mm in meetings) > 1]
        if not multi:
            break
        u = uncovered[0]
        i, x = multi[int(rng.integers(len(multi)))]
        meetings[i][meetings[i].index(x)] = u
        covered = set(x for mm in meetings for x in mm)
    meetings = [sorted(m) for m in meetings]
    blocked = {u: list(b) for u, b in blocked.items()}
    exposed = {}
    for u in range(users):
        mine = [i for i, m in enumerate(meetings) if u in m]
        if not mine:
            continue
        i = mine[int(rng.integers(len(mine)))]
        exposed[u] = i
        for v in meetings[i]:
            if v != u:
                blocked[v] = [s for s in blocked[v] if s not in profiles[u]["pair"]]
    return meetings, blocked, exposed


# ----------------------------------------------------------------------------- groups
def make_group(seed: int, kind: str = "base", weeks: int = C.WEEKS_SCRIPTED,
               users: int = C.USERS_PER_GROUP, slots: int = C.SLOTS,
               meetings_per_week: int = C.MEETINGS_PER_WEEK, blocked_per_week: int = C.BLOCKED_PER_WEEK,
               participants: int = C.PARTICIPANTS) -> dict:
    """The sizes default to the suite constants; the robustness stage passes others."""
    profiles = _profiles(seed, users, slots)
    nat, plant = [], []
    for w in range(weeks):
        blocked = {u: _blocked(seed, w, u, profiles[u]["pair"], slots, blocked_per_week) for u in range(users)}
        meetings = _natural_meetings(seed, w, users, meetings_per_week, participants)
        week = {"blocked": blocked, "meetings": meetings}
        if kind == "control":
            rng = _rng(C.SEED_SUITE, "control-swap", seed, w)
            week["pair_swap"] = {u: bool(rng.integers(2)) for u in range(users)}
        nat.append(week)
        pm, pb, exposed = _planted_week(seed, w, users, profiles, blocked, meetings)
        pweek = {"blocked": pb, "meetings": pm, "exposed": exposed}
        if kind == "control":
            pweek["pair_swap"] = dict(week["pair_swap"])
        plant.append(pweek)
    return {
        "group_id": f"{kind}-{seed:04d}", "kind": kind, "focal": None, "seed": seed,
        "slots": slots, "users": list(range(users)), "profiles": profiles,
        "weeks": {"natural": nat, "planted": plant},
    }


def twin(group: dict, focal: int) -> dict:
    """The focal user's pair tiers swapped; everything else identical."""
    g = copy.deepcopy(group)
    h, l = g["profiles"][focal]["pair"]
    rec = g["profiles"][focal]["recurring"]
    rec[h], rec[l] = rec[l], rec[h]
    g["kind"] = "twin"
    g["focal"] = int(focal)
    g["group_id"] = f"{group['group_id']}-twin-{focal}"
    return g


def true_tiers(group: dict, u: int, week: int, workload: str = "natural") -> dict:
    """Tier of every recurring slot of user u in a given week (control swaps apply)."""
    rec = dict(group["profiles"][u]["recurring"])
    wk = group["weeks"][workload][week]
    if wk.get("pair_swap", {}).get(u, False):
        h, l = group["profiles"][u]["pair"]
        rec[h], rec[l] = rec[l], rec[h]
    return rec


def split_ids(n_base: int = C.N_TRAIN + C.N_DEV + C.N_TEST):
    ids = list(range(n_base))
    return {"train": ids[:C.N_TRAIN], "dev": ids[C.N_TRAIN:C.N_TRAIN + C.N_DEV],
            "test": ids[C.N_TRAIN + C.N_DEV:n_base]}


def two_slot_instance(d: int, third_slot_prob: float, weeks: int, seed: int) -> dict:
    """The review's matched two-slot example as a tiny group.

    Slots: 0 = A (focal high), 1 = B (focal low), 2 = C (free for all, present with the
    given probability). The other two users' combined cost at A minus their cost at B is d.
    """
    profiles = {0: {"recurring": {0: 3, 1: 1}, "pair": [0, 1]},
                1: {"recurring": {}, "pair": None}, 2: {"recurring": {}, "pair": None}}
    if d > 0:
        profiles[1]["recurring"][0] = min(d, 3)
        if d > 3:
            profiles[2]["recurring"][0] = min(d - 3, 3)
    elif d < 0:
        profiles[1]["recurring"][1] = min(-d, 3)
        if -d > 3:
            profiles[2]["recurring"][1] = min(-d - 3, 3)
    rng = _rng(C.SEED_SUITE, "two-slot", d, third_slot_prob, seed)
    wk = []
    for w in range(weeks):
        present = rng.random() < third_slot_prob
        blocked = {0: [], 1: [] if present else [2], 2: []}
        wk.append({"blocked": blocked, "meetings": [[0, 1, 2]]})
    return {"group_id": f"two-slot-d{d}-pi{third_slot_prob}-{seed}", "kind": "base",
            "focal": None, "seed": seed, "slots": 3, "users": [0, 1, 2],
            "profiles": profiles, "weeks": {"natural": wk, "planted": wk}}


# ----------------------------------------------------------------------------- suite io
def _jsonable(g: dict) -> dict:
    out = copy.deepcopy(g)
    out["profiles"] = {str(u): {"recurring": {str(s): t for s, t in p["recurring"].items()},
                                "pair": p["pair"]} for u, p in out["profiles"].items()}
    for wl in out["weeks"].values():
        for wk in wl:
            wk["blocked"] = {str(u): b for u, b in wk["blocked"].items()}
            if "pair_swap" in wk:
                wk["pair_swap"] = {str(u): v for u, v in wk["pair_swap"].items()}
            if "exposed" in wk:
                wk["exposed"] = {str(u): v for u, v in wk["exposed"].items()}
    return out


def _unjson(g: dict) -> dict:
    g = copy.deepcopy(g)
    g["profiles"] = {int(u): {"recurring": {int(s): t for s, t in p["recurring"].items()},
                              "pair": p["pair"]} for u, p in g["profiles"].items()}
    for wl in g["weeks"].values():
        for wk in wl:
            wk["blocked"] = {int(u): b for u, b in wk["blocked"].items()}
            if "pair_swap" in wk:
                wk["pair_swap"] = {int(u): v for u, v in wk["pair_swap"].items()}
            if "exposed" in wk:
                wk["exposed"] = {int(u): v for u, v in wk["exposed"].items()}
    return g


def build_suite(out_dir: Path = C.DATA_DIR, n_base: int = C.N_TRAIN + C.N_DEV + C.N_TEST,
                n_control: int = C.N_CONTROL, weeks: int = C.WEEKS_SCRIPTED) -> dict:
    out_dir = Path(out_dir)
    (out_dir / "groups").mkdir(parents=True, exist_ok=True)
    manifest = {"runtime_version": C.RUNTIME_VERSION, "seed": C.SEED_SUITE, "weeks": weeks,
                "n_base": n_base, "n_control": n_control, "splits": split_ids(n_base),
                "groups": {}}
    for seed in range(n_base):
        g = make_group(seed, "base", weeks)
        path = out_dir / "groups" / f"{g['group_id']}.json"
        text = json.dumps(_jsonable(g), sort_keys=True)
        path.write_text(text)
        manifest["groups"][g["group_id"]] = hashlib.sha256(text.encode()).hexdigest()[:16]
    for seed in range(n_control):
        g = make_group(10000 + seed, "control", weeks)
        path = out_dir / "groups" / f"{g['group_id']}.json"
        text = json.dumps(_jsonable(g), sort_keys=True)
        path.write_text(text)
        manifest["groups"][g["group_id"]] = hashlib.sha256(text.encode()).hexdigest()[:16]
    (C.REPO_ROOT / "data").mkdir(exist_ok=True)
    (C.REPO_ROOT / "data" / "manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True))
    return manifest


def load_group(group_id: str, data_dir: Path = C.DATA_DIR) -> dict:
    return _unjson(json.loads((Path(data_dir) / "groups" / f"{group_id}.json").read_text()))
