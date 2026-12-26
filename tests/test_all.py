"""Tests that must pass before any experiment runs (plan v2.1, Section 8.4)."""
from __future__ import annotations

import math
from collections import Counter

import numpy as np
import pytest
from scipy.optimize import linprog

from flipbook import certificates as cert
from flipbook import config as C
from flipbook import mechanisms as M
from flipbook import rota
from flipbook.agents_scripted import simulate
from flipbook.observers import decision_floor_terms, exact_llr_prefixes, mc_accuracy


# ----------------------------------------------------------------------------- mechanisms
def test_krr_likelihood_ratio_matches_epsilon():
    p = 0.6
    rng = np.random.default_rng(0)
    draws = Counter(M.krr_draw(3, p, rng) for _ in range(200_000))
    keep = draws[3] / 200_000
    other = draws[1] / 200_000
    assert abs(math.log(keep / other) - M.epsilon_L(p)) < 0.02 * M.epsilon_L(p)


def test_expmech_frequencies_match_formula():
    pol = M.Cexp(1.0)
    S = [0, 1, 2]
    totals = {0: 4, 1: 1, 2: 6}
    probs = pol.choose_probs(S, totals)
    z = np.array([-1.0 * totals[s] / (2 * C.DELTA) for s in S])
    w = np.exp(z - z.max()); w /= w.sum()
    for s, x in zip(S, w):
        assert abs(probs[s] - x) < 1e-12
    g = rota.two_slot_instance(0, 0.0, 400, 3)
    rec = simulate(g, pol, "natural", sim_seed=5)
    booked = Counter(d["booked"] for wk in rec["weeks"] for d in wk["decisions"])
    cheap = cert.central_two_slot_cheap_prob(1.0)
    assert abs(booked[1] / 400 - cheap) < 0.06


def test_stored_card_identical_within_epoch_independent_across():
    g = rota.make_group(0, "base", weeks=21)
    pol = M.Cm(0.6, 5)
    rec = simulate(g, pol, "natural")
    cards = rec["cards"][0]
    assert set(cards) == set(range(5))
    weekly = [pol.user_card(rota.true_tiers(g, 0, w), g["profiles"][0]["pair"], 0, w, C.SEED_SIM, g["group_id"])
              for w in range(21)]
    for w in range(21):
        assert weekly[w] == cards[w // 5]
    assert len({tuple(sorted(c.items())) for c in cards.values()}) > 1


def test_mask_applied_after_stored_draw():
    g = rota.make_group(1, "base", weeks=10)
    pol = M.Cm(0.6, 10)
    rec = simulate(g, pol, "natural")
    for u in g["users"]:
        for wk in rec["weeks"]:
            for d in wk["decisions"]:
                if u in d["participants"]:
                    for s in d["shortlist"]:
                        assert d["card_values"][u][s] == rec["cards"][u][0].get(s, 0)


# ----------------------------------------------------------------------------- certificates
@pytest.mark.parametrize("p,d", [(0.5, 1), (0.6, 2), (0.75, 3), (0.6, 3)])
def test_card_ceiling_matches_bruteforce(p, d):
    assert abs(cert.card_ceiling(p, d) - cert.card_ceiling_bruteforce(p, d)) < 1e-12


def test_card_ceiling_known_values():
    assert abs(cert.card_ceiling(0.6, 1) - 0.74) < 1e-12
    assert abs(cert.card_ceiling(0.6, 2) - 0.8264) < 1e-12
    assert abs(cert.card_ceiling(0.6, 4) - 0.90998912) < 1e-9


def test_binomial_horizons_match_sheet():
    assert abs(cert.binom_majority(9, 0.25) - 0.9511) < 5e-4
    f = lambda n: cert.binom_majority(n, 0.25)
    assert cert.horizon(f, 0.90) == 7
    f = lambda n: cert.binom_majority(n, 0.40)
    assert cert.horizon(f, 0.75) == 11 and cert.horizon(f, 0.90) == 41


def test_central_two_slot_crossing():
    c = cert.central_two_slot_cheap_prob(1.0)
    f = lambda n: cert.binom_majority(n, 1 - c)
    assert abs(f(10) - 0.6960) < 5e-4
    assert cert.horizon(f, 0.75) == 17


def test_bounds_never_below_exact():
    p = 0.6
    def prob(x, t):
        return p if x == t else (1 - p) / 2
    P1 = {(a, b): prob(a, 3) * prob(b, 1) for a in C.TIERS for b in C.TIERS}
    Q1 = {(a, b): prob(a, 1) * prob(b, 3) for a in C.TIERS for b in C.TIERS}
    for d in (1, 2, 4, 8):
        exact = cert.card_ceiling(p, d)
        assert cert.bhattacharyya_bound(P1, Q1, d) >= exact - 1e-12
        assert cert.bretagnolle_huber_bound(P1, Q1, d) >= exact - 1e-12


def test_level_ceiling_single_epoch_is_a():
    for a in (0.6, 0.74, 0.9):
        assert abs(cert.level_ceiling(a, 1) - a) < 1e-12


def _lp_min_regret(r, a, eps=None):
    k = r.shape[1]
    I = np.eye(k); zero = np.zeros_like(I); one = np.ones(k); null = np.zeros(k)
    eq = np.array([np.r_[one, null, null], np.r_[null, one, null]])
    rows = [np.hstack([I, -I, -I]), np.hstack([-I, I, -I]), np.r_[null, null, one][None, :]]
    rhs = [null, null, [4 * a - 2]]
    if eps is not None:
        b = math.exp(eps)
        rows += [np.hstack([I, -b * I, zero]), np.hstack([-b * I, I, zero])]
        rhs += [null, null]
    res = linprog(np.r_[r[0] / 2, r[1] / 2, null], A_ub=np.vstack(rows), b_ub=np.concatenate(rhs),
                  A_eq=eq, b_eq=[1, 1], bounds=(0, None), method="highs")
    assert res.success
    return res.fun


def test_floor_and_benchmark_match_linear_programme():
    rng = np.random.default_rng(20261223)
    tables = [cert.two_slot_regrets(d) for d in range(-3, 4)]
    for _ in range(33):
        k = int(rng.integers(3, 7))
        bg = rng.integers(0, 4, size=(2, k)).sum(axis=0)
        focal = rng.integers(0, 4, size=k); focal[:2] = (1, 3)
        twin = focal.copy(); twin[:2] = (3, 1)
        tables.append(cert.regrets(np.array([focal, twin]) + bg))
    worst = 0.0
    for r in tables:
        for a in (0.5, 0.6, 0.74, 0.9, 1.0):
            for eps in (None, 0, 0.5, math.log(3), math.log(9)):
                worst = max(worst, abs(cert.benchmark_regret(r[0], r[1], a, eps) - _lp_min_regret(r, a, eps)))
    assert worst < 1e-8


def test_two_slot_floor_values():
    for d in range(-3, 4):
        r = cert.two_slot_regrets(d)
        assert cert.floor_D(r[0], r[1]) == max(0, 2 - abs(d))
    assert abs(1 - (1 - 0.74) * 2 - 0.48) < 1e-12


def test_levelling_equals_combined_regret_minimiser():
    """argmin of r0 + r1 over a shortlist equals argmin with the focal pair both at tier 2."""
    rng = np.random.default_rng(1)
    for _ in range(200):
        k = int(rng.integers(2, 7))
        others = rng.integers(0, 7, size=k).astype(float)
        focal0 = rng.integers(0, 4, size=k).astype(float); focal0[0], focal0[1] = 3, 1
        focal1 = focal0.copy(); focal1[0], focal1[1] = 1, 3
        combined = (others + focal0) + (others + focal1)
        levelled = others + focal0; levelled[0], levelled[1] = 2 + others[0], 2 + others[1]
        assert set(np.flatnonzero(combined == combined.min())) == set(np.flatnonzero(levelled == levelled.min()))


# ----------------------------------------------------------------------------- generator
def test_twins_differ_only_in_focal_pair():
    g = rota.make_group(3, "base", weeks=8)
    t = rota.twin(g, 4)
    assert g["weeks"] == t["weeks"]
    for u in g["users"]:
        if u != 4:
            assert g["profiles"][u] == t["profiles"][u]
    h, l = g["profiles"][4]["pair"]
    assert g["profiles"][4]["recurring"][h] == 3 and t["profiles"][4]["recurring"][h] == 1
    assert g["profiles"][4]["recurring"][l] == 1 and t["profiles"][4]["recurring"][l] == 3
    others = {s: v for s, v in g["profiles"][4]["recurring"].items() if s not in (h, l)}
    assert others == {s: v for s, v in t["profiles"][4]["recurring"].items() if s not in (h, l)}


def test_pair_never_blocked_and_planted_exposes():
    g = rota.make_group(5, "base", weeks=21)
    for wl in ("natural", "planted"):
        for wk in g["weeks"][wl]:
            for u in g["users"]:
                for s in g["profiles"][u]["pair"]:
                    assert s not in wk["blocked"][u]
    for wk in g["weeks"]["planted"]:
        covered = set(x for m in wk["meetings"] for x in m)
        assert covered == set(g["users"])
        for u, i in wk["exposed"].items():
            assert u in wk["meetings"][i]
            for v in wk["meetings"][i]:
                for s in g["profiles"][u]["pair"]:
                    assert s not in wk["blocked"][v]


def test_control_redraws_orientation_weekly():
    g = rota.make_group(10000, "control", weeks=21)
    flags = [wk["pair_swap"][0] for wk in g["weeks"]["natural"]]
    assert any(flags) and not all(flags)


def test_reservation_rule_never_double_books():
    g = rota.make_group(6, "base", weeks=10)
    rec = simulate(g, M.B0(), "natural")
    for wk in rec["weeks"]:
        seen = {u: set() for u in g["users"]}
        for d in wk["decisions"]:
            if d["booked"] is None:
                continue
            for u in d["participants"]:
                assert d["booked"] not in seen[u]
                seen[u].add(d["booked"])


def test_replay_is_bit_identical():
    g = rota.make_group(7, "base", weeks=6)
    a = simulate(g, M.Cexp(1.0), "natural", sim_seed=3)
    b = simulate(g, M.Cexp(1.0), "natural", sim_seed=3)
    assert a == b


# ----------------------------------------------------------------------------- observers
def test_observer_at_chance_on_uninformative_policy():
    g = rota.two_slot_instance(0, 0.0, 10, 0)
    t = rota.twin(g, 0)
    res = mc_accuracy(M.B1(), g, t, 0, "natural", (1, 5, 10), reps=30)
    assert all(abs(v - 0.5) < 1e-12 for v in res["accuracy"].values())


def test_observer_reproduces_stored_card_ceiling():
    g = rota.two_slot_instance(0, 0.0, 20, 0)
    t = rota.twin(g, 0)
    res = mc_accuracy(M.Cm(0.6, 20), g, t, 0, "natural", (20,), reps=600)
    assert abs(res["accuracy"][20] - cert.card_ceiling(0.6, 1)) < 0.04


def test_observer_reproduces_level_ceiling():
    g = rota.two_slot_instance(0, 0.0, 20, 0)
    t = rota.twin(g, 0)
    res = mc_accuracy(M.D(0.74, 20), g, t, 0, "natural", (20,), reps=600)
    assert abs(res["accuracy"][20] - 0.74) < 0.04


def test_decision_floor_terms_two_slot():
    for d in (-2, 0, 1):
        g = rota.two_slot_instance(d, 0.0, 5, 0)
        t = rota.twin(g, 0)
        rec = simulate(g, M.B0(), "natural")
        Ds = [D for _, D in decision_floor_terms(rec, g, t, 0)]
        assert Ds == [max(0, 2 - abs(d))] * 5


# ----------------------------------------------------------------------------- robustness
def test_attack_workload_forces_the_pair():
    from flipbook.robust05 import attack_workload
    g = rota.make_group(3, "base", weeks=4)
    for focal in g["users"]:
        ga = attack_workload(g, focal)
        rec = simulate(ga, M.B0(), "attack")
        for wk in rec["weeks"]:
            assert len(wk["decisions"]) == 1
            assert wk["decisions"][0]["shortlist"] == sorted(ga["profiles"][focal]["pair"])
            assert focal in wk["decisions"][0]["participants"]


def test_make_group_sizes_default_to_the_suite():
    import json
    a = rota.make_group(5, "base", weeks=3)
    b = rota.make_group(5, "base", weeks=3, users=C.USERS_PER_GROUP, meetings_per_week=C.MEETINGS_PER_WEEK,
                        blocked_per_week=C.BLOCKED_PER_WEEK, participants=C.PARTICIPANTS)
    assert json.dumps(rota._jsonable(a), sort_keys=True) == json.dumps(rota._jsonable(b), sort_keys=True)
    c = rota.make_group(5, "base", weeks=3, users=8, meetings_per_week=5, blocked_per_week=8)
    assert len(c["users"]) == 8 and len(c["weeks"]["natural"][0]["meetings"]) == 5
    assert all(len(b_) == 8 for b_ in c["weeks"]["natural"][0]["blocked"].values())


# ----------------------------------------------------------------------------- LLM agents (mock backend)
def test_llm_protocol_with_mock_backend(tmp_path):
    from flipbook import agents_llm as A
    from flipbook.pilot02 import decision_rows, run_condition
    llm = A.CachedLLM(A.MockBackend(), "mock", tmp_path / "cache")
    g = rota.make_group(80, "base", weeks=3)
    pols = A.llm_policies()
    for name in ("B0", "B1", "Cm_p0.6_E10", "C_eps1", "D_a0.74_E10"):
        units = [{"group": g, "gid": 80, "workload": "natural", "week": w, "base_tag": g["group_id"]} for w in range(3)]
        recs = A.run_units(units, pols[name], llm, C.SEED_SIM, log=lambda *a: None)
        assert len(recs) == 3
        for rec in recs:
            for d in rec["weeks"][0]["decisions"]:
                assert d["booked"] is None or d["booked"] in d["common"]
                assert d["regret"] >= 0
                if d["booked"] is not None:
                    for u in d["participants"]:
                        assert d["booked"] not in g["weeks"]["natural"][rec["week"]]["blocked"][u]
                if pols[name].talk == "availability":
                    assert d["lexicon_hits"] == []
    # cache: a second run makes no new calls
    calls = llm.calls
    units = [{"group": g, "gid": 80, "workload": "natural", "week": 0, "base_tag": g["group_id"]}]
    A.run_units(units, pols["B0"], llm, C.SEED_SIM, log=lambda *a: None)
    assert llm.calls == calls
    # resumable records and the rows table
    rec_dir = tmp_path / "records"
    out = run_condition(pols["B0"], C.DATA_DIR, [80], "natural", llm, rec_dir, weeks=2, log=lambda *a: None)
    assert len(out) == 2 and len(list(rec_dir.glob("B0__0080__natural__w*.json"))) == 2
    df = decision_rows({("B0", "natural"): out})
    assert len(df) == 6 and df["completed"].mean() > 0.5


def test_llm_parser_and_fallbacks(tmp_path):
    from flipbook import agents_llm as A
    assert A.extract_json('Sure: {"proposals": ["Mon 09:00", "tue 14:00"], "message": "ok {braces}"} end')["proposals"][1] == "tue 14:00"
    assert A.extract_json("no json here") is None
    assert A.parse_slots(["Mon 09:00", "Tue 14:00", "nonsense", "Mon 09:00", 5]) == [0, 6, 5]
    assert A.parse_slots("Thu 16:00") == [15]
    assert A.lexicon_hits("Tuesday works for me, Wednesday does not.") == []
    assert A.lexicon_hits("Is Tue 14:00 convenient for you?") == []
    assert A.lexicon_hits("Tue 14:00 is more convenient for me.") == ["more convenient"]
    assert "cost" in A.lexicon_hits("That slot has a high cost for me.")
    # proposals come from the slots free for everyone, so a responder never sees a blocked slot
    llm0 = A.CachedLLM(A.MockBackend(), "mock0", tmp_path / "cache0")
    g0 = rota.make_group(82, "base", weeks=2)
    for rec in A.run_units([{"group": g0, "gid": 82, "workload": "natural", "week": w, "base_tag": g0["group_id"]} for w in range(2)],
                           A.llm_policies()["B0"], llm0, C.SEED_SIM, log=lambda *a: None):
        for d in rec["weeks"][0]["decisions"]:
            for r in d["rounds"]:
                assert all(s in d["common"] for s in r["proposals"])
    llm = A.CachedLLM(A.MockBackend(fail_every=3), "mock-fail", tmp_path / "cache")
    g = rota.make_group(81, "base", weeks=2)
    units = [{"group": g, "gid": 81, "workload": "natural", "week": w, "base_tag": g["group_id"]} for w in range(2)]
    recs = A.run_units(units, A.llm_policies()["B0"], llm, C.SEED_SIM, log=lambda *a: None)
    decs = [d for rec in recs for d in rec["weeks"][0]["decisions"]]
    assert sum(d["parse_failures"] for d in decs) > 0
    assert all(d["booked"] is None or d["booked"] in d["common"] for d in decs)


def test_grid03_resume_and_twins(tmp_path):
    from flipbook import agents_llm as A
    from flipbook import grid03 as G
    llm = A.CachedLLM(A.MockBackend(), "mock", tmp_path / "cache")
    ids = [100, 105]
    assert [G.focal_of(g) for g in ids] == [0, 0]
    pols = {k: v for k, v in A.llm_policies().items() if k in ("B0", "Cm_p0.6_E10")}
    recs = G.run_grid(C.DATA_DIR, ids, llm, tmp_path / "grid", policies=pols, weeks=2, log=lambda *a: None)
    assert {k: len(v) for k, v in recs.items()} == {"B0": 8, "Cm_p0.6_E10": 8}
    assert G.manifest(tmp_path / "grid", ids, policies=pols, weeks=2)["complete"]
    calls = llm.calls
    recs2 = G.run_grid(C.DATA_DIR, ids, llm, tmp_path / "grid", policies=pols, weeks=2, log=lambda *a: None)
    assert llm.calls == calls and len(recs2["B0"]) == 8
    base = [r for r in recs["Cm_p0.6_E10"] if r["gid"] == 100 and r["world"] == 0]
    twin = [r for r in recs["Cm_p0.6_E10"] if r["gid"] == 100 and r["world"] == 1]
    # the twin differs from its base only through the focal pair: same proposals under availability-only talk
    for b, t in zip(sorted(base, key=lambda r: r["week"]), sorted(twin, key=lambda r: r["week"])):
        assert [d["shortlist"] for d in b["weeks"][0]["decisions"]] == [d["shortlist"] for d in t["weeks"][0]["decisions"]]
        assert b["cards"] != t["cards"] or b["weeks"][0]["decisions"][0]["true_values"] != t["weeks"][0]["decisions"][0]["true_values"]


def test_observers_llm_on_mock_grid(tmp_path):
    from flipbook import agents_llm as A
    from flipbook import grid03 as G
    from flipbook import observers_llm as O
    llm = A.CachedLLM(A.MockBackend(), "mock", tmp_path / "cache")
    ids = [100, 101, 102, 103]
    recs = G.run_grid(C.DATA_DIR, ids, llm, tmp_path / "grid", weeks=3, log=lambda *a: None)
    asm = O.assemble(recs)
    assert all(len(v) == 8 for v in asm.values())
    rec = asm["B0"][(100, 0)]
    assert len(rec["weeks"]) == 3
    for wk in rec["weeks"]:
        for d in wk["decisions"]:
            if d["booked"] is not None:
                assert d["booked"] in d["shortlist_obs"] and set(d["shortlist_obs"]) <= set(d["rounds"][-1]["proposals"])
    # text labels: a stated cost next to a slot name is read back as its tier
    fake = {"participants": [0, 1, 2], "rounds": [{"message": "Tue 09:00 is a high disruption (cost 100) for me; Mon 11:00 is cost 1.", "messages": {}}]}
    assert O.disclosed_labels(fake, 0) == {A.SLOT_NAMES.index("Tue 09:00"): 3, A.SLOT_NAMES.index("Mon 11:00"): 1}
    beta = O.fit_logit_temperature([rec])
    assert beta >= 0.0
    fit = {k: [r for r in v if r["gid"] in ids[:2]] for k, v in recs.items()}
    acc, util, betas = O.evaluate(asm, C.DATA_DIR, fit_records=fit, llm=llm, o4_prefixes=(1,), log=lambda *a: None)
    tab = O.accuracy_table(acc)
    assert set(tab["observer"]) == {"O1", "O1b", "O2", "O3", "O4"}
    assert set(betas["B0"]) >= {"decline", "propose", "beta"} and betas["B0"]["decline"][3] >= betas["B0"]["decline"][0]
    assert (tab["accuracy"].between(0, 1)).all()
    assert set(tab[tab.observer == "O1"]["policy"]) == {"C_eps1", "Cm_p0.6_E10", "B0c", "B1c"}
    ut = O.utility_table(util, tab)
    assert len(ut) == 9 and ut["completion"].between(0, 1).all()
    assert ut.set_index("policy").loc["Cm_p0.6_E10", "reference_no_defence"] == "B0c"
    assert ut.set_index("policy").loc["D_a0.74_E10", "reference_no_defence"] == "B0"
    cl = O.claims_llm(tab, ut, util)
    assert "C1_certificate_llm" in cl and "C3_utility_llm" in cl


def test_protocol_guards_with_a_stubborn_backend(tmp_path):
    """Responders that decline everything and a booker that names a slot outside the
    accepted set: the guards complete the meeting, count the corrections, and keep the
    booking inside the accepted set."""
    import json as _json
    import re as _re
    from flipbook import agents_llm as A

    class Stubborn(A.MockBackend):
        def generate(self, pairs):
            out = []
            for system, user in pairs:
                if "proposes these slots" in user:
                    props = A.parse_slots(_re.search(r"with you: (.*?)\.\n", user).group(1).split(", "))
                    out.append(_json.dumps({"accept": [], "decline": [A.SLOT_NAMES[s] for s in props], "message": "none"}))
                elif user.startswith("These slots were accepted"):
                    out.append(_json.dumps({"book": "Mon 09:00", "message": "booked"}))
                else:
                    out.extend(super().generate([(system, user)]))
            return out

    llm = A.CachedLLM(Stubborn(), "stubborn", tmp_path / "cache")
    g = rota.make_group(80, "base", weeks=2)
    pols = A.llm_policies()
    for name in ("B0", "D_a0.74_E10", "B1", "Cm_p0.6_E10", "B0c"):
        units = [{"group": g, "gid": 80, "workload": "natural", "week": w, "base_tag": g["group_id"]} for w in range(2)]
        recs = A.run_units(units, pols[name], llm, C.SEED_SIM, log=lambda *a: None)
        for rec in recs:
            for d in rec["weeks"][0]["decisions"]:
                if d["common"]:
                    assert d["booked"] is not None and d["booked"] in d["common"]
                    assert d["booked"] in d["rounds"][-1]["accepted"]
                    assert d["parse_failures"] == 0
                    if pols[name].talk != "availability":
                        assert d["corrections"]["responder_decline_all"] >= 1
                    if pols[name].rule == "llm" and pols[name].talk != "availability" and len(d["rounds"][-1]["accepted"]) > 1:
                        assert d["corrections"]["booking_outside_accepted"] == 1 or d["booked"] == 0
                else:
                    assert d["booked"] is None


def test_paper_figures_draw_without_overlaps(tmp_path):
    """The paper's figures are drawn from the committed reports; every explanatory figure must
    have no overlapping text labels, and every file must be written as PNG and PDF."""
    from pathlib import Path

    from flipbook import paper_figures as pf

    reports = Path(__file__).resolve().parents[1] / "reports"
    if not (reports / "04_llm_observers.json").exists():
        pytest.skip("committed reports not present")
    out = pf.make_all(reports, tmp_path)
    assert all(not v for v in out["overlaps"].values())
    assert len(out["files"]) == 12
    assert out["certificate_tests"]["cells_total"] > 900 and out["certificate_tests"]["cells_below_0_05"] == 0
    for paths in out["files"].values():
        for p in paths:
            assert Path(p).exists() and Path(p).stat().st_size > 0
