# Amendments

Dated decisions that change the plan after it was committed. Each entry names the notebook
that triggered it, what was decided and why.

(none yet)


## Operating points (stage 11, scripted grid on development groups)

{"C": "C_eps2", "Cm": "Cm_p0.6_E20", "D": "D_a0.74_E20"}

Rule: largest eps_C and largest p whose exact-observer accuracy on V2 stays at or below 0.75 after 10 weeks on the natural workload; FlipBook-D at a = 0.74, E = 20. Stages from 11 on are kept in notebook 00 at the author's instruction; the scripted side-information comparison for C5 is the exact observer against the learned observer.


## Stage 12 (robustness, the plan's notebook 05)

Active attacker, suite sensitivity, parameter sweeps and the occupancy side table run on the scripted engine; cost-scale sensitivity deferred to the LLM stages (scripted choosers are ordinal). Ceiling checks: {"C1_attacker": {"holds": true, "exceedances": 0}, "C1_sensitivity": {"holds": true, "exceedances": 0}, "C1_sweep": {"holds": true, "exceedances_V2": 0, "exceedances_V4": 0}}


## Amendment 1 (stage 14, LLM pilot): dig

Model Qwen/Qwen2.5-7B-Instruct. Gate: {"completion_at_least_0.90": false, "parse_failures_at_most_0.02": false, "lexicon_clean_on_availability_conditions": false, "R_B1_greater_than_R_B0": false}. Twin pairs needed for a 3-point completion margin: {"B0|natural": 49, "B0|planted": 57, "B1|natural": 25, "B1|planted": 2, "B2|natural": 53, "C_eps1|natural": 21, "Cm_p0.6_E10|natural": 27, "D_a0.74_E10|natural": 27, "Lm_p0.6_E10|natural": 35}.


## Amendment 1 (stage 15, LLM pilot second pass): dig

First pass failed the gate (card-talk completion 29 to 48%, parse failures 2 to 3%, bare 'convenient' flagged). Wrapper changes: calendar exchange before proposals (initiator proposes from the slots free for all three), responders decline only a high slot and never all, 320-token completions with 30-word messages, lexicon keeps graded and negated 'convenient' only. Second pass gate: {"completion_at_least_0.90": false, "parse_failures_at_most_0.02": false, "lexicon_clean_on_availability_conditions": false, "R_B1_greater_than_R_B0": true}. Twin pairs needed for a 3-point completion margin: {"B0|natural": 48, "B0|planted": 29, "B1|natural": 0, "B1|planted": 0, "B2|natural": 18, "C_eps1|natural": 0, "Cm_p0.6_E10|natural": 0, "D_a0.74_E10|natural": 11, "Lm_p0.6_E10|natural": 11}.
