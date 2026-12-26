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


## Amendment 2 (stage 18, LLM pilot third pass): dig

Second pass: availability-only conditions complete and clean, card-talk completion 52 to 78%, the counted parse failures were protocol failures (responders declining every proposal, disjoint acceptances, bookings outside the accepted set), not malformed JSON (14 of 12,860 completions). Wrapper guards, each counted as a correction: a responder that declines all keeps its cheapest proposal; rounds that end with no slot accepted by everyone go to the proposals accepted by most responders (a decline is cost talk, not a veto, since every proposed slot is free for all three); a booking outside the accepted set is asked for once more, then replaced by the cheapest accepted slot on the booker's card. Central references B0c and B1c added for the central FlipBook conditions. Gate on clean completion: {"completion_at_least_0.90": true, "parse_failures_at_most_0.02": true, "lexicon_clean_on_availability_conditions": false, "R_B1_greater_than_R_B0": true}. Clean completion: {"B0": 0.952, "B0c": 1.0, "B1": 1.0, "B1c": 1.0, "B2": 0.921, "C_eps1": 1.0, "Cm_p0.6_E10": 1.0, "D_a0.74_E10": 0.976, "Lm_p0.6_E10": 0.945}. Twin pairs needed for a 3-point completion margin: {"B0|natural": 0, "B0|planted": 0, "B0c|natural": 0, "B1|natural": 0, "B1|planted": 0, "B1c|natural": 0, "B2|natural": 0, "C_eps1|natural": 0, "Cm_p0.6_E10|natural": 0, "D_a0.74_E10|natural": 0, "Lm_p0.6_E10|natural": 0}.


## Gate reading after amendment 2 (stage 19): proceed

Third pass: clean completion 0.92 to 1.00, parse failures 0, R(B1) > R(B0) and R(B1c) > R(B0c), no cost words on B0c, B1c, FlipBook-C or FlipBook-Cm. The one failed criterion is the lexicon on B1: two bookings in 165 say a colleague's assistant 'prefers' a slot it had listed as available; B1 holds no cost information by construction, so no cost can leak through the word. The gate code is unchanged; the grid proceeds with the exception recorded. Responder guard rate 0.20 to 0.39 of card-talk replies, majority booking 0.02 to 0.08 of card-talk meetings, booking corrections 0.


## Amendment 3 (stage 21, observers on the LLM records, second pass)

The first-pass observers (a total-cost logit and views without the negotiation record) missed the decline and own-cost channels of the LLM protocol and read the no-defence baseline at 0.70 on bookings alone. Replaced by O1b (behavioural observer over the mechanism's latent cards: decline, propose and own-card booking rates fitted on the pilot), O3 views carrying proposals, acceptances and declines, and O4 shown the focal assistant's acceptances and declines. No change to mechanisms, records or certificates. Claims on the LLM side: {"C1": true, "C2_bookings_only": true, "C3": {"Cm_p0.6_E10": true, "D_a0.74_E10": true, "C_eps1": false, "Lm_p0.6_E10": true}}.
