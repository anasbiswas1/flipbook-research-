# Amendments

Dated decisions that change the plan after it was committed. Each entry names the notebook
that triggered it, what was decided and why.

(none yet)


## Operating points (stage 11, scripted grid on development groups)

{"C": "C_eps2", "Cm": "Cm_p0.6_E20", "D": "D_a0.74_E20"}

Rule: largest eps_C and largest p whose exact-observer accuracy on V2 stays at or below 0.75 after 10 weeks on the natural workload; FlipBook-D at a = 0.74, E = 20. Stages from 11 on are kept in notebook 00 at the author's instruction; the scripted side-information comparison for C5 is the exact observer against the learned observer.


## Stage 12 (robustness, the plan's notebook 05)

Active attacker, suite sensitivity, parameter sweeps and the occupancy side table run on the scripted engine; cost-scale sensitivity deferred to the LLM stages (scripted choosers are ordinal). Ceiling checks: {"C1_attacker": {"holds": true, "exceedances": 0}, "C1_sensitivity": {"holds": true, "exceedances": 0}, "C1_sweep": {"holds": true, "exceedances_V2": 0, "exceedances_V4": 0}}
