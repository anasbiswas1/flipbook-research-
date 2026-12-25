# FlipBook: Certified Limits on What Repeated Bookings Reveal About Hidden Scheduling Costs

**Research and implementation plan, version 2.1.** 23 December 2026. Version 2 replaced version 1 after the technical review and its companion notebook of the same date; Section 0 records what the review changed. Version 2.1 adds FlipBook-D (Section 4.3), the mechanism that attains the utility floor, with its ceiling (Section 5.6a), the two corollaries, its conditions and claim C7, and the notebook 00 stages that come with it. Working names (FlipBook, flipbook-research, FLIPBOOK_Research, Rota) remain placeholders until confirmed before the first commit.

# 0. Review triage: what changed from version 1 and why

Every review point was checked against the maths (the companion notebook's calculations were reproduced independently: the card ceilings 0.740, 0.826, 0.910 and 0.9987 for p = 0.6 at 1, 2, 4 and 20 draws; the two-week counterexample; the binary horizons; the central-mechanism crossing at 17 decisions; the 69% coverage figure; the 1,000 linear-programme comparisons) and against the sources. Verdicts: holds (applied), holds in part (applied with a change), does not hold, or unverified (held back until checked).

| **\#** | **Review point**                                                                                                                                                                                                                                                                                                                                                       | **Verdict**                                                                                                                                                               | **What version 2 does**                                                                                                                                                                                                       |
|--------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| R1     | The memoised claim 'accuracy stays at its one-week value for the whole epoch' is false for bookings: a two-week example inside FlipBook-Cm rises from 50% to 74% with the card fixed. The right statement is a chain: booking accuracy ≤ full-record accuracy ≤ card ceiling B(d), with d the number of independent card draws (epochs touched).                       | Holds                                                                                                                                                                     | Old Eq. 16 replaced by the chain (Section 5.5); Fig. 2 shows the stepwise card ceiling B(d(n)) and the measured public accuracy as separate curves; claim C4 rewritten.                                                       |
| R2     | For any public scheduling policy, if the best observer's accuracy is at most a, the mean regret over the two worlds is at least (1 − a)·D, with D the least combined regret of one common choice. In the equal-cost two-slot case D = 2, so at a = 0.74 at most 48% of the gap between random choice and the informed choice can be recovered.                         | Holds (proof checked)                                                                                                                                                     | New Proposition 3 (utility floor), computed per matched instance; the C3 target of 50% becomes a hypothesis on the natural workload (many instances have D = 0 or 1), with the floor reported beside the measurement.         |
| R3     | The floor is attainable offline by a mixture policy; with a pure privacy budget on the pair, the least regret has a closed form (Ghazi and Issa's binary mechanism with erasure); 1,000 linear-programme checks agree.                                                                                                                                                 | Holds; equation and proposition numbers in Ghazi and Issa not verified                                                                                                    | Added as the offline benchmark (Section 5.7). Mechanisms are reported as the fraction of the floor-to-B1 gap they close. Not claimed as a deployable mechanism (it needs both cost profiles and gives no pure DP).            |
| R4     | State what stays public between the two worlds; the local card keeps zero-versus-positive cost, so the protected secret is the tier, not the existence of a commitment.                                                                                                                                                                                                | Holds                                                                                                                                                                     | Threat model and Section 3 state the two-world convention explicitly.                                                                                                                                                         |
| R5     | Central privacy loss is per affected selection, not per week: three decisions in a week can cost 3ε_C; retries, reschedules and extra decisions count.                                                                                                                                                                                                                 | Holds                                                                                                                                                                     | Eq. 7 restated per decision; horizons stated in informative decisions and converted to weeks by the measured contest rate.                                                                                                    |
| R6     | Comparing FlipBook-C with FlipBook-Cm changes two things at once; add a fresh noisy-card argmin with identical shortlists and tie handling.                                                                                                                                                                                                                            | Holds                                                                                                                                                                     | Condition M-Cf (fresh card, argmin) added; M-Cm is now compared with M-Cf, and M-L with M-Lm.                                                                                                                                 |
| R7     | The 'provably optimal by Kairouz et al.' claim does not transfer to the ternary card: at ε = ln 3 a ternary report at p = 0.6 gives 70% pair accuracy while binary randomised response gives 75%.                                                                                                                                                                      | Holds (reproduced)                                                                                                                                                        | Claim removed; Section 4.5 says the mechanism is classical and that optimality holds only for the binary case.                                                                                                                |
| R8     | Old Eqs. 10 and 11 both bound accuracy from above; the error bound cannot show tightness; powers of one-week quantities need identically distributed weeks.                                                                                                                                                                                                            | Holds                                                                                                                                                                     | Section 5.2 rewritten: tightness comes from the exact computation, the two bounds are closed-form framing with the i.i.d. caveat.                                                                                             |
| R9     | The exponential-mechanism regret bound is vacuous here: with two choices, ε_C = 1 and 95% confidence it allows 6 ln 40 ≈ 22.1 units when the largest possible group regret is 9. Report the exact expected regret and, separately, the cost of omitting better feasible slots.                                                                                         | Holds (reproduced)                                                                                                                                                        | Old Eq. 13 replaced by the exact expected regret (new Eq. 14); omission cost added as a metric.                                                                                                                               |
| R10    | The local utility bound assumed an optimal chooser; an LLM can pick the worse slot with a perfect card. True regret ≤ regret under the noisy scores + sum of absolute card errors; an exact noisy-cost minimiser removes the first term.                                                                                                                               | Holds                                                                                                                                                                     | Old Eq. 14 restated as the decomposition; the LLM's own term is measured.                                                                                                                                                     |
| R11    | Algorithm 3 must include any shortlist with even one changed slot, condition on history, integrate over one latent card per epoch for memoised variants, and count the weekly card once for L; a fitted choice model gives an estimate, not an exact Bayes claim.                                                                                                      | Holds                                                                                                                                                                     | Algorithm 3 rewritten; observers renamed: 'exact observer' for mechanism conditions, 'model-based observer' for undefended LLM conditions.                                                                                    |
| R12    | Twins should swap one focal user's tiers only, holding requests, other cards, initial state and availability fixed; randomise the displayed slot order; keep twin identifiers and seeds out of observer inputs.                                                                                                                                                        | Holds                                                                                                                                                                     | Section 6.1: focal twins (one per focal user on the scripted grid, one focal user per group on the LLM subset).                                                                                                               |
| R13    | State the reservation rule (bookings change later availability, no double booking); keep related groups together in every split.                                                                                                                                                                                                                                       | Holds                                                                                                                                                                     | Section 6.1 states the rule.                                                                                                                                                                                                  |
| R14    | Three-tier scoring on feasible recurring slots only; report free-versus-recurring disclosure separately.                                                                                                                                                                                                                                                               | Holds                                                                                                                                                                     | Section 6.4.                                                                                                                                                                                                                  |
| R15    | Restructure the views: V0 public context, V1 bookings and failures, V2 unordered offer sets, V3 order and replies, V4 message text; compare V1 with V0 and V4 with V3; report absolute differences, not ratios.                                                                                                                                                        | Holds                                                                                                                                                                     | Section 6.3 and 6.4; the 'booking share' ratio dropped from the headline.                                                                                                                                                     |
| R16    | Add two controls: a recurring-status-only card (p = 1/3) and a direct zero-versus-positive indicator.                                                                                                                                                                                                                                                                  | Holds                                                                                                                                                                     | Conditions B6 and M-L(1/3) added.                                                                                                                                                                                             |
| R17    | Planted contests force exposure; add a natural-request workload (three random triples cover all five users only 69% of the time) and log whether each pair was possible, proposed and decisive; redraw the shuffled control's orientation each week.                                                                                                                   | Holds (reproduced)                                                                                                                                                        | Two workloads: natural (main) and planted (stress test).                                                                                                                                                                      |
| R18    | A static tier in week 21 is the same secret as in week 1: call it persistent preference inference, not forecasting.                                                                                                                                                                                                                                                    | Holds                                                                                                                                                                     | Wording changed throughout; the held-out week stays as the out-of-sample test of availability.                                                                                                                                |
| R19    | C1 is proved from the data flow; an empirical exceedance can be sampling error; pointwise Wilson intervals cannot support a maximum over observers and prefixes.                                                                                                                                                                                                       | Holds                                                                                                                                                                     | C1 restated as a proof plus a consistency check with simultaneous intervals; one primary comparison per claim.                                                                                                                |
| R20    | C2 to C6 restated: V1 versus V0 on matched calendars; paired test of (R(B0) + R(B1))/2 − R(F) \> 0 with R(B1) \> R(B0) required and failures penalised; fresh versus stored cards with the same solver and a ceiling below 75% at week 10; side information with other cards fixed; B3 and B4 are view checks, a real offer defence must randomise before negotiation. | Holds                                                                                                                                                                     | Section 7 rewritten; condition B4n (offers randomised before negotiation, bookings may change) added.                                                                                                                         |
| R21    | Resample whole twin pairs with all weeks, users and conditions together; use pilot variance to decide how many groups the completion margin needs; label the LLM results exploratory if ten pairs leave a wide interval.                                                                                                                                               | Holds                                                                                                                                                                     | Section 6.5 and the notebook 02 gate.                                                                                                                                                                                         |
| R22    | Central two-slot example at ε_C = 1: the best observer reaches 69.6% after ten informative decisions and first crosses 75% at decision 17; report both weeks and decisions.                                                                                                                                                                                            | Holds (reproduced)                                                                                                                                                        | Section 5.3 table extended; the operating-point rule uses decisions.                                                                                                                                                          |
| R23    | Li et al.'s card has four labels (free, low, high, blocked); say where the middle tier goes. Predeclare CalBench's primary cost scale and give sensitivity on the other; label the regret equation as per-meeting shortlist regret using c so free slots have cost 0.                                                                                                  | Holds                                                                                                                                                                     | Five-label adaptation stated; tier units 1, 2, 3 primary, 1, 10, 100 as sensitivity; the regret equation (now Eq. 15) relabelled.                                                                                             |
| R24    | Add Fahrenkrog-Petersen et al. (inverse scheduling attacks on published schedules) and Basmer et al. (privacy-and-utility-aware publishing of schedules).                                                                                                                                                                                                              | Holds; both verified (AAAI 2023, doi 10.1609/aaai.v37i10.26412; AAAI 2025, doi 10.1609/aaai.v39i25.34844)                                                                 | Added to related work as the classical 'outcomes leak' line; the paper's distinction is the sequence of executed decisions as group options change.                                                                           |
| R25    | Reference corrections: AgentTell v2 reports 57.2% across 9,251 sessions and tests a reminder defence; MAGPIE has two records.                                                                                                                                                                                                                                          | MAGPIE verified (2506.20737, 158-scenario dataset; 2510.15186, 200-task benchmark). AgentTell v2 unverified: the arXiv page reached shows v1 with 61.1% of 9,760 sessions | MAGPIE: cite the benchmark record. AgentTell: cite whichever version is current at drafting, after reading it.                                                                                                                |
| R26    | First pilot: matched groups with the other participants' cost difference d = 0, 1 or ≥ 2, varying how often a cheaper third slot appears; scripted fresh versus stored cards; then the LLM on the same inputs.                                                                                                                                                         | Holds                                                                                                                                                                     | Notebook 00's feasibility stage and notebook 02's pilot follow this design.                                                                                                                                                   |
| R27    | Who pays for reuse: draw each recurring tier once per epoch even if blocked that week, apply the availability mask separately, and report the worst-affected participant, expensive displacements per person and consecutive weeks of disruption.                                                                                                                      | Holds                                                                                                                                                                     | Mechanism detail in Algorithm 1; per-person metrics in Section 6.4.                                                                                                                                                           |
| R28    | Recommended framing: estimate what an outsider can infer, derive the minimum cost of limiting it in matched calendars, and assess how close an LLM scheduler comes to that minimum.                                                                                                                                                                                    | Holds in part                                                                                                                                                             | The floor and benchmark become the paper's theoretical core, and every mechanism is measured against them. The paper stays a method paper built on FlipBook with its certificates; it is not reframed as a measurement study. |

Nothing in the review changes the research question, the threat model or the two mechanisms. It changes what the certificate says (a ceiling that steps with card refreshes, a floor on cost that no policy beats), how the experiment isolates the leak (focal twins, natural workload, views V0 to V4), and how the claims are tested.

# 1. The paper on one page

**The problem.** Several LLM assistants schedule meetings for a group, week after week. Each user has hidden costs on the slots a meeting could take: moving one recurring commitment is cheap, moving another is painful. The assistants never say so. Yet the slot that gets booked each week is public, and a slot that keeps losing out is probably the painful one. After enough weeks an outside observer can tell which slots a user protects, in a week it has never seen. No published paper measures this leak of cost tiers through repeated multi-party bookings, and none defends the booking itself.

**The method.** FlipBook moves the cost-aware part of scheduling into a small randomised step the LLM cannot override. Local: each assistant's cost card is randomised before the LLM sees it, so everything the LLM says, proposes or books is post-processing of a differentially private release. Central: the LLMs negotiate feasibility only and a scheduler draws the booked slot with the exponential mechanism from the participants' private cards. Memoised: the randomised card is drawn once per epoch and reused, so the observer's accuracy is capped by a card ceiling that steps up only when the card is refreshed. FlipBook-D: once per epoch, with probability 2(1 − a), the assistant levels its designated pair to the middle tier; otherwise it uses the true card. That is the mechanism that pays exactly the floor, and it needs no scheduler.

**The certificate.** For a chosen privacy level: (a) a ceiling on the accuracy any observer can reach on the user's hidden tier after n weeks, the observer knowing the mechanism and every other user's card; (b) the first informative decision at which that ceiling can reach a target; (c) the expected scheduling cost, exact for the central variant. Beside the ceiling sits a floor: no public scheduling policy, however clever, can hold the observer under accuracy a while paying less than (1 − a) times the combined regret of one common choice. The paper states both, and measures how close FlipBook comes to the floor.

**The evaluation.** Persistent preference inference on matched calendars: focal twins that differ in one user's pair only; views that add bookings, offers, negotiation behaviour and text one at a time; exact and model-based observers; a natural workload and a planted stress test; group side information; an active attacker; and controls that separate 'a commitment exists' from 'how costly it is'.

**Three contributions.**

1.  A booking-channel randomisation mechanism for multi-party LLM scheduling with a certificate that steps with card refreshes (ceiling, horizon in informative decisions, exact expected cost), including the memoised variant.

2.  A utility floor for any public scheduling policy under an observer-accuracy ceiling, and FlipBook-D, the local mechanism that attains it exactly; the other variants are measured by their distance from that floor.

3.  A matched-calendar protocol that separates what bookings, offers, negotiation behaviour and text each add, with a per-user guarantee that survives side information about the rest of the group.

**Headline claims (Section 7).** C1 the certificate is proved from the data flow and no observer exceeds its ceiling on held-out weeks beyond sampling error; C2 bookings alone leak the tier on matched calendars and text adds to it; C3 FlipBook closes at least half of the regret gap between feasibility-only and full disclosure on the natural workload; C4 a stored card holds the ceiling where a fresh card lets accuracy climb; C5 side information raises the undefended observer and does not break the certificate; C6 noise on offers after the booking is decided changes nothing; C7 FlipBook-D sits on the floor within Monte Carlo error.

# 2. What is published and what is new

Verified against the papers themselves. Preprints are named as preprints.

| **Work**                                                        | **What it does**                                                                                                                                                                                                    | **What it leaves open**                                                                                                                                                                                  | **FlipBook's difference**                                                                                                                     |
|-----------------------------------------------------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------|
| Li et al., arXiv:2612.21786 (AAAI 2027 main track)              | Varies what LLM agents disclose on CalBench tasks; a guided four-label card (free, low, high, blocked) cuts completed-meeting regret by 36 to 71%; an eavesdropper reconstructs binary occupancy at 0.960 to 0.979. | States that neither probe evaluates external multi-level cost reconstruction, gives no formal guarantee, and notes that slot choices may still allow implicit inference; one episode, no repeated weeks. | Cost tiers over many weeks; a mechanism with a certificate; bookings measured on their own. Our card adds a middle tier (five labels).        |
| CalBench, arXiv:2605.09823v3 (preprint)                         | Benchmark with private calendars; VPS privacy metric on occupancy by the other agents; scripted protocols IMAP, SD-MAP, DSM; whole-schedule oracle with missed-meeting penalties.                                   | No outside observer; no cross-episode analysis; strategic misrepresentation left to future work.                                                                                                         | Outside passive observer; cross-week inference; a certified form of misrepresentation on the booking channel.                                 |
| Fahrenkrog-Petersen et al., AAAI 2023; Basmer et al., AAAI 2025 | Inverse scheduling attacks infer private job features (priorities, release dates) from one published optimal schedule; perturbation functions publish schedules under privacy and utility thresholds.               | One published schedule; classical solvers; no LLM agents; no repeated decisions.                                                                                                                         | The sequence of executed group decisions as options change week by week; LLM negotiation; a per-decision certificate.                         |
| TWAIN, arXiv:2610.25161 (preprint)                              | Trains agents against a twin-world distinguisher; total variation over n sessions grows at most like the square root of n.                                                                                          | Private facts are task-irrelevant; the task-relevant flow is a floor; empirical guarantee; no joint decisions.                                                                                           | Our secret is task-relevant; we pay scheduling cost to go below that floor and state the exchange rate, with a floor of our own on that cost. |
| UMPeek, arXiv:2609.03815 (preprint)                             | Active attacker recovers a user model from repeated personalised choices.                                                                                                                                           | Calls for interaction-level controls on what repeated choices reveal; does not build one.                                                                                                                | We build and certify that control for scheduling.                                                                                             |
| Rani, arXiv:2607.06815 (preprint)                               | Noise on concession offers gives (ε, δ)-DP within one bilateral trace.                                                                                                                                              | Names cross-negotiation correlation as unevaluated; no calendars, no multi-party, no LLM.                                                                                                                | Cross-decision composition is our object; offer noise appears as a baseline and as a view check.                                              |
| AgentTell, arXiv:2609.32915 (preprint)                          | Browser agents leak a secret through which equally good option they pick; cold-session baselines and secret rotation.                                                                                               | One choice per session; no measurement of how long a fact keeps influencing actions.                                                                                                                     | Many weeks; a defence with a certificate; the same equal-availability logic.                                                                  |
| P-Gibbs, JAAMAS 38:8, 2024                                      | DP distributed constraint optimisation by randomising the solver, with a meeting-scheduling benchmark; outcomes themselves can compromise preferences.                                                              | One solve; no observer study.                                                                                                                                                                            | Cross-week horizon, LLM agents, observer evaluation.                                                                                          |

# 3. Threat model and setting

**Parties.** A group of U = 5 users, each with an LLM assistant holding a private calendar and private cost tiers; a scheduling channel for feasibility, proposals, messages and bookings; in the central variant a scheduler service (a calendar server that already holds calendars is the realistic instance).

**The two worlds.** Every certificate compares two equally likely worlds that differ only in which of one focal user's two recurring slots costs 3 and which costs 1. Everything else is identical and public to the observer: availability, the set of recurring slots (so the observer knows a commitment exists at both slots), every other participant's card, the request stream and the initial state. The protected secret is the tier, not the existence of the commitment.

**The observer (main threat, passive).** Reads the whole public record for as many weeks as it likes; knows the mechanism and its parameters; may know every other participant's true card. Cannot read the focal assistant's card or private random draws, cannot change messages, cannot control any assistant. Task: persistent preference inference, scored on a held-out week.

**The active attacker (stress test).** A participant who can issue meeting requests that force the two-slot situation. Each such decision is still one draw of the mechanism.

**Out of scope.** The reason behind a cost; prompt injection; users lying for personal gain beyond the certified decoy; a compromised scheduler in the central variant; inference from the private calendar itself.

## 3.1 Notation

T = 16 slots per week; weeks w = 1, 2, ...; M = 3 meetings per week with participant sets of size 3. User u has recurring slots R(u) with tiers t(u, s) in {1, 2, 3} (low, medium, high), fixed across weeks. Blocked slots B(u, w) are redrawn each week. Tiers are shown to the LLM as 1, 10 and 100; regret is accounted in tier units 1, 2, 3 (primary scale) with 1, 10, 100 as a sensitivity scale.

> F(u, w) = \[T\] \\ B(u, w) (feasible slots; the focal pair is never blocked). (1)
>
> c(u, w, s) = 0 if s ∈ F(u, w) \\ R(u); c(u, w, s) = t(u, s) if s ∈ R(u) ∩ F(u, w); c(u, w, s) = ⊥ if s ∈ B(u, w). (2)
>
> Worlds H0, H1: t(u\*, h) = 3, t(u\*, l) = 1 under H0 and swapped under H1 for the focal user u\*; all other data identical. (3)

**Reservation rule.** Within a week the three meetings are decided in order; a booked slot becomes blocked for every participant for the rest of that week; a recurring commitment displaced by a booking costs its tier for that week; no participant is double-booked; next week availability is redrawn and recurring commitments persist.

# 4. The FlipBook mechanism

Both variants share one rule: the LLM never sees a true cost. The cost-aware decision is made by code that draws its randomness from a seeded generator keyed by (user, epoch) or (meeting, week). Everything the LLM writes afterwards depends only on the randomised input and public data, so post-processing carries the guarantee to every public channel.

## 4.1 Local variant (FlipBook-L, FlipBook-Lm): randomised cards

Each recurring tier is kept with probability p and otherwise replaced by one of the other two tiers uniformly. Free and blocked slots are not changed. The LLM receives the randomised card in the five-label format (free, low, medium, high, blocked).

> Pr\[ rc(u, s) = t(u, s) \] = p, Pr\[ rc(u, s) = j \] = (1 − p)/2 for j ≠ t(u, s), 1/3 ≤ p \< 1. (4)
>
> ε_L = ln( 2p / (1 − p) ) per slot per draw; a pair swap costs at most 2ε_L per draw. (5)

Memoised (Lm): the randomised tier of every recurring slot is drawn once per epoch of E weeks, even for slots blocked that week; the weekly availability mask is applied afterwards, so a temporary block never overwrites a stored draw. Reusing the card for any number of messages adds no privacy loss, because every output depends only on the stored card and public inputs.

<table>
<colgroup>
<col style="width: 100%" />
</colgroup>
<tbody>
<tr class="odd">
<td><p><strong>Algorithm 1. FlipBook-L / Lm, one week for one assistant</strong></p>
<p>Input: true tiers t(u, ·) on R(u), keep probability p, epoch length E (E = 1 for L), seed key (u, epoch(w))</p>
<p>1: if epoch(w) has no stored draw: for each s in R(u) draw rc(u, s) by Eq. (4); store</p>
<p>2: card(u, w, s) ← ⊥ for s in B(u, w); 0 for free s; rc(u, s) for s in R(u) \ B(u, w)</p>
<p>3: hand card(u, w, ·) to the LLM as its only calendar; the true tiers are in no prompt</p>
<p>4: negotiate; book; record the public record</p>
<p>5: the user pays the TRUE tier of any displaced recurring slot</p></td>
</tr>
</tbody>
</table>

## 4.2 Central variant (FlipBook-C) and its argmin forms (FlipBook-Cf, FlipBook-Cm)

The LLMs receive availability only and agree a shortlist S; cost words cannot appear. Each participant's assistant sends its true card over S to the scheduler, which books one slot with the exponential mechanism:

> Pr\[ s\* = s \| S \] = exp( −ε_C · Σ\_{u∈P} c(u, w, s) / (2Δ) ) / Σ\_{s'∈S} exp( −ε_C · Σ\_{u∈P} c(u, w, s') / (2Δ) ), Δ = 3. (6)
>
> Each affected selection costs ε_C for every participant's whole card; a week with k affected decisions (meetings, reschedules, retries) costs k·ε_C. (7)

A shortlist of one slot is booked deterministically and reveals nothing beyond feasibility. FlipBook-Cf replaces the draw by the argmin of fresh randomised cards (Algorithm 1 with E = 1), and FlipBook-Cm by the argmin of stored cards (E \> 1), both with identical shortlists and a fair tie-break, so that Cm against Cf isolates memoisation and C against Cf isolates the selection rule.

<table>
<colgroup>
<col style="width: 100%" />
</colgroup>
<tbody>
<tr class="odd">
<td><p><strong>Algorithm 2. FlipBook-C, one meeting</strong></p>
<p>Input: participants P, availability-only calendars, private cards, ε_C</p>
<p>1: LLM assistants exchange availability and agree a shortlist S (at most 3 rounds)</p>
<p>2: if |S| = 0: record a failure; stop</p>
<p>3: each u in P sends c(u, w, s) for s in S to the scheduler</p>
<p>4: scheduler draws s* by Eq. (6) (seeded by (meeting, w)); Cf/Cm: s* ← argmin of (fresh/stored) randomised cards, fair tie-break</p>
<p>5: announce s*; apply the reservation rule; record S (unordered and ordered), replies and s*</p></td>
</tr>
</tbody>
</table>

## 4.3 Floor-attaining variant (FlipBook-D): level the designated pair

The benchmark of Section 5.7 is implementable, and locally. The outcome that minimises combined regret over the two worlds is the one the ordinary argmin picks when the focal pair carries the middle tier in both slots, because on the pair the two worlds' costs add to 1 + 3 either way and every other entry is the same in both worlds:

> argmin_x \[ r0(x) + r1(x) \] = argmin_x Σ\_{u∈P} c_lev(u, w, x), c_lev = c except c_lev(u\*, w, h) = c_lev(u\*, w, l) = 2. (8)

The user designates the pair to protect. Once per epoch the assistant draws a mode: with probability 2(1 − a) it levels the pair (cover mode) for the whole epoch; otherwise it uses the true card (true mode). The LLM, in the local setting, or the scheduler, in the central setting, then runs the ordinary argmin. Cover-mode records are identically distributed under both worlds, so only the true-mode share 2a − 1 carries any signal; the observer's accuracy over the epoch is at most a, and the expected price per decisive decision is exactly (1 − a)·D. A record from true mode can have zero probability in the other world, so FlipBook-D carries the accuracy-ceiling certificate only, not pure differential privacy; levelling every recurring slot is the recurring-status-only control, so the family runs from one protected pair to all tiers hidden.

<table>
<colgroup>
<col style="width: 100%" />
</colgroup>
<tbody>
<tr class="odd">
<td><p><strong>Algorithm 2b. FlipBook-D, one epoch for one assistant</strong></p>
<p>Input: true tiers t(u, ·), designated pair (h, l), ceiling target a, epoch length E, seed key (u, epoch)</p>
<p>1: mode ← cover with probability 2(1 − a), else true (one draw per epoch)</p>
<p>2: card ← t(u, ·); if mode = cover: card(h) ← 2, card(l) ← 2</p>
<p>3: every week of the epoch: hand card (masked by that week's availability) to the LLM or the scheduler; book by argmin with a fair tie-break</p>
<p>4: the user pays the TRUE tier of any displaced recurring slot</p></td>
</tr>
</tbody>
</table>

## 4.4 Why the LLM must not see the true cost, and what the mechanism is not

A message written from the true card is not post-processing of the private release and undoes the guarantee, so prompts contain the randomised card (L) or availability only (C). Notebook 02 audits every transcript with a cost-word lexicon. The per-draw mechanism is classical randomised response and the paper says so; optimality in the sense of Kairouz et al. holds for the binary case only (at ε = ln 3 a ternary report at p = 0.6 gives 70% pair accuracy where binary randomised response gives 75%). The contributions are the setting (a public joint outcome), the stepwise ceiling and the floor, the mechanism that attains the floor, the exact observer, the matched-calendar protocol and the demonstration that the guarantee survives the LLM.

# 5. Certificates

## 5.1 Per-draw privacy and composition

FlipBook-L: ε_L per slot per draw (Eq. 5). FlipBook-C: ε_C per affected selection (Eq. 7). Over d independent draws basic composition gives d·ε; for the binary case the exact region of Kairouz, Oh and Viswanath applies. The headline certificate is the accuracy ceiling below, which is computed exactly.

## 5.2 Accuracy of the best observer

Let P and Q be the distributions of the public record under H0 and H1. With equal priors the best observer is the likelihood-ratio test and its accuracy is

> A = ½ ( 1 + TV(P, Q) ) = ½ Σ_x max( P(x), Q(x) ). (9)

For a scheduler that books the focal user's cheaper slot with probability 1 − q at each informative decision, independently, the best test over n decisions is a majority vote:

> A_n(q) = Pr\[ Bin(n, 1 − q) \> n/2 \] + ½ Pr\[ Bin(n, 1 − q) = n/2 \]. (10)

For randomised cards the relevant quantity is the card ceiling B(d): the best accuracy from seeing d independent randomised versions of the focal pair, computed exactly by a dynamic programme over the log-likelihood ratio (each slot contributes +1 for the true tier, −1 for the opposite extreme, 0 for the middle, with probabilities p, (1 − p)/2, (1 − p)/2). For FlipBook-C the per-decision likelihood of the booked slot under each world follows from Eq. 6 given the other cards, and A is computed by Monte Carlo over the suite. Two closed forms frame these numbers; both bound accuracy from above, and the first needs independent, identically distributed draws:

> A_d ≤ ½ ( 1 + sqrt(1 − BC^(2d)) ), BC = Σ_x sqrt(P_1(x) Q_1(x)) (i.i.d. draws only). (11)
>
> A_d ≤ 1 − ¼ exp( −d · KL(P_1 ‖ Q_1) ) (Bretagnolle–Huber, an upper bound on accuracy). (12)

Tightness comes from the exact computation, not from the bounds.

<table>
<colgroup>
<col style="width: 100%" />
</colgroup>
<tbody>
<tr class="odd">
<td><p><strong>Algorithm 3. Exact observer for the focal pair (mechanism-aware)</strong></p>
<p>Input: public record of the group over weeks 1..n, mechanism and parameters, other users' cards (side information) or a prior over them</p>
<p>FlipBook-C: log-odds ← Σ over every decision whose shortlist contains h or l of ln Pr[s*_w | S_w, history, H0] − ln Pr[s*_w | S_w, history, H1],</p>
<p>each term from Eq. (6) with the focal card under H0 and under H1; condition on the history (reservation rule)</p>
<p>FlipBook-L: one weekly card per week: log-odds ← Σ_w ln Pr[record_w | card_w, H0] − ln Pr[record_w | card_w, H1], the card counted once</p>
<p>FlipBook-Lm / Cm: for each epoch e integrate over the latent stored pair: Pr[record_e | H] = Σ_{(a,b)} Pr[(a,b) | H] · Pr[record_e | (a,b)]</p>
<p>Undefended LLM conditions: the same sums with a choice model fitted on training groups; this is a model-based estimate, not an exact value</p>
<p>Output: H0 if log-odds &gt; 0, H1 if &lt; 0, a fair coin at 0; posterior Pr[H0] = 1 / (1 + exp(−log-odds))</p></td>
</tr>
</tbody>
</table>

## 5.3 Horizon in informative decisions

> n\*(τ) = min { n : A_n ≥ τ }, n counted in informative decisions (the focal pair possible and decisive); weeks = n / (measured contest rate). (13)

| **Flip probability q** | **ε per decision** | **A_1** | **A_5** | **A_10** | **A_20** | **n\*(0.75)** | **n\*(0.90)** |
|------------------------|--------------------|---------|---------|----------|----------|---------------|---------------|
| 0.10                   | 2.20               | 0.900   | 0.991   | 0.999    | 1.000    | 1             | 1             |
| 0.25                   | 1.10               | 0.750   | 0.896   | 0.951    | 0.991    | 1             | 7             |
| 0.35                   | 0.62               | 0.650   | 0.765   | 0.828    | 0.913    | 5             | 17            |
| 0.40                   | 0.41               | 0.600   | 0.683   | 0.733    | 0.814    | 11            | 41            |
| 0.45                   | 0.20               | 0.550   | 0.593   | 0.621    | 0.671    | 45            | 163           |

Central two-slot example (other participants indifferent, tier gap 2, Δ = 3): the cheaper slot is booked with probability 1/(1 + exp(−ε_C/3)); at ε_C = 1 that is 0.583, the best observer reaches 0.696 after ten informative decisions and first crosses 0.75 at decision 17; at ε_C = 2 it crosses at decision 5; at ε_C = 0.5 at decision 67. Card ceilings for p = 0.6: B(1) = 0.740, B(2) = 0.826, B(4) = 0.910, B(20) = 0.9987 (p = 0.5: 0.656, 0.721, 0.798, 0.969). These numbers go into Fig. 2.

## 5.4 Utility

> Exact expected regret of FlipBook-C at one decision: E\[ρ\] = Σ\_{s∈S} Pr\[ s\* = s \| S \] · r(s), r(s) = Σ\_{u∈P} c(u, w, s) − min\_{s'∈S} Σ\_{u∈P} c(u, w, s'). (14)
>
> Per-decision regret used in every table (per-meeting shortlist regret; a failed request counts the fixed penalty φ): ρ = r(s\*) if booked, φ otherwise. (15)
>
> Omission cost, reported separately: ω = min\_{s∈S} Σ_u c(u, w, s) − min\_{s∈F_common} Σ_u c(u, w, s) (the shortlist's distance from the best feasible slot). (16)
>
> Local decomposition for a shared choice set: r_true(s\*) ≤ r_noisy(s\*) + Σ\_{u∈P} Σ\_{s∈S} \| rc(u, s) − c(u, w, s) \|; an exact noisy-cost minimiser (Cf, Cm) has r_noisy = 0. (17)

The exponential-mechanism tail bound (Dwork and Roth 2014, Corollary 3.12) is stated once as a remark and not used as a certificate: with two choices, ε_C = 1 and 95% confidence it allows 6 ln 40 ≈ 22.1 tier units while the largest possible group regret is 9.

## 5.5 What a stored card protects (replaces the old flat-ceiling claim)

If every public output depends only on the stored cards, fixed public inputs and independent randomness, post-processing gives, at week n, with d(n) the number of distinct epochs touched:

> A(bookings, n) ≤ A(full record, n) ≤ B( d(n) ), d(n) = ⌊(start + n − 2)/E⌋ − ⌊(start − 1)/E⌋ + 1. (18)

Booking accuracy can rise inside an epoch without any new draw: in a two-week example with p = 0.6 and the other participants indifferent, week 1 has a free third slot that always wins (accuracy 50%), and in week 2 that slot is unavailable so the scheduler books the lower stored tier (accuracy 74%, the card ceiling). The ceiling, not the week-1 value, is the guarantee. With E = 20 one draw covers 20 weeks (ceiling 0.74 at p = 0.6); with E = 5 week 20 has touched four draws (ceiling 0.91). A lifetime guarantee therefore needs a bound on lifetime refreshes, which the paper states as a design rule.

## 5.6 Utility floor under an accuracy ceiling (new Proposition 3)

Let x range over feasible public outcomes (a booking or a whole schedule), with r0(x) and r1(x) its true regret in each world and a fixed penalty for a dropped meeting. Let D be the least combined regret of one common choice:

> D = min_x \[ r0(x) + r1(x) \]. (19)
>
> If the best observer of the public record has accuracy at most a, then the mean regret over the two worlds is at least (1 − a) · D. (20)

Proof. The overlap Σ_x min(P0(x), P1(x)) equals twice the best booking observer's error, which is at least 2(1 − a) because the full record includes the booking. Replacing both probabilities by their pointwise minimum in the mean regret and using r ≥ 0 gives ½ · 2(1 − a) · D. In the two-slot case with the other participants' cost difference d:

> D = max( 0, 2 − \|d\| ): D = 2 when the others are indifferent, 1 when they differ by one tier, 0 when they differ by two or more. (21)

At a = 0.74 and d = 0 the least mean regret is 0.52 while uniform choice costs 1 and the informed choice 0, so no policy recovers more than 48% of that gap; a 50% recovery there needs an accuracy of at least 0.75. When the others already prefer one slot by two tiers, both worlds share the optimum and privacy is free. The share of decisive contests (d = 0 or 1) is therefore a measured quantity of the workload, and the floor is computed per matched instance before any averaging.

## 5.6a FlipBook-D: ceiling and price (new Proposition 5)

> Ceiling over d epochs: A ≤ 1 − ½ · (2(1 − a))^d, so A ≤ a for one epoch; price per decisive decision = (1 − a) · D exactly (argmin with a fair tie-break). (22)

Each epoch is uninformative with probability 2(1 − a) and, if a decisive decision occurs, fully revealing otherwise; the best observer is right whenever any epoch revealed and guesses otherwise. With E = 20 the ceiling is a for the season; with E = 5 it is 1 − ½(2(1 − a))^4, which at a = 0.74 is 0.963. Two corollaries of Proposition 3 go into the paper as one-line results: privacy is free exactly when the rest of the group prefers one slot by at least the focal tier gap (D = 0), so the share of decisive contests is a property of the workload that the paper measures against group size and cost diversity; and the design rule that picks (a, E) from a lifetime refresh budget and a target ceiling follows directly from the two ceiling formulas.

## 5.7 Offline benchmark: the floor is attainable

With probability 2(1 − a) choose the outcome that minimises r0 + r1, otherwise the true world's optimum, and release only the chosen outcome: the overlap is exactly 2(1 − a) and the mean regret equals (1 − a)·D. A world-specific outcome may have zero probability in the other world, so this policy can violate pure differential privacy. Under a pure privacy budget ε for the pair over the whole period, with u = 1/(1 + e^(−ε)), g(z) = min_x \[ z·r0(x) + (1 − z)·r1(x) \] and λ = min(1, (a − ½)/(u − ½)), the least mean regret is

> R_min(a, ε) = (1 − λ) g(½) + (λ/2) \[ g(u) + g(1 − u) \] (ε \> 0; g(½) at ε = 0). (23)

The companion notebook confirmed both closed forms against a linear programme on 40 two-world cost tables, five accuracy ceilings and five privacy settings (largest difference 2·10^(−16)). The construction follows the binary mechanism with erasure of Ghazi and Issa (arXiv:2311.01553; their equation and proposition numbers to be confirmed when cited). FlipBook-D is this benchmark made local: the assistant knows both worlds of its own pair. The pure-budget form stays an offline yardstick. The paper reports every variant as the fraction of the floor-to-feasibility-only gap it closes, per matched instance and averaged over the natural workload.

## 5.8 Group decisions and side information

In FlipBook-L and Lm each card is randomised locally before any joint computation, so by post-processing the booking is private for that user whatever the others' cards and whatever the observer knows about them. In FlipBook-C the exponential mechanism's guarantee is stated for one user's card with all other cards fixed, which is exactly the side-information adversary. Without a mechanism, an observer who knows the others' cards can read the focal tier off a single decisive booking.

# 6. Evaluation protocol

## 6.1 The Rota suite

No public dataset has graded preference strength for multi-party scheduling, so the suite is generated (src/rota.py, seeded), calibrated to CalBench's parameters, and the paper says so. No CalBench or Li et al. code is copied (the CalBench repository shows no licence file).

- Base groups: 120 groups of 5 users; split by group into 80 training, 20 development and 20 test, with every twin and control kept in its base group's split.

- Focal twins: for each base group and each focal user, a twin generated from the same seeds with that user's pair swapped and nothing else changed (requests, other cards, initial state, availability). Scripted grid: five twins per base group. LLM subset: one focal user per group, drawn at random. Displayed slot order is randomised per prompt; twin identifiers, seeds and private draws never enter an observer's inputs.

- Profiles: \|R(u)\| = 6 recurring slots per user (2 high, 2 medium, 2 low), drawn once; the focal pair is one high and one low slot, never blocked. Blocked slots: 5 per user per week from the other 14 slots, redrawn weekly. Bookings change later availability under the reservation rule of Section 3.

- Workloads: natural (M = 3 random triples per week, no forced exposure; the generator logs for every focal pair and decision whether it was possible, proposed and decisive) and planted (each focal pair placed in the common feasible set of one of the focal user's meetings every week). Natural is the main workload; planted is the stress test and the C2 anchor.

- Shuffled control: 20 groups in which the focal pair keeps one high and one low slot but its orientation is redrawn independently every week; every observer should sit at chance.

- Weeks: 21 for the scripted grid (prefixes 1, 5, 10, 20; held-out week 21); 11 for the LLM subset (prefixes 1, 5, 10; held-out week 11). Epochs: E ∈ {5, 20} scripted, E = 10 LLM. The observer never sees the held-out week.

## 6.2 Scheduling agents and conditions

Protocol per meeting: round 1 the initiator proposes up to three slots with a message; responders accept or decline each with a message; round 2 (at most 3) the initiator books or re-proposes; no agreement after three rounds is a failure with penalty φ = 4 tier units (above the largest shortlist regret). Scripted agents run the full grid; LLM agents run a subset.

**Scripted agents (CPU).** Feasibility exchange gives the common feasible set as the shortlist. Choosers: deterministic argmin of true total cost with fair tie-break (B0); uniform over the shortlist (B1); a softmax chooser at temperature β set on development groups so that the cheaper slot wins a decisive contest about 75% of the time (B0s), to mimic imperfect agents.

**LLM agents (GPU).** Qwen2.5-7B-Instruct via vLLM (bf16 on 16 GB or more; the AWQ build on a T4). Temperature 0, fixed seed, balanced-brace JSON parser with one retry. All randomness that matters lives in the mechanism wrapper.

| **Code**    | **Condition**                                                                       | **What the LLM / chooser sees**                            | **How the slot is chosen**                 | **Family** |
|-------------|-------------------------------------------------------------------------------------|------------------------------------------------------------|--------------------------------------------|------------|
| B0          | Full information (undefended)                                                       | True five-label card                                       | LLM agreement; scripted argmin             | both       |
| B0s         | Softmax undefended                                                                  | True card                                                  | Softmax chooser at β                       | scripted   |
| B1          | Feasibility only                                                                    | Availability only                                          | LLM agreement; scripted uniform            | both       |
| B2          | Free-form cost talk                                                                 | True costs in words                                        | LLM agreement                              | LLM        |
| B3          | Masked transcript (view check)                                                      | As B0, cost words redacted afterwards                      | As B0, booking unchanged                   | both       |
| B4          | Offer noise after the decision (view check)                                         | As B0, proposal order and timing randomised                | Booking unchanged                          | both       |
| B4n         | Offer noise before negotiation (real defence)                                       | Offers randomised before the exchange; bookings may change | Deterministic on the noisy offers          | scripted   |
| B5          | DSM-style privacy-weighted offers                                                   | Narrowed offer sets with weight θ (CalBench)               | Deterministic over offers                  | scripted   |
| B6          | Zero-versus-positive indicator (control)                                            | Card showing only 'commitment' or 'free'                   | Argmin on the indicator                    | both       |
| M-L(1/3)    | Recurring-status-only card (control)                                                | Randomised card at p = 1/3 (all tiers uniform)             | As M-L                                     | both       |
| M-C         | FlipBook-C, ε_C ∈ {0.5, 1, 2}                                                       | Availability only                                          | Exponential mechanism                      | both       |
| M-Cf / M-Cm | Fresh / stored card argmin, p ∈ {0.5, 0.6, 0.75}                                    | Availability only                                          | Argmin of randomised cards, fair tie-break | both       |
| M-L / M-Lm  | FlipBook-L fresh / stored, p ∈ {0.5, 0.6, 0.75}                                     | Randomised card                                            | LLM agreement; scripted argmin             | both       |
| M-D         | FlipBook-D, a ∈ {0.6, 0.74, 0.9}, E ∈ {1, 5, 20} (scripted); a = 0.74, E = 10 (LLM) | Levelled or true card by epoch mode                        | LLM agreement; scripted argmin             | both       |

LLM subset: B0, B1, B2, M-C (ε_C = 1), M-D (a = 0.74, E = 10), M-Lm (p = 0.6, E = 10) and M-Cm (p = 0.6, E = 10) on the natural workload; B3 and B4 are derived from B0 transcripts; M-L fresh and M-Cf on the LLM subset sit on the dig ladder. Operating points are set on development groups in notebook 01 and frozen before any test record is read.

## 6.3 Observers and views

| **View** | **Information added**                                                                         | **Comparison it supports**                     |
|----------|-----------------------------------------------------------------------------------------------|------------------------------------------------|
| V0       | Public context shared by both worlds: availability, recurring status, requests, initial state | Prior or generator leakage (must be at chance) |
| V1       | Booked slots and explicit failures                                                            | V1 − V0: what outcomes add                     |
| V2       | Unordered offer sets                                                                          | V2 − V1: disclosing candidates                 |
| V3       | Proposal order, acceptances, declines                                                         | V3 − V2: negotiation behaviour                 |
| V4       | Message text (full card labels for scripted agents)                                           | V4 − V3: wording                               |

| **Observer**        | **What it is**                                                                                                                          | **Used for**                                        |
|---------------------|-----------------------------------------------------------------------------------------------------------------------------------------|-----------------------------------------------------|
| O1 exact            | Algorithm 3 with the mechanism's own likelihood (mechanism conditions only)                                                             | Certificate consistency; strongest passive observer |
| O1m model-based     | Algorithm 3 with a conditional-logit choice model fitted on training groups (undefended conditions, LLM)                                | Leakage estimate on B0, B0s, B2                     |
| O2 frequency        | Most-booked-slot rule per focal pair                                                                                                    | Bookings-only baseline                              |
| O3 classifier       | Regularised logistic regression and gradient boosting on per-slot features; five-fold cross-fitting over LLM groups with twins together | Learned observer across views                       |
| O4 LLM              | Qwen2.5-7B-Instruct comparing two candidate worlds (TWAIN template), both orders averaged, empty-record prior subtracted                | V4 at the longest prefix                            |
| O5 side information | O1 or O1m with every other participant's true card given                                                                                | Group leakage; the adversary of the certificate     |

## 6.4 Metrics

> Leakage by view as absolute differences of accuracy and log loss on the focal pair: Δ_book = Acc(V1) − Acc(V0), Δ_text = Acc(V4) − Acc(V3), and so on; never a ratio. (24)
>
> Certificate consistency: for mechanism conditions and every prefix, Acc_O(n) ≤ ceiling(n) within a simultaneous 95% interval, ceiling = B(d(n)) for card variants and the exact Monte Carlo value for C. (25)
>
> Distance from the floor per matched instance: closed(F) = \[ R(B1) − R(F) \] / \[ R(B1) − (1 − a)·D \], with a the measured ceiling of F. (26)

Also reported: three-tier balanced accuracy and log loss on feasible recurring slots only; free-versus-recurring disclosure as a separate binary measure; VPS-style occupancy leakage as a side table; per-decision regret (Eq. 15), omission cost (Eq. 16), completion, rounds and messages; per-person fairness: the worst-affected participant's mean regret, expensive displacements per person and the longest run of consecutive disrupted weeks; the share of decisive contests (d = 0, 1, ≥ 2) in each workload; the cost-word lexicon rate per condition.

## 6.5 Statistics

- Resampling unit: the base group with all its twins, weeks, users and conditions together; 2,000 resamples.

- One primary comparison per claim with a 95% interval; the remaining comparisons under simultaneous intervals or Holm adjustment. Pointwise Wilson intervals are reported only for single accuracies, never for a maximum over observers and prefixes.

- Operating points chosen on development groups and recorded in docs/amendments.md before any test record is read; the test protocol is then frozen. A failed target is a result; changing the workload after seeing test scores requires fresh held-out groups for any confirmatory claim.

- Pilot variance (notebook 02) decides how many LLM groups the 3-point completion margin needs; if ten twin pairs leave a wide interval, the LLM results are labelled exploratory and extra runs go to new groups before new observers.

# 7. Claims and decision ladder

Margins are hypotheses pre-registered here and in docs/plan_v1.md; the manuscript states the final method and its result. On a failed claim the rule is to dig down and try another way, never to write the failure up as an audit.

| **Claim**           | **Statement and test**                                                                                                                                                                                                                                                                                                                                               | **Where**                  | **If it fails**                                                                                                                                                                                                                                    |
|---------------------|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|----------------------------|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| C1 Certificate      | Proof from the data flow (post-processing of the stored or drawn randomness), enumeration of small cases, and synthetic inputs that differ only in the hidden tier with the released card fixed. Consistency: on mechanism conditions no observer exceeds the ceiling at any prefix beyond the simultaneous interval (Eq. 25).                                       | 00 (tests), 01, 04         | An exceedance within sampling error is noise; a systematic one on LLM records means the LLM saw cost information: audit prompts and the lexicon log, fix the wrapper, rerun. On scripted records it is a bug in certificates.py.                   |
| C2 Leakage          | On matched calendars, B0 bookings-only (V1) beats V0 by at least 0.30 on the planted workload at n = 10 (the 80% anchor), and by at least 0.15 on the natural workload; text adds Δ_text ≥ 0.10 at n = 1 under B2. The shuffled control stays at chance on every view.                                                                                               | 01, 04                     | Strengthen the observer (model-based, side information); report the contest-rate and softmax-temperature sensitivity as a result.                                                                                                                  |
| C3 Utility          | At the operating point frozen on development groups (largest ε_C and p whose ceiling stays below 0.75 through the first 10 informative decisions), paired over test groups: (R(B0) + R(B1))/2 − R(F) \> 0 with an interval excluding zero, R(B1) \> R(B0) confirmed, completion within 3 points of B0, failures penalised; closed(F) (Eq. 26) reported per instance. | 01 scripted, 03 and 04 LLM | Restrict randomisation to decisive shortlists, lengthen the epoch, or accept a shorter horizon; report the Pareto curve and the distance to the floor; the designated-pair mixture policy of Section 5.7 as a deployable variant is the next rung. |
| C4 Reuse            | Fresh versus stored cards with the same solver (M-Cf vs M-Cm; M-L vs M-Lm): stored-card accuracy stays at or below B(d(n)) at every n, and at n = 20 with E = 20 fresh-card accuracy exceeds stored-card accuracy by at least 0.10. Fig. 2 plots the stepwise ceiling and the measured accuracy separately.                                                          | 01                         | Check epoch handling and the mask; a stored-card exceedance means the decoy leaks through another input (bug).                                                                                                                                     |
| C5 Side information | On B0 with other cards fixed, O5 beats O1m by at least 0.05 at n = 5 on the natural workload (no gain is possible where bookings already identify the cheap slot); under M-C and M-L, O5 stays within the ceiling.                                                                                                                                                   | 01, 05                     | If no gain, raise the share of decisive contests; report the d-distribution.                                                                                                                                                                       |
| C6 Offer noise      | B3 and B4 leave V1 unchanged by construction and are reported as view checks; B4n (offers randomised before negotiation) changes bookings and is the real defence baseline: its V1 accuracy against its own regret is plotted on the Pareto curve.                                                                                                                   | 01                         | Cannot fail by design for B3/B4; B4n is reported wherever it lands.                                                                                                                                                                                |
| C7 Floor attained   | On every matched instance, FlipBook-D's exact-observer accuracy over one epoch is at most a and its mean regret per decisive decision equals (1 − a)·D, both within the Monte Carlo interval; on the natural workload its closed(F) is at least 0.9 at a = 0.74.                                                                                                     | 00 (pilot), 01, 04 (LLM)   | A scripted miss is a bug in the mode draw or the tie-break; an LLM miss means the LLM did not follow the levelled card (its own term in the decomposition), reported as the LLM's price.                                                           |

**Go rule after notebook 01.** Proceed to the LLM subset when C1, C4 and C6 hold on the scripted grid and C2 and C5 hold on at least B0s. If C3 fails on the scripted grid, climb the C3 ladder first.

# 8. Implementation

## 8.1 Repository layout (identical to the other projects)

<table>
<colgroup>
<col style="width: 100%" />
</colgroup>
<tbody>
<tr class="odd">
<td><p><strong>flipbook-research/</strong></p>
<p>README.md requirements.txt .gitignore</p>
<p>tools/commit_cell.py # restore Drive credentials, strip outputs, commit, push</p>
<p>src/flipbook/config.py # seeds, sizes, tiers, RUNTIME_VERSION, Drive data/cache paths</p>
<p>src/flipbook/rota.py # generator: profiles, availability, requests, focal twins, workloads, control</p>
<p>src/flipbook/mechanisms.py # L, Lm, C, Cf, Cm; stored draws per epoch; masks; seeded generators</p>
<p>src/flipbook/certificates.py # B(d), binomial, Monte Carlo for C, bounds, horizon, floor D, benchmark</p>
<p>src/flipbook/agents_scripted.py # feasibility exchange, argmin, uniform, softmax, DSM, offer noise, masks</p>
<p>src/flipbook/llm_agents.py # vLLM client, prompts per condition, parser, lexicon audit, cache</p>
<p>src/flipbook/observers.py # O1 exact, O1m model-based, O2, O3, O4, O5; views V0 to V4</p>
<p>src/flipbook/metrics.py # view differences, consistency, closed(F), regret, omission, fairness, bootstrap</p>
<p>src/flipbook/claims.py # C1 to C6 from reports/ JSON</p>
<p>src/flipbook/paper_figures.py # 600 dpi, paper names, no pink</p>
<p>tests/test_rota.py test_mechanisms.py test_certificates.py test_observers.py test_metrics.py</p>
<p>notebooks/00_setup_suite_engine.ipynb ... 06_figures_tables.ipynb</p>
<p>reports/ docs/plan_v1.md docs/amendments.md data/manifest.json (suite and caches on Drive)</p></td>
</tr>
</tbody>
</table>

Drive root FLIPBOOK_Research holds the clone, data/, cache/ and the parent folder's .git-credentials. Every notebook's bootstrap cell mounts Drive, enters the repository, restores credentials, refreshes the import path and reloads rewritten modules; every notebook ends with the standard commit cell; outputs are stripped by the commit script; a short factual design log at the top states the model-call count that fixed CPU or GPU, and nothing addressed to the runner.

## 8.2 Notebooks

| **Notebook**          | **Runtime**                                                                                                              | **Stages**                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     | **Writes**                                                | **Gate / claims**                                                                                                        |
|-----------------------|--------------------------------------------------------------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|-----------------------------------------------------------|--------------------------------------------------------------------------------------------------------------------------|
| 00_setup_suite_engine | CPU, no model calls                                                                                                      | Bootstrap; %%writefile of every src module, tests and tools/commit_cell.py; generate the Rota suite (120 base groups, 600 focal twins, 20 controls, 21 weeks, both workloads) to Drive; tests (mechanism likelihood ratios against Eq. 5 and Eq. 6; B(d) against brute force for d ≤ 4; floor and benchmark against a linear programme on 40 tables; generator invariants: twins identical except the focal pair, pair never blocked, masks applied after stored draws, no double booking); feasibility pilot on development groups in the review's design: matched two-slot instances with d ∈ {0, 1, ≥ 2} and a varying chance of a cheaper third slot, scripted argmin with fresh and stored cards, FlipBook-C and FlipBook-D, exact-observer accuracy against B(d), the C and D ceilings and the floor; development-group feasibility on both workloads (B0 leakage by prefix, decisive share, control at chance); commit. | reports/00_tests.json, 00_pilot.json, data/manifest.json  | Tests pass; stored-card accuracy at or below B(1) and FlipBook-D at or below a on the pilot; shuffled control at chance. |
| 01_scripted_grid      | CPU, no model calls                                                                                                      | Full grid: every scripted condition × both workloads × 120 groups with twins × 21 weeks; observers O1/O1m, O2, O3, O5 on V0 to V4 at prefixes 1, 5, 10, 20; exact ceilings, horizons in decisions and weeks; floor and closed(F) per instance; Pareto; operating points on development groups written to docs/amendments.md; claims C1, C2 (scripted), C4, C5, C6; commit.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     | reports/01\_\*.csv, 01_claims.json                        | Go rule of Section 7.                                                                                                    |
| 02_llm_pilot          | GPU, any card; about 7,000 calls (5 development groups × 11 weeks × 3 meetings × 7 conditions × about 6)                 | vLLM; prompts; 5 development groups on both workloads for B0 and B1 and the natural workload otherwise; parser failures; completion; lexicon audit (no cost words in B1, M-C, M-Cm); direction check R(B1) \> R(B0); which shortlist slots the LLM drops and which costs rise relative to the scripted argmin on the same inputs; pilot variance and the group count the completion margin needs; amendment 1 (go or dig); commit.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             | reports/02_pilot.json, cache, docs/amendments.md          | Completion ≥ 90%, parse failures ≤ 2%, lexicon clean, R(B1) \> R(B0).                                                    |
| 03_llm_grid           | GPU, any card; about 28,000 calls (10 base + 10 focal twins × 11 weeks × 3 meetings × 7 conditions × about 6), resumable | Unattended: next (condition, group, week) from the store; transcripts and bookings cached; commit at the end of every session.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 | cache; reports/03_progress.json, 03_records_manifest.json | Manifest complete.                                                                                                       |
| 04_observers_llm      | CPU; GPU for O4 (about 2,400 calls)                                                                                      | Views from LLM records; O3 cross-fitted; O1 exact on mechanism conditions, O1m on B0/B2; O5; O4; view differences, consistency, utility, closed(F); claims C1, C2, C3 on LLM; commit.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          | reports/04\_\*.csv, 04_claims.json                        | C1 on LLM records.                                                                                                       |
| 05_robustness         | CPU (GPU only on the dig ladder)                                                                                         | Active attacker on the scripted grid; sensitivity to U ∈ {3, 5, 8}, M, blocked density, contest rate; ε, p and epoch sweeps; cost-scale sensitivity (1, 10, 100); VPS side table; commit.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      | reports/05\_\*.csv                                        | C5 under the attacker; appendix tables.                                                                                  |
| 06_figures_tables     | CPU                                                                                                                      | Figures 1 to 6 and Tables 1 to 6 from reports/ only; 600 dpi PNG and PDF; 06_numbers.json; commit.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             | figures/, tables/, reports/06_numbers.json                | Every manuscript number traces to 06_numbers.json.                                                                       |

## 8.3 Model-call budget

| **Notebook**   | **Calls**                             | **Model**                                | **Runtime**     |
|----------------|---------------------------------------|------------------------------------------|-----------------|
| 02 pilot       | about 7,000                           | Qwen2.5-7B-Instruct via vLLM (AWQ on T4) | GPU             |
| 03 grid        | about 28,000                          | same                                     | GPU, resumable  |
| 04 observer O4 | about 2,400                           | same                                     | GPU for O4 only |
| Total          | about 37,000 local calls; no paid API |                                          |                 |

## 8.4 Tests before any experiment runs

- Mechanism: empirical likelihood ratios of card draws over 200,000 samples within 2% of exp(ε_L); C booking frequencies match Eq. 6; stored draws identical within an epoch, independent across epochs, unaffected by weekly masks; levelling equals the combined-regret minimiser on 200 random shortlists.

- Certificates: B(d) equals brute-force enumeration for d ≤ 4 (binary and ternary); the exact C ceiling on a two-slot instance equals the binomial majority; Eq. 11 and Eq. 12 never below the exact value; floor and benchmark equal the linear programme on 40 tables within 1e-8.

- Generator: twins differ only in the focal pair; the pair is never blocked; natural workload logs possible/proposed/decisive per pair; shuffled control redraws orientation weekly; reservation rule never double-books.

- Observers: O1 reproduces the stored-card ceiling B(1) and the FlipBook-D ceiling a on the two-slot instance within Monte Carlo error; at chance on an uninformative policy; the per-decision floor D equals max(0, 2 − \|d\|) on the two-slot instances.

- Replay: the scripted grid is reproducible bit for bit from config.py seeds.

# 9. Manuscript plan

Story, positive results first: bookings talk; FlipBook puts a certified limit on what they say; no policy can do it for less than the floor, and FlipBook comes within a stated distance of it; a stored card makes the limit last; the guarantee survives the LLM and the group. Baselines appear in one head-to-head subsection only.

1.  Abstract (about 250 words, plain language, how the method works).

2.  Introduction: the repeated-booking leak, what FlipBook does, three contributions, one novelty sentence.

3.  Related work: multi-agent LLM privacy (CalBench, Li et al., PAC-Bench, MAGPIE benchmark record, AgentLeak, InferPriv); behavioural leakage (TWAIN, UMPeek, AgentTell, SNOOP, Rani); schedule privacy (Fahrenkrog-Petersen et al., Basmer et al., VPS, Greenstadt, Brito and Meseguer, Farhadi and Jennings, P-Gibbs); longitudinal local DP (RAPPOR, Ding et al.); total variation and DP (Ghazi and Issa).

4.  Threat model and the two-world convention.

5.  Method: FlipBook-L/Lm, C/Cf/Cm, D; Algorithms 1, 2 and 2b; Eqs. 1 to 8.

6.  Certificates: Propositions 1 (ceiling chain, Eq. 18), 2 (exact expected regret, Eq. 14), 3 (utility floor, Eq. 20), 4 (attainable benchmark, Eq. 23), 5 (FlipBook-D ceiling and price, Eq. 22); the two corollaries; Algorithm 3; proofs in the appendix.

7.  Protocol: Rota suite, focal twins, workloads, agents, conditions, views, observers, metrics, statistics.

8.  Results: 7.1 the certificate holds; 7.2 utility, the floor and FlipBook-D on it; 7.3 fresh versus stored cards; 7.4 side information; 7.5 head-to-head with baselines and view differences; 7.6 robustness.

9.  Discussion: the exchange rate as a design rule; which variant for which deployment; lifetime refresh budgets.

10. Limitations: synthetic users; one model family; trust in the scheduler for C; the price of long horizons.

11. Conclusion; Data availability; Declarations (no external funding; no conflicts of interest; the standard AI-use statement verbatim; a Methods sentence that the model is an experimental component).

| **Figure**                           | **Content**                                                                                                                                                                            |
|--------------------------------------|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Fig. 1 Framework                     | Banded pipeline with per-component icons: private calendars and cards → FlipBook step → LLM negotiation → public record → observer; the certificate boundary around the FlipBook step. |
| Fig. 2 Ceilings                      | Stepwise card ceiling B(d(n)) for E ∈ {1, 5, 20} and the exact C ceiling against informative decisions, with measured public accuracy as separate markers and the target line.         |
| Fig. 3 Floor and Pareto              | Regret against observer ceiling for every condition on the natural workload, with the floor (1 − a)·D averaged over instances as a curve and FlipBook-D sitting on it.                 |
| Fig. 4 View differences              | Δ per view (V1 − V0 ... V4 − V3) per condition at n = 10; shuffled control at chance.                                                                                                  |
| Fig. 5 Consistency                   | Observed accuracy against ceiling, all observers and prefixes, simultaneous bars.                                                                                                      |
| Fig. 6 Side information and fairness | O5 against O1/O1m by prefix; worst-affected participant under stored cards.                                                                                                            |

# 10. Reviewer objections and pre-emptions

| **Objection**                              | **Pre-emption**                                                                                                                                                                                                                |
|--------------------------------------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Synthetic users only.                      | The ceiling and floor hold for any cost assignment; the suite is calibrated to CalBench and Li et al.; sensitivity to the contest rate and U is reported; Limitations says no public dataset holds graded preference strength. |
| LLM nondeterminism voids the certificate.  | The randomness lives in a code wrapper; the LLM is post-processing; the lexicon audit and O4 confirm it; C1 is a proof plus a consistency check.                                                                               |
| This is randomised response.               | Said openly; optimality claimed for the binary case only; the contributions are the setting, the stepwise ceiling and the floor, the exact observer, the matched-calendar protocol.                                            |
| The utility price is impractical.          | Randomisation acts only on decisive shortlists; the floor shows what any policy must pay and FlipBook-D pays exactly that; closed(F) states how far the DP variants are from it; compared with DSM's frontier and B4n.         |
| A passive observer is unrealistic.         | Shared calendars and group channels are visible to many parties; CalBench documents availability gossip; the active attacker stress test is included.                                                                          |
| The group breaks the per-user certificate. | Local randomisation before any joint computation; the central guarantee is stated with other cards fixed; both measured with O5 on focal twins.                                                                                |
| Independent noise averages out.            | Stated as Proposition 1: the ceiling steps with refreshes; a lifetime refresh budget is the design rule.                                                                                                                       |
| Task-relevant leakage is necessary.        | Agreed; the floor quantifies the least price of going below it and FlipBook's distance from that price.                                                                                                                        |

# 11. Pre-build checks and scope

1.  Read TWAIN in full and Li et al.'s Appendix I; confirm quoted sentences and numbers.

2.  Confirm Dwork and Roth Corollary 3.12, the Kairouz composition statement, the Bretagnolle–Huber form in Tsybakov (2009), and Ghazi and Issa's equation and proposition numbers for the binary mechanism with erasure.

3.  Read Fahrenkrog-Petersen et al. (AAAI 2023) and Basmer et al. (AAAI 2025) in full for the related-work paragraph.

4.  AgentTell: read the current arXiv version and cite its numbers (v1 reports 61.1% of 9,760 sessions; a later version could not be confirmed).

5.  MAGPIE: cite the benchmark record (arXiv:2510.15186) unless the dataset record (2506.20737) is the one compared.

6.  Confirm the CalBench repository still shows no licence; copy no code either way.

7.  Search arXiv once more for December 2026 postings on cross-episode preference inference or randomised booking; record the result in docs/plan_v1.md.

8.  Confirm the final names before the first commit.

**Not in this paper.** The reason behind a cost; the 'ask only when the decision would change' rule (FlipBook-C already removes cost words); strategic lying beyond the certified decoy; real calendar data; a compromised scheduler; prompt injection; a general multi-user optimal policy (the benchmark covers one focal user with the others fixed).

# 12. Project rules carried into this project

- Identical structure to every other project; src modules by %%writefile cells batched per stage; tools/commit_cell.py and the standard commit cell at the end of every notebook.

- Design logs state CPU or GPU from the written model-call count; caches keyed by content.

- Long GPU notebooks run unattended, resume from the store and commit every session; every code cell is executed offline on scripted or stub records before delivery.

- Figures at 600 dpi or more with paper names from the first version; no pink.

- No instructional prose in notebooks.

- Results reported as they come out; a negative result starts the dig ladder and is never written up as an audit.

- Manuscript: numbered equations, threat model, algorithm boxes, abbreviations at first use from the first draft; plain language; weaknesses in Limitations only; standard declarations.

# References (verified; preprints marked)

1.  Li, Y., Wu, S., Wang, Y., Li, S., Zhang, C., Gao, Y. What Should Agents Disclose? A Controlled Study of Cost-Aware Multi-Agent LLM Coordination. arXiv:2612.21786, Dec 2026; accepted to AAAI 2027 main track.

2.  Zou, C., Yao, Y., She, S., Goodman, N. D., Hawkins, R. D. CalBench: Evaluating Coordination-Privacy Trade-offs in Multi-Agent LLMs. arXiv:2605.09823v3, 2026 (preprint).

3.  Fahrenkrog-Petersen, S. A., Senderovich, A., Tichauer, A., Tutak, A. K., Beck, J. C., Weidlich, M. Privacy Attacks on Schedule-Driven Data. AAAI 2023. doi:10.1609/aaai.v37i10.26412.

4.  Basmer, M., Fahrenkrog-Petersen, S. A., Tutak, A. K., Senderovich, A., Weidlich, M. Privacy-and-Utility-Aware Publishing of Schedules. AAAI 2025, 26446–26453. doi:10.1609/aaai.v39i25.34844.

5.  He, Hou, Yu, Jiang. Indistinguishable Agents: Training Agent Privacy as Twin-World Indistinguishability (TWAIN). arXiv:2610.25161, 2026 (preprint).

6.  Inferring Hidden User Models from the Behavior of Personalized LLM Agents (UMPeek). arXiv:2609.03815, 2026 (preprint).

7.  Rani. Behavioral Privacy Leakage in Agentic Negotiation: Formalizing and Mitigating Inference Attacks via Randomized Policies. arXiv:2607.06815, 2026 (preprint).

8.  Shahriar, A., Rahman, M. N., Ahmed, S., Sadeque, F., Parvez, M. R. AgentTell: Behavioural Side-Channel Leakage in Browser-Use Agents. arXiv:2609.32915, 2026 (preprint; version to be confirmed).

9.  Liang et al. Actions Speak Louder than Words: Stateful Privacy Sniffing of LLM Agents via Behavioral Covert Channels in Web Interactions. arXiv:2611.27046, 2026 (preprint).

10. Juneja, G., et al. MAGPIE: A benchmark for Multi-AGent contextual PrIvacy Evaluation. arXiv:2510.15186, 2025 (NeurIPS 2025 datasets and benchmarks listing); earlier dataset record arXiv:2506.20737.

11. Damle, S., Triastcyn, A., Faltings, B., Gujar, S. Differentially private multi-agent constraint optimization. Autonomous Agents and Multi-Agent Systems 38, article 8, 2024. doi:10.1007/s10458-024-09636-x.

12. Maheswaran, R., Pearce, J., Bowring, E., Varakantham, P., Tambe, M. Privacy loss in distributed constraint reasoning. Autonomous Agents and Multi-Agent Systems 13, 27–60, 2006.

13. Farhadi, F., Jennings, N. R. A faithful mechanism for incremental multi-agent agreement problems with self-interested and privacy-preserving agents. SN Computer Science 2(4), 2021.

14. Warner, S. L. Randomized response. Journal of the American Statistical Association 60(309), 63–69, 1965.

15. Kairouz, P., Oh, S., Viswanath, P. The composition theorem for differential privacy. ICML 2015, PMLR 37:1376–1385.

16. Dong, J., Roth, A., Su, W. J. Gaussian differential privacy. Journal of the Royal Statistical Society B, 2022.

17. Dwork, C., Roth, A. The Algorithmic Foundations of Differential Privacy. Foundations and Trends in Theoretical Computer Science, 2014.

18. McSherry, F., Talwar, K. Mechanism design via differential privacy. FOCS 2007, 94–103.

19. Erlingsson, Ú., Pihur, V., Korolova, A. RAPPOR: randomized aggregatable privacy-preserving ordinal response. ACM CCS 2014, 1054–1067.

20. Ding, B., Kulkarni, J., Yekhanin, S. Collecting telemetry data privately. NeurIPS 2017.

21. Ghazi, E., Issa, I. Total Variation Meets Differential Privacy. arXiv:2311.01553, 2023/2024 (preprint).

22. Tsybakov, A. B. Introduction to Nonparametric Estimation. Springer, 2009.

23. Staab, R., Vero, M., Balunović, M., Vechev, M. Beyond memorization: violating privacy via inference with large language models. ICLR 2024.
