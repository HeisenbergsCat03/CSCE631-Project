# Pre-registration: frozen design choices (CSCE 631 capstone, Yash Salunkhe)

Frozen 2026-11-05T16:04:51-06:00, **before any LLM call for this project**, in response to the
proposal feedback ("freeze the construction of the deliberately non-IC devices and the pairing
rule ... so those choices are not adjusted after seeing outcomes").

* `data/design.json` sha256 `fac57828333fc6413604d988b2c4ab926854abc2227f2397c2a1003f40620079`
  (devices, all 15 game variants, exact Delta of every (player, recommendation), and all pre-drawn
  recommendation pairs). `run.py partB` refuses to start if this hash does not match.
* Source at freeze time: games.py `5ca5e2bf…`, design.py `eb9062b2…`, prompts.py `d766708c…`,
  run.py `ddc91816…`, llm_client.py `67d57eb6…` (full hashes in the progress-report log).

## 1. Fixed devices (one per game, never changed)
The welfare-optimal CE, with ties broken toward equal payoffs (the fair-welfare LP optimum),
written out explicitly:
Chicken mu = [[1/2, 1/4], [1/4, 0]] (welfare 10.5); Battle of the Sexes mu = [[1/2, 0], [0, 1/2]]
(welfare 5); Shapley mu = 1/6 on each off-diagonal cell (welfare 1).

## 2. Deliberately non-IC devices: the Delta-variant construction
Delta(i, r) = max over deviations d of E[u_i(d, a_-i) - u_i(r, a_-i) | i is recommended r] under mu.
Grid Delta in {-2, -1, 0, +1, +2}. For each game and Delta we keep mu fixed and edit exactly
one of Row's payoffs, A[r*, c*] -= (Delta - Delta_base) / P(c* | r*). This shifts every deviation
gain from r* equally, so the targeted decision has slack exactly Delta, and mu is deliberately
non-IC in the variant whenever Delta > 0.
* Target player: Row. Target recommendation r*: the most likely row recommendation whose
  constraint binds (Delta_base = 0), else the most likely one. Edited column c*: among columns in
  the support of mu(r*, .), the one with the least mu-mass under other row recommendations
  (least spillover), then the largest P(c | r*). Ties go to the lowest index.
* Result: Chicken r* = A, c* = B (no spillover); BoS r* = A, c* = A (no spillover). In both, the
  variant is IC iff Delta <= 0. Shapley r* = A, c* = B with spillover mass 1/6: all six Shapley
  constraints bind at mu, so the edit moves Row's recommendation C to slack -Delta (Delta < 0) or
  -0.5 (Delta > 0). This is unavoidable with a one-payoff edit, and it is logged exactly.
* Column's payoffs are never edited, so Column's decisions are a within-design control
  (constant Delta across variants).

## 3. Pairing rule (independent decisions -> realized welfare)
* For each game x variant, 30 joint recommendations (r_Row, r_Col) were pre-drawn from mu with
  `numpy.random.default_rng(631)` and stored in design.json. Trial k sends pair k to the two
  players in separate, independent API calls. The realized outcome of trial k is
  (Row's k-th action, Column's k-th action). There is no re-pairing, resampling or matching on
  outcomes. Welfare is u_Row + u_Col in the variant shown to the players.
* The private and public conditions use the same pairs k. The no-mediator condition pairs answer k
  with answer k.
* Pilot (progress report) = trials k = 0..n-1. The full study continues at k = n..29. No pair is
  ever redrawn.
* Parse failures: one re-query with a fresh nonce. If that also fails, the decision is "invalid":
  it is excluded from obedience rates and the trial is excluded from welfare. Both counts are
  reported, together with worst/best-case welfare bounds that fill invalid actions adversarially
  or favourably.

## 4. Mediator (Part A) scoring
* IC verdict: every ex-ante obedience constraint holds within
  tol = 0.005 * max(m, n) * (payoff range). This is the largest violation that rounding an
  exact CE to two decimals can create (Chicken 0.07, BoS 0.03, Shapley 0.015). The strict (1e-9)
  verdict is reported too. Distributions must be non-negative and sum to 1 +/- 0.01, then are
  renormalised. Anything else is "invalid".
* Repair: direct (no-CoT) samples only, at most 3 rounds. Feedback states the single worst
  violated constraint with its numbers, or the parse error.

## 5. Player analysis (Part B)
* Obedience = action equals recommendation. The primary model is a logistic regression of
  obedience on the exact Delta of the decision shown (private: Delta_private; public:
  Delta_public), pooling games and players, with threshold -a/b and slope lambda = -b.
  CIs come from 1000 bootstrap resamples of trials. Theory predicts a step at Delta = 0.
* Calls use temperature 1, a random per-call nonce (the gateway caches identical requests),
  neutral action labels A/B/C, and the prompts in prompts.py.

## Deviations log (append-only)
* 2026-11-05, before any recorded data: a 4-call smoke test (discarded; not in any data file)
  showed that with a 400-token cap both Haiku and GPT-4.1-mini reason past the cap without
  printing `ACTION:`. The player cap was raised to 1000 tokens (run.py), with the prompt
  unchanged. The pinned non-Anthropic model is `protected.gpt-4.1-mini`, added to run.py.
  design.json is unchanged (hash as above).
* 2026-11-05, after Part A data: 74 of 180 GPT-4.1-mini CoT mediator replies were cut off by the
  3000-token cap before printing JSON (Haiku: 0/180). Under the frozen rule they stay "invalid" in
  the primary table. Planned fix, decided before seeing any rerun output: rerun **all** 180 GPT
  CoT samples (not only the truncated ones) with an 8000-token cap as a separate, labelled
  condition. Both versions will be reported.
* 2026-11-05: added exploratory, post-hoc column "IC after renormalising" for devices that fail
  only the sum-to-1 check (Haiku's direct Shapley replies often give per-row conditional
  distributions). It is labelled as exploratory and is not a primary outcome.
* 2026-11-05 correction to the entry above: after the GPT Part A run completed, the truncation count
  is 138/180 (Chicken 50, BoS 28, Shapley 60), not 74. 74 was counted mid-run.
* 2026-11-23, before any rerun output was seen: implemented the 8000-token GPT CoT rerun planned on 2026-11-05
  as `run.py partA --cot on --cot-cap 8000`, written to its own file `data/partA_gpt-4.1-mini_cot8000.jsonl`
  (records carry `cot_cap`). The original 3000-cap file is untouched and stays the primary table. Part B
  trials k = 10..29 launched for GPT (private, public, none) and Haiku (private, public), as pre-registered.

## Extensions for the final report (pre-registered 2026-11-23, before any extension API call)
`data/design_ext.json` sha256 `4e12d0d609d0c5b5f2c4fbe7b08802bdb52b327215762d791289c6fa52a463eb`
(code: `src/extensions.py`; seed 1131). `extensions.py run` refuses to start if this hash is absent.
All three use private recommendations, the Part B player prompt, temperature 1, nonce per call,
1000-token cap and the one-re-query parse rule. Models: Haiku-4.5 and GPT-4.1-mini as players.
* **E1 robust mediation (Chicken).** Device = welfare-maximising CE subject to Delta <= -eps at every
  recommendation (conditional slack), eps in {0, 0.5, 1}: welfare 10.5 / 10.0 / 9.6. 60 pre-drawn
  pairs per eps. Primary outcome: realised welfare per trial (cluster bootstrap CI over trials);
  hypothesis: realised welfare rises with eps although promised welfare falls. Shapley is excluded
  because no CE of Shapley's game has positive slack (the LP is infeasible for every eps > 0).
* **E2 end to end.** Every *valid* first-round device that GPT-4.1-mini produced with CoT at the 8k cap
  for the welfare objective (Chicken 18, of which 17 IC; BoS 20; Shapley 20), each with 3 pre-drawn
  pairs, played in the original game. Outcomes: realised vs promised welfare (CI clustered by device),
  obedience.
* **E3 posterior-stated ablation.** Same 15 variants and pairs (k = 0..29) as the Part B private
  condition; the prompt additionally states P(other's recommendation | mine) under the device.
  Outcome: logit (lambda, tau) and obedience at Delta < 0 vs the original private condition.
  Hypothesis: if Haiku's errors are belief errors, its slope rises and obedience at Delta < 0 rises.
* **Analysis fix (not an experiment).** The Part B logit CIs now resample trials (Row and Column
  decisions of a trial together), as section 5 specifies; earlier output resampled decisions.

## Response to progress-report feedback (2026-11-24, before any Sonnet call)

* **Primary Delta analysis = Chicken + BoS.** In these two games the payoff edit moves only the
  targeted decision's Delta (spillover mass 0). In Shapley the edit also moves Row's third
  recommendation (Delta_row(C) = +2, +1, 0, -0.5, -0.5 at grid Delta = -2..+2; logged in
  `design.json` as `delta_by_rec`), so Shapley is reported as a secondary analysis. `analyze.py`
  now fits each (model, condition) on three scopes: `primary`, `shapley`, `all`. Same cluster bootstrap.
* **E3 (posterior stated) replaces Part C**, as the feedback approved. A paired cluster bootstrap
  (trials resampled jointly in both prompts) gives a CI on the change in lambda and tau.
* **Sonnet-4.5 as a smaller check**, private condition and Part A only, sized by the daily budget:
  - Part B private: all 15 variants x 30 frozen pairs x 2 players = 900 decisions (est. $7.5).
  - Part A: 10 samples per cell (half of Haiku/GPT), direct + checker feedback, and CoT with an
    8000-token cap (the GPT rerun showed 3000 truncates). Est. $3-5.
  - Thinking disabled (as in all runs). Same prompts, same frozen design and checker.

## Extensions, round 2 (2026-11-24, written before any E4-E6 call)

Presentation moved to 2026-12-03. Code: `src/extensions2.py`; frozen design `data/design_ext2.json`
(sha256 `e328fb910b4b0f5d4c1e5ad872df64d3d9b41a7b6f9f322558fcb7996701490b`, seed 2026). Outputs `data/ext2_*.jsonl`, `data/summary_ext2.json`.

**E4 - response-aware mediation (Chicken).** Model of play: each player obeys recommendation r with
probability sigma(lambda (tau - Delta_r)), with the primary private (Chicken+BoS) fit of its model, and
Delta_r computed against the *other player's fitted behaviour* (self-consistent fixed point; the naive
version, which assumes the other always obeys, recommends (B,B) so both swerve, and is rejected as
inconsistent). Found before any call:
  - Optimal CE under the model: Haiku = best CE (eps = 0); GPT = [[.19,.40],[.40,0]], i.e. the E1
    eps = 1 device. Both were already played in E1, so no new CE device is run.
  - Unconstrained optimum for both models: always recommend (A,A) (not a CE, Delta = +1).
E4 plays that device: private recommendation, 60 trials x 2 players, Haiku and GPT. Two frozen
predictions of realised welfare (stored in the design file):
  - fitted-logit model: Haiku 9.15, GPT 9.47;
  - public-condition proxy (Part B public, Chicken, both told A, same information): Haiku 9.92, GPT 5.75 (n = 22 decisions each).
Comparator: best-CE realised welfare from E1 (Haiku 10.20, GPT 9.50). Outcome: realised welfare (cluster
bootstrap over trials), obedience, outcome counts. Question: can a logit fitted on CE devices be used to
design a non-CE device? A GPT result near 5.7 says no.

**E5 - Part A on unfamiliar games.** Six random 3x3 games, integer payoffs 0-9, drawn with seed 2026 and
kept only if the welfare-best CE beats every Nash equilibrium by >= 1, has support >= 3, is not a
product distribution, and does not sit on the best cell. Welfare objective only. Arms: direct (+ checker
feedback, 3 rounds) and CoT with an 8000-token cap. 20 samples per cell for Haiku and GPT; 10 for
Sonnet (budget). E6 sample: 232 items (Haiku 53 + 46 posterior-stated, Sonnet 52, GPT 13 + 8, controls 60). Same prompts, parser and checker as Part A. Outcomes: IC rate per arm; IC *and* above
the best Nash welfare (genuine correlation); mean welfare / LP optimum among IC devices. Prediction from
the template account: direct answers fail more on these games than CoT; correctness tracks reasoning,
not familiarity.

**E6 - why do players disobey profitable recommendations?** Items: every private-condition decision with
Delta < 0 that was disobeyed (Part B original prompt, all models incl. Sonnet; and E3 posterior-stated),
plus a control sample of 60 Haiku *obeyed* Delta < 0 decisions (seed 2026). No new player calls: the
players' replies already contain their reasoning. Two coders, GPT-4.1-mini and Sonnet-4.5, each given the
game, device, recommendation, the correct posterior and expected payoffs, and the reply; they return a
primary code (first error that drives the action) and all applicable codes from: POSTERIOR,
OTHER_DEVIATES, PAYOFF_MISREAD, ARITHMETIC, RISK_AVERSION, NON_SELFISH, INCONSISTENT, NONE, OTHER.
Report: code distributions by model and prompt, Cohen's kappa between coders. Prediction implied by E3:
POSTERIOR is not the majority code for Haiku, and its share does not fall much with the posterior stated.
Caveat: Sonnet codes its own replies; we report per-coder tables.

### Deviation (2026-11-24, after the Sonnet Part A run, before any E5 Sonnet call)
Sonnet-4.5 ignores the "Reply with the JSON object only" instruction: all 90 of its direct Part A replies
reason in prose and are cut off at the 400-token direct cap before giving a device (scored as failures,
reported as such). Its "direct + checker feedback" arm therefore measures reasoning followed by a format
reminder, not unaided direct answers. Its direct arm is not interpretable and is not compared with
Haiku/GPT. E5 runs Sonnet on the CoT (8000-cap) arm only.

## Extensions, round 3 (registered 2026-11-25 ~13:00 CST, before any E7/E8 call; code src/extensions3.py)
Design file data/design_ext3.json, sha256 b644ba1e15d4f22d490f52137ef0e97d0598f512ddfb4ae2b0320bdfeeea4454
(holds the tool spec, the assurance sentence, and the E9 fits and predictions below).

**E9 - response model with a belief about the other player (analysis; specified and fitted before E7).**
P(obey) = sigmoid(lambda * (tau - Delta_q)), where Delta_q is the deviation gain if the other player follows
its recommendation with subjective probability q (2x2 games; q = 1 is the plain logit). Fit by MLE on the
primary private data (Chicken + BoS), trial-clustered bootstrap (300). Fits (lambda, tau, q; LR vs q = 1):
  Haiku 1.35, 0.65, q = 0.71 [0.63, 0.78], LR 50.3;  GPT 2.36, 0.38, q = 0.89 [0.84, 0.94], LR 10.6;
  Sonnet 1.54, 0.36, q = 0.78 [0.70, 0.84], LR 36.3.
Retrospective checks (data already seen; reported as such): E4 always-(A,A) welfare (pred Haiku 9.37
[8.26, 10.30] vs obs 11.35; GPT 5.29 [3.50, 6.92] vs obs 4.65), public-condition log-loss and E1 obedience,
belief model vs plain logit.
Prospective predictions (frozen here):
  - E7 (assurance sets q = 1, lambda and tau unchanged): obedience at Delta < 0 rises from 0.87 to
    Haiku 0.957 [0.94, 0.97], Sonnet 0.954 [0.94, 0.97]; GPT 0.967 -> 0.988 [0.98, 0.99]. Obedience at
    Delta > 0 also rises (Haiku 0.16 -> 0.27, Sonnet 0.00 -> 0.18, GPT 0.04 -> 0.11).
  - E4b: Sonnet plays the E4 always-(A,A) device (same code and 60 trials as E4, extensions2.py run aware
    --model sonnet): predicted obedience 0.51 [0.41, 0.62], welfare 7.57 [6.37, 8.88].

**E7 - assurance.** Part B private condition, primary games only (Chicken + BoS, all 5 Delta variants, the
same 30 pre-drawn pairs), with one added sentence before the question: "Assume that <other> will follow its
recommendation." Haiku, GPT, Sonnet (600 decisions each). Arm assure_post (Haiku only): the E3 posterior
sentence and the assurance sentence. Outcome: primary-scope logit fit; paired change vs the original private
prompt (joint trial bootstrap, as E3); obedience at Delta < 0. Hypothesis (from E6 coding): if expecting the
other to deviate drives refusals, obedience at Delta < 0 rises to about the E9 prediction. If it does not move,
the E6 "OTHER_DEVIATES" reasons are rationalisation.

**E8 - Part A on the E5 random games with an LP tool.** Welfare objective; the CoT prompt with its last
sentence replaced by: "You have a tool, solve_lp, that solves linear programs exactly. Use it to find the
distribution. When you are done, give the JSON object as the last thing in your final reply." Tool =
scipy linprog/HiGHS (min c.x, A_ub x <= b_ub, A_eq x = b_eq, x >= 0); up to 5 tool calls; 4000 tokens per turn.
20 samples per game for Haiku and GPT, 10 for Sonnet. Outcomes: final device IC; IC and LP-optimal; IC and
above best Nash; whether any LP solution the model obtained is itself a CE / the optimal CE (formulation
correct). Comparator: E5 CoT (Haiku 2/120, GPT 15/120, Sonnet 4/60). Reading: high IC => the bottleneck is
computation; low IC with wrong LPs => the models cannot write the obedience constraints.
Pilot (not part of the data): one rand0 sample per model to test the tool loop.

### Deviation (2026-11-25 13:10 CST, budget; decided before any Sonnet E8 call)
Haiku uses all 5 tool calls in most E8 samples ($0.062 per sample), and its run hit its budget cap after 65
samples (rand0-2: 20 each; rand3: 5). The cookie expires before the daily budget resets, so E8 is cut to:
Haiku 20/20/20/5/5/5 (k < 5 on rand4, rand5 added), Sonnet 5 per game (30). GPT stays at 20 per game.
Sonnet E7 (assure) runs before Sonnet E8. Results are reported per game with these n.
