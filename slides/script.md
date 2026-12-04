# Narration script: "Can an LLM Be a Mediator?"

**Target length:** about 13:30 (allowed 12–15). That is about 1,760 words at 130 words per minute, a calm pace.
- The times are cumulative targets and are slightly generous, so treat each as "no later than". If you are more than 30 s behind at slide 9, skip the *[optional]* sentences.
- Say numbers the way the slide shows them, because the audience reads along.
- When a slide has a figure, point at it while you speak, for example by moving the cursor to the bar or column you mention.

---

## Title (0:00 – 0:15)

Hi, I'm Yash Salunkhe. My project asks whether a large language model can act as a mediator in a game. Can it design a correlated equilibrium, and do LLM players actually follow one?

## 1. The question (0:15 – 1:00)

LLM agents are increasingly coordinated by another model: an orchestrator, a router, a recommender. Whenever one model advises others who have their own incentives, we should ask whether that advice is self-enforcing.

Game theory's answer is the correlated equilibrium: a mediator draws a joint action and privately tells each player only its own part.

So I ask two questions. Q1: can an LLM, acting as the mediator, design a device that really is a correlated equilibrium? Q2: when LLMs are the players, do they obey a recommendation exactly when obeying is a best response?

## 2. Correlated equilibrium (1:00 – 2:05)

The mediator draws a pair r, c from a distribution mu. Mu is a correlated equilibrium if a player who is told r never gains in expectation by switching to another action d. That is the obedience constraint on the slide: one inequality for each player, each recommendation and each possible deviation.

These constraints are linear in mu, so the best CE is a linear program. That LP is my ground truth for Q1.

For a single recommendation I define the deviation gain, Delta: the best expected gain from deviating, given what the recommendation tells you about the other player. Best response says obey when Delta is negative and deviate when it is positive, so the prediction is a step at zero. That is what I test in Q2.

At the bottom are the assumptions: one-shot play, a commonly known mu, private recommendations, and Bayesian players. Part of what I find is which of these LLMs violate.

## 3. Three games (2:05 – 2:55)

Three small games make the mediator's job progressively harder. In Battle of the Sexes, the best CE is a coin flip between two Nash equilibria. In Chicken, the best CE reaches welfare 10.5, above any Nash equilibrium, but only through correlation that no Nash equilibrium uses. In Shapley's game, the best CE raises welfare from two thirds to 1, and every obedience constraint is binding, so there is no slack anywhere.

All prompts use neutral labels A, B, C, so a model cannot recognise "Chicken" from the story.

## 4. Part A method (2:55 – 3:35)

In Part A the model gets a payoff matrix and an objective, and outputs a joint distribution. There are three arms. Direct: JSON only. Direct plus checker feedback: my checker names the violated constraint, for up to three rounds. And chain of thought. I ran twenty samples per cell for Haiku 4.5 and GPT-4.1-mini, and ten for Sonnet 4.5 as a smaller check, because of the daily budget.

## 5. Part B method (3:35 – 4:40)

Part B needs players who face a known Delta. I keep the device fixed at the best CE and edit one of Row's payoffs, using the formula on the slide. This shifts the deviation gain of the target recommendation by exactly the amount I choose, from minus two to plus two. When Delta is positive, the device is deliberately not a CE.

Private is the true CE setting; public announces both recommendations; GPT also has a no-mediator baseline.

For each of 15 game variants I pre-drew 30 recommendation pairs. Row and Column are separate API calls. The devices, payoff edits and pairs were hashed and pre-registered before the first LLM call, so nothing could be tuned after seeing results.

## 6. Q1 result (4:40 – 5:25)

Here is the share of designed devices that are correlated equilibria. Battle of the Sexes is easy: near 100% even without reasoning. Chicken is hard: direct answers are essentially never a CE. Shapley is the hardest.

The orange bars are GPT's chain of thought re-run with an 8,000-token cap, a logged deviation, because most answers hit the original cap. With room to finish, GPT is at 95 to 100% on every game. Sonnet's chain of thought is at 80 to 100%.

## 7. Q1 interpretation (5:25 – 6:00)

The failures are instructive. 46 of Haiku's 60 direct Chicken answers were the textbook device: half on A-A, half on B-B. That is the CE of Battle of the Sexes. In Chicken it fails: a player told B knows the other was told B, and gains two by swerving. The model is retrieving a template, not solving the constraints.

With reasoning, the models succeed on these games. But are they reasoning, or recalling?

## 8. Unfamiliar games (6:00 – 7:05)

To test this I pre-registered six random three-by-three games. In each, the best CE beats every Nash equilibrium and needs correlation, so no textbook answer exists.

Look at the first three columns. Without a tool, every arm is between 0 and 13% CE, against 47 to 97% on Shapley's game, in grey, which is the same size. So competence tracks familiarity.

Then I gave the models a tool: a linear-program solver they could call. Look at the fourth column. Sonnet now solves 29 of 30, and 26 of those are the optimal CE. GPT and Haiku do no better, because they cannot write the obedience constraints down: only 33 of GPT's 221 LPs even have the 12 rows needed. So for the small models the bottleneck is formulating the problem, not computing the answer.

## 9. Q2 result (7:05 – 7:35)

Now the players. This is the primary analysis, Chicken and Battle of the Sexes; Shapley is reported separately because there my payoff edit also shifts a second recommendation. The grey dotted line is best response. Neither model produces a step: both curves are smooth. GPT, in orange, is steep; Haiku, in blue, is shallow.

## 10. Fits table (7:35 – 8:20)

I fit a logit: the probability of obeying equals sigma of lambda times tau minus Delta. Lambda is the precision of a quantal response; infinite lambda is best response. GPT's lambda is about 2.4 times Haiku's, with non-overlapping intervals; Sonnet sits in between.

Tau is the threshold where obedience crosses one half; theory says zero. All three models have tau above zero, which is an obedience bias: they follow advice that costs them between a third and two thirds of a payoff unit. Yet Haiku and Sonnet both refuse 13% of recommendations that are strictly profitable to follow. That is the puzzle for the next three slides.

## 11. Is it beliefs? (8:20 – 8:50)

My first guess was beliefs: a CE assumes the player updates on its recommendation. So I ran a pre-registered ablation in which the prompt also states the posterior. If beliefs were the problem, Haiku should improve. It barely does: the confidence intervals on the change include zero. GPT does get sharper.

## 12. Why players disobey (8:50 – 9:40)

Two LLM coders, given the correct posterior and payoffs, labelled the main reason for every disobedience at negative Delta, with a kappa of 0.69.

For Haiku, about half the disobediences are belief errors, and half come from expecting the other player to deviate. Stating the posterior halves the belief errors, but distrust takes their place, which is why obedience did not move. Sonnet, the strongest model, disobeys for strategic reasons 81% of the time: it reasons that the other player will not obey.

A typical Haiku reply in Chicken: it is told B, correctly works out that Row must have been told A, and then decides Row will deviate anyway, so it swerves to protect itself. The belief about the recommendation is right; the belief about obedience is wrong.

## 13. Testing it: "assume the other player obeys" (9:40 – 10:35)

If distrust is the cause, removing it should fix the behaviour. So I pre-registered one more condition: the same private prompt plus one sentence, "Assume that Column will follow its recommendation."

Look at Sonnet, the top two rows. Obedience on profitable advice goes from 87% to 100%, it still never obeys when deviating pays, and the slope lambda jumps from about 1 to about 8. With one sentence, Sonnet becomes a best responder. Its errors were entirely distrust.

Haiku improves only a little with the assurance alone. It needs both fixes: assurance plus the stated posterior brings it to 99%, matching the coders, who found both kinds of error. GPT gets sharper.

One thing does not go away: the obedience bias, tau above zero, remains for Sonnet and GPT.

## 14. Welfare (10:35 – 11:15)

Does mediation help? In Shapley's game, yes: mediated GPT and Sonnet players reach the CE level, while unmediated GPT sits at Nash. In Chicken, no: realised welfare never gets near the device's 10.5 and is mostly below Nash. The best CE makes the key recommendation binding, which is exactly where obedience leaks, and a single mutual dare costs twelve points.

## 15. Designing for the players (11:15 – 12:40)

Can we design better devices? On the left: leave slack, the best CE that keeps every Delta below minus epsilon. For GPT, obedience rises to 98% and mutual dares disappear. For Haiku, obedience stays at 88% whatever the slack, so welfare just falls with what the device promises.

On the right: response-aware design, maximising welfare under each model's fitted response. Without the CE restriction, the answer is always recommend A-A. That is not a CE: a player told A knows the other plays A, and gains one by daring.

I ran it. For Haiku, welfare is 11.35, better than every CE: Haiku obeys 89% of the time even though daring pays, so both usually swerve and earn 12. For GPT it collapses to 4.65; half the trials crash. The same device is the best or the worst, depending on who plays.

The plain logit cannot predict this. A belief model, where each player thinks the other obeys with probability q, does better: with predictions frozen before Sonnet played, it ranks all three models correctly, though it under-predicts the Claude models.

## 16. Conclusions (12:40 – 13:45)

Q1: can an LLM design a CE? On familiar games, if it reasons. On unfamiliar games, chain of thought mostly fails, but with an LP solver, Sonnet succeeds; the smaller models cannot formulate the constraints.

Q2: do LLM players obey exactly when they should? No. Obedience is a smooth logit in Delta, biased toward obeying, for all three models. Profitable advice is refused mainly because players expect the other to deviate: told to assume the other obeys, Sonnet becomes a best responder, and Haiku also needs the posterior.

The implication: being a CE is neither sufficient nor necessary for good play among LLMs. A mediator must be designed for the players it actually has: proving advice is incentive-compatible is not enough; it must be tested against the agents that receive it.

The main limitations: small games, one-shot play, one prompt family, and welfare differences mostly within noise.

## 17. Next steps (13:45 – 14:15)

Next, I would study repeated play: the assurance result says trust is the lever, so can a mediator earn it over time? I would build response models with an unconditionally obedient type, which is what the belief model misses for Haiku. And I would teach smaller models the LP formulation, so they can mediate unfamiliar games too.

Thank you.

---

## Recording checklist (from the handout)

1. **Record.** Record the slides full screen, using Zoom, OBS, or PowerPoint/Keynote's "record slide show" on the PDF. Then check the length is 12–15 minutes and the audio is clear.
2. **Upload.** Upload the video to YouTube as Unlisted, or to Google Drive with "Anyone with the link can view". The instructor must be able to play it in class without asking for access.
3. **Add the link to the slides.** Send me the link and I'll put it back on the title slide and the last slide and rebuild. The placeholder is removed for now.
4. **Submit.** Upload `slides.pdf` to the Canvas Presentation assignment by **Dec 1, 11:59 PM CST**. Then open the uploaded PDF and click the link from a logged-out or private browser window, to check it plays for someone else.
