**Language:** [한국어](CASE_STUDY.md) | **English**

# Baseball AI — Validation & Problem-Solving Case Studies

[← Back to README](../README_EN.md)

Dec 19, 2026

## Project Overview

Built an end-to-end baseball decision-support system for pitch sequencing, pitcher/batter development, game-theoretic pitch mixing, and automated scouting reports using two seasons of MLB Statcast data (2024–2025, ~1.4M pitches). Every model and prescriptive rule was evaluated out-of-sample on the following season; components that failed validation were redesigned or removed.

- **Goal**: Build a practical decision-support workflow similar to MLB/KBO club analytics platforms (e.g., Hanwha HITS) that coaches and players can use directly.
- **Data**: Pitch-level Statcast data (velocity, spin, movement, location, outcomes) and bat-tracking kinematics (bat speed, attack angle, contact point). OpenBiomechanics motion capture was referenced only for local prototyping visualization and excluded from this repository due to its license restriction on pro club personnel.
- **Deliverable**: A 4-menu Streamlit web app—Matchup Analysis (Defense/Sequencing, Offense/Approach, Game Theory, 3D Pitch Trajectory), Player Development (Pitcher, Batter, Player Similarity via deep-learning embeddings), Series Scouting Report, and AI Analyst (Claude tool use) ([Live Demo](https://baseball-ai-cho.streamlit.app)).

Four validation principles govern every decision:

1. **Strict Temporal Ordering**: Train on 2024, evaluate on 2025. Hyperparameters and calibration constants are chosen strictly inside 2024.
2. **Natural Experiments**: Any prescriptive recommendation ("change X to improve Y") is tested against players who actually changed X between 2024 and 2025.
3. **Explicit Uncertainty**: Player-clustered bootstrap 95% confidence intervals and measurement-noise ceilings are reported alongside headline figures.
4. **Discard What Fails**: Features without out-of-sample predictive power are redesigned or removed from the app, while retaining their failure logs.

Cases 1–9 below document the exact moments where models failed, how those failures were diagnosed, and how the system was revised.

![System Architecture](images/architecture.png)

The out-of-sample validation gate sits at the center of the architecture. Cases 1–3 show how features rejected at that gate were rebuilt.

## Case 1. Why Pitcher Release-Point Recommendations Failed

Recommending release-height or extension changes to boost whiffs failed completely when tested on 365 pitcher×pitch-type cases who actually shifted their release point year-over-year (**r = −0.06**). The model had mistaken cross-pitcher correlation for within-pitcher causality, so the development workflow was rebuilt around **pitch-shape targets** (**r = 0.28–0.29**).

**Question.** If a pitcher raises their release height or increases extension, will they generate more whiffs?

**Initial approach.** Take the pitcher's actual 2024 pitches, perturb only the release-point inputs, and re-score them through the swing/whiff model. For Paul Skenes, this produced: "raise release height +15 cm, higher arm slot → splitter whiff +2.1%p."

**Suspicion.** Raising release height reduces splitter drop, yet the model predicted *more* whiffs. The model was reacting to the raw release-height coordinate itself.

**Validation.** Collected 365 pitcher×pitch-type pairs that shifted release height, side, or extension by ≥8 cm (0.25 ft) between 2024 and 2025. Compared whiff-rate changes predicted using 2024 data alone against actual 2025 changes (adjusted for pitch-type league trends). Because single-season SwStr% carries ±2.6%p sampling noise, even an oracle predictor has an approximate correlation ceiling (noise ceiling) of **r ≈ 0.56**.

| Prediction Method | Correlation with Actual 2025 Change |
| --- | --- |
| Perturb release point directly (initial method) | −0.06 (fastballs −0.17) |
| Release point → learned movement shift → whiff | +0.06 |
| Actual observed pitch-shape change (movement + velo) only | +0.28 (fastballs +0.39) |

**Root cause.** The swing model learned a cross-sectional association ("pitchers who naturally throw from higher slots happen to miss more bats"), not a causal effect of altering release height. By contrast, sensitivity to pitch-shape changes validated cleanly with realistic calibration (actual ≈ 1.3× predicted).

**What changed.** Replaced the primary recommendation with **pitch-shape targets** (e.g., Skenes four-seam IVB +10 cm → whiff +4.2%p). Release-point what-if was demoted to a reference view computed strictly through the chain `release → movement shift → whiff`.

**Follow-up check.** The learned `release → movement` model got the direction right but explained only part of actual movement shifts (predicted 0.48 in vs. actual 1.22 in). Fitting pitcher-specific `release → movement` relationships did not beat the league-wide model (correlation diff −0.002), so personalization was kept informational only.

**Takeaway.** Observational what-if curves only prove that a model is sensitive to a feature—never bring a prescriptive change to a coach until it is checked against players who actually made that change.

## Case 2. When the Batter Swing Model Memorized Players

The initial batter swing model looked strong on validation correlation, yet recommended "keep your exact current swing" for elite hitters regardless of perturbation—the trees were using season-average swing metrics as a player ID. Separating pitch context from a low-parameter smooth swing-style equation fixed what-if behavior at a modest accuracy trade-off.

**Question.** How do whiff rate and contact quality respond to changes in bat speed, attack angle, and contact point?

**Initial approach.** Fed pitch features plus each batter's season-average bat-tracking metrics into LightGBM. Validated on 286 hitters (≥300 swings in both 2024 and 2025) who changed swings year-over-year: whiff correlation **0.40**, contact quality **0.59**.

**Anomaly.** For Aaron Judge and Shohei Ohtani, perturbing *any* swing parameter in *any* direction predicted worse outcomes. Season averages are nearly unique per batter, so the tree model identified individual hitters and memorized their outcomes; moving away from their training point turned them into "a different, worse hitter."

**Confirmation.** When tested on out-of-sample batters unseen during training, only 1 of 60 hitters had "current swing = optimal." The issue was not global predictive accuracy—it was local sensitivity around memorized training points.

**What changed.** Delegated pitch context (pitch type, location, count) to a pitch-only LightGBM offset, and modeled batter swing style with a smooth parametric equation of a few dozen coefficients (linear, quadratic, location interactions, and swing-metric cross terms such as `bat_speed × attack_angle`). Too few degrees of freedom to memorize individuals.

| Model | Whiff (r) | Contact Quality (r) | Per-Swing xwOBA (r) | Usable for What-If |
| --- | --- | --- | --- | --- |
| Initial (GBM with season averages) | 0.40 | 0.59 | 0.32 | No (memorizes players) |
| Redesigned (Pitch GBM + smooth style equation) | 0.42 | 0.48 | 0.26 | Yes |

Numbers are correlations between predicted and actual 2024→2025 changes across 286 hitters. We deliberately traded some contact-quality correlation to get a well-behaved what-if surface; calibration slope was also well-aligned (actual ≈ 0.8–1.1× predicted).

**Takeaway.** Predictive accuracy and counterfactual reliability are distinct goals. Features that act as player IDs boost prediction while breaking what-if analysis.

## Case 3. Should a Contact Hitter Really Swing More Upward?

The model told contact hitter Steven Kwan to raise his attack angle. Baseball intuition raised a red flag; stratifying actual 2024→2025 movers by bat speed showed that contact hitters gain virtually nothing per swing by swinging more upward. Adding archetype-specific rules and a "negligible gain" gate changed Kwan's recommendation to "maintain current style."

**Trigger.** Kwan sits near the bottom of MLB in bat speed (63.9 mph) and bottom 3% in attack angle, yet the model recommended `+4°` attack angle for a predicted gain of `+1.8` xwOBA points per swing.

**Empirical check.** Split the 286 hitters who changed attack angle between 2024 and 2025 into bat-speed tertiles. Actual outcome change per `+1°` attack angle:

| Batter Archetype | Whiff Rate | Contact Quality (xwOBA pts) | Overall Per-Swing xwOBA |
| --- | --- | --- | --- |
| Contact (slow bat) | +0.7%p | +5 | +0.4 (95% CI −1.4 to +1.9) |
| Balanced | +1.2%p | +2 | −2.3 |
| Power (fast bat) | +0.7%p | +12 | +1.6 |

For contact hitters, added whiffs cancel out the modest contact-quality gain, leaving net per-swing value near zero. Power hitters gain more than twice as much contact quality per degree—bat speed is required to turn loft into extra-base damage.

**Why the model missed it.**

1. Displayed tiny gains sitting well inside noise bounds as actionable recommendations.
2. Assumed attack-angle payoff was mostly uniform across bat speeds ("slow bat + loft = weak fly balls" was underweighted).
3. Extreme outliers like Kwan have sparse neighborhood support.

**What changed.**

1. **Archetype-specific objectives**: Contact hitters optimize contact quality without increasing whiffs; power hitters allow up to +1.5%p whiff trade-off for contact quality.
2. **Swing cross-terms**: Added explicit `bat_speed × attack_angle` interactions. The model now captures the direction for power hitters but still underestimates magnitude (+5 vs. actual +12), so archetype rules remain alongside it.
3. **"Negligible difference" gate**: Any gain smaller than one-third of natural year-to-year batter SD (per-swing 16.8 pts, contact quality 38.6 pts, whiff 3.3%p) displays as "maintain current style."
4. **Coupled contact point**: Moving contact point 1 inch further out front shifts attack angle by `+0.52°` and attack direction `0.98°` more pull-side (estimated from actual year-to-year hitter shifts), replacing independent sliders with coupled mechanics.

**Result.** Kwan's recommendation became "maintain current style (negligible difference)." Catching the ball out front increases loft and pull angle, which leaves no meaningful net benefit for a contact profile.

**Takeaway.** When a model conflicts with baseball domain knowledge, one of them is wrong—test which one in the data, then fix the model. Caveat: swing metrics and outcomes are measured contemporaneously within each season, so this check does not establish strict causality.

## Case 4. Game Theory — Do Hitters Anticipate, and Do MLB Pitchers Play Minimax?

Hitters whiff less often on predictable pitches in both seasons, and MLB pitchers as a whole play remarkably close to minimax equilibrium. The sole systematic departure replicating across both 2024 and 2025 is **0-2 offspeed**, which beats fastballs by **0.74–1.07 runs per 100 pitches**.

**Background.** Location recommendations validated cleanly on 2025 data, but pitch-type *rankings* ("which pitch is #1") did not. Hypothesis: throwing only the single best pitch lets hitters sit on it.

**Stage 1: Do hitters actually anticipate?** Measured how batter outcomes deviate from model expectations when a pitcher throws a pitch type 10%p more often than usual in a given count (strictly within the same pitcher × pitch type).

| Season | Swing Rate | Whiff Rate (given swing) | Run Value (per 100 pitches) |
| --- | --- | --- | --- |
| 2025 | +0.04%p \[−0.10, +0.16\] | −0.15%p \[−0.30, −0.00\] | −0.25 \[−0.32, −0.17\] |
| 2024 | +0.34%p \[+0.21, +0.48\] | −0.38%p \[−0.51, −0.23\] | −0.18 \[−0.25, −0.10\] |

Whiff rate drops in both seasons—when hitters expect a pitch, they make more contact. Run value appears to *improve* with higher usage due to selection bias (pitchers lean on pitches that work in that count). Because observational data cannot cleanly separate anticipation from pitcher selection, this limitation is documented explicitly.

**Stage 2: Inverse game theory for anticipation strength (β).** Modeled expected run value as `model_RV + β × (usage − baseline_usage)` and solved the mixed-strategy equilibrium (equalizing marginal value across active pitches). Fitting ~4,200 MLB pitcher×count cells yielded **β = 20** (cross-entropy **1.33** vs. **3.70** for pure "best pitch only"). However, static baseline usage achieves **1.30**, indicating the simple single-β form does not capture every count-specific adjustment.

**Stage 3: Minimax audit.** Under minimax indifference, all pitch groups used in the same situation should yield equal expected run value. Tested within pitcher × count × handedness fixed effects (~470 pitchers with ≥500 pitches, ~620k pitches/season):

- **League-wide**: Gaps across pitch groups are tiny (0.1–0.3 runs/100)—close to equilibrium. Unlike 2000s studies finding fastball overuse (Kovash & Levitt, 2009), breaking balls now surrender slightly more runs than fastballs.
- **0-2 offspeed**: Changeups/splitters beat fastballs by **−0.74** (2024) and **−1.07** (2025) runs/100 pitches—the *only* count×group cell whose 95% CI excludes zero in both seasons (0-2 fastball share remains ~43%).
- **Pitcher-level variation**: Year-over-year correlation of pitcher-specific gaps is only **0.11** (mostly noise), though pitchers whose fastballs underperformed in 2024 trimmed fastball usage slightly in 2025 (**r = 0.14**), consistent with gradual equilibrium adjustment.

![Offspeed minus Fastball RV by Count](images/offspeed_by_count.png)

*`minimax.pkl` (`build_minimax.py`) · MLB 2024–2025, ≥500-pitch pitchers, pitcher-clustered bootstrap*

Most counts cluster near zero, while hitter's counts (3-1) favor fastballs. Only 0-2 shifts decisively toward offspeed across two consecutive seasons.

**Shipped in the app.** `⚾ Matchup Analysis → ♟️ Game Theory` outputs count-specific mixed strategies (e.g., Skenes vs. Judge 1-1: four-seam 39% → 29%, changeup 5% → 11%; model expected RV/100: greedy +13.78, baseline +1.92, mixed +1.49). Because no randomized pitch-calling experiment exists to causally verify the mix payoff, it is presented transparently as a decision-support tool.

**Takeaway.** Game theory is not about picking the single best pitch—it is about choosing ratios that deny hitters a predictable look. Always check observational signals for selection effects.

## Case 5. Player Embeddings — Learning Representations Instead of Handcrafted Summaries

A multi-task neural network learning 16-dimensional batter and pitcher embeddings edged out the LightGBM + handcrafted-profile model on 2025 out-of-sample data, and averaging the two performed best overall. As expected, rookies without prior-season pitches see no embedding gain.

**Background.** Handcrafted batter summaries (overall whiff%, chase%, etc.) miss fine-grained tendencies such as vulnerability specifically to elevated four-seamers.

**Method.** Trained a multi-task PyTorch network (exported to pure NumPy for lightweight deployment) taking pitch context plus 16-dim batter/pitcher embeddings and element-wise pitch×player interactions, jointly predicting swing, whiff, run value, and contact quality. L2 regularization on embeddings acts as empirical-Bayes shrinkage for low-sample players. Trained on 2024, evaluated on ~710k 2025 pitches:

| Model | Swing AUC | Whiff AUC |
| --- | --- | --- |
| LightGBM + handcrafted profile (baseline) | 0.874 | 0.787 |
| Neural Net, embeddings disabled (ablation) | 0.865 | 0.775 |
| Neural Net + 16-dim embeddings | 0.877 | 0.792 |
| Ensemble average (LGBM + NN) | **0.880** | **0.797** |

- **Ablation proof**: Disabling embeddings inside the exact same network drops whiff AUC from 0.792 → 0.775.
- **Complementary signals**: Averaging beats both individual models.
- **Cold-start boundary**: For 2025 rookies (0 pitches in 2024), both models tie (swing AUC 0.867 vs. 0.867); the largest embedding gain appears in the 500–1,500 pitch bucket (whiff AUC 0.788 → 0.796).

**Baseball interpretability.** Cosine nearest neighbors in embedding space recover recognizable player archetypes without ever feeding batting average or scouting labels:

- **Steven Kwan** → Tyler Freeman, Miguel Rojas, Nico Hoerner, Jung Hoo Lee, Justin Turner (contact profiles)
- **Aaron Judge** → Teoscar Hernández, Giancarlo Stanton, James Wood (power profiles)

`🛠️ Player Development → 🧬 Player Similarity` visualizes the 2D PCA player map and nearest neighbors, useful for comps on limited-sample hitters.

**Extra gate before shipping into pitch recommendations.** AUC evaluates swing/whiff probabilities, whereas pitch-target rankings depend on run-value predictions:

- **Swing/whiff probabilities**: Confirmed identical gain using deployed model files (whiff AUC 0.787 → 0.797) → **adopted** for displayed probabilities on recommendation cards.
- **Run-value location ranking**: Tested head-to-head on 8,000 2025 pitches where LightGBM and the NN blend disagreed on target location (23–62% of pitches across weights 25–100%). No significant difference in actual outcomes (50% weight: **+0.13 [−1.30, +1.59]**). Distance-to-target slope was slightly steeper (+0.50 [+0.02, +0.98] per ft), but tested across 5 candidate weights → **held back**; kept LightGBM for location ranking.
- **Bonus audit catch**: Discovered the original location backtest had run against an earlier matchup model checkpoint; re-running on the current model confirmed the same conclusion.

**Takeaway.** Deep learning rarely beats strong gradient boosting as a generic replacement; it wins when given a clear structural job (learning latent player representations) verified via a clean ablation control.

## Case 6. Scouting Report — Shipping Only Validated Outputs in Coach Language

Automatically generates a 1-page-per-batter A4 series scouting packet for an opposing 9-man lineup × 3 starters. Every section was gated by validation evidence, and an initial "throw it middle-middle" artifact was diagnosed quantitatively and translated into coach-ready guidance.

![Scouting Report — Juan Soto Page](images/scouting_soto.png)

**Structure.** Per hitter: 5×5 hot/cold zone, pitch-group whiff (with calibrated 90% interval), chase, and xwOBA vs. league average, embedding comps, count × starter attack plan, and defensive alignment. Opposing lineup uses the team's most frequent 2024 starting lineup by batting order slot; our rotation uses the top 3 starters by starts.

**Evidence-gated design choices.**

- Location targets validated → shown per pitch type.
- Pitch-type rankings did not validate → replaced with game-theoretic pitch mixes (Case 4, β = 20).
- Swing/whiff probabilities use the LGBM + NN ensemble (Case 5).
- Defensive tips rely on observed spray distributions rather than modeled shift names, whose isolated effect was small.

**Problem.** In the first draft (Pirates starters vs. Yankees), nearly half of recommended targets—and almost 100% in 2-0 and full counts—were "middle-middle." The optimizer wasn't wrong mathematically: under 0.5 ft command scatter in hitter's counts, nibbling an edge risks a walk more than throwing over the plate hurts. Yet "throw it down the middle to Juan Soto" is unusable in a dugout.

**Quantifying the flatness.** Computing the expected run-value gap between the optimal middle target and the best edge target revealed a median difference of just **0.12 runs/100 pitches**—tiny relative to backtest uncertainty (±1.4). The real answer wasn't "middle is uniquely best"; it was "the surface inside the zone is nearly flat."

**Fix.** Whenever the middle-vs-edge gap is `< 0.3` runs/100, display the best edge target marked with `≈` (indifferent); when `≥ 0.3`, display "attack the zone ※" alongside the edge alternative and its explicit run cost (`+0.8`, etc.). Middle-middle callouts fell from **56% → 10%**, and layout was compressed from 3 pages to 1 A4 page per hitter via a count × starter matrix.

**Takeaway.** A model's raw `argmin` is not always a coachable instruction. When an objective surface is flat near its minimum, communicating that flatness quantitatively is part of the analyst's job.

## Case 7. Pitcher-Specific Command Error — Measurable Signal, Unchanged Decisions

Estimated pitcher-specific command scatter using single-intent fastball counts. The metric is year-to-year stable and predicts next-season walk rate, yet plugging it into location optimization yielded no backtest gain—so it is displayed as pitcher context only.

**Background.** Case 6's middle-middle issue assumed every pitcher shares the same 0.5 ft command scatter. Intuitively, elite command pitchers should get more edge targets.

**Challenge.** Public Statcast lacks catcher target coordinates, so observed pitch spread mixes intentional location changes with true execution error.

**Method.** Isolated single-intent counts (`3-0`, `3-1`, `2-0` fastballs where intent is overwhelmingly "throw a strike"). Computed mean horizontal/vertical scatter around each pitcher × batter-handedness mean location, applying empirical-Bayes shrinkage toward league average (~560 pitchers, median 45 pitches).

| Validation Check | Result |
| --- | --- |
| League-average command scatter | 0.69 ft (larger than assumed 0.5 ft; treated as an upper bound due to residual intent mix) |
| True between-pitcher SD | 0.06 ft |
| 2024 → 2025 stability | **r = 0.33 \[0.23, 0.43\]** (real pitcher trait, not pure noise) |
| 2024 command → 2025 BB% | **r = 0.37 \[0.28, 0.46\]** (prior BB% → 2025 BB% is 0.54) |
| Incremental value given 2024 BB% | Standardized coef **+0.10 \[−0.03, +0.22\]** (small) |

Face validity checks out: tightest scatter includes Steven Matz, Jameson Taillon, and Jacob deGrom; widest includes Aroldis Chapman and Joe Boyle.

**Head-to-head backtest (8,000 2025 pitches).** Recomputed location targets under three command assumptions and compared outcomes strictly on pitches where targets changed:

| Comparison | Pitches with Different Target | Actual Outcome Diff (New − Current, RV/100) |
| --- | --- | --- |
| League mean 0.69 vs. current 0.50 | 3,444 | −1.17 \[−2.71, +0.33\] |
| Pitcher-specific vs. league mean 0.69 | 462 | +1.59 \[−2.15, +5.64\] |

**Decision.**

- Keep pitcher-specific command out of the location optimizer: true pitcher spread (0.06 ft) is tiny relative to the mean (0.69 ft), changing only 462 targets with no gain.
- Keep league default at 0.50 ft: 0.69 ft includes residual intent variation, and its CI crosses zero.
- Display "Estimated Command Error" on scouting reports and the app's pitcher tab as validated contextual info.

**Takeaway.** A *measurable* trait (`r = 0.33`) is not automatically a *decision-changing* input. Every new feature must prove not just signal, but downstream decision lift.

## Case 8. Hierarchical Bayes — Honesty Over Accuracy, Plus 2024 Residual Calibration

Jointly estimated batter, pitcher, and batter×pitch-group random effects in a single hierarchical model. It achieved the best single-model whiff prediction, and more importantly produced honest uncertainty intervals: after diagnosing why initial coverage was narrow and calibrating **strictly inside 2024**, **89%** of 2025 actuals (**90%** for returning batters) fell inside the 90% interval (vs. **65%** for point estimates with sampling error alone).

**Background.** Previously, batter profiles were shrunk toward league average using hand-tuned pseudocounts before entering LightGBM, providing no uncertainty bounds on whether a batter's slider whiff rate truly differed from league average.

**Model.** `logit P(whiff) = pitch-only GBM offset (2-fold OOF) + batter u_b + pitcher v_p + batter×group w_bg`, with variance components `(τ_u², τ_v², τ_w²)` estimated from data via Laplace approximation + EM. Estimated standard deviations (logit scale) are **batter 0.38**, **batter×group 0.22**, and **pitcher 0.15**—confirming whiff rates are driven more by the hitter than the pitcher.

| Whiff (2024 Train → 2025 Holdout) | AUC | Logloss | Rookie Logloss |
| --- | --- | --- | --- |
| Pitch features only | 0.7813 | 0.4340 | 0.4484 |
| LightGBM + handcrafted profile (baseline) | 0.7873 | 0.4285 | 0.4513 |
| Neural Net + embeddings | 0.7918 | 0.4264 | 0.4576 |
| **Hierarchical Bayes** | **0.7928** | **0.4249** | **0.4474** |
| Hierarchical + NN ensemble | 0.7977 | 0.4204 | 0.4474 |

For swing prediction, Hierarchical Bayes trailed LightGBM+profile slightly (AUC 0.8721 vs. 0.8737).

**Are the intervals honest? Diagnosis & 2024-only calibration.** Initial validation showed 86% coverage on 90% intervals (slightly overconfident). Diagnosing coverage by sample size uncovered two distinct root causes:

1. **Coarse binomial sampling approximation**: The original simulator collapsed pitch-by-pitch whiff probabilities into a single group mean `Binomial(n, p̄)`, overstating small-sample variance by ~24% (whiff) to ~64% (swing) and masking severe under-coverage among high-volume batters (`n ≥ 200`). Switching to exact **pitch-level Bernoulli** draws revealed true uncalibrated coverage of **84%** (whiff) and **78%** (swing).
2. **Shrinkage-biased drift estimation**: The original `drift` step compared already-shrunk posterior means across 2024 halves, biasing the variance difference toward zero (`0.0000` for whiff). Replacing it with a **Paule-Mandel residual variance estimator** on **2024 first-half train → second-half test** (solving for additive logit variance `δ²` such that mean squared standardized residual equals 1—never touching 2025) yielded **whiff `δ² = 0.0239` (SD 0.155)** and **swing `δ² = 0.0282` (SD 0.168)**.

Out-of-sample 2025 coverage across 1,369 batter×group cells (≥50 swings in 2025, exact pitch-level Bernoulli):

| Whiff 90% Interval (2025 Holdout) | Overall | Returning Batters | Rookies | Median Width |
| --- | --- | --- | --- | --- |
| Point estimate + sampling error only | 65% | 67% | 51% | — |
| Hierarchical Bayes (uncalibrated) | 84% | 84% | 85% | 13.8%p |
| **Hierarchical Bayes (2024 `δ²` calibrated)** | **89%** | **90%** | **85%** | **15.6%p** |

Widening median interval width by just **+1.8%p** lifted returning-batter coverage from **84% → 90%**. Swing 90% coverage improved identically from **78% → 89%** (rookies **92%**, without blowing up prior intervals). Unseen rookies naturally receive wider intervals (~25%p), though rookie whiff coverage remains slightly narrow at 85%.

**Definition bug caught during rollout.** Initially, displayed rates were evaluated on "league-average pitches," which showed Juan Soto's breaking-ball whiff at 37%—contradicting his actual 23% stat line because Soto only swings at hittable pitches. Switched the display definition to "pitches this batter actually swung at" (post-calibration **25% [21–30]**), matching the validated definition.

**Decision.** Kept out of the main pitch-ranking blend (ensemble AUC lift was tiny: 0.7969 → 0.7977). Deployed calibrated `[90% intervals]` on scouting reports and the app's batter tab; scouting report "Key Takeaways" surface only traits whose interval lies completely outside league average.

**Takeaway.** Honest intervals enable a clean rule: *only speak when you're sure.* When coverage falls short of target, diagnose residuals by sample size to fix the statistical cause strictly in-sample (2024) so calibration holds out-of-sample (2025).

## Case 9. Retraining on Individual Swings — Higher Accuracy, Worse What-If

In Case 2, preventing player memorization cost contact-quality correlation (0.59 → 0.48). We tested whether training on individual swing measurements plus a batter random effect could recover that correlation. Swing-level accuracy surged, yet what-if prediction got *worse*—so the app was left unchanged.

**Idea.** Even the same hitter varies bat speed and attack angle swing-to-swing (~270k 2024 swings). Using a pitch-context GBM offset, a batter random intercept `u_b` (Case 8 style) to absorb baseline hitter talent, and per-swing smooth features forces swing coefficients to learn from *within-batter* variation—preventing player memorization. Check/defensive swings (bottom 10% of each batter's bat speed) were excluded.

**Result.** Validated on the exact same 286 movers as Case 2 (correlation between predicted and actual 2024→2025 changes):

| Model | Whiff (r) | Contact Quality (r) | Per-Swing xwOBA (r) | 2025 Swing-Level Whiff AUC |
| --- | --- | --- | --- | --- |
| B Initial (season avg in GBM, memorizes players) | 0.40 | 0.59 | 0.32 | 0.781 |
| **F Deployed app (smooth style equation)** | **0.42** | **0.48** | **0.26** | **0.780** |
| G Swing-level + batter random effect | 0.28 | 0.46 | 0.20 | 0.868 |
| H Style equation + within-batter deviation + random effect | 0.43 | 0.48 | 0.28 | 0.796 |

**The trap.** Model G boosted swing-level whiff AUC from **0.780 → 0.868**, yet performed significantly *worse* on what-if changes (whiff correlation diff **−0.14 [−0.24, −0.04]**, slope **0.33**—overstating changes ~3×). Two causes explain it:

- **Outcome leakage in per-swing kinematics**: A single swing's measured speed, attack angle, and contact point already partially reflect whether the hitter was fooled or late on that pitch, inflating per-swing AUC.
- **Within-swing timing ≠ seasonal mechanical change**: Swing-to-swing variance mostly reflects pitch-by-pitch timing adjustments rather than an intentional offseason swing overhaul.

Removing the random effect (`G0`) behaved nearly identically (0.30 / 0.47 / 0.25), confirming the culprit was swing-level features themselves.

**Ensemble check & selection-bias guard.** Blending F with Case 2's large-leaf GBM (`E`, ≥6,000 swings/leaf) lifted the 286-hitter validation to 0.48 / 0.58 / 0.34 (contact quality **+0.10 [+0.04, +0.15]** over F). Because 5 candidate models were compared on those same 286 hitters, we ran a clean check on **103 untouched hitters** (≥120 swings both seasons, <300 in at least one): whiff **−0.05**, contact quality **+0.08 [−0.00, +0.17]**, per-swing **+0.01**—inconclusive.

**Decision.** Keep F in production, discard G, and flag the F+E contact-quality blend for re-evaluation once 2026 data arrives. All models still understate attack-angle payoff for power hitters (actual +11.8 vs. modeled +2 to +6), left as an open limitation.

**Takeaway.** Whenever accuracy jumps suspiciously high, suspect target leakage in the inputs first. Whenever selecting among multiple candidates, verify the winner on an untouched group. Full log: `results/swing_hier_2025.txt`.

---

## Case 10. 2026 Blind Holdout — Catching an ABS Strike-Zone Schema Shift and Replicating 3 Core Findings

**Question.** Did our 2025 findings hold only for one season, or do they generalize untouched into a third season? Without retuning any model, rule, or `δ²` variance parameter, we evaluated three core pillars blindly on the **2026 MLB regular season (`711,835` valid pitches; `318,501` full-season bat-tracking swings)** via `validate_2026.py`.

**Unexpected catch — MLB's 2026 ABS Challenge changed Statcast's `sz_top`/`sz_bot` definition.** League whiff (`23.16% → 23.14% → 22.91%`) and swing (`48.01% → 47.77% → 47.70%`) rates barely moved across 2024–2026, yet scoring the 2024–2025 Hierarchical Bayes model on raw 2026 data produced a massive **`+2.70%p` whiff bias** and **`−2.34%p` swing bias**, pulling 90% coverage down to 79–80%. Inspecting feature distributions exposed the exact cause:

- **Root cause**: With the **2026 ABS Challenge System**, Statcast switched `sz_top`/`sz_bot` from per-pitch operator crouch tagging to fixed height-percentage bounds. Mean zone height (`sz_top − sz_bot`) shrank from **`1.830 ft` (2025) → `1.592 ft` (2026, −13.0%; `sz_top` −2.64 in)** and `std(sz_top)` collapsed `0.192 → 0.105`.
- **Effect**: Physical pitch height spread (`std(plate_z)` `0.964` vs. `0.966`) did not change, so dividing by a 13% smaller zone stretched `z_norm` outward by **`+14.3%`** (`std 0.532 → 0.608`). Pre-2026 models misread borderline 2026 pitches as balls outside the zone.
- **Alignment**: Mapping 2026 `sz_top`/`sz_bot` back to pre-2026 coordinates using only the box geometry of 544 returning batters (zero 2026 pitch-outcome leakage) restored `std(z_norm)` to `0.534` (vs. `0.532` in 2025).

**2026 Blind Validation Results Across 3 Core Pillars**

| Pillar | Raw 2026 (Unaligned ABS) | Zone-Aligned 2026 | 2025 Holdout (Ref) | Takeaway |
| --- | --- | --- | --- | --- |
| **Hierarchical Bayes Whiff** (`n = 339,528`) | Bias +2.70%p · AUC 0.7973 · 90% cov **79%** | Bias **+0.59%p** · AUC **0.7968** (ll 0.4204) · 2024 `δ²` cov **87%** (returning 87%, naive 66%) | AUC 0.7928 · cov 89% | Locked `2024 δ²` generalizes to 2026 once zone units match |
| **Hierarchical Bayes Swing** (`n = 711,835`) | Bias −2.34%p · AUC 0.8689 · 90% cov **80%** | Bias **+0.52%p** · AUC **0.8702** (ll 0.4468) · 2024 `δ²` cov **89%** (returning 88%, naive 62%) | cov 89% | Higher AUC + honest 90% calibration replicated |
| **Location Backtest** (`2024` model → 2026 `7,991` pitches) | ≤0.5 ft −3.53 vs. >1.5 ft +2.72 · H2H **+1.23** | ≤0.5 ft **−2.46** vs. >1.5 ft **+2.18** · H2H **−1.10 [−4.23, +2.37]** | ≤0.5 ft −2.58 vs. >1.5 ft +2.27 · H2H −4.27 | Distance gradient holds 2 years out, but 2-year-stale model narrows H2H edge → annual refresh needed |
| **Batter Swing Model F** (`2025→2026`, `278` full-season hitters) | — (zone-independent) | Whiff **r = +0.392** (slope 0.76) · Contact quality **r = +0.437** (slope 0.95) · Per-swing **r = +0.319** | Whiff 0.42 (0.78) · Contact 0.48 (1.09) | Full-season correlation and calibration replicate cleanly |
| **Attack Angle +1° Archetype Rule** (`2025→2026`) | — | Contact per-swing **−0.07 [−1.3, +1.2]** · Power contact quality **+5.56** (F pred **+5.53**) | Contact +0.4 · Power +11.8 (F +5.5) | Resolves Case 9's open puzzle—on 2 full bat-tracking seasons, F (+5.53) matches actual (+5.56) |

**Takeaway.** Silent upstream schema changes can break production sports models as severely as overfitting. Testing blindly on 2026 proved the necessity of monitoring tracking definitions (ABS zone units) and annual retraining for matchup models, while confirming two-year out-of-sample replication for Hierarchical Bayes calibration and Batter Swing Model F. Full log: `results/val_2026_summary.txt`.

---

## Case 11. Starter Fatigue, Third-Time-Through-the-Order (TTO) Decomposition, and Bullpen Pull Timing (2024–2025 → 2026)

**Question.** How large is the true TTO penalty once manager survivorship bias is removed? Which aspects of late-outing fade repeat across seasons—physical stuff loss or individual TTO run-prevention collapse? Trained on 2024–2025 (`9,602` starts, `211,438` starter PAs) and evaluated blindly on 2026 (`4,858` starts, `104,230` starter PAs) via `build_tto.py`.

**Trap 1 — Manager survivorship bias.** Raw 2024–2025 starter `xwOBA` climbs `0.311 (TTO 1) → 0.321 (TTO 2) → 0.334 (TTO 3)` and then *appears to drop* to `0.327` in `TTO 4+`, because managers only leave dominating starters in for the 4th time through. Controlling for **within-start fixed effects (`game_pk × pitcher` FE + prior batter quality + platoon)** exposes the true monotonic penalty:

- **2024–2025 Within-Start FE**: `TTO 2 +12.2 [+8.5, +15.5]` → `TTO 3 +24.3 [+20.0, +28.4]` → **`TTO 4+ +29.1 [+6.0, +56.9]`** xwOBA pts (`wOBA +12.6 / +29.4 / +37.0`)
- **2026 Blind Within-Start FE**: `TTO 2 +16.9 [+11.6, +21.3]` → `TTO 3 +30.1 [+23.2, +37.3]` → **`TTO 4+ +41.8`** (`wOBA +16.9 / +25.9 / +43.2`)

**Physical fade is highly repeatable; individual TTO run penalty is noise (`2024–2025 → 2026`, `n = 152` starters).**

| Pitcher Metric (`TTO 3 − TTO 1`) | 2024–2025 → 2026 `r` [95% CI] | Decision |
| --- | --- | --- |
| **Fastball velocity drop (`mph`)** | **`+0.657 [+0.565, +0.740]`** (slope 0.58) | **Shipped** on pitcher tab |
| **Release-height drop (`in`)** | **`+0.636 [+0.548, +0.722]`** (slope 0.63) | **Shipped** on pitcher tab |
| **Vertical break change (`in`)** | **`+0.425 [+0.274, +0.557]`** (slope 0.55) | **Shipped** on pitcher tab |
| Individual `xwOBA` TTO penalty | `+0.056 [−0.070, +0.178]` | **Dropped** — noise; use league FE penalty |
| Individual `wOBA` TTO penalty | `−0.052 [−0.193, +0.099]` | **Dropped** — zero repeatability |

Similarly, the 4+-pitch-arsenal TTO 3 mitigation (`−2.3 [−9.8, +6.3]` / `−8.1 [−20.1, +2.9]`) and standalone in-game `−1 mph` drop (`−1.1` / `−2.6`) both spanned zero and were excluded as standalone rules.

**Trap 2 — Pitch-count confounding in pooled regression (`pc_100 = −95.2`).** Including both `TTO` and `pitch_count` (`r = 0.972`) in pooled Ridge flipped `pc_100` to **`−95.2` pts** (predicting 95 pitches outperforms 75!) because high-K aces throw more pitches per batter and survive deeper into starts. Discarded in favor of an **FE-Anchored Pull Model** that locks the unbiased 2024–2025 within-start FE TTO offsets (`+12.2 / +24.3 / +29.1`) and learns baseline pitcher/batter/platoon terms separately.

**2026 Blind Backtest (`103,368` starter PAs vs. 2026 actual mean fresh reliever `xwOBA 0.309` / `wOBA 0.320`).**

| Model Pull-Gain Bucket (`Starter − Avg Reliever`) | 2026 PAs | Pred `xwOBA` | Actual 2026 `xwOBA` [95% CI] | Actual vs. Reliever | Actual `wOBA` |
| --- | --- | --- | --- | --- | --- |
| **Strong Keep (`< −10 pts`)** | 5,729 | 0.297 | **0.274** [0.265, 0.283] | **−34.7 pts** | 0.285 |
| Lean Keep (`−10 to 0`) | 27,243 | 0.308 | **0.299** [0.295, 0.304] | −9.6 pts | 0.308 |
| Borderline (`0 to +10`) | 31,871 | 0.318 | **0.316** [0.312, 0.320] | +6.9 pts | 0.325 |
| Lean Pull (`+10 to +20`) | 23,597 | 0.329 | **0.334** [0.330, 0.339] | **+25.4 pts** | 0.342 |
| **Strong Pull (`+20 pts+`)** | 14,928 | 0.343 | **0.347** [0.342, 0.354] | **+38.5 pts** | 0.345 |

Every bucket separates cleanly with zero overlapping 95% CIs (`0.274 → 0.347`, **+73 pts spread**). Even top-15% starters reach `0.329` expected `xwOBA` in TTO 3—`+19 pts` worse than an average fresh reliever (`0.310`) and `+29 pts` worse than a platoon-advantaged reliever (`0.300`). Validated physical fatigue profiles and the FE-anchored pull table are live on the Defense → Pitcher Arsenal tab. Full log: `results/tto_2026.txt`.


---

## Case 12. Catcher Framing & 2026 ABS Challenge Value Shift (2024–2025 vs. 2026)

**Question.** How much catcher framing value survived MLB's 2026 **ABS Challenge System**? Did framing shrink uniformly across the strike zone or shift across borders? Evaluated on **`1,053,424` taken pitches** (`0%` missing `fielder_2`, 148 catchers) across 2024–2026 and **`2,662` PA-ending 2026 ABS pitch challenges** via `build_framing.py`.

**Model (reusing Case 8 Hierarchical Bayes).** Each season fits a game-grouped 2-fold OOF LightGBM baseline using only pitch coordinates (`plate_x`, `plate_z`, `sz_top`/`sz_bot`), count, handedness, and pitch shape, followed by crossed random effects (`build_hier.fit_re`, Laplace + EM) for **`catcher`, `game_pk` (absorbing both home-plate umpire bias and park calibration since Statcast `umpire` is null), `pitcher`, and `batter`**. Expected extra strikes are weighted by pooled 2024–2026 empirical count run values (`0-0` 0.072 to `3-2` 0.584 runs) to produce **EB Framing Runs with 90% credible intervals**.

**Finding 1 — A sharper zone compressed catcher Framing Runs SD by −41.7%.**

| Season | Taken Pitches | Base OOF AUC / LogLoss | `τ_catcher` | `τ_game` (Ump+Park) | Qualified Runs SD (P90−P10) | Max / Min Runs | H1→H2 OOF ΔLogLoss |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2024 (Pre-ABS) | 343,592 | 0.9851 / 0.1471 | 0.186 | 0.354 | **5.42** (13.76) | +20.5 / −9.5 | +4.43 bps |
| 2025 (Pre-ABS) | 353,336 | 0.9861 / 0.1418 | 0.139 | 0.342 | **4.19** (9.55) | +17.6 / −9.1 | +2.72 bps |
| **2026 (ABS Challenge)** | **356,496** | **0.9908 / 0.1151** | **0.161** | **0.297 (−14.7%)** | **2.80 (−41.7%)** (7.02) | **+8.7 / −6.0** | **+0.78 bps (−78%)** |

Log-odds `τ_catcher` (`0.161`) did not vanish, yet a much sharper league-wide strike zone (OOF LogLoss `0.1445 → 0.1151`) and **`−14.7%` lower umpire/park variance (`τ_game`)** cut qualified catcher Framing Runs SD by **`−41.7%`** and more than halved the top framing ceiling (`+20.5 / +17.6 → +8.7` runs; e.g., Patrick Bailey `+2.37 → +0.62 runs/1k`). Within-season H1→H2 out-of-sample LogLoss lift from catcher identity also fell `78%` (`+3.58 → +0.78 bps`).

**Finding 2 — Framing did not disappear; vertical framing shrank while horizontal edge framing held steady.**
- **Cross-season out-of-sample repeatability** (prior EB → next-season raw unshrunk runs/1k): `2024→2025` **`r = +0.562 [+0.335, +0.720]`** vs. `2025→2026` **`r = +0.458 [+0.273, +0.639]`** (`2024–25→2026`, `n = 61`, **`r = +0.463`, slope `0.56`**). Top-third 2024–25 framers compressed from `+0.91 → +0.49 runs/1k` while bottom-third stayed at `−0.74/1k`.
- **Four-border decomposition**: In fixed physical coordinates, 2026 ABS dropped top-band called strikes by **`−16.8%p`** (`60.2% → 43.4%`) and raised bottom-band strikes by **`+10.0%p`** (`63.8% → 73.8%`). Catcher `τ_catcher` shrank **`−23.6%` on the top edge** and **`−25.8%` on the bottom edge**, while **inside (`+3.0%`) and outside (`+6.6%`, repeatability `r = +0.373 → +0.453`) held firm**.

**Trap — Terminal-PA censoring in Statcast ABS challenges & uncensored `3-2` full-count analysis (`n = 989`).** Because Statcast `des` only logs plate-appearance-ending events, non-`3-2` counts suffer **100% / 0% censoring** (`0-2~2-2` logs only defense overturns and offense confirmations; `3-0~3-1` does the exact inverse). Only **`3-2` full counts (`n = 989`)** end the PA unconditionally regardless of outcome:
- **Uncensored `3-2` overturn rate**: **Defense `43.9%` (`217/494`) [39.7, 48.2%]** vs. **Offense `38.4%` (`190/495`) [33.9, 42.6%]** (`+5.5%p [−0.1, +12.0%p]`). Each overturned `3-2` pitch flips expected runs by `0.584` (`|ΔRE| = 0.297` one-sided from 3-2 baseline; `|ΔWPA| = 2.86%p`).
- **Border asymmetry on `3-2`**: Defense dominated **top (`50.5%` vs. offense `27.7%`, `n = 146`)** and **bottom (`50.3%` vs. `39.8%`, `n = 381`)** challenges; batters only led on **inside (`39.2%` vs. `31.8%`, `n = 181`)**.
- **Unconfirmed hypothesis**: Continuous correlation between 2024–25 framing skill and 2026 opponent challenge rate (`r = +0.118 [−0.093, +0.318]`) or `3-2` batter overturns (`r = +0.141 [−0.096, +0.366]`) leaned positive (top-third 40.1% vs. bottom-third 30.7%) but spanned zero on single-season volume, so individual targeting is not claimed as proven.

**Takeaway.** Challenge-era ABS does not eliminate framing—it **halves its run ceiling (−41.7% SD) and shifts relative edge value from vertical to horizontal borders**. Shipped in the app under **Player Development → 🧤 Catcher · ABS**; full log in `results/framing_abs_2026.txt`.

---

## Case 13. 3D Pitch Tunneling, `arm_angle`, Stuff+/Location+ Decomposition & Berkson's Paradox (2024–2025 → 2026)

**Question.** Between pure pitch physics (`Stuff+`), release `arm_angle`, pure command (`Location+`), and **3D Pitch Tunneling**, which actually predicts next-season MLB pitching performance? Trained solely on 2024–2025 (`1,394,650` pitches, `1,034,660` sequential pairs) and evaluated blindly on 2026 (`711,143` pitches, `527,630` pairs, `235` qualified pitchers) via `build_tunneling.py`.

**3D Ballistic Physics Verification.** Anchoring Statcast `y0 = 50 ft` kinematics (`vx0–az`) at home plate reconstructs 3D trajectory coordinates at the batter decision/tunnel point (**`y = 23.8 ft`**, ~150 ms pre-plate) and post-tunnel separation (`post_break_in`). Back-projected release-point median error is **`0.05 in` (~1.3 mm)** in 2024–2025 (`0.99 in` in 2026).

**Finding 1 — Pure physics `Stuff+` (with `arm_angle`) beat 2-year actual `FIP` and `xwOBA` on 2026 blind forecasting (`n = 235`).**

| 2024–2025 Predictor | 2026 Actual `FIP` (r) | 2026 Actual `xwOBA` (r) | 2026 Actual `K-BB%` (r) | 2026 Actual `Whiff%` (r) |
| --- | --- | --- | --- | --- |
| Prior Actual `FIP` | +0.470 [+0.36, +0.57] | +0.451 [+0.34, +0.55] | +0.469 [+0.36, +0.57] | +0.400 [+0.28, +0.51] |
| Prior Actual `xwOBA` | +0.421 [+0.30, +0.53] | +0.497 [+0.39, +0.60] | +0.486 [+0.37, +0.60] | +0.471 [+0.34, +0.59] |
| `Stuff+` (no `arm_angle`) | +0.462 [+0.34, +0.57] | +0.541 [+0.44, +0.63] | +0.546 [+0.41, +0.66] | +0.562 [+0.40, +0.70] |
| **`Stuff+` (`arm_angle` + residuals)** | **+0.471** [+0.34, +0.58] | **+0.561** [+0.46, +0.65] | **+0.551** [+0.42, +0.67] | **+0.566** [+0.40, +0.71] |
| **`FIP + Stuff+` Blend** | **+0.542** [+0.42, +0.64] | **+0.583** [+0.48, +0.67] | **+0.588** [+0.47, +0.69] | +0.557 [+0.42, +0.68] |
| `Location+` (standalone, count-centered) | −0.124 [−0.24, +0.00] | −0.129 [−0.25, −0.01] | −0.013 [−0.13, +0.10] | −0.219 [−0.34, −0.09] |
| `3D Tunnel Tightness (−dist)` | −0.084 [−0.20, +0.04] | −0.084 [−0.21, +0.04] | −0.006 [−0.12, +0.11] | −0.122 [−0.25, +0.01] |
| `Post-Tunnel Separation (+break)` | +0.081 [−0.05, +0.21] | +0.037 [−0.08, +0.15] | **+0.199** [+0.08, +0.32] | **+0.193** [+0.07, +0.31] |

Without seeing a single historical hit, walk, or run, **`Stuff+`** (`r = +0.860` year-to-year stability) outperformed 2-year actual `FIP` and `xwOBA` at forecasting 2026 `xwOBA`, `K-BB%`, and `Whiff%`. Adding `arm_angle` (`r = +0.973` stability) and arm-angle-adjusted movement residuals consistently lifted 2026 whiff AUC (`0.6384 → 0.6415`, `+3.14 × 10⁻³`) and `xwOBA` forecast correlation (`+0.541 → +0.561`).

**Trap & Finding 2 — Count-weight confounding & Berkson's Paradox (MLB selection collider bias) in `Location+`.**
1. Training `Location+` on count-agnostic `rv_cn` penalized `0-2` chase balls and rewarded `3-0` center-cut strikes. Switching to count-specific demeaned run values (`rv_loc`) jumped 2026 pitch-level `R²` from `0.0488 → 0.0655`.
2. Yet standalone pitcher `Location+` still showed near-zero/negative correlation with `FIP` (`−0.124` cross-year, `−0.047` in-year). Checking 2026 qualified pitchers (`n = 265`) revealed **`corr(Stuff+, Location+) = −0.173`**—classic **Berkson's Paradox**: soft-tossing pitchers only survive in MLB with elite command, while elite-stuff power arms (`Mason Miller: Stuff+ 126.8, Loc+ 98.4, FIP 1.16`) dominate despite average command. The two metrics divide labor cleanly—**`Stuff+` drives `K%` (`r = +0.628`)**, **`Location+` drives `BB%` (`r = −0.657`)**—and controlling for `Stuff+` multiplies `Location+`'s partial correlation **2–4×** (`K-BB% +0.147 → +0.302`, `xwOBA −0.042 → −0.175`, `FIP −0.047 → −0.152`).

**Finding 3 — 3D Pitch Tunneling separates sequencing value from season-level forecasting.**
- **Pitch-sequence execution (confirmed)**: Across `352,118` mixed-pitch 2026 pairs, tight tunnels (`Q1: 0–6.2 in` at `y = 23.8 ft`) suppressed runs by **`−0.425 runs/100 pitches`** vs. wide tunnels (`Q4: 14.1+ in`) *even after controlling for `Pitching+`* (`−0.048 ± 0.116` vs. `+0.377 ± 0.094`, >5σ; `FB → Sec`: `+0.101` vs. `+0.440`).
- **Season-level forecasting (rejected)**: Despite strong repeatability (`r = +0.692`), pitcher-average `tunnel_dist_in` had **zero** partial correlation with 2026 `K-BB%` (`r = −0.004 [−0.143, +0.135]`) or `FIP` (`+0.036`) given `Stuff+` and `Location+`. Only post-tunnel separation (`post_break_in`, `r = +0.760` stability) showed modest secondary signal (`K-BB% r = +0.199`, partial `+0.153`).

**Takeaway.** Combining prior `FIP` with `Stuff+` achieved the strongest 2026 blind forecast (`FIP r = +0.542`, `K-BB% +0.588`), while `Location+` must always be read conditional on `Stuff+` due to MLB roster selection bias. Shipped in the app under **Player Development → 🔥 Stuff & Tunneling**; full log in `results/tunneling_2026.txt`.

---

## Case 14. Batted-Ball Quality, Spray-Adjusted `sxwOBA`, and Post-Shift-Ban Infield Positioning (2024–2025 → 2026)

**Question.** Official Statcast `xwOBA` uses only exit velocity (`EV`) and launch angle (`LA`), ignoring spray direction. Does spray-adjusted `sxwOBA` actually improve next-season batter forecasting? And after MLB's 2023 shift ban, how much does `Infield shade` actually save on pulled/middle grounders vs. cost on opposite-field grounders? Trained on 2024–2025 (`244,273` BIP) and evaluated blindly on 2026 (`123,321` BIP, `217` qualified batters) via `build_batted_ball.py`.

**Finding 1 — Huge descriptive leap vs. honest predictive limit.**
- **2026 blind single-batted-ball accuracy (`n = 123,321`)**:
  - Official `xwOBA` (`EV+LA`): `RMSE 0.4306` · `R² 0.4345`
  - **`sxwOBA` (`EV+LA+Spray`)**: **`RMSE 0.3686`** (`−0.0620 [−0.0637, −0.0603]`) · **`R² 0.5857` (+0.1512)** — lifting grounders `0.141 → 0.275`, line drives `0.248 → 0.466`, and fly balls `0.539 → 0.701` (`0.715` with park `pxwOBA`).
  - Fixes systematic undervaluation of repeatable pulled-air hitters (`Pull-Air%` stability `r = +0.762`, spray bonus `r = +0.517`): e.g. 2026 **Nolan Arenado** official `0.328` → `sxwOBA 0.403` (actual `0.406`), **Isaac Paredes** `0.311` → `0.373` (actual `0.365`), **Spencer Torkelson** `0.402` → `0.445` (actual `0.442`).
- **Next-season `wOBAcon` forecasting (`2024–25 → 2026`, `n = 217`)**:
  - Calibration RMSE improved from official `45.5 pts` → `sxwOBA 44.1 pts` → **`pxwOBA 43.8 pts`**, yet rank correlation `r` did **not** beat official `xwOBA` (`+0.596` vs. `sxwOBA +0.585`, `Δr = −0.012 [−0.044, +0.018]`; fly-ball-only `air_sxwOBA +0.575`; `pxwOBA +0.592`).
  - Even after removing spray and park, `wOBA − pxwOBA` still repeated at `r = +0.284 [+0.141, +0.414]`, led by elite speedsters (**Oneil Cruz** `0.464` vs. actual `0.547`; **Jackson Chourio** `0.385` vs. `0.450`), pointing to sprint speed as the remaining unmodeled driver.

**Finding 2 — Post-shift-ban `Infield shade` tradeoff replicates across 2024–2025 and 2026 (within-batter FE + `EV·LA·Spray` controlled).**

| Ground-Ball Direction (`Infield shade` vs. `Standard`) | 2024–2025 BABIP Δ [95% CI] | 2026 Blind BABIP Δ [95% CI] | 2026 `wOBA` Δ |
| --- | --- | --- | --- |
| **Pulled GB (`Pull > 12°`)** | **`−11.5`** [−18.8, −5.0] pts | **`−14.2`** [−24.3, −4.4] pts | −16.9 pts |
| **Up-the-Middle GB (`−12° to +12°`)** | **`−31.6`** [−48.3, −17.6] pts | **`−43.6`** [−73.4, −19.4] pts | −40.7 pts |
| **Opposite-Field GB (`Oppo < −12°`)** | **`+44.1`** [+23.5, +65.3] pts | **`+37.9`** [+5.2, +68.1] pts | +28.5 pts |
| **All Ground Balls (NET)** | `−5.3` [−11.0, +0.9] pts | **`−11.2`** [−19.9, −2.2] pts | **−13.4 pts** |

Because shaded pull hitters send ~63% of grounders to the pull side vs. ~11% opposite-field, `Infield shade` delivers a clean net defensive gain (`−11.2 pts` BABIP / `−13.4 pts` wOBA in 2026) even under the shift ban. By contrast, `Strategic` alignments (`+17.7 / +25.0 pts` BABIP) mix infield-in and bunt-defense states where infielders intentionally trade ground-ball range to prevent runs at home.

**Takeaway.** Massive in-sample/batted-ball `R²` gains (`+0.151`) do not automatically translate into higher year-over-year forecast correlation `r`. `sxwOBA` is deployed for in-season batted-ball diagnosis and pull-air evaluation alongside replicated infield-positioning tradeoffs under **Player Development → 📊 Batted Ball & Defense**; full log in `results/batted_ball_2026.txt`.
## Validation Summary

Cases 1–9 were trained on 2024 and evaluated on 2025; Case 10 blindly tested the untouched models again on the 2026 regular season. Brackets denote 95% confidence intervals. Run values are expected opposing runs per 100 pitches (negative = pitcher-favorable).

| Component | Validation Design | 2025 Out-of-Sample Result | Decision |
| --- | --- | --- | --- |
| Pitch location recommendation | RV by distance to target, pitcher/count adjusted | Within 0.5 ft **−2.58**, >1.5 ft **+2.27**; deviating toward target vs. habit: **−4.27 \[−7.10, −1.57\]** | Shipped |
| Pitch-type ranking | RV by recommended pitch rank | #1 −0.18 vs. #3+ +0.36 (overlapping CIs) | Dropped → game-theory mix (Case 4) |
| High fastball vs. fly-ball hitters | 2025 2nd half, fly-ball vs. ground-ball hitters | Both profiles favor high fastballs (−0.56, −0.44); interaction **−0.12 \[−0.68, +0.47\]** | Rejected profile-specific claim |
| Release point → whiff | 365 release-shift cases (noise ceiling 0.56) | **r = −0.06** | Dropped (Case 1) |
| Pitch shape → whiff | Same 365 cases | **r = 0.28–0.29**, slope 1.2–1.4 (unexaggerated) | Shipped → pitch-shape targets |
| Personalized release → movement | 1,143 cases, league vs. pitcher-specific | 0.045 vs. 0.049 (both near zero) | Context only, no personalization |
| Batter swing model | 286 swing-change hitters | B (0.39 / 0.59) memorized players → F (**0.42 / 0.48**, slopes 0.78 · 1.09) | Shipped F (Case 2) |
| Raising attack angle | Bat-speed tertiles | Power contact quality **+11.8/° \[7.9, 16.1\]**; Contact per-swing **+0.4 \[−1.4, +1.9\]** | Archetype rules (Case 3) |
| Player embeddings | ~710k 2025 pitches, AUC | Whiff 0.787 → 0.792 (ensemble **0.797**); ablation 0.775 | Shipped for map & probabilities (Case 5) |
| Ensemble RV location ranking | Head-to-head on disagreement pitches | Weights 25–100% all null (50%: **+0.13 \[−1.30, +1.59\]**) | Held back, kept LGBM (Case 5) |
| Batter anticipation | +10%p count usage shift | Whiff drops both seasons; RV confounded by selection | Partial evidence, caveat noted |
| Minimax equilibrium | Pitcher×count×hand FE, two seasons | Near equilibrium overall; **0-2 offspeed** replicates; pitcher r = 0.11 | League finding only (Case 4) |
| Pitcher command error | 3-ball/2-0 fastball scatter | 2024→2025 **r = 0.33**; 2025 BB% **r = 0.37** | Pitcher context only (Case 7) |
| Command scatter in optimizer | 0.5 vs. 0.69 vs. pitcher-specific backtest | 0.69: −1.17 \[−2.71, +0.33\]; pitcher-specific: +1.59 \[−2.15, +5.64\] | Kept 0.50 ft default (Case 7) |
| Hierarchical Bayes (whiff) | 2025 AUC/logloss + exact Bernoulli 90% coverage | AUC **0.7928** (best single); uncal 84% → 2024 `δ²` calibrated **89%** (returning **90%**, naive 65%) | Shipped calibrated intervals (Case 8) |
| Swing-level + random effect | Same 286 + 103 untouched hitters | Swing AUC 0.780 → 0.868 yet what-if whiff **−0.14 \[−0.24, −0.04\]**; ensemble unconfirmed on 103 | Dropped, kept F (Case 9) |
| **2026 Blind Holdout (3 pillars)** | 2026 regular season `711,835` pitches (after aligning −13% ABS `sz_top`/`sz_bot` shift) | HB whiff AUC **0.7968** · 90% cov **87%** / swing **89%** (2024 `δ²`), Batter F `25→26` **0.39 / 0.44** (Power +5.56 vs. F +5.53), 2024 location **−2.46 vs. +2.18** (H2H −1.10) | 2-yr replication + schema guard & annual refresh evidenced (Case 10) |
| **Starter Fatigue & TTO Pull Timing** | 2024–2025 within-start FE → 2026 blind (`103,368` PAs · 152 starters) | 2026 FE TTO 3 **+30.1 pts**; velo/arm-drop repeatability **`r = 0.66 / 0.64`** vs. individual TTO xwOBA **`r = 0.056`** (dropped); FE-anchored backtest **0.274 → 0.347** (+73 pts) | Shipped physical fade + FE pull table; dropped individual TTO & pooled pitch count (Case 11) |
| **Catcher Framing & 2026 ABS Shift** | 1.05M taken pitches (2024–2026) HB + `3-2` uncensored challenges (`n = 989`) | Qualified Runs SD **−41.7%** (`5.42/4.19→2.80`), `τ_game` **−14.7%**, vertical `τ` **−24–26%** vs. horizontal intact, `24–25→26` **`r = 0.46`** (slope 0.56); `3-2` Def 43.9% vs. Off 38.4% | Shipped Catcher·ABS view; held back individual challenge-targeting claim (`r=0.12`, CI spans 0) (Case 12) |
| **3D Tunneling, `arm_angle`, Stuff+/Location+** | 2024–25 1.39M pitches → 2026 blind 711k pitches · 235 pitchers (`y=23.8ft` physics err `0.05in`) | **`Stuff+` 26 xwOBA `r=+0.561`** (beats prior FIP `+0.451`), **`FIP+Stuff+` `r=+0.542`/`+0.588`**; Berkson's Paradox (`corr −0.173`, `Loc+`→`BB% −0.657`, partial `K-BB% +0.302`); tight vs. wide tunnel **−0.43 RV/100** (null pitcher forecast) | Shipped Stuff+/Loc+/Tunneling view; dropped avg tunnel dist from pitcher forecasting (Case 13) |
| **Spray `sxwOBA` & Infield Positioning** | 2024–25 244k BIP → 2026 blind 123k BIP · 217 batters + within-batter FE | BIP `R²` **0.435 → 0.586** (RMSE `−0.062`), next-yr RMSE `45.5→43.8` (`r` tied `0.59`); Infield shade **−14.2 Pull / −43.6 Middle vs. +37.9 Oppo → −11.2 net** | Shipped `sxwOBA` diagnosis & defense tradeoff; avoided overclaiming forecast `r` (Case 14) |

All failed validation scripts (`validate_release.py`, `backtest.py`, `build_swing_hier.py`) remain in the repository for full transparency.

## Tech Stack, Limitations, and Next Steps

**Tech Stack**

- **Data**: MLB Statcast 2024–2026 (`pybaseball`), ~2.1M pitches including bat-tracking kinematics and 2026 ABS challenge logs.
- **Modeling**: LightGBM (matchup, swing, batted ball), logistic/ridge parametric style equations, PyTorch multi-task neural network with player embeddings (exported to NumPy), Hierarchical Bayes (Laplace approximation + EM + Paule-Mandel residual calibration).
- **Statistics**: Fixed effects, player-clustered bootstrap, empirical-Bayes shrinkage, seasonal natural experiments, measurement-noise ceilings.
- **Game Theory**: Mixed-strategy equilibrium (indifference principle) and inverse estimation of anticipation parameter β.
- **AI Analyst & App**: Claude API tool use (11 grounded tools, zero fabricated numbers), Streamlit + Plotly, automated UI checks via `AppTest`.

**Limitations**

- **Observational data only**: Pitch-mix optimization and anticipation effects on run value are not causally identified without randomized experiments.
- **No motion-capture kinematics**: Development recommendations end at ball-flight and bat-tracking targets; mechanical cueing belongs to coaches and biomechanics labs.
- **Individual prediction noise**: Year-over-year correlations (~0.3–0.5) are useful in expectation but noisy for individual players, motivating explicit uncertainty intervals.
- **Park & tracking drift**: Partially mitigated via park/season adjustments, not eliminated.
- **Pitcher–batter focus**: Baserunning and fielder range are excluded.

**Next Steps**

1. **Catcher target coordinates**: Re-run Case 7 command modeling once club-internal catcher framing/target tracking data is available.
2. **KBO / TrackMan transfer**: Port the pipeline to KBO TrackMan data, where smaller league samples make Hierarchical Bayes (Case 8) even more impactful.
3. ~~90% interval calibration~~ → **Done.** Fixed pitch-level Bernoulli simulation and added 2024 H1→H2 Paule-Mandel residual variance (`δ²`), lifting 2025 holdout coverage from 84% → **89%** (returning batters **90%**, swing 78% → **89%**) (Case 8).
4. ~~NN + LightGBM ensemble in recommendations~~ → **Done.** Adopted for swing/whiff probabilities; held back from run-value ranking (Case 5).
5. ~~Automated series scouting reports~~ → **Done** (Case 6, sample: [sample_scouting_PIT_vs_NYY.pdf](sample_scouting_PIT_vs_NYY.pdf)).
6. ~~Pitcher-specific command error~~ → **Done.** Validated and displayed as pitcher context; excluded from optimizer (Case 7).
7. ~~Hierarchical Bayes model~~ → **Done.** Best single-model whiff AUC (0.7928), calibrated 90% coverage 89% (returning 90%), displayed on batter views and reports (Case 8).
