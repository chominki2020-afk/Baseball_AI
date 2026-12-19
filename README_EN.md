**Language:** [한국어](README.md) | **English**

# ⚾ Baseball AI: Out-of-Sample Validated Pitch Sequencing & Player Development System

> Pitch sequencing, pitcher/batter development targets, game-theoretic pitch mixing, and automated scouting reports built on two seasons of MLB Statcast data (~1.4M pitches).
> Every feature was **trained on 2024 and evaluated out-of-sample on 2025**—components that failed validation were redesigned or dropped.

**▶ Live Demo: [baseball-ai-cho.streamlit.app](https://baseball-ai-cho.streamlit.app)** (runs in the browser with no local setup; cold starts after inactivity may take ~1 minute)

![App screenshot: Skenes vs. Judge 3-2 pitch recommendation](docs/images/app_defense.png)

## At a Glance

| Question | Answer (2025 Out-of-Sample Validation) |
| --- | --- |
| Do recommended pitch locations actually prevent runs? | Pitches within 0.5 ft of the target allow **−2.58 runs/100 pitches** vs. **+2.27** when >1.5 ft away. Pitches deviating from a pitcher's usual habit toward the recommendation outperform habit pitches by **−4.27 [−7.10, −1.57]** |
| Are pitcher release-point change recommendations valid? | **No.** Across 365 pitcher×pitch-type cases who actually shifted release points year-over-year, correlation with actual whiff change was **r = −0.06**. Dropped and replaced with **pitch-shape targets** (**r = 0.29**) |
| Does the batter swing model actually understand mechanics? | The initial GBM **memorized individual players**. Diagnosed via 2024→2025 movers and redesigned to separate pitch context from a smooth parametric swing-style model |
| Should contact hitters like Steven Kwan raise attack angle? | **No.** Power hitters gain **+11.8 xwOBA pts/°** on contact quality, whereas contact hitters gain **+0.4 [−1.4, +1.9]** per swing. Replaced with archetype-specific rules |
| Can this be packaged into a club-ready workflow? | Automatically generates a **series scouting report** for an opposing 9-man lineup × our top 3 starters ([Sample PDF](docs/sample_scouting_PIT_vs_NYY.pdf)). Shows only validated location targets and replaces unvalidated pitch-type rankings with game-theoretic mixes |
| Should pitcher-specific command error alter recommendations? | Estimated from single-intent counts (3-ball & 2-0 fastballs): year-to-year stable (**r = 0.33**) and predicts next-season walk rate (**r = 0.37**), but produced no gain in location backtests → **displayed as pitcher context only** |
| How certain is a batter's pitch-group weakness? | Hierarchical Bayes with 2024 residual-calibrated 90% intervals covers **89%** of 2025 actuals (**90%** for returning batters vs. **65%** for point-estimate + sampling error alone). Best single-model whiff AUC (**0.7928**). Reports flag only **high-certainty traits** excluding league average |
| Does training on individual swings improve batter what-if? | Swing-level whiff AUC jumped **0.780 → 0.868**, yet out-of-sample what-if correlation dropped (**−0.14** vs. baseline) because per-swing metrics partially encode outcome/timing. **Kept existing model** (Case 9) |
| Do MLB pitchers play close to minimax equilibrium? | League-wide play is near equilibrium. **0-2 offspeed** is the only cell outperforming fastballs across both seasons (**−0.74 to −1.07 runs/100 pitches**) |
| Do deep-learning player embeddings add value? | Whiff AUC **0.787 → 0.792** (and **0.797** ensembled with LightGBM) → adopted for swing/whiff probabilities and player similarity map; no gain in run-value location ranking backtests → kept LightGBM for ranking |
| Do these findings hold blindly in 2026? | Blind check on 711k 2026 pitches uncovered an **ABS −13% `sz_top`/`sz_bot` schema shift**. After unit alignment: Hierarchical Bayes whiff **AUC 0.7968** · 90% cov **87%** / swing **89%** (locked `2024 δ²`); Batter F **r = 0.39 / 0.44** (Power actual **+5.56** vs. F **+5.53**); 2024 location gradient holds (**−2.46 vs. +2.18**) while H2H narrows (**−1.10**, showing need for annual retraining) (Case 10) |
| When should a starter be pulled in TTO 3? | Within-start FE (removing survivorship bias) reveals a **+30.1 xwOBA pts** TTO 3 penalty in 2026. Pitcher **velo fade (`r = 0.657`) & arm-slot drop (`r = 0.636`)** repeat strongly, while individual TTO xwOBA penalties are noise (`r = 0.056`, dropped). FE-anchored pull model 2026 backtest (`103,368` PAs): Strong Keep **0.274** vs. Strong Pull **0.347** (+73 pts, Case 11) |
| How much did 2026 ABS shrink catcher framing value? | Hierarchical Bayes on 1.05M taken pitches (2024–2026, `catcher·game[ump+park]·pitcher·batter`): qualified Framing Runs SD fell **−41.7%** (`5.42/4.19→2.80`), `τ_game` **−14.7%**, vertical `τ` **−24–26%** while horizontal borders held steady, `24–25→26` repeatability **`r = +0.46`** (slope 0.56). Uncensored `3-2` challenges (`n = 989`): Defense **43.9%** vs. Offense **38.4%** (Case 12) |
| Between 3D pitch tunneling, `arm_angle`, Stuff+, and Location+, what best forecasts next season? | Trained on 1.39M 2024–25 pitches → 2026 blind (`235` pitchers): pure-physics **`Stuff+` (with `arm_angle`) hit `r = +0.561` on 2026 xwOBA and `+0.551` on K-BB%**, beating prior actual `FIP` (`+0.451`), and **`FIP+Stuff+` reached `r = +0.542` FIP / `+0.588` K-BB%**. `Location+` owns `BB%` (`r = −0.657`) and jumps to `+0.302` partial `K-BB%` once Berkson's Paradox (`corr −0.173`) is controlled. Tight 3D tunneling suppresses runs by **−0.43 RV/100** pitch-to-pitch but adds zero pitcher-level forecast lift (Case 13) |
| Do spray-adjusted `sxwOBA` and post-shift-ban infield shading actually work? | Across 367k BIP (2024–2026): `sxwOBA` lifts 2026 single-BIP `R²` from **`0.435 → 0.586`** (+15.1 pts) and corrects undervaluation of pull-air hitters (`Arenado`, `Paredes`), though next-year rank `r` ties official `xwOBA` (`0.59`; RMSE `45.5→43.8 pts`). Within-batter FE `Infield shade` saves **−14.2 Pull / −43.6 Middle** vs. **+37.9 Oppo** for a replicated **−11.2 pts** net BABIP gain in 2026 (Case 14) |

Full diagnostic write-ups—what failed, how it was caught, and what changed—are documented in [Case Studies (14 Deep Dives)](docs/CASE_STUDY_EN.md).

## System Architecture

```mermaid
flowchart TD
    D["MLB Statcast 2024·2025<br/>~1.4M Pitches · Bat Tracking"] --> M1["Matchup Model<br/>LightGBM · Pitch Type × Location RV"]
    D --> M2["Swing & Pitch-Shape Models<br/>Pitcher & Batter Development Targets"]
    D --> M3["Neural Net + Embeddings<br/>16-dim Player Vectors"]
    D --> M4["Game Theory<br/>Mixed Strategy · Inverse β Estimation"]
    M1 --> G{"2025 Holdout Gate<br/>Only Validated Features Ship"}
    M2 --> G
    M3 --> G
    M4 --> G
    G --> A["Streamlit App · 4 Menus"]
    G --> AI["AI Analyst<br/>Claude Tool Use · 11 Tools"]
```

**Validation Principles**

1. **Strict Temporal Split**: Train on 2024, evaluate on 2025. All hyperparameters and calibration terms are selected strictly inside 2024.
2. **Natural Experiments**: Every prescriptive recommendation ("change X to improve Y") is tested on players who actually changed X between 2024 and 2025.
3. **Explicit Uncertainty**: Player-clustered bootstrap 95% confidence intervals and measurement-noise ceilings accompany every headline metric.
4. **Drop What Fails**: Features without out-of-sample predictive power are redesigned or removed from the app, while keeping their failure logs in the repository.

## App Menus

The app is organized into 4 top-level menus, with segmented sub-views inside Matchup Analysis and Player Development. Matchup sub-views share the selected pitcher, batter, and count from the sidebar.

| Menu | Sub-view | What It Does |
| --- | --- | --- |
| ⚾ Matchup Analysis | 🛡️ Defense · Pitch Sequencing | Recommended pitch types, target locations, and defensive positioning by pitcher, batter, count, and base-out state |
| | ⚔️ Offense · Approach | Hitter's perspective: pitches to hunt/take and expected spray profile |
| | ♟️ Game Theory | Mixed-strategy pitch ratios accounting for batter anticipation, plus MLB minimax audit |
| | 🎯 Pitch Trajectory | 3D pitch flight visualization and release-point what-if simulation |
| 🛠️ Player Development | 🛠️ Pitcher | Pitch-arsenal audit → target pitch shapes (IVB, HB, velocity) |
| | 🏏 Batter | Bat speed, attack angle, and contact-point targets (archetype-specific rules) |
| | 🧬 Player Similarity | 2D PCA player map and cosine-nearest neighbors from learned embeddings |
| 📋 Scouting Report | | Generates a printable 1-page-per-batter A4 series scouting report (HTML/PDF) for any opposing lineup × selected starters |
| 🤖 AI Analyst | | Natural-language Q&A powered by Claude calling 11 model tools so every figure is grounded in computed outputs |

| Pitcher Development | Batter Development (Kwan) | Minimax Audit |
| --- | --- | --- |
| ![](docs/images/pitcher_improvement.png) | ![](docs/images/batter_kwan.png) | ![](docs/images/minimax.png) |

## Series Scouting Report

One A4 page per opposing hitter: hot/cold zones, pitch-group whiff/chase/xwOBA vs. league average with calibrated 90% intervals, **count × starter game-theoretic pitch mixes and target locations**, and defensive alignment tips.

| Cover (Series Overview) | Batter Page (Juan Soto) |
| --- | --- |
| ![](docs/images/scouting_cover.png) | ![](docs/images/scouting_soto.png) |

```bash
python scouting.py --opp NYY --us PIT                       # Opponent = Yankees, our top 3 Pirates starters
python scouting.py --opp LAD --pitchers Skenes Cole Sale    # Specify starters manually
```

During development, nearly half of raw optimal targets landed "middle-middle" in hitter's counts. Measuring the expected run-value gap between middle and edge targets (median 0.12 runs/100 pitches) led to an explicit indifference rule for coach-ready output → [Case 6](docs/CASE_STUDY_EN.md#case-6-scouting-report--shipping-only-validated-outputs-in-coach-language).

## Quick Start

```bash
# Option A: Run immediately (recommended) — auto-downloads trained models (~30 MB) from GitHub Releases on first launch
pip install -r requirements.txt
streamlit run app.py          # Windows: double-click run_app.bat

# Option B: Reproduce end-to-end from raw Statcast fetch through training and 2025 validation (~850 MB raw data)
pip install -r requirements-pipeline.txt
python pipeline.py --list     # List pipeline stages
python pipeline.py
```

- **Streamlit Cloud deployment**: Connect this repository directly. `packages.txt` installs Korean fonts on Linux, and `bootstrap.py` fetches trained model artifacts automatically.
- **AI Analyst setup**: Copy `secrets.toml.example` to `.streamlit/secrets.toml` and add your Anthropic API key (`.streamlit/secrets.toml` is gitignored).
- **UI & smoke tests**: Run `python tests/test_app_defense.py`, `python tests/test_app_report.py`, etc. (Streamlit `AppTest`).

## Repository Map

Flat module layout so app views, modeling scripts, and validation scripts share imports cleanly.

| Category | Files |
| --- | --- |
| App & Inference | `app.py`, `analyst.py` (AI Analyst), `scouting.py` (Scouting Report), `recommend.py`, `strategy.py`, `trajectory.py`, `animation.py`, `mechanics.py`, `batter_mech.py`, `embed.py`, `game.py` |
| Training | `stuff_plus.py` (Statcast fetch + Stuff+), `build_*.py` (per-model builders) |
| Validation | `validate_release.py`, `validate_personal.py`, `backtest.py`, `backtest_ensemble.py`, `build_command.py`, `backtest_command.py`, `build_hier.py`, `build_swing_hier.py`, `validate_swing_ens.py`, `validate_swing_holdout.py`, `test_high_fastball.py`, `build_minimax.py` |
| Validation Outputs | `val_*.csv` (also read by the app), `results/*.txt` |
| Orchestration & Deploy | `pipeline.py`, `bootstrap.py` (auto model download), `packages.txt` |

## Data & Licensing

- **Statcast**: Fetched from Baseball Savant via [pybaseball](https://github.com/jldbc/pybaseball). Raw Statcast CSVs are excluded from the repository (property of MLB Advanced Media).
- **Player Bio**: MLB Stats API (`fetch_bio.py`).
- **OpenBiomechanics (Driveline)**: Referenced during early prototyping for 3D pitching visualization, but excluded from this repository (both data and conversion code) due to its restriction on professional club personnel. The app skips that visualization cleanly when the file is absent.
- **Code License**: [MIT](LICENSE). Pre-trained model artifacts in GitHub Releases are provided for research and portfolio review.

## Limitations

- **Observational data only**: Pitch-mix recommendations and batter anticipation effects on run value are not causally identified (no randomized pitch-calling experiments).
- **No biomechanical motion capture**: Development targets stop at ball-flight metrics (pitch shape) and bat-tracking kinematics (bat speed, attack angle, contact point); achieving those targets mechanically belongs to coaches and lab sensors.
- **Noisy player-level predictions**: Out-of-sample correlations for year-over-year changes sit around 0.3–0.5—reliable on average, uncertain for any single player, which is why uncertainty intervals are shown alongside point estimates.
- **Pitcher–batter duel only**: Baserunning and fielder-level range modeling are out of scope.
