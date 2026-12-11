# **Soccer Simulation Engine — Ground-Up Project Plan & Milestones**

An engineering roadmap and technical specification for building a deterministic, agent-based 2D soccer match simulation engine from first principles on a standardized 105m × 68m coordinate frame at 5 Hz.

# **1\. Core Philosophy, Determinism & Scope Boundaries**

* **Numbers first (data-derived):** Define "realistic" numerically in `data/targets.md` by computing metrics directly from audited tracking data and StatsBomb open event data before writing simulation AI.  
* **Real physical units at a single fixed rate:** Model all entities in SI units (meters, seconds, m/s, m/s²) on a 105m × 68m pitch at 5 Hz (0.2s tick interval) with one documented downsampling step.  
* **Strict determinism:** Every match uses a single dedicated `numpy.random.Generator` seeded per match (no global RNG calls). Identical seeds must produce byte-identical replays and debug snapshots.  
* **Dumb baseline second:** Build the simplest end-to-end match loop, thin 2D replay viewer, and LLM-readable debug snapshot early so every commit is visually and numerically verified from Day 1\.  
* **One mechanism at a time behind statistical gates:** Add features sequentially. A change is kept only if it improves target metrics by at least **2 standard errors (SE)** across `N=20` seeds without regressing other core metrics by \>= 2 SE (keeping `N=8` strictly for fast dev sanity runs); otherwise revert.  
* **Data hygiene before fitting:** Audit receiver tagging and lock 1–2 full holdout matches in Phase 1 before fitting any empirical model.  
* **Version-Controlled Source of Truth (Git \+ Google Doc):** Keep `PLAN.md`, `data/targets.md`, and `results/latest.md` committed in the Git repository (`~/soccer_sim`) alongside this Google Doc mirror, commit passing steps with clear messages, use short Git commit hashes (`git rev-parse --short HEAD`) to identify engine revisions, and use `git checkout -- .` / `git revert` rather than manual folder copies.  
* **Data attribution:** Include required StatsBomb Open Data attribution in `README.md`.  
* **Defer computer vision:** Treat broadcast video extraction as an isolated downstream project once the core simulation engine is validated.

## **1.1 Explicit v1 Scope Boundaries**

* **In Scope (v1):** 11v11 4-3-3 match flow, basic goalkeeper behavior (positioning, shot-stopping, distribution), and basic restarts (kickoffs, throw-ins, goal kicks, corner kicks).  
* **Out of Scope (v1):** Offside rule, fouls/cards/free kicks/penalties, substitutions, scripted set-piece routines, and player stamina/fatigue modeling.

# **2\. Phase 1: Data Audit, Canonical Dataset & Scoreboard**

Audit the raw data pipeline, lock validation holdouts, compute real targets from data, and build the headless benchmark harness before writing simulation logic.

* **Coordinate & Rate Normalization (`scripts/convert_tracking.py`):** Convert raw tracking and event feeds once into canonical 105m × 68m coordinates at 5 Hz (`data/canonical_5hz/`).  
* **Receiver-Tagging & Event Audit:** Inspect and fix tracking-to-event join heuristics, timestamp offsets, and interception radius bugs before fitting anything (e.g., verify why raw pass completion drops below \~80–85% and resolve tagging artifacts).  
* **Lock Validation Holdout (Sportec vs. Metrica Separation):** Reserve 1–2 complete **Sportec** matches in a frozen holdout split (`data/canonical_5hz/holdout/`) and compute all tracking-derived targets and empirical models strictly from the remaining **Sportec training matches only**. Either exclude Metrica from `targets.md` or label it separately as an optional cross-provider sanity check (never mix Metrica and Sportec in the same train/holdout pool).  
* **Compute Data-Derived `targets.md`:** Replace provisional estimates with exact values. Tracking-derived targets must be computed strictly from the **non-holdout training split only** (never from locked holdout matches) to prevent validation leakage. Record the exact source for every row.  
* **Pin Level-Matched StatsBomb Subset:** Pin one or more complete **2015/16 Big-5 full seasons** (e.g., 2015/16 Premier League, La Liga, Serie A, or Ligue 1 — noting that the 2015/16 Bundesliga open-data index was reduced to Bayer Leverkusen's 34 matches, so verify the competitions list first). Record both the exact competition/season filter and the era gap vs. Sportec tracking in `data/targets.md`.  
* **Build Multi-Seed Benchmark Harness (`scripts/benchmark.py`):** Run `N=8` seeds for quick dev sanity checks, `N=20` seeds for \>= 2 SE keep/revert gates, and `N=40–50` headless seeds for high-variance goal-count gates. Output mean, standard deviation, standard error (SE), and delta vs. target, writing results to `results/latest.md`.

| Target Metric | Provisional Reference (Replace in Phase 1\) | Unit / Denominator | Data Source |
| :---- | :---- | :---- | :---- |
| Passes per match minute (both teams) | \~10–11 (verify: \~14–18 per ball-in-play min) | passes / match min | StatsBomb \+ Canonical 5Hz (Sportec train) |
| Overall pass completion rate | \~80–85% (post-audit) | % completed | StatsBomb \+ Canonical 5Hz (Sportec train) |
| Pass completion by third (Def / Mid / Att) | \~85% / \~80% / \~72% | % completed | StatsBomb Open Data |
| Shots per 90-min match (both teams) | \~22–26 | shots / 90m | StatsBomb Open Data |
| Goals per 90-min match (both teams) | \~2.4–2.8 | goals / 90m | StatsBomb Open Data |
| Possession-chain length | median \~3–5, p90 \~8–11 | passes / chain | StatsBomb \+ Canonical 5Hz (Sportec train) |
| Out-of-play restarts per 90m (non-foul only: throw-ins, GK, corners) | To compute in Phase 1 (non-foul restarts only; expect \~45–65) | events / 90m | StatsBomb Open Data |
| Active ball-in-play share (excl. foul stoppages) | \~62–70% (computed excl. fouls; \~55–65% full-match baseline) | % match time | Canonical 5Hz Tracking (Sportec train) |
| Pitch thirds ball share (Def / Mid / Att) | \~25–30% / \~40–45% / \~25–30% | % in-play time | Canonical 5Hz Tracking (Sportec train) |
| Team length (x-span) | \~30–40 | meters | Canonical 5Hz Tracking (Sportec train) |
| Team width (y-span) | \~38–48 | meters | Canonical 5Hz Tracking (Sportec train) |
| Outfield player distance per 90m | \~9.5–11.5 | km / player | Canonical 5Hz Tracking (Sportec train) |
| Player speed distribution | median \~1.3–1.6, p90 \~3.6–4.3 | m/s | Canonical 5Hz Tracking (Sportec train) |
| Ball speed distribution | median \~5.0–6.5, p90 \~15.0–18.0 | m/s | Canonical 5Hz Tracking (Sportec train) |
| Clumping-frame rate (\>=4 teammates within 4.5 m) | To compute in Phase 1 (sim gate \<0.5%) | % frames | Canonical 5Hz Tracking (Sportec train) |
| Mean pass length | To compute in Phase 1 | meters | Canonical 5Hz Tracking (Sportec train) |
| Turnovers per 90m | To compute in Phase 1 | events / 90m | Canonical 5Hz Tracking (Sportec train) \+ StatsBomb |
| Ping-pong turnover rate (\<=0.4s back-and-forth) | To compute in Phase 1 (sim hygiene ceiling \<1.0%) | % turnovers | Canonical 5Hz Tracking (Sportec train) |
| Progressive pass share | To compute in Phase 1 | % passes | Canonical 5Hz Tracking (Sportec train) |
| Unforced turnover rate (no defender within 3.0 m of passer / 2.0 m of lane) | To compute in Phase 1 | % passes | Canonical 5Hz Tracking (Sportec train) |
| Summed xG per 90m | To compute in Phase 1 (\~2.4–2.8) | xG / 90m | Pinned StatsBomb Big-5 Subset |
| Shot-in-box share | To compute in Phase 1 (\>=60%) | % shots | Pinned StatsBomb Big-5 Subset |
| Final-third entries per 90m | To compute in Phase 1 | entries / 90m | Pinned StatsBomb Big-5 Subset \+ Canonical 5Hz Tracking (Sportec train) |

**Phase 1 Pass/Fail Gate:** Canonical 5 Hz dataset is generated; receiver-tagging audit confirms realistic pass completion (\~80–85%); 1–2 Sportec holdout matches are locked (with Metrica separated); all 23 rows in `targets.md` are populated from non-holdout Sportec training matches plus the pinned StatsBomb Big-5 subset; and `benchmark.py` executes cleanly across dev seeds (`N=8`) and gate seeds (`N=20`) and writes `results/latest.md`.

# **3\. Phase 2: Dumbest End-to-End Baseline, Thin Replay Viewer & Debug Snapshot**

Establish the complete deterministic simulation loop, continuous tick physics, visual playback, and LLM-readable debugging before adding tactical intelligence.

* **Agent Baseline (`engine/agents.py`):** 22 agents holding static 4-3-3 anchor positions with velocity/acceleration caps (\$v\_{\\max} \\approx 8.5\\text{ m/s}\$, calm Phase 2 baseline \$a\_{\\max} \\approx 3.5\\text{ m/s}^2\$ whose empirical value of \~5–7 m/s² will be fitted once in Phase 3 via `scripts/fit_models.py` and wired into pressing and recovery sprints in Step 4.3).  
* **Tick-Level Continuous Ball Physics (`engine/physics.py`):** Implement 2D ball motion with rolling drag and boundary handling. **Critical 5 Hz rule:** Because a 15–20 m/s pass travels 3–4 m per 0.2s tick, all interception and tackle checks must test the **continuous line segment** from `ball_prev` to `ball_curr` (closest point on segment), never just the ball's end-of-tick position.  
* **Match State Machine (`engine/sim.py`):** Basic stochastic carrier actions (pass, carry, shot with fixed probabilities) plus kickoffs, throw-ins, goal kicks, corners, and goal resets using one `numpy.random.Generator` per match.  
* **Thin 2D Replay Viewer (`viewer/replay_viewer.py`):** Minimal renderer showing pitch lines, 22 colored dots, ball, match clock, and simple debug toggles.

**Phase 2 Pass/Fail Gate:** Across `N=8` full 90-minute seeds: 0 crashes, 0 coordinate teleports (player step \>2.5m/tick or ball step \>7.5m/tick \[\~37.5 m/s\] outside restarts and active shots), 0 loose-ball stalls \>10s, 0 out-of-bounds invariant errors, and byte-identical determinism on repeated runs with the same seed.

## **3.1 Milestone 2B: LLM-Readable Debug Snapshot (engine/debug.py & scripts/snap.py)**

Built immediately after the Phase 2 baseline passes so any bug can be diagnosed in a fresh chat without pasting the codebase.

* **Goal:** One command produces plain text that, pasted alone into a fresh Gemini or Claude chat, lets the model describe what is happening on the pitch and spot bugs.  
* **CLI Command & Options:**  
  * `uv run python -m scripts.snap --seed 7 --tick 1200 --mode brief --copy`  
  * `--copy`: Pipes output directly to `pbcopy` on macOS.  
  * `--from-replay file.json --tick N`: Snapshots real tracking data in the exact same format so simulated and real states can be compared side-by-side.  
  * `--break-on <condition>`: Stops the sim at the first anomaly (e.g., `--break-on "pass_len>40"` or `--break-on "invariant"`) and prints the snapshot.  
* **Snapshot Contents (Strict Order):**  
  1. **Header:** Seed, tick, match clock, period, score, sim version / short git commit hash (`git rev-parse --short HEAD`), pitch size (105m × 68m), explicit attack direction for Home and Away (which flips at halftime), and possession team with possession duration.  
  2. **ASCII Pitch:** \~70×23 characters, fixed width per row. Home \= lowercase letters/digits, Away \= UPPERCASE, `*` \= ball, `@` \= ball carrier. Includes legend line and goal markers.  
  3. **Player Table:** ID, team, role, x/y in meters, speed, current intent (press, run, hold shape, carry, etc.), and distance to ball.  
  4. **Ball Line:** Position, velocity, owner, and last touch.  
  5. **Last 10 Events:** Tick, type (pass, tackle, shot, out of bounds), actor(s), and outcome.  
  6. **Carrier Decision Trace:** Candidate actions with \$P\_{\\text{success}}\$, value, utility, and chosen action.  
  7. **Metrics Window:** Rolling 60-second metrics alongside `targets.md` thresholds with out-of-range flags.  
  8. **Invariant Warnings:** Flags out-of-pitch players, speed \> max, two players within 0.3 m, ball owner not near ball, or collapsed/excessive team shape.  
  9. **Repro Line:** Exact CLI command that regenerates the snapshot.  
* **Output Modes & Size Budgets:**  
  * `brief`: Items 1–4 and 8–9. Target **under 3,800 characters** with all 22 players, OR **under 3,000 characters** by limiting the player table to the 8 players nearest the ball (verify exact budget via test during implementation).  
  * `full`: All items 1–9, strictly under 8,000 characters.  
  * `diff --from-tick A --to-tick B`: Compact delta summary between two ticks.  
* **Milestone 2B Pass/Fail Gates:**  
  * **Determinism:** Same seed and tick produce byte-identical output (enforced by automated test).  
  * **Size budget:** `brief` and `full` stay within their configured character ceilings (automated test).  
  * **Rendering integrity:** Uniform row width across the ASCII pitch with all 22 players and the ball rendered (automated test).  
  * **Blind LLM comprehension test:** Paste a `brief` snapshot into a fresh chat with no other context and ask (1) who has the ball, (2) which team is pressing, and (3) what is wrong with this picture. Pass requires \>=5 of 6 correct, including 2 snapshots with deliberately injected bugs.  
* **Standard Prompt Template (Paste Above Snapshot):**  
  * *"This is a debug snapshot from my 2D soccer simulator (Python, 105x68 m pitch, 5 ticks/sec). Home \= lowercase, Away \= UPPERCASE, \* \= ball, @ \= ball carrier. Read each team's attack direction from the snapshot header (teams swap ends at halftime). Using only this snapshot, describe the game state, flag anything that looks unrealistic, and say which file/function is the likely cause."*  
* **LLM Debugging Workflow Tips:**  
  * Paste the snapshot alongside only the single relevant function being debugged.  
  * Use `--break-on` to capture the exact tick where an anomaly first occurs.  
  * Keep the snapshot format frozen once validated.

# **4\. Phase 3: Empirical Model Fitting (scripts/fit\_models.py)**

Fit all statistical models required by Phase 4 using clean, audited, non-holdout data so no mechanism is built on unverified priors.

* **Hybrid Data Strategy:**  
  * **Pass Completion Model:** Fit \$P(\\text{success} \\mid \\text{distance, lane clearance, pressure})\$ strictly on the **non-holdout Sportec canonical 5 Hz tracking data** (not standard StatsBomb events, which only carry a boolean pressure flag and lack defender coordinates for lane clearance outside 360 frames, and never mixing Metrica into the holdout comparison pool).  
  * **Shot xG & xT Grid:** Fit shot xG and the possession-value xT grid on the pinned **StatsBomb Big-5 subset**.  
  * **Spatial Movement & Pitch Control:** Fit speed quantiles, calibrated acceleration limits (owning the single empirical fit of sprint acceleration \$a\_{\\max} \\to 5\\text{–}7\\text{ m/s}^2\$), team compactness, spacing, and Spearman pitch-control reaction/arrival parameters strictly on non-holdout Sportec canonical 5 Hz tracking matches.  
* **Export Artifacts:** Save versioned model weights and calibration metadata to `data/policies/`.

**Phase 3 Pass/Fail Gate:** All models are trained with zero holdout leakage, pass out-of-sample calibration checks (logged Brier score / log-loss), and serialize cleanly to `data/policies/`.

# **5\. Phase 4: Sequential Mechanism Addition (Gated Progression)**

Add one simulation mechanism at a time. **Statistical Gate Rule:** Every step must improve its targeted metrics by at least **2 standard errors (SE) across N=20 seeds** (using `N=8` only for quick dev sanity checks) without regressing other core metrics by \>= 2 SE; otherwise revert.

## **4.1 Shifting Formation Shape**

Dynamic team block depth (\$x\$) and width (\$y\$) shift with ball position while preserving role lanes (GK, CB, FB, CDM, CM, W, ST).

* *Numeric Gate:* Mean team x-span and y-span fall within ±3.0 m of `targets.md` bounds, with \<0.5% clumping frames (\>=4 teammates within 4.5 m).

## **4.2 Empirical Pass Model**

Use the Phase 3 conditional pass model \$P(\\text{success} \\mid \\text{distance, lane clearance, pressure})\$ with realistic miss scatter on failed passes.

* *Numeric Gate:* Overall pass completion within ±5 percentage points of `targets.md` target, and mean pass length within ±1.5 m of target.

## **4.3 Pressing & Tackling**

Add nearest-defender pressing triggers, wire in the empirical sprint acceleration \$a\_{\\max}\$ fitted in Phase 3 (rather than re-calibrating it here) for responsive closing and recovery, segment-based interception/tackle windows, and a post-tackle grace period (0.4–0.8s) to prevent rapid turnover oscillations.

* *Numeric Gate:* Median possession-chain length within ±1 pass of `targets.md`, turnovers per 90m within ±15% of target, and \<1.0% rapid \<=0.4s ping-pong turnover loops.

## **4.4 Pitch Control (Time-to-Intercept)**

Add a Spearman-style arrival-time pitch control model (`engine/pitch_control.py`), initially used solely to score passing options and open target space.

* *Numeric Gate:* Improves pass completion and progressive pass share by **\>= 2 SE across N=20 seeds** over Step 4.2/4.3 and reduces unforced turnovers (defined as an incomplete pass where no defender is within 3.0 m of the passer and no defender is within 2.0 m of the passing lane) by \>=10%.

## **4.5 Utility-Based Decisions (xT \+ Softmax)**

Carrier evaluates carry, pass, and shot actions via \$U(a) \= \\mathbb{E}\[\\Delta \\text{xT}(a)\] \- \\lambda \\cdot P(\\text{turnover} \\mid a)\$, sampled with temperature-controlled softmax.

* *Numeric Gate:* Shots per 90m within ±3 of `targets.md`, summed xG per 90m within ±0.35 of target across `N=20` seeds, goals per 90m within ±0.5 of target verified across `N=40–50` headless seeds, and \>=60% of shots originating inside or near the 18-yard box.

## **4.6 Off-Ball Runs & Tactical Phases**

Add structural match phases (build-up, progression, final-third penetration, rest defense, counter-press) and targeted off-ball runs into high-value space.

* *Numeric Gate:* Increases final-third entries per 90m and attacking-third ball share toward `targets.md` by **\>= 2 SE across N=20 seeds** over Step 4.5 without pushing team x-span/y-span or clumping outside Step 4.1 bounds.

# **6\. Phase 5: Distributional & Multi-Seed Validation (scripts/validate.py)**

Evaluate the completed engine against the untouched 1–2 Sportec holdout matches across full 90-minute runs (`N=20–30` seeds).

* **Distribution Matching (KS Statistic \$D\$ vs. \$D\_{\\text{floor}}\$):** First compute the real-vs-real noise floor (\$D\_{\\text{floor}}\$) across real matches or match halves to quantify natural sampling variance. Then gate simulated distributions relative to that floor rather than arbitrary fixed cutoffs across `N=20–30` seeds (and `N=40–50` headless seeds for goal-rate verification).  
* **Multi-Seed Stability:** Verify cross-seed variance stays realistic and 100% of 90-minute runs finish with zero invariant errors or stalls.  
* **Blind Visual Turing Check:** **3–5 human reviewers** (unfamiliar with internal sim tells) each evaluate **20 unmarked 30-second 2D radar clips** (10 simulated, 10 real Sportec holdout, randomized order, rendered in the identical viewer) to verify visual pacing and spatial realism. **Pass criterion:** pooled classification accuracy **\<= 60%** (near the 50% coin-flip baseline) with no recurring visual artifact flagged across multiple clips.

**Phase 5 Pass/Fail Gate:** Two-sample KS statistic satisfies \$D\_{\\text{sim}} \\le D\_{\\text{floor}} \+ 0.05\$ for pass length, player/ball speed, and possession-chain length distributions; goal counts within ±0.5 per 90m over `N=40–50` headless seeds; all core multi-seed averages meet tolerances; and the blind visual Turing check achieves pooled reviewer accuracy \<= 60% with no recurring visual artifacts.

# **7\. Phase 6: Broadcast Computer Vision Ingestion (Isolated Track)**

Begin only after Phases 1–5 are validated. Treat as an independent ingestion pipeline outputting canonical 105m × 68m @ 5 Hz files:

* **Shot Filtering:** Drop replays, close-ups, and dead-ball cutaways.  
* **Homography & Calibration:** Project broadcast camera pixels onto the 105m × 68m pitch template.  
* **Multi-Object Tracking (MOT):** Track players and ball with jersey-color team clustering.  
* **Off-Screen Imputation:** Fill off-camera players using Phase 4 formation shift models.

# **8\. Repository Layout**

```
soccer-sim/
├── README.md                     # Project overview + StatsBomb Open Data attribution
├── PLAN.md                       # Version-controlled mirror of this project plan
├── data/
│   ├── raw/                      # Untouched event and tracking inputs
│   ├── canonical_5hz/            # Normalized (105x68m, 5 Hz) train & locked holdout/ splits
│   ├── targets.md                # Data-derived reference benchmarks and sources
│   └── policies/                 # Fitted model weights (xG, xT, pass model, pitch control)
├── results/
│   └── latest.md                 # Latest multi-seed benchmark output and gate log
├── engine/
│   ├── __init__.py
│   ├── pitch.py                  # 105x68m coordinates, boundaries, zones
│   ├── physics.py                # Kinematics, drag, continuous segment-based ball checks
│   ├── agents.py                 # Player roles, physical limits, decision logic
│   ├── debug.py                  # LLM-readable ASCII snapshot renderer and invariant checks
│   ├── pitch_control.py          # Spearman time-to-intercept spatial model
│   └── sim.py                    # Core 5 Hz tick engine, state machine, per-match RNG
├── scripts/
│   ├── convert_tracking.py       # Raw coordinate normalization to 5 Hz + tagging audit
│   ├── benchmark.py              # Multi-seed test harness (mean, std, SE, deltas)
│   ├── snap.py                   # CLI for brief/full/diff snapshots and --break-on triggers
│   ├── fit_models.py             # Model fitting (StatsBomb events + non-holdout tracking)
│   └── validate.py               # KS-D distributional validation against locked holdouts
└── viewer/
    └── replay_viewer.py          # Thin 2D visualizer with tactical debug overlays
```

# **9\. Workflow & Chat Organization Plan**

Use one dedicated chat per phase (\~7 chats total) to keep context clean and avoid piling up discarded code in one marathon thread.

* **Chat 1 — Phase 1 (Data Audit, Targets & Scoreboard):** Convert tracking data to 105m × 68m @ 5 Hz, audit receiver tagging, lock 1–2 Sportec holdout matches (keeping Metrica separate), verify and pin the StatsBomb Big-5 subset, compute all 23 rows of `data/targets.md`, and build `scripts/benchmark.py`.  
* **Chat 2 — Phase 2 (Dumb Baseline, Viewer & Milestone 2B):** Build the 22-agent baseline with continuous segment physics, thin 2D viewer, and Milestone 2B (`engine/debug.py` \+ `scripts/snap.py` LLM snapshots).  
* **Chat 3 — Phase 3 (Empirical Model Fitting):** Fit the pass model and spatial/kinematic parameters (including `a_max`) on non-holdout Sportec tracking data, fit xG/xT on the pinned StatsBomb Big-5 subset, log calibration checks, and export to `data/policies/`.  
* **Chat 4 — Early Phase 4 (Steps 4.1–4.3):** Implement Shifting Shape, Empirical Pass Model, and Pressing/Tackling (wiring in Phase 3's fitted `a_max`) behind \>= 2 SE gates across `N=20` seeds.  
* **Chat 5 — Late Phase 4 (Steps 4.4–4.6):** Implement Pitch Control, xT Utility \+ Softmax, and Off-Ball Runs/Phases behind \>= 2 SE gates across `N=20` seeds (and `N=40–50` headless seeds for goal counts).  
* **Chat 6 — Phase 5 (Distributional, Multi-Seed & Visual Turing Validation):** Run `N=20–30` full seeds against locked Sportec holdouts checking KS \$D\_{\\text{sim}} \\le D\_{\\text{floor}} \+ 0.05\$, verify goal rates across `N=40–50` headless seeds, and run the 3–5 reviewer, 20-clip blind visual Turing check (\<= 60% accuracy).  
* **Chat 7 — Phase 6 (Optional Broadcast Computer Vision):** Build broadcast video ingestion as an isolated track once the simulation engine is validated.

**Handoff Protocol (Dual Sync):**

* Start each new chat in regular Chat mode (not Temporary Chat) with Google Workspace enabled, referencing this document by title or link and stating which phase is starting.  
* After clearing each phase gate, commit `PLAN.md`, `data/targets.md`, and `results/latest.md` in Git in addition to updating this Google Doc so the next chat starts clean with zero baggage.

# **10\. Personal Working Playbook (AI-Assisted Coding Guide)**

## **10.1 Set Up the Working Loop**

* Work on one small task at a time (e.g., "write `convert_tracking.py` so it does X") rather than asking to "do Phase 1".  
* Start each chat with the same three things: the plan (`PLAN.md`), the phase you are on, and the current files that matter.  
* When Gemini writes code, save it into the exact file it names in VS Code, and run the exact command it gives you in the terminal.  
* When something fails, paste the entire error message back along with the file it came from—never describe the error in your own words.

## **10.2 Starter Prompt for Every Coding Chat**

Use the Shared Header and phase-specific prompts in Section 11 at the start of every coding session.

## **10.3 Make Each Step Prove Itself**

* Ask for a test or a check with every piece, such as "print a summary table I can read" or "fail loudly if the data looks wrong".  
* Never accept "it should work"—the proof is a command you ran and output you pasted back.  
* Have Gemini explain results in plain language: what the numbers mean, and whether they are good or bad against `data/targets.md`.

## **10.4 Protect Your Work**

* Commit working progress in Git (`git add .` and `git commit -m "..."`) before and after major steps so you have instant rollback points (`git checkout -- .` or `git revert`), and record the short commit hash (`git rev-parse --short HEAD`) when a gate passes.  
* Do not let Gemini rewrite working files "to clean up". Instruct: "change only the function I named".

## **10.5 Use Two AIs as a Check**

* Paste the code Gemini wrote, plus its terminal output, into a different chat (Claude or a fresh Gemini chat) and ask: "Review this against the plan. What's wrong, risky, or missing?" A second opinion catches bugs cheaply.

## **10.6 Know When You're Stuck in a Loop**

* If Gemini fails to fix the same error three times, stop. Start a new chat, paste the plan, the file, and the error, and say: "This has failed three times, so suggest a different approach."

## **10.7 Keep the Pace Small**

* Phase 1 is a good starting point because it is data work with clear checks (whether pass completion lands near 80–85%, whether all targets get filled in). The simulation itself comes later, once you are comfortable with the working loop.

# **11\. Copy-Paste Starter Prompts (Chats 1–7)**

Each first message has two parts: the **Shared Header** pasted at the top every time, followed by the **phase-specific prompt**. Attach `PLAN.md` to every chat, plus the specific files listed for that chat.

## **Shared Header (Paste at the Top of Every Chat)**

```
I'm not a programmer. You write all the code and I run it in VS Code on a Mac (project folder ~/soccer_sim, Python via uv). I've attached PLAN.md, which is the source of truth for the whole project.

Rules:
- Give me complete files with the exact file path, never partial snippets.
- Tell me the exact terminal command to run and what output I should see.
- Do only the tasks listed below, nothing from later phases.
- Change only the files/functions I name. Don't rewrite working code.
- If anything is unclear or a plan assumption looks wrong, ask me before guessing.
- Every step must end with a check I can run and paste back as proof.
- When a step is done, tell me which gate in PLAN.md it moves toward and whether we passed it, in plain language.

- Track revisions with Git commit hashes (git rev-parse --short HEAD) and tell me when to commit (git add . / git commit) after passing a step or gate.

```

## **Chat 1 — Phase 1 (Data Audit, Targets & Scoreboard)**

**Attach:** `PLAN.md`

```
[Paste Shared Header]

We're on Phase 1. Work through it in this order, one step at a time, and wait for me to paste results before moving on:
1. Check which tracking matches I have in data/raw and what format each is in. Tell me which are Sportec and which are Metrica.
2. Write scripts/convert_tracking.py to convert to 105x68 m at 5 Hz.
3. Audit receiver tagging and the pass completion rate. If it comes out below 80-85%, find out why before we continue.
4. Lock 1-2 Sportec matches as the holdout in data/canonical_5hz/holdout/, keeping Metrica separate from the Sportec train/holdout pool.
5. Check which StatsBomb Open Data competitions exist, and propose the best complete 2015/16 Big-5 full-season match for the Sportec Bundesliga data (don't assume 2015/16 Bundesliga is a full league). Record any era gap in data/targets.md.
6. Compute all 23 rows of data/targets.md strictly from the non-holdout Sportec training matches and the pinned StatsBomb Big-5 subset (including clumping-frame rate, mean pass length, turnovers per 90m, ping-pong turnover rate, progressive pass share, unforced turnover rate, summed xG per 90m, shot-in-box share, and final-third entries per 90m), with a source for each.
7. Write scripts/benchmark.py so it runs across N=8 (dev), N=20 (gate), and N=40-50 (goals) seeds and writes results/latest.md (mean, std, SE, delta vs target), even if the sim doesn't exist yet.
```

## **Chat 2 — Phase 2 (Dumb Baseline, Viewer & Milestone 2B)**

**Attach:** `PLAN.md`, `data/targets.md`, `results/latest.md`

```
[Paste Shared Header]

We're on Phase 2 (Phase 1 is done; targets.md and benchmark.py are ready). Build in this order, checking each before the next:
1. engine/pitch.py and engine/physics.py (use the continuous segment-based ball checks from the plan).

2. engine/agents.py and engine/sim.py: 22 static 4-3-3 agents (calm Phase 2 baseline a_max ~ 3.5 m/s^2), ball, simple stochastic pass/carry/shot, restarts, goals, and one numpy.random.Generator per match.
3. Run the Phase 2 gate on N=8 full 90-minute seeds and paste me the results table.
4. viewer/replay_viewer.py (thin 2D viewer) so I can watch a match.

5. Milestone 2B: engine/debug.py and scripts/snap.py with brief/full/diff modes and --copy / --from-replay / --break-on flags. Include short git commit hash support in the snapshot header. Check the brief character budget with a real snapshot and tell me which option from the plan we should use.
6. Help me run the blind LLM comprehension test (give me 6 snapshots, 2 with deliberately injected bugs).
```

## **Chat 3 — Phase 3 (Empirical Model Fitting)**

**Attach:** `PLAN.md`, `data/targets.md`, `results/latest.md`

```
[Paste Shared Header]

We're on Phase 3 only (Phases 1-2 are done). Write scripts/fit_models.py to:
1. Fit the conditional pass completion model P(success | distance, lane clearance, pressure) strictly on the non-holdout Sportec canonical 5 Hz training matches.
2. Fit shot xG and the xT grid on the pinned StatsBomb Big-5 subset.
3. Fit spatial movement, team shape, pitch-control parameters, and the empirical sprint acceleration cap (a_max ~ 5-7 m/s^2) strictly on the non-holdout Sportec training matches.
4. Log out-of-sample calibration checks (Brier score and log-loss) and save all versioned model weights to data/policies/.

Do NOT start Phase 4 or modify engine/ files in this chat. Confirm whether the Phase 3 gate passed in plain language.
```

## **Chat 4 — Early Phase 4 (Steps 4.1–4.3: Shape, Pass Model, Pressing & Tackling)**

**Attach:** `PLAN.md`, `data/targets.md`, `results/latest.md`, `engine/sim.py`, `engine/agents.py`, plus the `data/policies/` filenames

```
[Paste Shared Header]

We're on Phase 4 steps 4.1, 4.2, and 4.3 (Phases 1-3 are done and fitted models are in data/policies/). Work through them one at a time in order:
- Step 4.1: Shifting Formation Shape
- Step 4.2: Empirical Pass Model
- Step 4.3: Pressing & Tackling (wire in the empirical a_max fitted in Phase 3 rather than re-calibrating it here)

Each step must pass its numeric gate and improve targeted metrics by >= 2 SE across N=20 seeds (use N=8 only for quick sanity checks) without regressing other core metrics by >= 2 SE. Wait for me to confirm each gate before moving to the next step. If any step fails its gate, tell me to revert to my backup copy of ~/soccer_sim and propose one focused fix.
```

## **Chat 5 — Late Phase 4 (Steps 4.4–4.6: Pitch Control, xT Utility, Off-Ball Runs)**

**Attach:** `PLAN.md`, `data/targets.md`, `results/latest.md`, `engine/sim.py`, `engine/agents.py`, `engine/pitch_control.py` (if it exists), plus the `data/policies/` filenames

```
[Paste Shared Header]

We're on Phase 4 steps 4.4, 4.5, and 4.6 (Steps 4.1-4.3 are done and passing; files attached, latest results in results/latest.md). Do them in order, one at a time, each behind its gate (>= 2 SE across N=20 seeds; goals per 90m in Step 4.5 verified across N=40-50 headless seeds):
- Step 4.4: Pitch Control (Time-to-Intercept)
- Step 4.5: Utility-Based Decisions (xT + Softmax)
- Step 4.6: Off-Ball Runs & Tactical Phases

After each step, paste me the benchmark table and tell me in plain language whether it passed. Don't start the next step until I say so. If a step fails, tell me to revert to my backup copy of ~/soccer_sim and propose one fix, not three.
```

## **Chat 6 — Phase 5 (Distributional, Multi-Seed & Visual Turing Validation)**

**Attach:** `PLAN.md`, `data/targets.md`, `results/latest.md`, `scripts/benchmark.py`

```
[Paste Shared Header]

We're on Phase 5, validation. Write scripts/validate.py to:
1. Compute D_floor between real Sportec matches or match halves in the non-holdout set, and separately against the locked Sportec holdout.
2. Compare simulated distributions (pass length, player speed, ball speed, possession-chain length) to the locked Sportec holdout across N=20-30 full 90-minute seeds using the KS statistic D, with the gate D_sim <= D_floor + 0.05.
3. Run goal-rate checks across N=40-50 headless seeds (within ±0.5 per 90m of target).
4. Prepare 20 unmarked 30-second 2D radar clips (10 simulated, 10 real Sportec holdout, randomized order, rendered in the identical viewer) plus a short instruction sheet for 3-5 blind reviewers (pass criterion: pooled accuracy <= 60% with no recurring visual artifact).

Explain every result in plain language and tell me which gates failed and which parts of the engine are the likely cause.
```

## **Chat 7 — Phase 6 (Optional Broadcast Computer Vision)**

**Attach:** `PLAN.md`, plus a short description of the broadcast footage and Mac hardware you have

```
[Paste Shared Header]

We're on Phase 6, the optional broadcast computer vision track. Phases 1-5 are done. Before writing any code, tell me whether this is realistic for a non-programmer with my footage and hardware, which parts can use existing open-source tools, and what the smallest first milestone is (for example, mapping one clip's pixels onto the 105x68 m pitch). Propose a plan and wait for my approval.
```

* 