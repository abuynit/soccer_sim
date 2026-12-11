# Simulation Target Benchmarks (`data/targets.md`)

## Dataset Pinning, Era Gap & Exclusions

- **Pinned StatsBomb Big-5 Subset:** `Premier League` (`competition_id=2`, `season_id=27`, `2015/2016`, verified matches: `380`).
- **Sportec Training Split (5 matches):** `J03WMX` (1. Bundesliga), `J03WOH` (2. Bundesliga), `J03WPY` (2. Bundesliga), `J03WQQ` (2. Bundesliga), `J03WR9` (2. Bundesliga).
- **Sportec Frozen Holdout Split (2 matches — excluded from target computation):** `J03WN1` (1. Bundesliga), `J03WOY` (2. Bundesliga).
- **Metrica Policy:** Excluded from Sportec train/holdout pool and `data/targets.md` because Metrica uses a different provider and coordinate convention that would muddy targets and holdout validation.
- **Era Gap & Competition Mismatch:** Sportec tracking/event data is from the **2022/23** season (German 1. and 2. Bundesliga), while the pinned StatsBomb Big-5 event dataset is from the **2015/16** season (~7-season gap plus competition/division differences). Metrics are evaluated against their respective pinned sources without assuming full 2015/16 Bundesliga league coverage.

## Discovered StatsBomb `2015/16` (`season_id=27`) Big-5 Competitions

| Competition ID | Competition | Country | Season | Verified Matches |
| ---: | --- | --- | --- | ---: |
| 9 | 1. Bundesliga | Germany | 2015/2016 | 34 |
| 11 | La Liga | Spain | 2015/2016 | 380 |
| 7 | Ligue 1 | France | 2015/2016 | 377 |
| 2 | Premier League | England | 2015/2016 | 380 |
| 12 | Serie A | Italy | 2015/2016 | 380 |

## 23 Target Metrics (Populated in Phase 1 Step 6)

| Target Metric | Value | Unit / Denominator | Source |
| --- | --- | --- | --- |
| Passes per match minute (both teams) | PENDING_STEP_6 | passes / match min | PENDING_STEP_6 |
| Overall pass completion rate | PENDING_STEP_6 | % completed | PENDING_STEP_6 |
| Pass completion by third (Def / Mid / Att) | PENDING_STEP_6 | % completed | PENDING_STEP_6 |
| Shots per 90-min match (both teams) | PENDING_STEP_6 | shots / 90m | PENDING_STEP_6 |
| Goals per 90-min match (both teams) | PENDING_STEP_6 | goals / 90m | PENDING_STEP_6 |
| Possession-chain length | PENDING_STEP_6 | passes / chain | PENDING_STEP_6 |
| Out-of-play restarts per 90m (non-foul only: throw-ins, GK, corners) | PENDING_STEP_6 | events / 90m | PENDING_STEP_6 |
| Active ball-in-play share (excl. foul stoppages) | PENDING_STEP_6 | % match time | PENDING_STEP_6 |
| Pitch thirds ball share (Def / Mid / Att) | PENDING_STEP_6 | % in-play time | PENDING_STEP_6 |
| Team length (x-span) | PENDING_STEP_6 | meters | PENDING_STEP_6 |
| Team width (y-span) | PENDING_STEP_6 | meters | PENDING_STEP_6 |
| Outfield player distance per 90m | PENDING_STEP_6 | km / player | PENDING_STEP_6 |
| Player speed distribution | PENDING_STEP_6 | m/s | PENDING_STEP_6 |
| Ball speed distribution | PENDING_STEP_6 | m/s | PENDING_STEP_6 |
| Clumping-frame rate (>=4 teammates within 4.5 m) | PENDING_STEP_6 | % frames | PENDING_STEP_6 |
| Mean pass length | PENDING_STEP_6 | meters | PENDING_STEP_6 |
| Turnovers per 90m | PENDING_STEP_6 | events / 90m | PENDING_STEP_6 |
| Ping-pong turnover rate (<=0.4s back-and-forth) | PENDING_STEP_6 | % turnovers | PENDING_STEP_6 |
| Progressive pass share | PENDING_STEP_6 | % passes | PENDING_STEP_6 |
| Unforced turnover rate (no defender within 3.0 m of passer / 2.0 m of lane) | PENDING_STEP_6 | % passes | PENDING_STEP_6 |
| Summed xG per 90m | PENDING_STEP_6 | xG / 90m | PENDING_STEP_6 |
| Shot-in-box share | PENDING_STEP_6 | % shots | PENDING_STEP_6 |
| Final-third entries per 90m | PENDING_STEP_6 | entries / 90m | PENDING_STEP_6 |
