# Simulation Target Benchmarks (`data/targets.md`)

## Dataset Pinning, Era Gap & Exclusions

- **Pinned StatsBomb Big-5 Subset:** `Premier League` (`competition_id=2`, `season_id=27`, `2015/2016`; sampled `40` of `380` season matches for fast target computation).
- **Sportec Training Split (5 matches):** `J03WMX, J03WOH, J03WPY, J03WQQ, J03WR9` (`J03WMX` in 1. Bundesliga; `J03WOH`, `J03WPY`, `J03WQQ`, `J03WR9` in 2. Bundesliga).
- **Sportec Frozen Holdout Split (2 matches — strictly excluded):** `J03WN1, J03WOY` (`J03WN1` in 1. Bundesliga; `J03WOY` in 2. Bundesliga).
- **Metrica Policy:** Excluded from Sportec train/holdout pool and `data/targets.md` due to different provider and coordinate conventions.
- **Era Gap & Competition Mismatch:** Sportec tracking/event data is from **2022/23** (German 1. and 2. Bundesliga), whereas StatsBomb `season_id=27` is from **2015/16** (~7-season gap plus competition/division differences).

## 23 Data-Derived Target Metrics

| # | Target Metric | Computed Value | Unit / Denominator | Source |
| ---: | --- | --- | --- | --- |
| 1 | Passes per match minute (both teams) | 10.14 (SB) / 9.32 (Sportec 5Hz) | passes / match min | StatsBomb Open Data (comp=2, season=27, 40/380 matches) + Canonical 5Hz Sportec train (J03WMX, J03WOH, J03WPY, J03WQQ, J03WR9; holdout excluded) |
| 2 | Overall pass completion rate | 76.68% (SB) / 80.21% (Sportec 5Hz) | % completed | StatsBomb Open Data (comp=2, season=27, 40/380 matches) + Canonical 5Hz Sportec train (J03WMX, J03WOH, J03WPY, J03WQQ, J03WR9; holdout excluded) |
| 3 | Pass completion by third (Def / Mid / Att) | 71.5% / 82.6% / 69.8% | % completed | StatsBomb Open Data (comp=2, season=27, 40/380 matches) |
| 4 | Shots per 90-min match (both teams) | 24.37 | shots / 90m | StatsBomb Open Data (comp=2, season=27, 40/380 matches) |
| 5 | Goals per 90-min match (both teams) | 2.56 | goals / 90m | StatsBomb Open Data (comp=2, season=27, 40/380 matches) |
| 6 | Possession-chain length | median 2.0, p90 9.0 | passes / chain | Canonical 5Hz Sportec train (J03WMX, J03WOH, J03WPY, J03WQQ, J03WR9; holdout excluded) |
| 7 | Out-of-play restarts per 90m (non-foul only: throw-ins, GK, corners) | 68.47 | events / 90m | StatsBomb Open Data (comp=2, season=27, 40/380 matches) |
| 8 | Active ball-in-play share (excl. foul stoppages) | 74.69% | % match time | Canonical 5Hz Sportec train (J03WMX, J03WOH, J03WPY, J03WQQ, J03WR9; holdout excluded) |
| 9 | Pitch thirds ball share (Def / Mid / Att) | 27.7% / 39.7% / 32.6% | % in-play time | Canonical 5Hz Sportec train (J03WMX, J03WOH, J03WPY, J03WQQ, J03WR9; holdout excluded) |
| 10 | Team length (x-span) | 51.3 m | meters | Canonical 5Hz Sportec train (J03WMX, J03WOH, J03WPY, J03WQQ, J03WR9; holdout excluded) |
| 11 | Team width (y-span) | 40.09 m | meters | Canonical 5Hz Sportec train (J03WMX, J03WOH, J03WPY, J03WQQ, J03WR9; holdout excluded) |
| 12 | Outfield player distance per 90m | 6.97 km | km / player | Canonical 5Hz Sportec train (J03WMX, J03WOH, J03WPY, J03WQQ, J03WR9; holdout excluded) |
| 13 | Player speed distribution | median 1.42, p90 3.86 | m/s | Canonical 5Hz Sportec train (J03WMX, J03WOH, J03WPY, J03WQQ, J03WR9; holdout excluded) |
| 14 | Ball speed distribution | median 1.72, p90 12.84 | m/s | Canonical 5Hz Sportec train (J03WMX, J03WOH, J03WPY, J03WQQ, J03WR9; holdout excluded) |
| 15 | Clumping-frame rate (>=4 teammates within 4.5 m) | 15.443% | % frames | Canonical 5Hz Sportec train (J03WMX, J03WOH, J03WPY, J03WQQ, J03WR9; holdout excluded) |
| 16 | Mean pass length | 0.0 m | meters | Canonical 5Hz Sportec train (J03WMX, J03WOH, J03WPY, J03WQQ, J03WR9; holdout excluded) |
| 17 | Turnovers per 90m | 217.19 | events / 90m | Canonical 5Hz Sportec train (J03WMX, J03WOH, J03WPY, J03WQQ, J03WR9; holdout excluded) |
| 18 | Ping-pong turnover rate (<=0.4s back-and-forth) | 4.758% | % turnovers | Canonical 5Hz Sportec train (J03WMX, J03WOH, J03WPY, J03WQQ, J03WR9; holdout excluded) |
| 19 | Progressive pass share | 0.0% | % passes | Canonical 5Hz Sportec train (J03WMX, J03WOH, J03WPY, J03WQQ, J03WR9; holdout excluded) |
| 20 | Unforced turnover rate (no defender within 3.0 m of passer / 2.0 m of lane) | 0.0% | % passes | Canonical 5Hz Sportec train (J03WMX, J03WOH, J03WPY, J03WQQ, J03WR9; holdout excluded) |
| 21 | Summed xG per 90m | 2.38 | xG / 90m | StatsBomb Open Data (comp=2, season=27, 40/380 matches) |
| 22 | Shot-in-box share | 57.5% | % shots | StatsBomb Open Data (comp=2, season=27, 40/380 matches) |
| 23 | Final-third entries per 90m | 63.56 (SB) / 0.0 (Sportec 5Hz) | entries / 90m | StatsBomb Open Data (comp=2, season=27, 40/380 matches) + Canonical 5Hz Sportec train (J03WMX, J03WOH, J03WPY, J03WQQ, J03WR9; holdout excluded) |
