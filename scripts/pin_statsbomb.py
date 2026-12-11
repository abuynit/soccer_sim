from __future__ import annotations

import json
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
TARGETS_PATH = DATA_DIR / "targets.md"
PIN_JSON_PATH = DATA_DIR / "statsbomb_pin.json"

COMPETITIONS_URL = "https://raw.githubusercontent.com/statsbomb/open-data/master/data/competitions.json"
MATCHES_URL_TEMPLATE = (
    "https://raw.githubusercontent.com/statsbomb/open-data/master/data/matches/{comp_id}/{season_id}.json"
)

BIG5_NAMES = {
    "Premier League",
    "La Liga",
    "1. Bundesliga",
    "Bundesliga",
    "Serie A",
    "Ligue 1",
}


def fetch_json(url: str) -> object:
    with urlopen(url, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    competitions_raw = fetch_json(COMPETITIONS_URL)
    if not isinstance(competitions_raw, list):
        raise ValueError("Unexpected competitions.json payload format")

    season_27_big5: list[dict[str, object]] = []
    for entry in competitions_raw:
        if not isinstance(entry, dict):
            continue
        season_id = entry.get("season_id")
        comp_name = str(entry.get("competition_name", ""))
        if season_id == 27 and comp_name in BIG5_NAMES:
            comp_id = entry.get("competition_id")
            match_count = None
            try:
                matches_data = fetch_json(MATCHES_URL_TEMPLATE.format(comp_id=comp_id, season_id=season_id))
                if isinstance(matches_data, list):
                    match_count = len(matches_data)
            except URLError:
                match_count = None

            season_27_big5.append(
                {
                    "competition_id": comp_id,
                    "competition_name": comp_name,
                    "country_name": entry.get("country_name"),
                    "season_id": season_id,
                    "season_name": entry.get("season_name"),
                    "match_count": match_count,
                }
            )

    # Prefer Premier League (comp_id=2, season_id=27) as the pinned complete 2015/16 Big-5 full season.
    pinned = next(
        (c for c in season_27_big5 if c["competition_id"] == 2 and c["season_id"] == 27),
        season_27_big5[0] if season_27_big5 else None,
    )
    if pinned is None:
        raise RuntimeError("No 2015/16 (season_id=27) Big-5 competition found in StatsBomb Open Data")

    pin_payload = {
        "pinned_competition": pinned,
        "all_season_27_big5": season_27_big5,
        "sportec_train_matches": ["J03WMX", "J03WOH", "J03WPY", "J03WQQ", "J03WR9"],
        "sportec_holdout_matches": ["J03WN1", "J03WOY"],
        "metrica_excluded": True,
        "metrica_exclusion_reason": (
            "Metrica uses a different provider/coordinate convention; excluded from Sportec train/holdout pool "
            "and targets.md to prevent cross-provider mixing."
        ),
        "era_gap": (
            "Sportec / DFL IDSSE tracking & events are from the 2022/23 season (1. and 2. Bundesliga), "
            "whereas StatsBomb Open Data season_id=27 is from the 2015/16 season (~7-season era gap and "
            "league/division differences vs. German 1./2. Bundesliga)."
        ),
    }
    PIN_JSON_PATH.write_text(json.dumps(pin_payload, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# Simulation Target Benchmarks (`data/targets.md`)",
        "",
        "## Dataset Pinning, Era Gap & Exclusions",
        "",
        f"- **Pinned StatsBomb Big-5 Subset:** `{pinned['competition_name']}` (`competition_id={pinned['competition_id']}`, `season_id={pinned['season_id']}`, `{pinned['season_name']}`, verified matches: `{pinned['match_count']}`).",
        "- **Sportec Training Split (5 matches):** `J03WMX` (1. Bundesliga), `J03WOH` (2. Bundesliga), `J03WPY` (2. Bundesliga), `J03WQQ` (2. Bundesliga), `J03WR9` (2. Bundesliga).",
        "- **Sportec Frozen Holdout Split (2 matches — excluded from target computation):** `J03WN1` (1. Bundesliga), `J03WOY` (2. Bundesliga).",
        "- **Metrica Policy:** Excluded from Sportec train/holdout pool and `data/targets.md` because Metrica uses a different provider and coordinate convention that would muddy targets and holdout validation.",
        "- **Era Gap & Competition Mismatch:** Sportec tracking/event data is from the **2022/23** season (German 1. and 2. Bundesliga), while the pinned StatsBomb Big-5 event dataset is from the **2015/16** season (~7-season gap plus competition/division differences). Metrics are evaluated against their respective pinned sources without assuming full 2015/16 Bundesliga league coverage.",
        "",
        "## Discovered StatsBomb `2015/16` (`season_id=27`) Big-5 Competitions",
        "",
        "| Competition ID | Competition | Country | Season | Verified Matches |",
        "| ---: | --- | --- | --- | ---: |",
    ]
    for c in season_27_big5:
        lines.append(
            f"| {c['competition_id']} | {c['competition_name']} | {c['country_name']} | {c['season_name']} | {c['match_count']} |"
        )

    lines.extend(
        [
            "",
            "## 23 Target Metrics (Populated in Phase 1 Step 6)",
            "",
            "| Target Metric | Value | Unit / Denominator | Source |",
            "| --- | --- | --- | --- |",
            "| Passes per match minute (both teams) | PENDING_STEP_6 | passes / match min | PENDING_STEP_6 |",
            "| Overall pass completion rate | PENDING_STEP_6 | % completed | PENDING_STEP_6 |",
            "| Pass completion by third (Def / Mid / Att) | PENDING_STEP_6 | % completed | PENDING_STEP_6 |",
            "| Shots per 90-min match (both teams) | PENDING_STEP_6 | shots / 90m | PENDING_STEP_6 |",
            "| Goals per 90-min match (both teams) | PENDING_STEP_6 | goals / 90m | PENDING_STEP_6 |",
            "| Possession-chain length | PENDING_STEP_6 | passes / chain | PENDING_STEP_6 |",
            "| Out-of-play restarts per 90m (non-foul only: throw-ins, GK, corners) | PENDING_STEP_6 | events / 90m | PENDING_STEP_6 |",
            "| Active ball-in-play share (excl. foul stoppages) | PENDING_STEP_6 | % match time | PENDING_STEP_6 |",
            "| Pitch thirds ball share (Def / Mid / Att) | PENDING_STEP_6 | % in-play time | PENDING_STEP_6 |",
            "| Team length (x-span) | PENDING_STEP_6 | meters | PENDING_STEP_6 |",
            "| Team width (y-span) | PENDING_STEP_6 | meters | PENDING_STEP_6 |",
            "| Outfield player distance per 90m | PENDING_STEP_6 | km / player | PENDING_STEP_6 |",
            "| Player speed distribution | PENDING_STEP_6 | m/s | PENDING_STEP_6 |",
            "| Ball speed distribution | PENDING_STEP_6 | m/s | PENDING_STEP_6 |",
            "| Clumping-frame rate (>=4 teammates within 4.5 m) | PENDING_STEP_6 | % frames | PENDING_STEP_6 |",
            "| Mean pass length | PENDING_STEP_6 | meters | PENDING_STEP_6 |",
            "| Turnovers per 90m | PENDING_STEP_6 | events / 90m | PENDING_STEP_6 |",
            "| Ping-pong turnover rate (<=0.4s back-and-forth) | PENDING_STEP_6 | % turnovers | PENDING_STEP_6 |",
            "| Progressive pass share | PENDING_STEP_6 | % passes | PENDING_STEP_6 |",
            "| Unforced turnover rate (no defender within 3.0 m of passer / 2.0 m of lane) | PENDING_STEP_6 | % passes | PENDING_STEP_6 |",
            "| Summed xG per 90m | PENDING_STEP_6 | xG / 90m | PENDING_STEP_6 |",
            "| Shot-in-box share | PENDING_STEP_6 | % shots | PENDING_STEP_6 |",
            "| Final-third entries per 90m | PENDING_STEP_6 | entries / 90m | PENDING_STEP_6 |",
        ]
    )

    TARGETS_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Pinned StatsBomb competition: {pinned}")
    print(f"Wrote {TARGETS_PATH.relative_to(PROJECT_ROOT)} and {PIN_JSON_PATH.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()