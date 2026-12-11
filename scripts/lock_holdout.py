from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CANONICAL_DIR = PROJECT_ROOT / "data" / "canonical_5hz"
HOLDOUT_DIR = CANONICAL_DIR / "holdout"

# 1 match from 1. Bundesliga (J03WN1) + 1 match from 2. Bundesliga (J03WOY) = 2 holdout, 5 train
DEFAULT_HOLDOUT_MATCHES: list[str] = ["J03WN1", "J03WOY"]


def lock_holdout(holdout_ids: list[str] = DEFAULT_HOLDOUT_MATCHES) -> dict[str, object]:
    summary_path = CANONICAL_DIR / "conversion_summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"Missing {summary_path}; run scripts.convert_tracking first.")

    all_summaries: list[dict[str, object]] = json.loads(summary_path.read_text(encoding="utf-8"))
    by_id: dict[str, dict[str, object]] = {str(item["match_id"]): item for item in all_summaries}

    for mid in holdout_ids:
        if mid not in by_id:
            raise KeyError(f"Requested holdout match {mid!r} not found in conversion_summary.json")

    HOLDOUT_DIR.mkdir(parents=True, exist_ok=True)

    holdout_records: list[dict[str, object]] = []
    train_records: list[dict[str, object]] = []

    for mid, item in sorted(by_id.items()):
        src_dir = CANONICAL_DIR / mid
        dst_dir = HOLDOUT_DIR / mid
        is_holdout = mid in holdout_ids

        if is_holdout:
            if src_dir.exists() and not dst_dir.exists():
                shutil.move(str(src_dir), str(dst_dir))
            elif not dst_dir.exists():
                raise FileNotFoundError(f"Holdout match folder missing for {mid}: {src_dir}")
            updated = dict(item)
            updated["split"] = "holdout"
            updated["canonical_path"] = str(dst_dir.relative_to(PROJECT_ROOT))
            holdout_records.append(updated)
        else:
            if not src_dir.exists():
                raise FileNotFoundError(f"Expected training match folder missing: {src_dir}")
            updated = dict(item)
            updated["split"] = "train"
            updated["canonical_path"] = str(src_dir.relative_to(PROJECT_ROOT))
            train_records.append(updated)

    if not (1 <= len(holdout_records) <= 2):
        raise ValueError(f"Holdout must contain 1-2 Sportec matches; got {len(holdout_records)}")

    holdout_manifest = {
        "provider": "Sportec / DFL IDSSE",
        "metrica_included": False,
        "metrica_policy": "Excluded from Sportec train/holdout pool and targets.md to prevent cross-provider coordinate mixing.",
        "locked_at_utc": datetime.now(timezone.utc).isoformat(),
        "holdout_match_ids": [str(r["match_id"]) for r in holdout_records],
        "matches": holdout_records,
    }
    (HOLDOUT_DIR / "HOLDOUT.json").write_text(json.dumps(holdout_manifest, indent=2) + "\n", encoding="utf-8")

    train_manifest = {
        "provider": "Sportec / DFL IDSSE",
        "metrica_included": False,
        "holdout_match_ids": [str(r["match_id"]) for r in holdout_records],
        "train_match_ids": [str(r["match_id"]) for r in train_records],
        "train_matches": train_records,
    }
    (CANONICAL_DIR / "TRAIN_SPLIT.json").write_text(json.dumps(train_manifest, indent=2) + "\n", encoding="utf-8")
    return {"holdout": holdout_manifest, "train": train_manifest}


def main() -> None:
    res = lock_holdout(DEFAULT_HOLDOUT_MATCHES)
    holdout_ids = res["holdout"]["holdout_match_ids"]  # type: ignore[index]
    train_ids = res["train"]["train_match_ids"]  # type: ignore[index]
    print(f"Locked holdout Sportec matches ({len(holdout_ids)}): {holdout_ids}")
    print(f"Remaining training Sportec matches ({len(train_ids)}): {train_ids}")
    print("Metrica matches in split: None (excluded)")


if __name__ == "__main__":
    main()