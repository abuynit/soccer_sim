from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
CANONICAL_DIR = PROJECT_ROOT / "data" / "canonical_5hz"

PITCH_LENGTH_M = 105.0
PITCH_WIDTH_M = 68.0
SOURCE_FPS = 25
TARGET_HZ = 5
DECIMATE_STEP = SOURCE_FPS // TARGET_HZ  # 5 frames -> 0.2s per tick at 5 Hz

MATCH_PATTERN = re.compile(
    r"^DFL_04_03_positions_raw_observed_(?P<comp>DFL-COM-\d+)_DFL-MAT-(?P<match>[A-Za-z0-9]+)\.xml$"
)


def discover_matches(raw_dir: Path) -> list[dict[str, Path | str]]:
    matches: list[dict[str, Path | str]] = []
    if not raw_dir.exists():
        return matches

    for tracking_path in sorted(raw_dir.rglob("DFL_04_03_positions_raw_observed_*.xml")):
        m = MATCH_PATTERN.match(tracking_path.name)
        if not m:
            continue
        comp = m.group("comp")
        match_id = m.group("match")
        match_dir = tracking_path.parent
        meta_path = match_dir / f"DFL_02_01_matchinformation_{comp}_DFL-MAT-{match_id}.xml"
        event_path = match_dir / f"DFL_03_02_events_raw_{comp}_DFL-MAT-{match_id}.xml"
        if not meta_path.exists() or not event_path.exists():
            raise FileNotFoundError(
                f"Missing meta or event XML for match {match_id} in {match_dir}: "
                f"meta_exists={meta_path.exists()}, event_exists={event_path.exists()}"
            )
        matches.append(
            {
                "match_id": match_id,
                "competition_id": comp,
                "division": "1. Bundesliga" if comp == "DFL-COM-000001" else "2. Bundesliga",
                "tracking_xml": tracking_path,
                "event_xml": event_path,
                "meta_xml": meta_path,
            }
        )
    return matches


def load_sportec_kloppy(tracking_xml: Path, event_xml: Path, meta_xml: Path) -> tuple[Any, Any]:
    try:
        from kloppy import sportec
    except ImportError as exc:
        raise RuntimeError(
            "kloppy is not installed in the active uv environment. "
            "Install it in ~/soccer_sim (e.g. `uv add kloppy pyarrow`) before running convert_tracking.py."
        ) from exc

    tracking_ds = sportec.load_tracking(
        meta_data=str(meta_xml),
        raw_data=str(tracking_xml),
        coordinates="sportec",
        only_alive=False,
    )
    event_ds = sportec.load_event(
        event_data=str(event_xml),
        meta_data=str(meta_xml),
        coordinates="sportec",
    )
    return tracking_ds, event_ds


def extract_sportec_source_dims(pitch_dims: Any) -> tuple[float, float]:
    """Return source pitch (length_m, width_m) from kloppy PitchDimensions."""
    if hasattr(pitch_dims, "pitch_length") and hasattr(pitch_dims, "pitch_width"):
        src_len = float(pitch_dims.pitch_length)
        src_wid = float(pitch_dims.pitch_width)
        if src_len > 0 and src_wid > 0:
            return src_len, src_wid

    x_dim = getattr(pitch_dims, "x_dim", None)
    y_dim = getattr(pitch_dims, "y_dim", None)
    if isinstance(x_dim, (tuple, list)) and len(x_dim) == 2 and isinstance(y_dim, (tuple, list)) and len(y_dim) == 2:
        src_len = float(x_dim[1]) - float(x_dim[0])
        src_wid = float(y_dim[1]) - float(y_dim[0])
        if src_len > 0 and src_wid > 0:
            return src_len, src_wid

    return PITCH_LENGTH_M, PITCH_WIDTH_M


def extract_frames_sequence(tracking_ds: Any) -> list[Any]:
    records = getattr(tracking_ds, "records", None)
    if isinstance(records, list):
        return records
    if hasattr(records, "frames"):
        return list(records.frames)
    if hasattr(tracking_ds, "frames"):
        return list(tracking_ds.frames)
    if records is not None:
        return list(records)
    raise TypeError(f"Unsupported tracking_ds.records type: {type(records)!r}")


def to_105x68_frame(
    frame: Any,
    pitch_length: float,
    pitch_width: float,
    src_length: float,
    src_width: float,
    frame_idx_5hz: int,
) -> dict[str, Any]:
    """Convert a kloppy Sportec frame (centered coordinates in meters) to [0..105] x [0..68] meters."""
    timestamp_s = round(frame_idx_5hz * (1.0 / TARGET_HZ), 3)
    period_obj = getattr(frame, "period", None)
    period_id = getattr(period_obj, "id", None)
    if period_id is None and isinstance(period_obj, int):
        period_id = period_obj

    period_ts = getattr(frame, "timestamp", None)
    period_ts_s = float(period_ts.total_seconds()) if period_ts is not None else np.nan

    scale_x = pitch_length / src_length
    scale_y = pitch_width / src_width

    ball_coords = getattr(frame, "ball_coordinates", None)
    if ball_coords is not None and ball_coords.x is not None and ball_coords.y is not None:
        ball_x = float(ball_coords.x) * scale_x + (pitch_length / 2.0)
        ball_y = float(ball_coords.y) * scale_y + (pitch_width / 2.0)
        ball_z = float(ball_coords.z) if ball_coords.z is not None else np.nan
    else:
        ball_x = np.nan
        ball_y = np.nan
        ball_z = np.nan

    players_data = getattr(frame, "players_data", {}) or {}
    rows: list[dict[str, Any]] = []

    for player, pdata in players_data.items():
        coords = getattr(pdata, "coordinates", None)
        if coords is None or coords.x is None or coords.y is None:
            px = np.nan
            py = np.nan
        else:
            px = float(coords.x) * scale_x + (pitch_length / 2.0)
            py = float(coords.y) * scale_y + (pitch_width / 2.0)

        speed = float(pdata.speed) if getattr(pdata, "speed", None) is not None else np.nan
        team_obj = getattr(player, "team", None)
        ground = getattr(team_obj, "ground", None)
        team_side = (
            ground.name.lower()
            if ground is not None and hasattr(ground, "name")
            else str(ground).lower()
        )
        jersey_no = getattr(player, "jersey_no", None)
        player_id = getattr(player, "player_id", None) or str(player)

        rows.append(
            {
                "frame_5hz": frame_idx_5hz,
                "raw_frame_id": getattr(frame, "frame_id", None),
                "period": period_id,
                "timestamp_s": timestamp_s,
                "period_timestamp_s": period_ts_s,
                "ball_x_m": ball_x,
                "ball_y_m": ball_y,
                "ball_z_m": ball_z,
                "team": team_side,
                "player_id": str(player_id),
                "jersey_no": str(jersey_no) if jersey_no is not None else "",
                "x_m": px,
                "y_m": py,
                "speed_mps": speed,
            }
        )

    if not rows:
        rows.append(
            {
                "frame_5hz": frame_idx_5hz,
                "raw_frame_id": getattr(frame, "frame_id", None),
                "period": period_id,
                "timestamp_s": timestamp_s,
                "period_timestamp_s": period_ts_s,
                "ball_x_m": ball_x,
                "ball_y_m": ball_y,
                "ball_z_m": ball_z,
                "team": "",
                "player_id": "",
                "jersey_no": "",
                "x_m": np.nan,
                "y_m": np.nan,
                "speed_mps": np.nan,
            }
        )

    return {"rows": rows}


def convert_match(match_info: dict[str, Path | str], out_root: Path) -> dict[str, Any]:
    match_id = str(match_info["match_id"])
    tracking_ds, event_ds = load_sportec_kloppy(
        Path(match_info["tracking_xml"]),
        Path(match_info["event_xml"]),
        Path(match_info["meta_xml"]),
    )

    pitch_dims = tracking_ds.metadata.pitch_dimensions
    src_length, src_width = extract_sportec_source_dims(pitch_dims)
    if src_length <= 0 or src_width <= 0:
        raise ValueError(f"Invalid Sportec pitch dimensions for {match_id}: {src_length} x {src_width}")

    raw_frames = extract_frames_sequence(tracking_ds)
    total_raw_frames = len(raw_frames)
    if total_raw_frames == 0:
        raise ValueError(f"No tracking frames found for match {match_id}")

    # Every 5th frame (index 0, 5, 10, ...) converts 25 fps -> exact 5 Hz (0.2s ticks) without interpolation.
    sampled_frames = raw_frames[::DECIMATE_STEP]

    all_rows: list[dict[str, Any]] = []
    for idx_5hz, frame in enumerate(sampled_frames):
        converted = to_105x68_frame(
            frame=frame,
            pitch_length=PITCH_LENGTH_M,
            pitch_width=PITCH_WIDTH_M,
            src_length=src_length,
            src_width=src_width,
            frame_idx_5hz=idx_5hz,
        )
        all_rows.extend(converted["rows"])

    df_5hz = pd.DataFrame(all_rows)
    out_dir = out_root / match_id
    out_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = out_dir / "tracking_5hz.parquet"
    df_5hz.to_parquet(parquet_path, index=False)

    events_df = event_ds.to_df()
    events_path = out_dir / "events.parquet"
    events_df.to_parquet(events_path, index=False)

    valid_x = df_5hz["x_m"].dropna()
    valid_y = df_5hz["y_m"].dropna()
    valid_bx = df_5hz["ball_x_m"].dropna()
    valid_by = df_5hz["ball_y_m"].dropna()

    summary = {
        "match_id": match_id,
        "division": match_info["division"],
        "competition_id": match_info["competition_id"],
        "source_fps": SOURCE_FPS,
        "target_hz": TARGET_HZ,
        "downsample_method": f"decimate_every_{DECIMATE_STEP}_frames (no interpolation)",
        "pitch_canonical_m": [PITCH_LENGTH_M, PITCH_WIDTH_M],
        "source_dims_m": [src_length, src_width],
        "raw_frames": total_raw_frames,
        "frames_5hz": len(sampled_frames),
        "player_rows_5hz": int(len(df_5hz)),
        "events_count": int(len(events_df)),
        "player_x_min_max_m": [float(valid_x.min()), float(valid_x.max())] if len(valid_x) else [None, None],
        "player_y_min_max_m": [float(valid_y.min()), float(valid_y.max())] if len(valid_y) else [None, None],
        "ball_x_min_max_m": [float(valid_bx.min()), float(valid_bx.max())] if len(valid_bx) else [None, None],
        "ball_y_min_max_m": [float(valid_by.min()), float(valid_by.max())] if len(valid_by) else [None, None],
        "tracking_parquet": str(parquet_path.relative_to(PROJECT_ROOT)),
        "events_parquet": str(events_path.relative_to(PROJECT_ROOT)),
    }
    (out_dir / "meta_5hz.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    matches = discover_matches(RAW_DIR)
    if not matches:
        raise FileNotFoundError(f"No Sportec matches found in {RAW_DIR}")

    CANONICAL_DIR.mkdir(parents=True, exist_ok=True)
    summaries: list[dict[str, Any]] = []

    print(f"Found {len(matches)} Sportec matches. Converting to {PITCH_LENGTH_M}x{PITCH_WIDTH_M}m @ {TARGET_HZ} Hz...")
    for match_info in matches:
        s = convert_match(match_info, CANONICAL_DIR)
        summaries.append(s)
        print(
            f"  [OK] {s['match_id']} ({s['division']}): "
            f"{s['raw_frames']:,} raw -> {s['frames_5hz']:,} @ 5Hz frames, "
            f"{s['events_count']:,} events -> {s['tracking_parquet']}"
        )

    index_path = CANONICAL_DIR / "conversion_summary.json"
    index_path.write_text(json.dumps(summaries, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote conversion summary to {index_path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()