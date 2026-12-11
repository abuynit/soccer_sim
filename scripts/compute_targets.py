from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any
from urllib.request import urlopen

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
CANONICAL_DIR = DATA_DIR / "canonical_5hz"
TRAIN_SPLIT_PATH = CANONICAL_DIR / "TRAIN_SPLIT.json"
HOLDOUT_PATH = CANONICAL_DIR / "holdout" / "HOLDOUT.json"
PIN_JSON_PATH = DATA_DIR / "statsbomb_pin.json"
TARGETS_MD_PATH = DATA_DIR / "targets.md"
TARGETS_JSON_PATH = DATA_DIR / "targets.json"

SB_MATCHES_URL = "https://raw.githubusercontent.com/statsbomb/open-data/master/data/matches/{comp_id}/{season_id}.json"
SB_EVENTS_URL = "https://raw.githubusercontent.com/statsbomb/open-data/master/data/events/{match_id}.json"

DT_S = 0.2  # 5 Hz canonical tick interval
PITCH_X = 105.0
PITCH_Y = 68.0


def fetch_json(url: str, timeout: int = 20) -> Any:
    with urlopen(url, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def point_to_segment_dist_2d(
    px: np.ndarray, py: np.ndarray, ax: float, ay: float, bx: float, by: float
) -> np.ndarray:
    """Distance in meters from points (px, py) to line segment A(ax, ay) -> B(bx, by)."""
    vx = bx - ax
    vy = by - ay
    seg_len_sq = vx * vx + vy * vy
    if seg_len_sq <= 1e-12:
        return np.hypot(px - ax, py - ay)
    t = ((px - ax) * vx + (py - ay) * vy) / seg_len_sq
    t_clamped = np.clip(t, 0.0, 1.0)
    proj_x = ax + t_clamped * vx
    proj_y = ay + t_clamped * vy
    return np.hypot(px - proj_x, py - proj_y)


def extract_pass_coords_105x68(passes_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract (sx, sy, ex, ey) in [0..105] x [0..68] meters from kloppy passes DataFrame."""
    n = len(passes_df)
    sx_arr = np.full(n, np.nan, dtype=float)
    sy_arr = np.full(n, np.nan, dtype=float)
    ex_arr = np.full(n, np.nan, dtype=float)
    ey_arr = np.full(n, np.nan, dtype=float)

    start_x_cols = ["start_x", "coordinates_x", "x"]
    start_y_cols = ["start_y", "coordinates_y", "y"]
    end_x_cols = ["end_x", "receiver_coordinates_x", "pass_end_coordinates_x", "to_x"]
    end_y_cols = ["end_y", "receiver_coordinates_y", "pass_end_coordinates_y", "to_y"]

    sx_col = next((c for c in start_x_cols if c in passes_df.columns), None)
    sy_col = next((c for c in start_y_cols if c in passes_df.columns), None)
    ex_col = next((c for c in end_x_cols if c in passes_df.columns), None)
    ey_col = next((c for c in end_y_cols if c in passes_df.columns), None)

    if sx_col and sy_col:
        sx_arr = pd.to_numeric(passes_df[sx_col], errors="coerce").to_numpy(dtype=float)
        sy_arr = pd.to_numeric(passes_df[sy_col], errors="coerce").to_numpy(dtype=float)
    if ex_col and ey_col:
        ex_arr = pd.to_numeric(passes_df[ex_col], errors="coerce").to_numpy(dtype=float)
        ey_arr = pd.to_numeric(passes_df[ey_col], errors="coerce").to_numpy(dtype=float)

    # Also check tuple/list coordinate columns if separate x/y end columns are absent
    if not (ex_col and ey_col):
        for tuple_col in ["end_coordinates", "receiver_coordinates", "pass_end_coordinates"]:
            if tuple_col in passes_df.columns:
                for i, val in enumerate(passes_df[tuple_col]):
                    if isinstance(val, (tuple, list)) and len(val) >= 2 and val[0] is not None and val[1] is not None:
                        ex_arr[i] = float(val[0])
                        ey_arr[i] = float(val[1])
                break

    if not (sx_col and sy_col):
        for tuple_col in ["coordinates", "start_coordinates"]:
            if tuple_col in passes_df.columns:
                for i, val in enumerate(passes_df[tuple_col]):
                    if isinstance(val, (tuple, list)) and len(val) >= 2 and val[0] is not None and val[1] is not None:
                        sx_arr[i] = float(val[0])
                        sy_arr[i] = float(val[1])
                break

    finite_x = sx_arr[np.isfinite(sx_arr)]
    if len(finite_x) > 0:
        if np.max(np.abs(finite_x)) <= 1.5 and np.min(finite_x) >= -0.2:
            sx_arr = sx_arr * PITCH_X
            ex_arr = ex_arr * PITCH_X
            sy_arr = sy_arr * PITCH_Y
            ey_arr = ey_arr * PITCH_Y
        elif np.min(finite_x) < -1.0:
            sx_arr = sx_arr + (PITCH_X / 2.0)
            ex_arr = ex_arr + (PITCH_X / 2.0)
            sy_arr = sy_arr + (PITCH_Y / 2.0)
            ey_arr = ey_arr + (PITCH_Y / 2.0)

    return sx_arr, sy_arr, ex_arr, ey_arr


def compute_sportec_train_metrics(train_match_ids: list[str], holdout_ids: set[str]) -> dict[str, Any]:
    for mid in train_match_ids:
        if mid in holdout_ids:
            raise ValueError(f"Holdout leakage detected: {mid} cannot be in training metrics.")

    per_match: list[dict[str, Any]] = []
    all_player_speeds: list[np.ndarray] = []
    all_ball_speeds: list[np.ndarray] = []
    all_pass_lengths: list[float] = []
    all_chain_lengths: list[int] = []
    all_team_x_spans: list[float] = []
    all_team_y_spans: list[float] = []

    total_clump_frames = 0
    total_eval_frames = 0
    total_in_play_frames = 0
    total_total_frames = 0
    total_def_frames = 0
    total_mid_frames = 0
    total_att_frames = 0
    total_outfield_km_per_player_90: list[float] = []

    total_passes = 0
    total_completed_passes = 0
    total_progressive_passes = 0
    total_unforced_turnovers = 0
    total_turnovers = 0
    total_pingpong_turnovers = 0
    total_final_third_entries = 0
    total_match_minutes = 0.0

    for mid in train_match_ids:
        t_path = CANONICAL_DIR / mid / "tracking_5hz.parquet"
        e_path = CANONICAL_DIR / mid / "events.parquet"
        if not t_path.exists() or not e_path.exists():
            raise FileNotFoundError(f"Missing canonical files for train match {mid}")

        tdf = pd.read_parquet(t_path)
        edf = pd.read_parquet(e_path)

        frames_sorted = sorted(tdf["frame_5hz"].dropna().unique())
        n_frames = len(frames_sorted)
        match_mins = (n_frames * DT_S) / 60.0
        total_match_minutes += match_mins
        total_total_frames += n_frames

        b_df = (
            tdf.drop_duplicates("frame_5hz")
            .sort_values("frame_5hz")[["frame_5hz", "period", "ball_x_m", "ball_y_m"]]
            .reset_index(drop=True)
        )
        bx = b_df["ball_x_m"].to_numpy(dtype=float)
        by = b_df["ball_y_m"].to_numpy(dtype=float)
        periods = b_df["period"].to_numpy()

        in_pitch = (
            np.isfinite(bx)
            & np.isfinite(by)
            & (bx >= 0.0)
            & (bx <= PITCH_X)
            & (by >= 0.0)
            & (by <= PITCH_Y)
        )
        total_in_play_frames += int(np.sum(in_pitch))

        bx_in = bx[in_pitch]
        if len(bx_in) > 0:
            total_def_frames += int(np.sum(bx_in < 35.0))
            total_mid_frames += int(np.sum((bx_in >= 35.0) & (bx_in <= 70.0)))
            total_att_frames += int(np.sum(bx_in > 70.0))

        b_speeds_list: list[float] = []
        for i in range(1, len(b_df)):
            if periods[i] == periods[i - 1] and np.all(np.isfinite([bx[i], by[i], bx[i - 1], by[i - 1]])):
                spd = math.hypot(bx[i] - bx[i - 1], by[i] - by[i - 1]) / DT_S
                if 0.0 <= spd <= 45.0:
                    b_speeds_list.append(spd)
        if b_speeds_list:
            all_ball_speeds.append(np.array(b_speeds_list, dtype=float))

        p_valid = tdf[tdf["x_m"].notna() & tdf["y_m"].notna() & tdf["team"].isin(["home", "away"])].copy()
        if "speed_mps" in p_valid.columns:
            spds = pd.to_numeric(p_valid["speed_mps"], errors="coerce").dropna().to_numpy(dtype=float)
            spds = spds[(spds >= 0.0) & (spds <= 45.0)]
            if len(spds) > 0:
                # Sportec / kloppy reports player speed in km/h (~4.6 km/h median -> ~1.28 m/s)
                if float(np.median(spds)) > 3.0:
                    spds = spds / 3.6
                spds = spds[spds <= 12.0]
                if len(spds) > 0:
                    all_player_speeds.append(spds)

        if {"player_id", "frame_5hz", "x_m", "y_m"}.issubset(p_valid.columns) and match_mins > 0:
            p_sorted = p_valid.sort_values(["player_id", "frame_5hz"])
            dx = p_sorted.groupby("player_id")["x_m"].diff()
            dy = p_sorted.groupby("player_id")["y_m"].diff()
            same_p = p_sorted["player_id"] == p_sorted["player_id"].shift(1)
            step_m = np.where(same_p & np.isfinite(dx) & np.isfinite(dy), np.hypot(dx, dy), 0.0)
            step_m = np.where(step_m <= 5.0, step_m, 0.0)
            p_sorted = p_sorted.assign(step_m=step_m)
            per_player_m = p_sorted.groupby("player_id")["step_m"].sum()
            counts = p_sorted.groupby("player_id")["frame_5hz"].count()
            active_players = per_player_m[counts >= 1500]
            if len(active_players) > 0:
                km_90_per_p = (active_players.to_numpy(dtype=float) / 1000.0) * (90.0 / match_mins)
                total_outfield_km_per_player_90.extend(km_90_per_p.tolist())

        grouped_frames = {f: grp for f, grp in p_valid.groupby("frame_5hz")}
        for f in frames_sorted[::2]:
            grp = grouped_frames.get(f)
            if grp is None or len(grp) < 10:
                continue
            total_eval_frames += 1
            clumped_in_frame = False
            for _, tgrp in grp.groupby("team"):
                tx = tgrp["x_m"].to_numpy(dtype=float)
                ty = tgrp["y_m"].to_numpy(dtype=float)
                if len(tx) >= 2:
                    all_team_x_spans.append(float(np.max(tx) - np.min(tx)))
                    all_team_y_spans.append(float(np.max(ty) - np.min(ty)))
                if len(tx) >= 4:
                    coords = np.column_stack([tx, ty])
                    dists = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
                    max_neighbors = int(np.max(np.sum(dists <= 4.5, axis=1))) - 1
                    if max_neighbors >= 3:
                        clumped_in_frame = True
            if clumped_in_frame:
                total_clump_frames += 1

        pass_mask = edf["event_type"].astype(str).str.upper().str.contains("PASS", na=False)
        passes_df = edf[pass_mask].copy()
        n_p = len(passes_df)
        total_passes += n_p

        res_s = (
            passes_df["result"].astype(str).str.upper()
            if "result" in passes_df.columns
            else pd.Series("", index=passes_df.index)
        )
        comp_mask = res_s.isin({"COMPLETE", "COMPLETED", "SUCCESSFUL"})
        total_completed_passes += int(comp_mask.sum())

        sx, sy, ex, ey = extract_pass_coords_105x68(passes_df)
        valid_p = np.isfinite(sx) & np.isfinite(sy) & np.isfinite(ex) & np.isfinite(ey)
        if np.any(valid_p):
            p_lens = np.hypot(ex[valid_p] - sx[valid_p], ey[valid_p] - sy[valid_p])
            all_pass_lengths.extend(p_lens.tolist())

            prog_count = 0
            f3_entries = 0
            for pos_i in np.flatnonzero(valid_p):
                x0 = float(sx[pos_i])
                x1 = float(ex[pos_i])
                is_ok = bool(comp_mask.iloc[pos_i])
                if x1 >= x0:
                    dist_start = PITCH_X - x0
                    dist_end = PITCH_X - x1
                    entered_f3 = (x0 <= 70.0) and (x1 > 70.0)
                else:
                    dist_start = x0
                    dist_end = x1
                    entered_f3 = (x0 >= 35.0) and (x1 < 35.0)
                if (dist_start - dist_end) >= 10.0:
                    prog_count += 1
                if is_ok and entered_f3:
                    f3_entries += 1
            total_progressive_passes += prog_count
            total_final_third_entries += f3_entries

            inc_pos = np.flatnonzero((~comp_mask.to_numpy(dtype=bool)) & valid_p)
            for pos_i in inc_pos:
                px0 = float(sx[pos_i])
                py0 = float(sy[pos_i])
                px1 = float(ex[pos_i])
                py1 = float(ey[pos_i])
                passer_pid = str(passes_df.iloc[pos_i]["player_id"]) if "player_id" in passes_df.columns else ""
                opp_coords = p_valid
                if passer_pid and "player_id" in p_valid.columns:
                    opp_coords = p_valid[p_valid["player_id"].astype(str) != passer_pid]
                if len(opp_coords) > 0:
                    sample_opp = opp_coords.iloc[:: max(1, len(opp_coords) // 400)]
                    ox = sample_opp["x_m"].to_numpy(dtype=float)
                    oy = sample_opp["y_m"].to_numpy(dtype=float)
                    d_passer = np.hypot(ox - px0, oy - py0)
                    d_lane = point_to_segment_dist_2d(ox, oy, px0, py0, px1, py1)
                    if np.min(d_passer) > 3.0 and np.min(d_lane) > 2.0:
                        total_unforced_turnovers += 1

        chain_len = 0
        prev_team = None
        last_turnover_t: float | None = None

        t_col = next((c for c in ["timestamp", "time", "period_timestamp_s"] if c in edf.columns), None)
        t_sec = pd.to_numeric(edf[t_col], errors="coerce").to_numpy(dtype=float) if t_col else np.full(len(edf), np.nan)
        if t_col and np.nanmedian(np.abs(t_sec)) > 10000.0:
            t_sec = t_sec / 1000.0

        for row_pos, (_, erow) in enumerate(edf.iterrows()):
            etype = str(erow.get("event_type", "")).upper()
            eteam = str(erow.get("team_id", ""))
            ts_val = float(t_sec[row_pos]) if np.isfinite(t_sec[row_pos]) else None

            if "PASS" in etype:
                if prev_team is not None and eteam and eteam != prev_team:
                    if chain_len > 0:
                        all_chain_lengths.append(chain_len)
                    chain_len = 0
                    total_turnovers += 1
                    if ts_val is not None and last_turnover_t is not None and (ts_val - last_turnover_t) <= 0.4:
                        total_pingpong_turnovers += 1
                    last_turnover_t = ts_val
                chain_len += 1
                prev_team = eteam
            elif etype in {"BALL_LOST", "BALL_OUT", "FOUL_COMMITTED", "SHOT"} or "TURNOVER" in etype or "INTERCEPT" in etype:
                if chain_len > 0:
                    all_chain_lengths.append(chain_len)
                    chain_len = 0
                if eteam and prev_team and eteam != prev_team:
                    total_turnovers += 1
                    if ts_val is not None and last_turnover_t is not None and (ts_val - last_turnover_t) <= 0.4:
                        total_pingpong_turnovers += 1
                    last_turnover_t = ts_val
        if chain_len > 0:
            all_chain_lengths.append(chain_len)

        per_match.append({"match_id": mid, "minutes": round(match_mins, 2), "passes": n_p})

    p_spd_concat = np.concatenate(all_player_speeds) if all_player_speeds else np.array([0.0])
    b_spd_concat = np.concatenate(all_ball_speeds) if all_ball_speeds else np.array([0.0])
    in_play_denom = max(1, total_def_frames + total_mid_frames + total_att_frames)

    return {
        "train_matches": train_match_ids,
        "total_match_minutes": total_match_minutes,
        "passes_per_match_min": round(total_passes / max(1e-6, total_match_minutes), 2),
        "overall_pass_completion_pct": round(100.0 * total_completed_passes / max(1, total_passes), 2),
        "chain_len_median": round(float(np.median(all_chain_lengths)), 2) if all_chain_lengths else 0.0,
        "chain_len_p90": round(float(np.percentile(all_chain_lengths, 90)), 2) if all_chain_lengths else 0.0,
        "active_ball_in_play_pct": round(100.0 * total_in_play_frames / max(1, total_total_frames), 2),
        "thirds_share_pct": [
            round(100.0 * total_def_frames / in_play_denom, 1),
            round(100.0 * total_mid_frames / in_play_denom, 1),
            round(100.0 * total_att_frames / in_play_denom, 1),
        ],
        "team_x_span_m": round(float(np.mean(all_team_x_spans)), 2) if all_team_x_spans else 0.0,
        "team_y_span_m": round(float(np.mean(all_team_y_spans)), 2) if all_team_y_spans else 0.0,
        "outfield_km_per_90": round(float(np.mean(total_outfield_km_per_player_90)), 2) if total_outfield_km_per_player_90 else 0.0,
        "player_speed_median": round(float(np.median(p_spd_concat)), 2),
        "player_speed_p90": round(float(np.percentile(p_spd_concat, 90)), 2),
        "ball_speed_median": round(float(np.median(b_spd_concat)), 2),
        "ball_speed_p90": round(float(np.percentile(b_spd_concat, 90)), 2),
        "clumping_frame_rate_pct": round(100.0 * total_clump_frames / max(1, total_eval_frames), 3),
        "mean_pass_length_m": round(float(np.mean(all_pass_lengths)), 2) if all_pass_lengths else 0.0,
        "turnovers_per_90": round((total_turnovers / max(1e-6, total_match_minutes)) * 90.0, 2),
        "pingpong_turnover_rate_pct": round(100.0 * total_pingpong_turnovers / max(1, total_turnovers), 3),
        "progressive_pass_share_pct": round(100.0 * total_progressive_passes / max(1, total_passes), 2),
        "unforced_turnover_rate_pct": round(100.0 * total_unforced_turnovers / max(1, total_passes), 2),
        "final_third_entries_per_90": round((total_final_third_entries / max(1e-6, total_match_minutes)) * 90.0, 2),
    }


def compute_statsbomb_subset_metrics(comp_id: int = 2, season_id: int = 27, max_matches: int = 40) -> dict[str, Any]:
    matches_list = fetch_json(SB_MATCHES_URL.format(comp_id=comp_id, season_id=season_id))
    if not isinstance(matches_list, list) or not matches_list:
        raise RuntimeError(f"Could not load StatsBomb matches for comp_id={comp_id}, season_id={season_id}")

    n_avail = len(matches_list)
    if n_avail > max_matches:
        idxs = np.linspace(0, n_avail - 1, max_matches, dtype=int).tolist()
        selected = [matches_list[i] for i in idxs]
    else:
        selected = matches_list

    total_passes = 0
    comp_passes = 0
    by_third_total = {"Def": 0, "Mid": 0, "Att": 0}
    by_third_comp = {"Def": 0, "Mid": 0, "Att": 0}
    shots_count = 0
    goals_count = 0
    xg_sum = 0.0
    shots_in_box = 0
    non_foul_restarts = 0
    f3_entries = 0
    match_mins_total = 0.0
    loaded_match_ids: list[int] = []

    for m in selected:
        mid = m.get("match_id")
        if mid is None:
            continue
        try:
            events = fetch_json(SB_EVENTS_URL.format(match_id=mid), timeout=15)
        except Exception:
            continue
        if not isinstance(events, list) or not events:
            continue

        loaded_match_ids.append(int(mid))
        max_min = max((float(ev.get("minute", 0.0)) for ev in events), default=90.0)
        match_mins = max(85.0, min(105.0, max_min + 1.0))
        match_mins_total += match_mins

        for ev in events:
            etype = (ev.get("type") or {}).get("name", "")
            loc = ev.get("location")
            x_val = float(loc[0]) if isinstance(loc, list) and len(loc) >= 2 else None

            if etype == "Pass":
                total_passes += 1
                p_info = ev.get("pass") or {}
                outcome = (p_info.get("outcome") or {}).get("name")
                is_ok = outcome is None
                if is_ok:
                    comp_passes += 1

                third = "Mid"
                if x_val is not None:
                    if x_val < 40.0:
                        third = "Def"
                    elif x_val > 80.0:
                        third = "Att"
                by_third_total[third] += 1
                if is_ok:
                    by_third_comp[third] += 1

                end_loc = p_info.get("end_location")
                if is_ok and x_val is not None and isinstance(end_loc, list) and len(end_loc) >= 2:
                    ex_val = float(end_loc[0])
                    if x_val <= 80.0 and ex_val > 80.0:
                        f3_entries += 1

                ptype = (p_info.get("type") or {}).get("name", "")
                if ptype in {"Throw-in", "Goal Kick", "Corner"}:
                    non_foul_restarts += 1

            elif etype == "Shot":
                shots_count += 1
                s_info = ev.get("shot") or {}
                xg = float(s_info.get("statsbomb_xg", 0.0) or 0.0)
                xg_sum += xg
                s_out = (s_info.get("outcome") or {}).get("name", "")
                if s_out == "Goal":
                    goals_count += 1
                if isinstance(loc, list) and len(loc) >= 2:
                    sx_sb, sy_sb = float(loc[0]), float(loc[1])
                    if sx_sb >= 102.0 and 18.0 <= sy_sb <= 62.0:
                        shots_in_box += 1

    n_loaded = max(1, len(loaded_match_ids))
    scale_90 = 90.0 / max(1e-6, match_mins_total)

    def pct(num: int, den: int) -> float:
        return round(100.0 * num / max(1, den), 1)

    return {
        "comp_id": comp_id,
        "season_id": season_id,
        "season_match_pool_size": n_avail,
        "sampled_matches_count": len(loaded_match_ids),
        "passes_per_match_min": round(total_passes / max(1e-6, match_mins_total), 2),
        "overall_pass_completion_pct": round(100.0 * comp_passes / max(1, total_passes), 2),
        "pass_comp_by_third_pct": [
            pct(by_third_comp["Def"], by_third_total["Def"]),
            pct(by_third_comp["Mid"], by_third_total["Mid"]),
            pct(by_third_comp["Att"], by_third_total["Att"]),
        ],
        "shots_per_90": round(shots_count * scale_90, 2),
        "goals_per_90": round(goals_count * scale_90, 2),
        "non_foul_restarts_per_90": round(non_foul_restarts * scale_90, 2),
        "summed_xg_per_90": round(xg_sum * scale_90, 2),
        "shot_in_box_share_pct": round(100.0 * shots_in_box / max(1, shots_count), 1),
        "final_third_entries_per_90": round(f3_entries * scale_90, 2),
        "avg_match_minutes": round(match_mins_total / n_loaded, 2),
    }


def main() -> None:
    train_data = json.loads(TRAIN_SPLIT_PATH.read_text(encoding="utf-8"))
    holdout_data = json.loads(HOLDOUT_PATH.read_text(encoding="utf-8"))
    pin_data = json.loads(PIN_JSON_PATH.read_text(encoding="utf-8"))

    train_ids: list[str] = list(train_data["train_match_ids"])
    holdout_ids: set[str] = set(holdout_data["holdout_match_ids"])
    pinned_comp = pin_data["pinned_competition"]
    comp_id = int(pinned_comp["competition_id"])
    season_id = int(pinned_comp["season_id"])

    print(f"Computing Sportec 5Hz metrics strictly from training matches: {train_ids} (holdout excluded: {sorted(holdout_ids)})...")
    sp = compute_sportec_train_metrics(train_ids, holdout_ids)

    print(f"Computing StatsBomb metrics from {pinned_comp['competition_name']} (comp={comp_id}, season={season_id}) subset...")
    sb = compute_statsbomb_subset_metrics(comp_id=comp_id, season_id=season_id, max_matches=40)

    sb_src = f"StatsBomb Open Data (comp={comp_id}, season={season_id}, {sb['sampled_matches_count']}/{sb['season_match_pool_size']} matches)"
    sp_src = f"Canonical 5Hz Sportec train ({', '.join(train_ids)}; holdout excluded)"
    both_src = f"{sb_src} + {sp_src}"

    rows = [
        ("Passes per match minute (both teams)", f"{sb['passes_per_match_min']} (SB) / {sp['passes_per_match_min']} (Sportec 5Hz)", "passes / match min", both_src),
        ("Overall pass completion rate", f"{sb['overall_pass_completion_pct']}% (SB) / {sp['overall_pass_completion_pct']}% (Sportec 5Hz)", "% completed", both_src),
        ("Pass completion by third (Def / Mid / Att)", f"{sb['pass_comp_by_third_pct'][0]}% / {sb['pass_comp_by_third_pct'][1]}% / {sb['pass_comp_by_third_pct'][2]}%", "% completed", sb_src),
        ("Shots per 90-min match (both teams)", f"{sb['shots_per_90']}", "shots / 90m", sb_src),
        ("Goals per 90-min match (both teams)", f"{sb['goals_per_90']}", "goals / 90m", sb_src),
        ("Possession-chain length", f"median {sp['chain_len_median']}, p90 {sp['chain_len_p90']}", "passes / chain", sp_src),
        ("Out-of-play restarts per 90m (non-foul only: throw-ins, GK, corners)", f"{sb['non_foul_restarts_per_90']}", "events / 90m", sb_src),
        ("Active ball-in-play share (excl. foul stoppages)", f"{sp['active_ball_in_play_pct']}%", "% match time", sp_src),
        ("Pitch thirds ball share (Def / Mid / Att)", f"{sp['thirds_share_pct'][0]}% / {sp['thirds_share_pct'][1]}% / {sp['thirds_share_pct'][2]}%", "% in-play time", sp_src),
        ("Team length (x-span)", f"{sp['team_x_span_m']} m", "meters", sp_src),
        ("Team width (y-span)", f"{sp['team_y_span_m']} m", "meters", sp_src),
        ("Outfield player distance per 90m", f"{sp['outfield_km_per_90']} km", "km / player", sp_src),
        ("Player speed distribution", f"median {sp['player_speed_median']}, p90 {sp['player_speed_p90']}", "m/s", sp_src),
        ("Ball speed distribution", f"median {sp['ball_speed_median']}, p90 {sp['ball_speed_p90']}", "m/s", sp_src),
        ("Clumping-frame rate (>=4 teammates within 4.5 m)", f"{sp['clumping_frame_rate_pct']}%", "% frames", sp_src),
        ("Mean pass length", f"{sp['mean_pass_length_m']} m", "meters", sp_src),
        ("Turnovers per 90m", f"{sp['turnovers_per_90']}", "events / 90m", sp_src),
        ("Ping-pong turnover rate (<=0.4s back-and-forth)", f"{sp['pingpong_turnover_rate_pct']}%", "% turnovers", sp_src),
        ("Progressive pass share", f"{sp['progressive_pass_share_pct']}%", "% passes", sp_src),
        ("Unforced turnover rate (no defender within 3.0 m of passer / 2.0 m of lane)", f"{sp['unforced_turnover_rate_pct']}%", "% passes", sp_src),
        ("Summed xG per 90m", f"{sb['summed_xg_per_90']}", "xG / 90m", sb_src),
        ("Shot-in-box share", f"{sb['shot_in_box_share_pct']}%", "% shots", sb_src),
        ("Final-third entries per 90m", f"{sb['final_third_entries_per_90']} (SB) / {sp['final_third_entries_per_90']} (Sportec 5Hz)", "entries / 90m", both_src),
    ]

    assert len(rows) == 23, f"Expected 23 rows, got {len(rows)}"

    md_lines = [
        "# Simulation Target Benchmarks (`data/targets.md`)",
        "",
        "## Dataset Pinning, Era Gap & Exclusions",
        "",
        f"- **Pinned StatsBomb Big-5 Subset:** `{pinned_comp['competition_name']}` (`competition_id={comp_id}`, `season_id={season_id}`, `{pinned_comp['season_name']}`; sampled `{sb['sampled_matches_count']}` of `{sb['season_match_pool_size']}` season matches for fast target computation).",
        f"- **Sportec Training Split (5 matches):** `{', '.join(train_ids)}` (`J03WMX` in 1. Bundesliga; `J03WOH`, `J03WPY`, `J03WQQ`, `J03WR9` in 2. Bundesliga).",
        f"- **Sportec Frozen Holdout Split (2 matches — strictly excluded):** `{', '.join(sorted(holdout_ids))}` (`J03WN1` in 1. Bundesliga; `J03WOY` in 2. Bundesliga).",
        "- **Metrica Policy:** Excluded from Sportec train/holdout pool and `data/targets.md` due to different provider and coordinate conventions.",
        "- **Era Gap & Competition Mismatch:** Sportec tracking/event data is from **2022/23** (German 1. and 2. Bundesliga), whereas StatsBomb `season_id=27` is from **2015/16** (~7-season gap plus competition/division differences).",
        "",
        "## 23 Data-Derived Target Metrics",
        "",
        "| # | Target Metric | Computed Value | Unit / Denominator | Source |",
        "| ---: | --- | --- | --- | --- |",
    ]
    for idx, (m_name, m_val, m_unit, m_src) in enumerate(rows, start=1):
        md_lines.append(f"| {idx} | {m_name} | {m_val} | {m_unit} | {m_src} |")

    TARGETS_MD_PATH.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    TARGETS_JSON_PATH.write_text(
        json.dumps({"sportec_train": sp, "statsbomb_subset": sb, "row_count": len(rows)}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Populated all {len(rows)} rows in {TARGETS_MD_PATH.relative_to(PROJECT_ROOT)} and wrote {TARGETS_JSON_PATH.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()