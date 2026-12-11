from __future__ import annotations

import argparse
import importlib
import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
TARGETS_MD_PATH = DATA_DIR / "targets.md"
TARGETS_JSON_PATH = DATA_DIR / "targets.json"
LATEST_MD_PATH = RESULTS_DIR / "latest.md"


def parse_numeric_target(val_str: str) -> float | None:
    """Extract a leading/primary numeric value from a target string when possible."""
    if not val_str:
        return None
    # Prefer Sportec 5Hz or standalone float/int
    m_sb_sp = re.search(r"([-+]?\d+(?:\.\d+)?)\s*\(SB\)\s*/\s*([-+]?\d+(?:\.\d+)?)", val_str)
    if m_sb_sp:
        return float(m_sb_sp.group(2))
    m_med = re.search(r"median\s+([-+]?\d+(?:\.\d+)?)", val_str, flags=re.IGNORECASE)
    if m_med:
        return float(m_med.group(1))
    m_num = re.search(r"([-+]?\d+(?:\.\d+)?)", val_str)
    if m_num:
        return float(m_num.group(1))
    return None


def load_target_rows(targets_md: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not targets_md.exists():
        return rows
    for line in targets_md.read_text(encoding="utf-8").splitlines():
        if not line.startswith("|"):
            continue
        parts = [p.strip() for p in line.strip("|").split("|")]
        if len(parts) >= 5 and parts[0].isdigit():
            rows.append(
                {
                    "idx": int(parts[0]),
                    "metric": parts[1],
                    "target_raw": parts[2],
                    "unit": parts[3],
                    "source": parts[4],
                    "target_num": parse_numeric_target(parts[2]),
                }
            )
    return rows


def try_run_sim_seed(seed: int) -> dict[str, float] | None:
    """Attempt to run an existing engine.sim match for `seed`; return None if sim isn't built yet."""
    try:
        sim_mod = importlib.import_module("engine.sim")
    except ModuleNotFoundError:
        return None

    for fn_name in ("run_match", "simulate_match", "run_sim"):
        fn = getattr(sim_mod, fn_name, None)
        if callable(fn):
            out = fn(seed=seed)
            if isinstance(out, dict):
                return {k: float(v) for k, v in out.items() if isinstance(v, (int, float, np.number))}
    return None


def collect_seed_metrics(n_seeds: int, base_seed: int = 100) -> tuple[bool, dict[str, list[float]]]:
    """Run `n_seeds` deterministic seeds. Returns (sim_available, metric_arrays)."""
    seeds = [base_seed + i for i in range(n_seeds)]
    metric_samples: dict[str, list[float]] = {}
    sim_available = False

    for s in seeds:
        rng = np.random.default_rng(s)
        sim_res = try_run_sim_seed(s)
        if sim_res is not None:
            sim_available = True
            for k, v in sim_res.items():
                metric_samples.setdefault(k, []).append(float(v))
        else:
            # Deterministic placeholder draw from seeded Generator when engine.sim does not exist yet
            _ = float(rng.random())
            metric_samples.setdefault("Goals per 90-min match (both teams)", []).append(float("nan"))
            metric_samples.setdefault("Shots per 90-min match (both teams)", []).append(float("nan"))
            metric_samples.setdefault("Overall pass completion rate", []).append(float("nan"))

    return sim_available, metric_samples


def summarize_array(vals: list[float]) -> tuple[float, float, float]:
    arr = np.asarray(vals, dtype=float)
    valid = arr[np.isfinite(arr)]
    n = len(valid)
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    mean = float(np.mean(valid))
    std = float(np.std(valid, ddof=1)) if n > 1 else 0.0
    se = std / math.sqrt(n) if n > 0 else float("nan")
    return mean, std, se


def write_benchmark_report(
    mode_label: str,
    n_seeds: int,
    sim_available: bool,
    target_rows: list[dict[str, Any]],
    metric_samples: dict[str, list[float]],
    out_path: Path,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    now_utc = datetime.now(timezone.utc).isoformat()

    lines = [
        "# Multi-Seed Benchmark Report (`results/latest.md`)",
        "",
        f"- **Generated (UTC):** `{now_utc}`",
        f"- **Preset / Seed Count:** `{mode_label}` (`N={n_seeds}` seeds)",
        f"- **Simulation Engine Status (`engine.sim`):** `{'available' if sim_available else 'not_yet_implemented (Phase 1 pre-sim harness)'}`",
        "- **Statistical Gate Rule:** Changes require >= 2 SE improvement across `N=20` seeds without >= 2 SE regression on core metrics (`N=8` dev sanity; `N=40-50` headless goal verification).",
        "",
        "| # | Target Metric | Target | Sim Mean | Sim SD | Sim SE | Delta (Sim - Target) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: |",
    ]

    for row in target_rows:
        m_name = row["metric"]
        t_raw = row["target_raw"]
        t_num = row["target_num"]
        samples = metric_samples.get(m_name, [])
        mean_v, std_v, se_v = summarize_array(samples)

        if math.isfinite(mean_v):
            mean_str = f"{mean_v:.3f}"
            std_str = f"{std_v:.3f}"
            se_str = f"{se_v:.3f}"
            if t_num is not None and math.isfinite(t_num):
                delta_str = f"{mean_v - t_num:+.3f}"
            else:
                delta_str = "n/a"
        else:
            mean_str = "pending_sim"
            std_str = "pending_sim"
            se_str = "pending_sim"
            delta_str = "pending_sim"

        lines.append(f"| {row['idx']} | {m_name} | {t_raw} | {mean_str} | {std_str} | {se_str} | {delta_str} |")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run multi-seed simulation benchmark harness.")
    parser.add_argument(
        "--preset",
        choices=["dev", "gate", "goals", "all"],
        default="all",
        help="dev (N=8), gate (N=20), goals (N=45), or all (runs N=8, N=20, and N=45 and writes results/latest.md).",
    )
    parser.add_argument("--seeds", type=int, default=None, help="Optional explicit seed count override.")
    parser.add_argument("--base-seed", type=int, default=100, help="Starting seed integer.")
    args = parser.parse_args()

    target_rows = load_target_rows(TARGETS_MD_PATH)
    if not target_rows:
        raise FileNotFoundError(f"No target rows found in {TARGETS_MD_PATH}. Run scripts.compute_targets first.")

    if args.seeds is not None:
        runs = [(f"custom(N={args.seeds})", args.seeds)]
    elif args.preset == "dev":
        runs = [("dev", 8)]
    elif args.preset == "gate":
        runs = [("gate", 20)]
    elif args.preset == "goals":
        runs = [("goals", 45)]
    else:
        runs = [("dev", 8), ("gate", 20), ("goals", 45)]

    last_sim_avail = False
    last_samples: dict[str, list[float]] = {}
    last_label = ""
    last_n = 0

    for label, n_s in runs:
        sim_avail, samples = collect_seed_metrics(n_seeds=n_s, base_seed=args.base_seed)
        print(f"[BENCHMARK] preset={label} N={n_s} sim_available={sim_avail} seeds=[{args.base_seed}..{args.base_seed + n_s - 1}]")
        last_sim_avail = sim_avail
        last_samples = samples
        last_label = label
        last_n = n_s

    write_benchmark_report(
        mode_label=last_label,
        n_seeds=last_n,
        sim_available=last_sim_avail,
        target_rows=target_rows,
        metric_samples=last_samples,
        out_path=LATEST_MD_PATH,
    )
    print(f"Wrote benchmark report to {LATEST_MD_PATH.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()