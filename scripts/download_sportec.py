from __future__ import annotations

import hashlib
import os
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
MANIFEST_PATH = RAW_DIR / "MANIFEST.md"

BASE_URL = "https://huggingface.co/datasets/pysport/idsse-data/resolve/main/{filename}"

MATCHES: list[tuple[str, str, str]] = [
    ("J03WMX", "1. Bundesliga", "DFL-COM-000001"),
    ("J03WN1", "1. Bundesliga", "DFL-COM-000001"),
    ("J03WOH", "2. Bundesliga", "DFL-COM-000002"),
    ("J03WOY", "2. Bundesliga", "DFL-COM-000002"),
    ("J03WPY", "2. Bundesliga", "DFL-COM-000002"),
    ("J03WQQ", "2. Bundesliga", "DFL-COM-000002"),
    ("J03WR9", "2. Bundesliga", "DFL-COM-000002"),
]

FILE_TEMPLATES: dict[str, str] = {
    "meta": "DFL_02_01_matchinformation_{competition}_DFL-MAT-{match_id}.xml",
    "event": "DFL_03_02_events_raw_{competition}_DFL-MAT-{match_id}.xml",
    "tracking": "DFL_04_03_positions_raw_observed_{competition}_DFL-MAT-{match_id}.xml",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download_if_missing(url: str, dest: Path) -> tuple[str, int, str]:
    if dest.exists() and dest.stat().st_size > 0:
        return "skipped", dest.stat().st_size, sha256_file(dest)

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(dest.suffix + ".part")
    try:
        with urlopen(url, timeout=60) as resp, tmp_path.open("wb") as out:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
        os.replace(tmp_path, dest)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise

    return "downloaded", dest.stat().st_size, sha256_file(dest)


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    rows: list[tuple[str, str, str, str, str, int, str]] = []

    for match_id, division, competition in MATCHES:
        match_dir = RAW_DIR / match_id
        for kind, template in FILE_TEMPLATES.items():
            filename = template.format(competition=competition, match_id=match_id)
            url = BASE_URL.format(filename=filename)
            dest = match_dir / filename
            try:
                status, size_bytes, digest = download_if_missing(url, dest)
                print(f"[{status.upper()}] {match_id} ({division}) {kind}: {dest.relative_to(PROJECT_ROOT)} ({size_bytes:,} bytes)")
                rows.append((match_id, division, kind, filename, status, size_bytes, digest))
            except (HTTPError, URLError, TimeoutError, OSError) as exc:
                print(f"[ERROR] {match_id} ({division}) {kind}: {filename} -> {exc}")
                rows.append((match_id, division, kind, filename, f"error: {exc}", 0, ""))

    lines = [
        "# Sportec / DFL IDSSE Raw Data Manifest",
        "",
        "- Source: `pysport/idsse-data` on Hugging Face (DFL IDSSE dataset, CC-BY 4.0).",
        "- Policy: Untouched raw files stored in `data/raw/`; treat `data/raw/` as read-only after download.",
        "- Note: Metrica data is excluded from this Sportec dataset and train/holdout split.",
        "",
        "| Match ID | Division | Feed | Filename | Status | Size (bytes) | SHA-256 |",
        "| --- | --- | --- | --- | --- | ---: | --- |",
    ]
    for match_id, division, kind, filename, status, size_bytes, digest in rows:
        lines.append(
            f"| {match_id} | {division} | {kind} | `{filename}` | {status} | {size_bytes:,} | `{digest}` |"
        )

    MANIFEST_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nWrote manifest to {MANIFEST_PATH.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()