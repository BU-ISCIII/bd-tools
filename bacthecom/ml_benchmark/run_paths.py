"""Resolve date-prefixed benchmark output folders."""
from __future__ import annotations

from datetime import date
from pathlib import Path
import re


def dated_output_path(configured: str | Path, output_root: Path) -> Path:
    """Prefix the configured output folder name with today's YYYYMMDD date."""
    path = Path(configured).expanduser()
    if not path.is_absolute():
        path = output_root / path
    return path.with_name(f"{date.today():%Y%m%d}_{path.name}").resolve()


def resolve_output_path(configured: str | Path, analysis_dir: Path) -> Path:
    """Resolve configured output, preferring the newest dated run when present."""
    path = Path(configured).expanduser()
    if not path.is_absolute():
        path = analysis_dir / path
    path = path.resolve()
    if path.exists():
        return path
    matches = sorted(
        candidate for candidate in path.parent.glob(f"????????_{path.name}")
        if re.match(r"^\d{8}_", candidate.name)
    )
    if matches:
        return matches[-1].resolve()
    return dated_output_path(path, path.parent)
