#!/usr/bin/env python3
"""Build aggregate reports for every numbered benchmark output folder."""

from __future__ import annotations

import sys

if __package__ in {None, ""}:
    script_dir = sys.path[0]
    if script_dir.endswith("ml_benchmark"):
        sys.path.pop(0)
        sys.path.insert(0, script_dir.rsplit("/", 1)[0] or ".")

import argparse
import re
import time
from datetime import datetime
from pathlib import Path

from ml_benchmark.reporting import build_aggregate_report


def log(message: str) -> None:
    print(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {message}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")

    root = args.root.resolve()
    output_dirs = sorted(
        (
            path for path in root.iterdir()
            if re.match(r"^[0-9]+-", path.name) and (path / "jobs").is_dir()
        ),
        key=lambda path: (int(path.name.split("-", 1)[0]), path.name),
    )
    if not output_dirs:
        parser.error(f"No numbered output folders with jobs/ found in {root}")

    log(f"Found {len(output_dirs)} output folder(s); {args.workers} workers per folder")
    for output_dir in output_dirs:
        n_job_dirs = sum(path.is_dir() for path in (output_dir / "jobs").iterdir())
        log(f"STARTED {output_dir.name}: {n_job_dirs} job directories")
        start = time.monotonic()
        report = build_aggregate_report(
            output_dir,
            workers=args.workers,
            progress=lambda done, total: log(
                f"{output_dir.name}: job diagnostics {done}/{total}"
            ),
        )
        log(
            f"COMPLETED {output_dir.name}: {report['n_jobs']} completed jobs, "
            f"{time.monotonic() - start:.1f}s, {report['reports_dir']}"
        )
    log("All report folders completed successfully")


if __name__ == "__main__":
    main()
