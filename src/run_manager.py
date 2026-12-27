from __future__ import annotations

import csv
import json
import logging
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

if __name__ == "__main__" and __package__ is None:
    import sys

    sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.config import AppConfig, load_config


RUN_PATTERN = re.compile(r"^(\d{3})_\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}_run$")


@dataclass(frozen=True)
class RunContext:
    """Paths for one numbered application execution."""

    root: Path
    logs_dir: Path
    metadata_dir: Path
    audio_dir: Path
    healthy_clips_dir: Path
    faults_dir: Path
    features_dir: Path
    spectrograms_dir: Path
    models_dir: Path
    plots_dir: Path
    reports_dir: Path
    exports_dir: Path
    log_file: Path


def get_next_run_number(runs_path: Path) -> int:
    """Inspect the runs folder and return the next numeric run id."""
    if not runs_path.exists():
        return 1
    highest = 0
    for child in runs_path.iterdir():
        if not child.is_dir():
            continue
        match = RUN_PATTERN.match(child.name)
        if match:
            highest = max(highest, int(match.group(1)))
    return highest + 1


def _build_run_context(root: Path) -> RunContext:
    logs_dir = root / "logs"
    metadata_dir = root / "metadata"
    audio_dir = root / "audio"
    features_dir = root / "features"
    return RunContext(
        root=root,
        logs_dir=logs_dir,
        metadata_dir=metadata_dir,
        audio_dir=audio_dir,
        healthy_clips_dir=audio_dir / "clips" / "healthy",
        faults_dir=audio_dir / "faults",
        features_dir=features_dir,
        spectrograms_dir=features_dir / "spectrograms",
        models_dir=root / "models",
        plots_dir=root / "plots",
        reports_dir=root / "reports",
        exports_dir=root / "exports",
        log_file=logs_dir / "run.log",
    )


def create_run_context(config: AppConfig) -> RunContext:
    """Create only the numbered run root; artifact folders are created lazily."""
    config.runs_path.mkdir(parents=True, exist_ok=True)
    while True:
        run_number = get_next_run_number(config.runs_path)
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        root = config.runs_path / f"{run_number:03d}_{timestamp}_run"
        try:
            root.mkdir()
            break
        except FileExistsError:
            # Another process claimed this run number between discovery and creation.
            continue

    return _build_run_context(root)


def open_run_context(run_root: Path, runs_path: Path | None = None) -> RunContext:
    """Open an existing numbered run without creating a new run directory."""
    root = run_root.expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Run folder not found: {root}")
    if not RUN_PATTERN.match(root.name):
        raise ValueError(f"Not a valid numbered run folder: {root}")
    if runs_path is not None:
        expected_parent = runs_path.expanduser().resolve()
        if root.parent != expected_parent:
            raise ValueError(f"Run folder is outside the configured runs directory: {root}")
    return _build_run_context(root)


def setup_logging(run: RunContext, level: int = logging.INFO, console: bool = True) -> None:
    """Configure file logging and optional console logging for the current run."""
    root_logger = logging.getLogger()
    root_logger.setLevel(level)
    for handler in list(root_logger.handlers):
        root_logger.removeHandler(handler)
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    ensure_run_directory(run, run.logs_dir)
    file_handler = logging.FileHandler(run.log_file, encoding="utf-8")
    file_handler.setFormatter(formatter)
    root_logger.addHandler(file_handler)
    if console:
        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(formatter)
        root_logger.addHandler(stream_handler)


def _validated_run_path(run: RunContext, path: str | Path) -> Path:
    candidate = Path(path)
    if not candidate.is_absolute():
        candidate = run.root / candidate
    root = run.root.resolve()
    resolved = candidate.resolve()
    if root not in resolved.parents and resolved != root:
        raise ValueError(f"Output path escapes run folder: {path}")
    return resolved


def ensure_run_directory(run: RunContext, path: str | Path) -> Path:
    """Validate and lazily create a directory contained by the current run."""
    directory = _validated_run_path(run, path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def ensure_run_parent(run: RunContext, path: str | Path) -> Path:
    """Validate an artifact path and lazily create only its parent directory."""
    output = _validated_run_path(run, path)
    output.parent.mkdir(parents=True, exist_ok=True)
    return output


def _resolve_run_output(run: RunContext, relative_path: str | Path) -> Path:
    return ensure_run_parent(run, relative_path)


def save_json(run: RunContext, data: Any, relative_path: str | Path) -> Path:
    """Save JSON data inside the current run folder."""
    path = _resolve_run_output(run, relative_path)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, default=str)
    return path


def save_text(run: RunContext, text: str, relative_path: str | Path) -> Path:
    """Save a text report inside the current run folder."""
    path = _resolve_run_output(run, relative_path)
    path.write_text(text, encoding="utf-8")
    return path


def save_csv(
    run: RunContext,
    rows: Iterable[dict[str, Any]],
    relative_path: str | Path,
    fieldnames: list[str] | None = None,
) -> Path:
    """Save CSV rows inside the current run folder."""
    path = _resolve_run_output(run, relative_path)
    row_list = list(rows)
    if fieldnames is None:
        fieldnames = sorted({key for row in row_list for key in row.keys()})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in row_list:
            writer.writerow(row)
    return path


if __name__ == "__main__":
    config = load_config()
    run = create_run_context(config)
    setup_logging(run)
    save_json(run, config.to_serializable_dict(), "metadata/config.json")
    print(f"Created test run: {run.root}")
