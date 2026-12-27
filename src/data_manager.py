from __future__ import annotations

import logging
import shutil
from pathlib import Path
from typing import Any

if __name__ == "__main__" and __package__ is None:
    import sys

    sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.config import AppConfig, load_config
from src.run_manager import RunContext, create_run_context, save_csv, save_text, setup_logging


LOGGER = logging.getLogger(__name__)


def copy_dataset_if_needed(config: AppConfig) -> Path:
    """Copy the raw dataset into data/datasets once and return the copied path."""
    source = config.dataset_source_path
    target = config.dataset_path
    if target.exists() and any(target.iterdir()):
        LOGGER.info("Dataset already copied at %s", target)
        return target
    if not source.exists():
        raise FileNotFoundError(
            f"Raw dataset folder not found: {source}. "
            f"Place the dataset there or prefill {target}."
        )
    target.parent.mkdir(parents=True, exist_ok=True)
    LOGGER.info("Copying dataset from %s to %s", source, target)
    shutil.copytree(source, target, dirs_exist_ok=True)
    LOGGER.info("Dataset copy complete")
    return target


def discover_audio_files(dataset_path: Path, config: AppConfig) -> list[Path]:
    """Discover supported audio files recursively in a dataset folder."""
    extensions = {ext.lower() for ext in config.dataset.audio_extensions}
    files = [
        path
        for path in dataset_path.rglob("*")
        if path.is_file() and path.suffix.lower() in extensions
    ]
    return sorted(files)


def discover_compressed_files(dataset_path: Path, config: AppConfig) -> list[Path]:
    """Find compressed files that need manual extraction before use."""
    extensions = {ext.lower() for ext in config.dataset.compressed_extensions}
    return sorted(
        path
        for path in dataset_path.rglob("*")
        if path.is_file() and path.suffix.lower() in extensions
    )


def read_audio_info(path: Path) -> dict[str, Any]:
    """Read duration, sample rate, and channel count without modifying the file."""
    try:
        import soundfile as sf

        info = sf.info(str(path))
        duration = float(info.frames) / float(info.samplerate) if info.samplerate else None
        return {
            "duration_seconds": duration,
            "sample_rate": info.samplerate,
            "channels": info.channels,
            "info_error": "",
        }
    except Exception as first_error:
        try:
            import librosa

            duration = float(librosa.get_duration(path=str(path)))
            return {
                "duration_seconds": duration,
                "sample_rate": "",
                "channels": "",
                "info_error": "",
            }
        except Exception as second_error:
            return {
                "duration_seconds": "",
                "sample_rate": "",
                "channels": "",
                "info_error": f"{first_error}; {second_error}",
            }


def build_dataset_index(run: RunContext, config: AppConfig, dataset_path: Path | None = None) -> Path:
    """Build and save an index CSV of all supported dataset audio files."""
    root = dataset_path or config.dataset_path
    if not root.exists():
        raise FileNotFoundError(f"Copied dataset folder not found: {root}")

    compressed = discover_compressed_files(root, config)
    if compressed:
        report = "\n".join(str(path) for path in compressed)
        save_text(run, report, "metadata/compressed_files_found.txt")
        LOGGER.warning("Compressed files detected. Extract them manually before use.")

    rows: list[dict[str, Any]] = []
    for index, audio_path in enumerate(discover_audio_files(root, config), start=1):
        info = read_audio_info(audio_path)
        rows.append(
            {
                "file_id": f"audio_{index:06d}",
                "file_path": str(audio_path),
                "file_name": audio_path.name,
                "extension": audio_path.suffix,
                "duration_seconds": info["duration_seconds"],
                "sample_rate": info["sample_rate"],
                "channels": info["channels"],
                "size_bytes": audio_path.stat().st_size,
                "info_error": info["info_error"],
            }
        )
    if not rows:
        raise FileNotFoundError(f"No supported audio files found in {root}")

    path = save_csv(
        run,
        rows,
        "metadata/dataset_index.csv",
        fieldnames=[
            "file_id",
            "file_path",
            "file_name",
            "extension",
            "duration_seconds",
            "sample_rate",
            "channels",
            "size_bytes",
            "info_error",
        ],
    )
    LOGGER.info("Indexed %d audio files at %s", len(rows), path)
    return path


if __name__ == "__main__":
    config = load_config()
    run = create_run_context(config)
    setup_logging(run)
    copied = copy_dataset_if_needed(config)
    index = build_dataset_index(run, config, copied)
    print(f"Dataset index saved: {index}")
