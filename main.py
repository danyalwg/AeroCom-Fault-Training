from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import os
import re
import sys
import threading
import traceback
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.dont_write_bytecode = True

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from src.audio_processing import prepare_healthy_clips
from src.config import AppConfig, load_config
from src.data_manager import (
    build_dataset_index,
    copy_dataset_if_needed,
    discover_audio_files,
    discover_compressed_files,
    read_audio_info,
)
from src.fault_injection import generate_fault_dataset
from src.features import ADVANCED_HANDCRAFTED_FEATURES, generate_spectrogram_dataset
from src.hybrid_classifiers import train_fault_classifier_suite
from src.model import find_latest_checkpoint
from src.run_manager import (
    RunContext,
    create_run_context,
    open_run_context,
    save_csv,
    save_json,
    setup_logging,
)
from src.training import (
    evaluate_model_on_features,
    finalize_saved_training_run,
    train_cnn_model,
    train_feature_classifier,
    train_model_on_features,
)
from src.model_plots import generate_model_plot_package


LOGGER = logging.getLogger("dataset_ai_app")


def safe_dataset_name(path: Path) -> str:
    """Return a stable local dataset folder name for any selected source folder."""
    name = re.sub(r"[^A-Za-z0-9_.-]+", "_", path.name).strip("._")
    digest = hashlib.sha1(str(path.resolve()).encode("utf-8")).hexdigest()[:8]
    return f"{name or 'selected_dataset'}_{digest}"


def config_with_dataset_source(config: AppConfig, source: Path | None) -> AppConfig:
    """Point a config at a user-selected dataset source and local app-owned copy."""
    if source is None:
        return config
    source = source.resolve()
    datasets_root = config.data_root / "datasets"
    try:
        source.relative_to(datasets_root.resolve())
        dataset_path = source
    except ValueError:
        dataset_path = datasets_root / safe_dataset_name(source)
    return replace(config, dataset_source_path=source, dataset_path=dataset_path)


def analyze_dataset(
    run: RunContext,
    config: AppConfig,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    stop_requested: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Analyze any selected audio folder without requiring a copy step."""
    dataset_path = config.dataset_source_path if config.dataset_source_path.exists() else config.dataset_path
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset folder not found: {dataset_path}")
    audio_files = discover_audio_files(dataset_path, config)
    compressed_files = discover_compressed_files(dataset_path, config)
    if not audio_files:
        raise FileNotFoundError(f"No supported audio files found in {dataset_path}")

    extension_counts: dict[str, int] = {}
    sample_rate_counts: dict[str, int] = {}
    channel_counts: dict[str, int] = {}
    rows: list[dict[str, Any]] = []
    durations: list[float] = []
    unreadable = 0
    total_size = 0
    progress_interval = max(1, len(audio_files) // 250)
    for position, audio_path in enumerate(audio_files, start=1):
        if stop_requested is not None and stop_requested():
            raise RuntimeError("Dataset analysis was cancelled.")
        total_size += audio_path.stat().st_size
        extension_counts[audio_path.suffix.lower()] = extension_counts.get(audio_path.suffix.lower(), 0) + 1
        info = read_audio_info(audio_path)
        duration = info["duration_seconds"]
        if isinstance(duration, (int, float)):
            durations.append(float(duration))
        else:
            unreadable += 1
        sample_rate = str(info["sample_rate"] or "unknown")
        channels = str(info["channels"] or "unknown")
        sample_rate_counts[sample_rate] = sample_rate_counts.get(sample_rate, 0) + 1
        channel_counts[channels] = channel_counts.get(channels, 0) + 1
        rows.append(
            {
                "file_path": str(audio_path),
                "extension": audio_path.suffix.lower(),
                "duration_seconds": duration,
                "sample_rate": info["sample_rate"],
                "channels": info["channels"],
                "size_bytes": audio_path.stat().st_size,
                "info_error": info["info_error"],
            }
        )
        if progress_callback is not None and (position % progress_interval == 0 or position == len(audio_files)):
            progress_callback(
                {
                    "event": "analysis_progress",
                    "current": position,
                    "total": len(audio_files),
                    "message": f"Inspected {position:,}/{len(audio_files):,} audio files",
                }
            )

    total_duration = sum(durations)
    clip_duration = config.audio.clip_duration_seconds
    estimated_clips = sum(max(1, int(duration // clip_duration)) for duration in durations if duration > 0)
    analysis = {
        "dataset_folder": str(dataset_path),
        "audio_files": len(audio_files),
        "readable_audio_files": len(durations),
        "unreadable_audio_files": unreadable,
        "compressed_files_found": len(compressed_files),
        "total_duration_seconds": round(total_duration, 3),
        "total_duration_hours": round(total_duration / 3600.0, 3),
        "average_duration_seconds": round(total_duration / len(durations), 3) if durations else 0,
        "minimum_duration_seconds": round(min(durations), 3) if durations else 0,
        "maximum_duration_seconds": round(max(durations), 3) if durations else 0,
        "estimated_3_second_clips": estimated_clips,
        "total_size_mb": round(total_size / (1024 * 1024), 3),
        "extensions": extension_counts,
        "sample_rates": sample_rate_counts,
        "channels": channel_counts,
        "analysis_csv": str(save_csv(run, rows, "metadata/selected_dataset_analysis.csv")),
    }
    save_json(run, analysis, "reports/selected_dataset_analysis.json")
    LOGGER.info("Analyzed %d audio files in %s", len(audio_files), dataset_path)
    return analysis


def setup_data(run: RunContext, config: AppConfig) -> dict[str, Any]:
    dataset_path = copy_dataset_if_needed(config)
    index_path = build_dataset_index(run, config, dataset_path)
    audio_count = len(discover_audio_files(dataset_path, config))
    return {"dataset_path": str(dataset_path), "index_path": str(index_path), "indexed_audio_files": audio_count}


def prepare_dataset(
    run: RunContext,
    config: AppConfig,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    stop_requested: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    setup_info = setup_data(run, config)
    clips = prepare_healthy_clips(run, config, progress_callback, stop_requested)
    return {**setup_info, **clips}


def generate_faults(
    run: RunContext,
    config: AppConfig,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    stop_requested: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    if not any(run.healthy_clips_dir.glob("*.wav")):
        raise FileNotFoundError(
            "No healthy clips found in this run. Run Prepare Dataset first or run --full-pipeline."
        )
    return generate_fault_dataset(run, config, progress_callback, stop_requested)


def generate_features(
    run: RunContext,
    config: AppConfig,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    stop_requested: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    has_fault_audio = any(run.faults_dir.glob("*/*.wav"))
    has_healthy_audio = any(run.healthy_clips_dir.glob("*.wav"))
    if not has_fault_audio and not has_healthy_audio:
        raise FileNotFoundError(
            "No run audio found. Run Prepare Dataset and Generate Faults first."
        )
    return generate_spectrogram_dataset(run, config, progress_callback, stop_requested)


def find_latest_features_dir(config: AppConfig, exclude_run: Path | None = None) -> Path | None:
    if not config.runs_path.exists():
        return None
    for child in sorted(config.runs_path.iterdir(), reverse=True):
        if not child.is_dir():
            continue
        if exclude_run and child.resolve() == exclude_run.resolve():
            continue
        spectrograms = child / "features" / "spectrograms"
        if spectrograms.exists() and any(spectrograms.glob("*/*.png")):
            return spectrograms
    return None


def _folder_has_files(folder: Path) -> bool:
    """Return quickly if a folder contains at least one file or child entry."""
    if not folder.exists() or not folder.is_dir():
        return False
    try:
        next(folder.iterdir())
    except StopIteration:
        return False
    except OSError:
        return False
    return True


def has_feature_images(features_dir: Path) -> bool:
    """Return whether a processed STFT feature folder is usable for training."""
    run_root = features_dir.parents[1] if len(features_dir.parents) >= 2 else features_dir
    if (run_root / "metadata" / "features_metadata.csv").exists():
        return True
    if not features_dir.exists() or not features_dir.is_dir():
        return False
    return any(child.is_dir() and _folder_has_files(child) for child in features_dir.iterdir())


def normalize_processed_features_path(path: Path) -> Path | None:
    """Resolve a run, features folder, or STFT folder to the canonical STFT root."""
    candidates = (
        path,
        path / "spectrograms",
        path / "features" / "spectrograms",
    )
    return next((candidate.resolve() for candidate in candidates if has_feature_images(candidate)), None)


def processed_dataset_capabilities(features_dir: Path, config: AppConfig) -> dict[str, Any]:
    """Describe a processed feature dataset without doing expensive full-file counts."""
    run_root = features_dir.parents[1] if len(features_dir.parents) >= 2 else features_dir
    mel_root = features_dir.parent / "mel_spectrograms"
    numeric_csv = run_root / "metadata" / "audio_features.csv"
    class_names = [label for label in config.class_labels if _folder_has_files(features_dir / label)]
    mel_ready = any(_folder_has_files(mel_root / label) for label in config.class_labels)
    numeric_columns: set[str] = set()
    if numeric_csv.is_file():
        try:
            with numeric_csv.open("r", encoding="utf-8-sig", newline="") as handle:
                numeric_columns = set(next(csv.reader(handle), []))
        except OSError:
            numeric_columns = set()
    enhanced_count = len(set(ADVANCED_HANDCRAFTED_FEATURES) & numeric_columns)
    lineage_columns = {"sample_id", "source_group", "source_file"}
    split_path = run_root / "reports" / "dataset_split_assignments.csv"
    return {
        "path": str(features_dir),
        "run_root": str(run_root),
        "run_name": run_root.name,
        "stft_ready": has_feature_images(features_dir),
        "mel_ready": mel_ready,
        "numeric_ready": numeric_csv.is_file() and enhanced_count > 0,
        "numeric_feature_count": enhanced_count,
        "numeric_feature_total": len(ADVANCED_HANDCRAFTED_FEATURES),
        "numeric_tier": (
            "Enhanced"
            if enhanced_count == len(ADVANCED_HANDCRAFTED_FEATURES)
            else "Legacy compatible"
            if enhanced_count > 0
            else "Missing"
        ),
        "lineage_ready": lineage_columns.issubset(numeric_columns),
        "split_ready": split_path.is_file(),
        "class_count": len(class_names),
        "class_names": class_names,
    }


def processed_dataset_choices(config: AppConfig, current_run: RunContext) -> list[dict[str, str]]:
    """Return processed feature datasets available for training."""
    choices: list[dict[str, str]] = []
    seen: set[Path] = set()

    def add(features_dir: Path, prefix: str = "") -> None:
        if not has_feature_images(features_dir):
            return
        resolved = features_dir.resolve()
        if resolved in seen:
            return
        seen.add(resolved)
        info = processed_dataset_capabilities(features_dir, config)
        badges = ["STFT"]
        if info["mel_ready"]:
            badges.append("Mel")
        if info["numeric_ready"]:
            badges.append("Numeric")
        class_count = int(info["class_count"])
        label_prefix = f"{prefix}: " if prefix else ""
        choices.append(
            {
                "label": f"{label_prefix}{info['run_name']} - {class_count}/{len(config.class_labels)} classes - {' + '.join(badges)}",
                "path": str(features_dir),
                "summary": f"{class_count}/{len(config.class_labels)} classes, {' + '.join(badges)}",
            }
        )

    add(current_run.spectrograms_dir, "Current run")
    if config.runs_path.exists():
        for run_dir in sorted(config.runs_path.iterdir(), reverse=True):
            if not run_dir.is_dir():
                continue
            if run_dir.resolve() == current_run.root.resolve():
                continue
            add(run_dir / "features" / "spectrograms")
    return choices


def train_current_or_selected_features(
    run: RunContext,
    config: AppConfig,
    features_dir: Path | None,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    stop_requested: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    selected_features = features_dir or run.spectrograms_dir
    if not selected_features.exists() or not any(selected_features.glob("*/*.png")):
        raise FileNotFoundError(
            "No spectrogram features found for training. Generate features in this run or pass --features-dir."
        )
    return train_model_on_features(
        run,
        config,
        selected_features,
        progress_callback=progress_callback,
        stop_requested=stop_requested,
    )


def train_single_branch_on_features(
    run: RunContext,
    config: AppConfig,
    features_dir: Path | None,
    branch: str,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    stop_requested: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Train one selected model branch while saving normal branch artifacts."""
    selected_features = features_dir or run.spectrograms_dir
    if not selected_features.exists() or not any(selected_features.glob("*/*.png")):
        raise FileNotFoundError(
            "No spectrogram features found for training. Generate features in this run first."
        )
    if branch == "stft":
        branch_summary = train_cnn_model(
            run,
            config,
            selected_features,
            "stft",
            config.training.default_model_name,
            progress_callback=progress_callback,
            stop_requested=stop_requested,
        )
    elif branch == "mel":
        mel_root = selected_features.parent / "mel_spectrograms"
        if not mel_root.exists() or not any(mel_root.glob("*/*.png")):
            raise FileNotFoundError("No Mel spectrogram features found. Run feature extraction first.")
        branch_summary = train_cnn_model(
            run,
            config,
            mel_root,
            "mel",
            config.training.default_model_name,
            progress_callback=progress_callback,
            stop_requested=stop_requested,
        )
    elif branch == "handcrafted":
        branch_summary = train_feature_classifier(
            run,
            config,
            selected_features,
            progress_callback=progress_callback,
            stop_requested=stop_requested,
        )
        if branch_summary is None:
            raise RuntimeError("Handcrafted feature classifier could not be trained. Check audio_features.csv.")
    else:
        raise ValueError(f"Unsupported branch: {branch}")
    summary = {
        "training_mode": f"{branch}_only",
        "target_accuracy": config.training.target_accuracy,
        "target_accuracy_met": float(branch_summary.get("test_accuracy", 0.0)) >= config.training.target_accuracy,
        "final_system_test_accuracy": float(branch_summary.get("test_accuracy", 0.0)),
        "final_system_test_macro_f1": float(branch_summary.get("test_macro_f1", 0.0)),
        "branch": branch,
        "summary": branch_summary,
    }
    summary["model_plot_package"] = generate_model_plot_package(
        run,
        config,
        summary,
        progress_callback=progress_callback,
    )
    save_json(run, summary, "reports/training_summary.json")
    return summary


def evaluate_latest_or_selected(
    run: RunContext,
    config: AppConfig,
    checkpoint: Path | None,
    features_dir: Path | None,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    stop_requested: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    selected_checkpoint = checkpoint or find_latest_checkpoint(config, exclude_run=run.root)
    if selected_checkpoint is None:
        raise FileNotFoundError("No trained model checkpoint found in this app.")

    selected_features = features_dir or find_latest_features_dir(config, exclude_run=run.root)
    if selected_features is None:
        raise FileNotFoundError("No spectrogram feature folder found in this app.")
    return evaluate_model_on_features(
        run,
        config,
        selected_checkpoint,
        selected_features,
        progress_callback=progress_callback,
        stop_requested=stop_requested,
    )


def run_full_pipeline(run: RunContext, config: AppConfig) -> dict[str, Any]:
    LOGGER.info("Starting full dataset and model pipeline")
    setup = setup_data(run, config)
    clips = prepare_healthy_clips(run, config)
    faults = generate_fault_dataset(run, config)
    features = generate_spectrogram_dataset(run, config)
    training = train_model_on_features(run, config, run.spectrograms_dir)
    checkpoint = Path(training.get("ensemble_manifest") or training["best_checkpoint"])
    evaluation = evaluate_model_on_features(run, config, checkpoint, run.spectrograms_dir)
    report = {
        "setup": setup,
        "clips": clips,
        "faults": faults,
        "features": features,
        "training": training,
        "evaluation": evaluation,
    }
    save_json(run, report, "reports/full_pipeline_report.json")
    return report


def model_choices(config: AppConfig, exclude_run: Path | None = None) -> list[str]:
    latest_dir = config.project_root / "data" / "models" / "latest"
    choices: list[Path] = []
    for name in (
        Path("ensemble_manifest.json"),
        Path("stft") / "best.pt",
        Path("stft") / "last.pt",
        Path("mel") / "best.pt",
        Path("mel") / "last.pt",
    ):
        candidate = latest_dir / name
        if candidate.exists():
            choices.append(candidate)
    seen: set[Path] = set()
    result: list[str] = []
    for path in choices:
        resolved = path.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        result.append(str(path))
    return result


def _csv_ready_row(data: dict[str, Any]) -> dict[str, Any]:
    return {
        key: json.dumps(value, default=str) if isinstance(value, (dict, list)) else value
        for key, value in data.items()
    }


def launch_gui(run: RunContext, config: AppConfig) -> None:
    try:
        from PySide6.QtCore import QObject, QThread, QUrl, Signal
        from PySide6.QtGui import QDesktopServices
        from PySide6.QtWidgets import QApplication
    except ImportError as exc:
        raise RuntimeError("PySide6 is required for the GUI. Install requirements.txt first.") from exc

    from src.gui import AeroComMainWindow

    class LogStream:
        def __init__(self, logger: logging.Logger, level: int) -> None:
            self.logger = logger
            self.level = level

        def write(self, text: str) -> int:
            for line in text.replace("\r", "\n").splitlines():
                clean = line.strip()
                if not clean or "%|" in clean or "it/s" in clean:
                    continue
                self.logger.log(self.level, clean)
            return len(text)

        def flush(self) -> None:
            return None

    class Worker(QObject):
        finished = Signal(str, object)
        failed = Signal(str, str)
        progress = Signal(object)

        def __init__(
            self,
            message: str,
            job: Callable[[Callable[[dict[str, Any]], None], Callable[[], bool]], Any],
        ) -> None:
            super().__init__()
            self.message = message
            self.job = job
            self.cancel_event = threading.Event()

        def cancel(self) -> None:
            self.cancel_event.set()

        def run(self) -> None:
            try:
                with redirect_stdout(LogStream(LOGGER, logging.INFO)), redirect_stderr(LogStream(LOGGER, logging.INFO)):
                    result = self.job(self.progress.emit, self.cancel_event.is_set)
                    if self.cancel_event.is_set():
                        raise RuntimeError("Task cancelled by the user.")
                    self.finished.emit(self.message, result)
            except Exception as exc:
                LOGGER.exception("GUI task failed")
                self.failed.emit(self.message, str(exc))

    class QtLogHandler(logging.Handler, QObject):
        message = Signal(str)

        def __init__(self) -> None:
            logging.Handler.__init__(self)
            QObject.__init__(self)
            self.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))

        def emit(self, record: logging.LogRecord) -> None:
            self.message.emit(self.format(record))

    class AppController(QObject):
        def __init__(self, window: AeroComMainWindow) -> None:
            super().__init__()
            self.window = window
            self.selected_dataset_source: Path | None = (
                config.dataset_source_path
                if config.dataset_source_path.exists()
                else config.dataset_path if config.dataset_path.exists() else None
            )
            self.selected_checkpoint: Path | None = find_latest_checkpoint(config, exclude_run=run.root)
            self.selected_training_features: Path | None = None
            self.latest_result: dict[str, Any] | None = None
            self.thread: QThread | None = None
            self.worker: Worker | None = None
            self.current_job_message = ""
            self.connect_signals()
            self.refresh_status()

        def connect_signals(self) -> None:
            self.window.dataset_folder_selected.connect(self.on_dataset_folder_selected)
            self.window.processed_dataset_selected.connect(self.on_processed_dataset_selected)
            self.window.processed_datasets_refresh_requested.connect(self.refresh_processed_datasets)
            self.window.cancel_requested.connect(self.cancel_current_task)
            self.window.analyze_dataset_requested.connect(
                lambda: self.run_background(
                    "Analyzing selected dataset",
                    lambda progress, stop: analyze_dataset(
                        run,
                        self.runtime_config(),
                        progress_callback=progress,
                        stop_requested=stop,
                    ),
                )
            )
            self.window.setup_data_requested.connect(
                lambda: self.run_background(
                    "Setting up dataset",
                    lambda progress, stop: setup_data(run, self.runtime_config()),
                )
            )
            self.window.prepare_dataset_requested.connect(
                lambda: self.run_background(
                    "Preparing healthy clips",
                    lambda progress, stop: prepare_dataset(
                        run,
                        self.runtime_config(),
                        progress_callback=progress,
                        stop_requested=stop,
                    ),
                )
            )
            self.window.generate_faults_requested.connect(
                lambda: self.run_background(
                    "Generating fault audio",
                    lambda progress, stop: generate_faults(
                        run,
                        self.runtime_config(),
                        progress_callback=progress,
                        stop_requested=stop,
                    ),
                )
            )
            self.window.generate_features_requested.connect(
                lambda: self.run_background(
                    "Generating features",
                    lambda progress, stop: generate_features(
                        run,
                        self.runtime_config(),
                        progress_callback=progress,
                        stop_requested=stop,
                    ),
                )
            )
            self.window.train_model_requested.connect(
                lambda: self.run_background(
                    "Training full ensemble",
                    lambda progress, stop: train_current_or_selected_features(
                        run,
                        self.runtime_config(),
                        self.selected_training_features_dir(),
                        progress_callback=progress,
                        stop_requested=stop,
                    ),
                )
            )
            self.window.train_stft_requested.connect(
                lambda: self.run_background(
                    "Training STFT branch",
                    lambda progress, stop: train_single_branch_on_features(
                        run,
                        self.runtime_config(),
                        self.selected_training_features_dir(),
                        "stft",
                        progress_callback=progress,
                        stop_requested=stop,
                    ),
                )
            )
            self.window.train_mel_requested.connect(
                lambda: self.run_background(
                    "Training Mel branch",
                    lambda progress, stop: train_single_branch_on_features(
                        run,
                        self.runtime_config(),
                        self.selected_training_features_dir(),
                        "mel",
                        progress_callback=progress,
                        stop_requested=stop,
                    ),
                )
            )
            self.window.train_features_requested.connect(
                lambda: self.run_background(
                    "Training handcrafted feature branch",
                    lambda progress, stop: train_single_branch_on_features(
                        run,
                        self.runtime_config(),
                        self.selected_training_features_dir(),
                        "handcrafted",
                        progress_callback=progress,
                        stop_requested=stop,
                    ),
                )
            )
            self.window.train_hybrid_classifiers_requested.connect(
                lambda: self.run_background(
                    "Training hybrid fault classifiers",
                    lambda progress, stop: train_fault_classifier_suite(
                        run,
                        self.runtime_config(),
                        self.selected_training_features_dir(),
                        progress_callback=progress,
                        stop_requested=stop,
                    ),
                )
            )
            self.window.evaluate_requested.connect(
                lambda: self.run_background(
                    "Evaluating model",
                    lambda progress, stop: evaluate_latest_or_selected(
                        run,
                        self.runtime_config(),
                        self.selected_checkpoint,
                        self.selected_training_features_dir(),
                        progress_callback=progress,
                        stop_requested=stop,
                    ),
                )
            )
            self.window.model_selected.connect(self.on_model_selected)
            self.window.open_run_folder_requested.connect(
                lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(run.root)))
            )
            self.window.export_json_requested.connect(self.export_json)
            self.window.export_csv_requested.connect(self.export_csv)

        def runtime_config(self) -> AppConfig:
            params = self.window.get_training_parameters()
            runtime = load_config(
                project_root=APP_DIR,
                epochs=params["epochs"],
                max_clips_per_class=params["max_clips_per_class"],
                batch_size=params["batch_size"],
                learning_rate=params["learning_rate"],
                early_stopping_patience=params["early_stopping_patience"],
                weight_decay=params["weight_decay"],
                model_name=params["model_name"],
                use_ensemble=params["use_ensemble"],
                min_delta=params["min_delta"],
                gradient_clip_norm=params["gradient_clip_norm"],
                scheduler_patience=params["scheduler_patience"],
                scheduler_factor=params["scheduler_factor"],
                target_accuracy=params["target_accuracy"],
                max_source_files=params["max_source_files"],
                max_healthy_clips=params["max_healthy_clips"],
                optimizer_name=params["optimizer_name"],
                scheduler_name=params["scheduler_name"],
                minimum_learning_rate=params["minimum_learning_rate"],
                label_smoothing=params["label_smoothing"],
                augmentation_probability=params["augmentation_probability"],
                mixed_precision=params["mixed_precision"],
                gradient_accumulation_steps=params["gradient_accumulation_steps"],
                source_group_split=params["source_group_split"],
                feature_classifier=params["feature_classifier"],
                calibrate_probabilities=params["calibrate_probabilities"],
                train_healthy_clipping_cascade=params["train_healthy_clipping_cascade"],
                time_mask_fraction=params["time_mask_fraction"],
                frequency_mask_fraction=params["frequency_mask_fraction"],
                group_split_candidates=params["group_split_candidates"],
                feature_tree_estimators=params["feature_tree_estimators"],
                feature_max_leaf_nodes=params["feature_max_leaf_nodes"],
                feature_min_samples_leaf=params["feature_min_samples_leaf"],
                enrich_legacy_features=params["enrich_legacy_features"],
                minimum_samples_per_class=params["minimum_samples_per_class"],
                minimum_source_groups=params["minimum_source_groups"],
                num_workers=params["num_workers"],
                train_split=params["train_split"],
                validation_split=params["validation_split"],
                test_split=params["test_split"],
                stft_weight=params["stft_weight"],
                mel_weight=params["mel_weight"],
                feature_weight=params["feature_weight"],
            )
            return config_with_dataset_source(runtime, self.selected_dataset_source)

        def on_dataset_folder_selected(self, text: str) -> None:
            self.selected_dataset_source = Path(text)
            self.window.set_dataset_source(self.selected_dataset_source)
            self.window.append_log(f"Selected dataset folder: {self.selected_dataset_source}")
            self.refresh_status()

        def on_model_selected(self, text: str) -> None:
            path = Path(text) if text else None
            self.selected_checkpoint = path if path and path.exists() else None
            self.refresh_status()

        def on_processed_dataset_selected(self, text: str) -> None:
            path = normalize_processed_features_path(Path(text)) if text else None
            self.selected_training_features = path
            if self.selected_training_features is not None:
                self.window.append_log(f"Selected processed training dataset: {self.selected_training_features}")
            self.refresh_status()

        def refresh_processed_datasets(self) -> None:
            self.refresh_status()
            self.window.append_log("Processed dataset list refreshed.")

        def selected_training_features_dir(self) -> Path | None:
            if self.selected_training_features is not None and has_feature_images(self.selected_training_features):
                return self.selected_training_features
            if has_feature_images(run.spectrograms_dir):
                return run.spectrograms_dir
            return None

        def refresh_status(self) -> None:
            # Readiness depends on files and class labels, not on an experiment draft.
            # Keeping it on the stable base config prevents an invalid in-progress
            # parameter edit from crashing unrelated folder/model refresh actions.
            active_config = config_with_dataset_source(config, self.selected_dataset_source)
            self.window.set_run_folder(run.root)
            self.window.set_dataset_source(self.selected_dataset_source or active_config.dataset_path)
            selected_source_ok = self.selected_dataset_source is not None and self.selected_dataset_source.exists()
            dataset_ok = active_config.dataset_path.exists() and any(active_config.dataset_path.iterdir())
            self.window.set_dataset_status(
                "Ready: local dataset folder found"
                if dataset_ok
                else "Selected source ready; setup not copied yet"
                if selected_source_ok
                else "Missing: select a dataset folder",
                dataset_ok or selected_source_ok,
            )
            choices = model_choices(active_config, exclude_run=run.root)
            selected = str(self.selected_checkpoint) if self.selected_checkpoint else ""
            self.window.set_available_models(choices, selected)
            model_ok = self.selected_checkpoint is not None and self.selected_checkpoint.exists()
            self.window.set_model_status(
                "Best cascaded ensemble loaded"
                if model_ok and self.selected_checkpoint.name == "ensemble_manifest.json"
                else f"Selected: {self.selected_checkpoint.name}"
                if model_ok
                else "No model selected",
                model_ok,
            )
            processed_choices = processed_dataset_choices(active_config, run)
            if self.selected_training_features is not None and not has_feature_images(self.selected_training_features):
                self.selected_training_features = None
            if self.selected_training_features is None and processed_choices:
                self.selected_training_features = Path(processed_choices[0]["path"])
            if self.selected_training_features is not None and all(
                Path(choice["path"]).resolve() != self.selected_training_features.resolve()
                for choice in processed_choices
            ):
                custom_info = processed_dataset_capabilities(self.selected_training_features, active_config)
                processed_choices.insert(
                    0,
                    {
                        "label": (
                            f"External: {custom_info['run_name']} - "
                            f"{custom_info['class_count']}/{len(active_config.class_labels)} classes"
                        ),
                        "path": str(self.selected_training_features),
                        "summary": "Externally selected processed feature set",
                    },
                )
            selected_features = self.selected_training_features_dir()
            self.window.set_available_processed_datasets(
                processed_choices,
                str(selected_features) if selected_features else "",
            )
            if selected_features is not None:
                info = processed_dataset_capabilities(selected_features, active_config)
                badges = ["STFT"]
                if info["mel_ready"]:
                    badges.append("Mel")
                if info["numeric_ready"]:
                    badges.append("Numeric")
                self.window.set_processed_dataset_status(
                    f"Training input: {info['run_name']} ({info['class_count']}/{len(active_config.class_labels)} classes, {' + '.join(badges)})",
                    bool(info["stft_ready"]),
                )
                self.window.set_processed_dataset_capabilities(info)
            else:
                self.window.set_processed_dataset_status(
                    "No processed dataset selected. Generate features first or refresh after processing is complete.",
                    False,
                )
                self.window.set_processed_dataset_capabilities({})
            self.window.set_button_enabled("analyze_dataset", selected_source_ok or dataset_ok)
            self.window.set_button_enabled("setup_data", selected_source_ok or dataset_ok)
            self.window.set_button_enabled("prepare_dataset", selected_source_ok or dataset_ok)
            self.window.set_button_enabled("generate_faults", any(run.healthy_clips_dir.glob("*.wav")))
            self.window.set_button_enabled(
                "generate_features",
                any(run.healthy_clips_dir.glob("*.wav")) or any(run.faults_dir.glob("*/*.wav")),
            )
            has_stft = selected_features is not None and has_feature_images(selected_features)
            has_mel = bool(
                selected_features
                and (selected_features.parent / "mel_spectrograms").exists()
                and any((selected_features.parent / "mel_spectrograms").glob("*/*.png"))
            )
            has_numeric = bool(
                selected_features
                and len(selected_features.parents) >= 2
                and (selected_features.parents[1] / "metadata" / "audio_features.csv").exists()
            )
            self.window.set_button_enabled("model_train_action", has_stft and has_mel and has_numeric)
            self.window.set_button_enabled("train_stft", has_stft)
            self.window.set_button_enabled("train_mel", has_mel)
            self.window.set_button_enabled("train_features", has_numeric)
            self.window.set_button_enabled("train_hybrid_classifiers", has_numeric)
            self.window.set_button_enabled("evaluate", bool(choices))

        def run_background(
            self,
            message: str,
            job: Callable[[Callable[[dict[str, Any]], None], Callable[[], bool]], Any],
        ) -> None:
            if self.thread is not None:
                return
            self.current_job_message = message
            self.window.set_busy(True, message)
            self.window.set_task_progress(
                {
                    "event": "task_started",
                    "message": message,
                    "current": 0,
                    "total": 0,
                }
            )
            self.thread = QThread()
            self.worker = Worker(message, job)
            self.worker.moveToThread(self.thread)
            self.thread.started.connect(self.worker.run)
            self.worker.progress.connect(self.handle_progress)
            self.worker.finished.connect(self.finish_task)
            self.worker.failed.connect(self.fail_task)
            self.worker.finished.connect(self.thread.quit)
            self.worker.failed.connect(self.thread.quit)
            self.thread.finished.connect(self.cleanup_thread)
            self.thread.start()

        def finish_task(self, message: str, result: Any) -> None:
            self.window.set_busy(False, "Ready")
            if isinstance(result, dict):
                self.latest_result = result
                self.window.set_step_result(message, result)
                if message == "Analyzing selected dataset":
                    self.window.set_dataset_analysis(result)
                if message == "Generating features":
                    self.selected_training_features = run.spectrograms_dir
                if "Training" in message:
                    self.window.set_training_summary(result)
                if message == "Evaluating model":
                    self.window.set_evaluation_summary(result)
                save_json(run, result, f"reports/gui_{message.lower().replace(' ', '_')}.json")
            self.selected_checkpoint = find_latest_checkpoint(self.runtime_config(), exclude_run=run.root)
            self.window.append_log(f"{message} complete.")
            self.current_job_message = ""
            self.refresh_status()

        def fail_task(self, message: str, error: str) -> None:
            self.window.set_busy(False, "Ready")
            if "cancel" in error.lower():
                self.window.append_log(f"{message} cancelled.")
                self.window.set_task_progress({"event": "cancelled", "message": f"{message} cancelled"})
            else:
                self.window.append_log(f"ERROR: {message} failed: {error}")
                self.window.set_task_progress({"event": "failed", "message": error})
            self.current_job_message = ""
            self.refresh_status()

        def handle_progress(self, payload: object) -> None:
            if not isinstance(payload, dict):
                return
            self.window.set_task_progress(payload)

        def cancel_current_task(self) -> None:
            if self.worker is None:
                return
            self.worker.cancel()
            self.window.set_busy(True, "Cancelling safely after the current batch...")

        def cleanup_thread(self) -> None:
            if self.worker is not None:
                self.worker.deleteLater()
            if self.thread is not None:
                self.thread.deleteLater()
            self.worker = None
            self.thread = None

        def export_json(self) -> None:
            if not self.latest_result:
                return
            path = save_json(run, self.latest_result, "exports/latest_result.json")
            self.window.append_log(f"Exported JSON: {path}")

        def export_csv(self) -> None:
            if not self.latest_result:
                return
            path = save_csv(run, [_csv_ready_row(self.latest_result)], "exports/latest_result.csv")
            self.window.append_log(f"Exported CSV: {path}")

    app = QApplication.instance() or QApplication(sys.argv)
    window = AeroComMainWindow(app_mode="trainer")
    log_handler = QtLogHandler()
    logging.getLogger().addHandler(log_handler)
    log_handler.message.connect(window.append_log)
    controller = AppController(window)
    window.show()
    app.exec()
    logging.getLogger().removeHandler(log_handler)
    controller.cleanup_thread()


def make_config(args: argparse.Namespace) -> AppConfig:
    config = load_config(
        project_root=APP_DIR,
        epochs=args.epochs,
        max_clips_per_class=args.max_clips_per_class,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        early_stopping_patience=args.early_stopping_patience,
        weight_decay=args.weight_decay,
        model_name=args.model_name,
        use_ensemble=args.use_ensemble,
        min_delta=args.min_delta,
        gradient_clip_norm=args.gradient_clip_norm,
        scheduler_patience=args.scheduler_patience,
        scheduler_factor=args.scheduler_factor,
        target_accuracy=args.target_accuracy,
        max_source_files=args.max_source_files,
        max_healthy_clips=args.max_healthy_clips,
        optimizer_name=args.optimizer_name,
        scheduler_name=args.scheduler_name,
        minimum_learning_rate=args.minimum_learning_rate,
        label_smoothing=args.label_smoothing,
        augmentation_probability=args.augmentation_probability,
        mixed_precision=args.mixed_precision,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        source_group_split=args.source_group_split,
        feature_classifier=args.feature_classifier,
        calibrate_probabilities=args.calibrate_probabilities,
        train_healthy_clipping_cascade=args.train_healthy_clipping_cascade,
        time_mask_fraction=args.time_mask_fraction,
        frequency_mask_fraction=args.frequency_mask_fraction,
        group_split_candidates=args.group_split_candidates,
        feature_tree_estimators=args.feature_tree_estimators,
        feature_max_leaf_nodes=args.feature_max_leaf_nodes,
        feature_min_samples_leaf=args.feature_min_samples_leaf,
        enrich_legacy_features=args.enrich_legacy_features,
        minimum_samples_per_class=args.minimum_samples_per_class,
        minimum_source_groups=args.minimum_source_groups,
        num_workers=args.num_workers,
        train_split=args.train_split,
        validation_split=args.validation_split,
        test_split=args.test_split,
        stft_weight=args.stft_weight,
        mel_weight=args.mel_weight,
        feature_weight=args.feature_weight,
    )
    if args.source_dataset:
        config = config_with_dataset_source(config, args.source_dataset)
    return config


def run_cli(args: argparse.Namespace, run: RunContext, config: AppConfig) -> int:
    try:
        if args.resume_run:
            result = finalize_saved_training_run(run, config)
        elif args.analyze_dataset:
            result = analyze_dataset(run, config)
        elif args.setup_data:
            result = setup_data(run, config)
        elif args.prepare_dataset:
            result = prepare_dataset(run, config)
        elif args.generate_faults:
            result = generate_faults(run, config)
        elif args.generate_features:
            result = generate_features(run, config)
        elif args.train:
            result = train_current_or_selected_features(run, config, args.features_dir)
        elif args.train_stft:
            result = train_single_branch_on_features(run, config, args.features_dir, "stft")
        elif args.train_mel:
            result = train_single_branch_on_features(run, config, args.features_dir, "mel")
        elif args.train_features:
            result = train_single_branch_on_features(run, config, args.features_dir, "handcrafted")
        elif args.evaluate:
            result = evaluate_latest_or_selected(run, config, args.checkpoint, args.features_dir)
        elif args.full_pipeline:
            result = run_full_pipeline(run, config)
        else:
            launch_gui(run, config)
            return 0
    except Exception as exc:
        LOGGER.exception("Command failed: %s", exc)
        print(f"ERROR: {exc}")
        print(f"Run folder: {run.root}")
        return 1

    print(json.dumps(result, indent=2, default=str))
    print(f"Run folder: {run.root}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="AeroCom Dataset and AI Model Studio")
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--analyze-dataset", action="store_true", help="Analyze the selected dataset folder.")
    actions.add_argument("--setup-data", action="store_true", help="Copy/index the local dataset.")
    actions.add_argument("--prepare-dataset", action="store_true", help="Create healthy clips.")
    actions.add_argument("--generate-faults", action="store_true", help="Create synthetic fault classes.")
    actions.add_argument("--generate-features", action="store_true", help="Create STFT, Mel, and numeric features.")
    actions.add_argument("--train", action="store_true", help="Train the model or ensemble.")
    actions.add_argument("--train-stft", action="store_true", help="Train only the STFT CNN branch.")
    actions.add_argument("--train-mel", action="store_true", help="Train only the Mel CNN branch.")
    actions.add_argument("--train-features", action="store_true", help="Train only the handcrafted feature classifier.")
    actions.add_argument("--evaluate", action="store_true", help="Evaluate a model.")
    actions.add_argument("--full-pipeline", action="store_true", help="Run the full dataset/model pipeline.")
    actions.add_argument(
        "--resume-run",
        type=Path,
        help="Finish reports, plots, and publication for an existing completed training run.",
    )

    parser.add_argument("--source-dataset", type=Path, help="Optional raw dataset folder to copy from.")
    parser.add_argument("--features-dir", type=Path, help="Feature folder for training or evaluation.")
    parser.add_argument("--checkpoint", type=Path, help="Checkpoint or ensemble manifest for evaluation.")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--early-stopping-patience", type=int)
    parser.add_argument("--weight-decay", type=float)
    parser.add_argument("--min-delta", type=float)
    parser.add_argument("--gradient-clip-norm", type=float)
    parser.add_argument("--scheduler-patience", type=int)
    parser.add_argument("--scheduler-factor", type=float)
    parser.add_argument("--target-accuracy", type=float)
    parser.add_argument("--max-clips-per-class", type=int)
    parser.add_argument("--max-healthy-clips", type=int)
    parser.add_argument("--max-source-files", type=int)
    parser.add_argument("--model-name", choices=["aerocom_resnet", "custom_cnn", "resnet18"])
    parser.add_argument("--optimizer-name", choices=["adamw", "sgd"])
    parser.add_argument("--scheduler-name", choices=["reduce_on_plateau", "cosine"])
    parser.add_argument("--minimum-learning-rate", type=float)
    parser.add_argument("--label-smoothing", type=float)
    parser.add_argument("--augmentation-probability", type=float)
    parser.add_argument("--time-mask-fraction", type=float)
    parser.add_argument("--frequency-mask-fraction", type=float)
    parser.add_argument("--gradient-accumulation-steps", type=int)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--train-split", type=float)
    parser.add_argument("--validation-split", type=float)
    parser.add_argument("--test-split", type=float)
    parser.add_argument("--group-split-candidates", type=int)
    parser.add_argument(
        "--feature-classifier",
        choices=["auto", "hist_gradient_boosting", "extra_trees", "random_forest"],
    )
    parser.add_argument("--feature-tree-estimators", type=int)
    parser.add_argument("--feature-max-leaf-nodes", type=int)
    parser.add_argument("--feature-min-samples-leaf", type=int)
    parser.add_argument("--minimum-samples-per-class", type=int)
    parser.add_argument("--minimum-source-groups", type=int)
    parser.add_argument("--stft-weight", type=float)
    parser.add_argument("--mel-weight", type=float)
    parser.add_argument("--feature-weight", type=float)
    parser.add_argument(
        "--mixed-precision",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    parser.add_argument(
        "--source-group-split",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    parser.add_argument(
        "--calibrate-probabilities",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    parser.add_argument(
        "--train-healthy-clipping-cascade",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    parser.add_argument(
        "--enrich-legacy-features",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--use-ensemble", dest="use_ensemble", action="store_true")
    mode.add_argument("--single-model", dest="use_ensemble", action="store_false")
    parser.set_defaults(use_ensemble=None)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    config = make_config(args)
    run = (
        open_run_context(args.resume_run, config.runs_path)
        if args.resume_run
        else create_run_context(config)
    )
    gui_mode = not any(
        (
            args.resume_run,
            args.analyze_dataset,
            args.setup_data,
            args.prepare_dataset,
            args.generate_faults,
            args.generate_features,
            args.train,
            args.train_stft,
            args.train_mel,
            args.train_features,
            args.evaluate,
            args.full_pipeline,
        )
    )
    setup_logging(run, console=not gui_mode)
    if not args.resume_run:
        save_json(run, config.to_serializable_dict(), "metadata/config.json")
    return run_cli(args, run, config)


def report_startup_error(exc: BaseException) -> int:
    """Persist startup errors and show a dialog when possible."""
    error_text = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    error_path = APP_DIR / "startup_error.log"
    try:
        error_path.write_text(error_text, encoding="utf-8")
    except Exception:
        pass
    try:
        from PySide6.QtWidgets import QApplication, QMessageBox

        app = QApplication.instance() or QApplication(sys.argv)
        QMessageBox.critical(
            None,
            "AeroCom Dataset and AI Model Studio failed to start",
            f"{exc}\n\nDetails were saved to:\n{error_path}",
        )
        app.quit()
    except Exception:
        pass
    print(f"Startup failed: {exc}")
    print(f"Details: {error_path}")
    return 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        raise SystemExit(report_startup_error(exc))
