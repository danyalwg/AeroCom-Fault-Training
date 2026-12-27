from __future__ import annotations

import logging
import math
import re
from pathlib import Path
from typing import Any, Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
from scipy import signal
from tqdm import tqdm

if __name__ == "__main__" and __package__ is None:
    import sys

    sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.config import AppConfig, load_config
from src.data_manager import copy_dataset_if_needed, discover_audio_files
from src.run_manager import RunContext, create_run_context, ensure_run_parent, save_csv, setup_logging


LOGGER = logging.getLogger(__name__)


def safe_stem(path: Path) -> str:
    """Return a filesystem-safe stem for generated artifact names."""
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", path.stem)[:80]


def normalize_audio(audio: np.ndarray, peak: float = 0.98) -> np.ndarray:
    """Remove DC offset and safely normalize peak amplitude."""
    audio = np.asarray(audio, dtype=np.float32)
    audio = audio[np.isfinite(audio)] if audio.ndim == 1 else np.nan_to_num(audio)
    if audio.size == 0:
        return np.zeros(0, dtype=np.float32)
    audio = audio - float(np.mean(audio))
    max_abs = float(np.max(np.abs(audio)))
    if max_abs > 1e-8:
        audio = audio / max_abs * peak
    return np.asarray(audio, dtype=np.float32)


def load_audio(path: Path, config: AppConfig) -> tuple[np.ndarray, int]:
    """Load audio, convert to mono, resample to target rate, and normalize."""
    target_sr = config.audio.sample_rate
    try:
        data, sr = sf.read(str(path), always_2d=True)
        mono = np.mean(data, axis=1).astype(np.float32)
        if sr != target_sr:
            divisor = math.gcd(sr, target_sr)
            mono = signal.resample_poly(mono, target_sr // divisor, sr // divisor).astype(np.float32)
        return normalize_audio(mono, config.audio.peak_normalization), target_sr
    except Exception as soundfile_error:
        LOGGER.warning("soundfile failed for %s: %s. Trying librosa.", path, soundfile_error)

    try:
        import librosa

        audio, _sr = librosa.load(str(path), sr=target_sr, mono=True)
        return normalize_audio(audio, config.audio.peak_normalization), target_sr
    except Exception as librosa_error:
        raise RuntimeError(
            f"Could not load audio with soundfile or librosa: {path}. "
            f"soundfile error: {soundfile_error}; librosa error: {librosa_error}"
        ) from librosa_error


def segment_audio(audio: np.ndarray, config: AppConfig) -> list[np.ndarray]:
    """Segment an audio array into fixed-duration clips."""
    sr = config.audio.sample_rate
    clip_len = int(round(config.audio.clip_duration_seconds * sr))
    overlap_len = int(round(config.audio.overlap_seconds * sr))
    step = max(1, clip_len - overlap_len)
    min_len = int(round(config.audio.minimum_clip_seconds * sr))
    if audio.size < min_len:
        return []
    if audio.size < clip_len:
        return [np.pad(audio, (0, clip_len - audio.size)).astype(np.float32)]

    clips: list[np.ndarray] = []
    for start in range(0, audio.size - clip_len + 1, step):
        clips.append(audio[start : start + clip_len].astype(np.float32))
    if not clips:
        clips.append(audio[:clip_len].astype(np.float32))
    return clips


def plot_waveform(audio_path: Path, output_dir: Path, config: AppConfig) -> Path:
    """Save a human-readable waveform plot for an audio file."""
    audio, sr = load_audio(audio_path, config)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{safe_stem(audio_path)}_waveform.png"
    time = np.arange(audio.size) / float(sr)
    fig, ax = plt.subplots(figsize=(8, 2.6), dpi=130)
    ax.plot(time, audio, color="#4cc9f0", linewidth=0.8)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude")
    ax.set_title(audio_path.name)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    return output_path


def prepare_healthy_clips(
    run: RunContext,
    config: AppConfig,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    stop_requested: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Load dataset audio and save normalized healthy clips for the current run."""
    dataset_path = copy_dataset_if_needed(config)
    audio_files = discover_audio_files(dataset_path, config)
    if config.dataset.max_source_files_for_preparation is not None:
        audio_files = audio_files[: config.dataset.max_source_files_for_preparation]
    if not audio_files:
        raise FileNotFoundError(f"No supported audio files found in {dataset_path}")

    rows: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []
    clip_count = 0
    max_clips = config.dataset.max_healthy_clips

    for source_index, audio_path in enumerate(tqdm(audio_files, desc="Preparing healthy clips"), start=1):
        if stop_requested is not None and stop_requested():
            raise RuntimeError("Dataset preparation was cancelled.")
        if max_clips is not None and clip_count >= max_clips:
            break
        try:
            audio, sr = load_audio(audio_path, config)
            clips = segment_audio(audio, config)
        except Exception as exc:
            LOGGER.warning("Skipping corrupt or unreadable audio %s: %s", audio_path, exc)
            skipped.append({"file_path": str(audio_path), "error": str(exc)})
            continue

        for clip_index, clip in enumerate(clips, start=1):
            if max_clips is not None and clip_count >= max_clips:
                break
            clip_count += 1
            output_path = run.healthy_clips_dir / (
                f"healthy_{clip_count:06d}_{safe_stem(audio_path)}_{clip_index:03d}.wav"
            )
            ensure_run_parent(run, output_path)
            sf.write(str(output_path), clip, sr)
            rows.append(
                {
                    "clip_id": f"healthy_{clip_count:06d}",
                    "output_file": str(output_path),
                    "source_file": str(audio_path),
                    "source_clip_index": clip_index,
                    "class_name": "healthy",
                    "sample_rate": sr,
                    "duration_seconds": round(len(clip) / sr, 6),
                }
            )
        if progress_callback is not None:
            progress_callback(
                {
                    "event": "dataset_progress",
                    "stage": "prepare",
                    "current": source_index,
                    "total": len(audio_files),
                    "items_created": clip_count,
                    "message": (
                        f"Prepared {clip_count:,} healthy clips from "
                        f"{source_index:,}/{len(audio_files):,} source recordings"
                    ),
                }
            )

    if not rows:
        raise RuntimeError("No healthy clips could be generated from the dataset.")

    metadata_path = save_csv(
        run,
        rows,
        "metadata/clips_metadata.csv",
        fieldnames=[
            "clip_id",
            "output_file",
            "source_file",
            "source_clip_index",
            "class_name",
            "sample_rate",
            "duration_seconds",
        ],
    )
    if skipped:
        save_csv(run, skipped, "metadata/skipped_audio.csv", fieldnames=["file_path", "error"])
    LOGGER.info("Generated %d healthy clips", len(rows))
    return {
        "healthy_clips": len(rows),
        "metadata_path": str(metadata_path),
        "skipped_files": len(skipped),
    }


if __name__ == "__main__":
    config = load_config()
    run = create_run_context(config)
    setup_logging(run)
    result = prepare_healthy_clips(run, config)
    print(result)
