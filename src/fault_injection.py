from __future__ import annotations

import json
import logging
import shutil
from pathlib import Path
from typing import Any, Callable

import numpy as np
import soundfile as sf
from scipy import signal
from tqdm import tqdm

if __name__ == "__main__" and __package__ is None:
    import sys

    sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.audio_processing import normalize_audio, prepare_healthy_clips, safe_stem
from src.config import AppConfig, ensure_reproducibility, load_config
from src.run_manager import RunContext, create_run_context, ensure_run_parent, save_csv, setup_logging


LOGGER = logging.getLogger(__name__)


def add_noise(audio: np.ndarray, sr: int, severity: str, rng: np.random.Generator) -> tuple[np.ndarray, dict[str, Any]]:
    """Add Gaussian noise at severity-dependent SNR levels."""
    snr_db = {"low": 25.0, "medium": 15.0, "high": 8.0}[severity]
    signal_power = float(np.mean(audio**2)) + 1e-12
    noise_power = signal_power / (10 ** (snr_db / 10.0))
    noise = rng.normal(0.0, np.sqrt(noise_power), size=audio.shape).astype(np.float32)
    return normalize_audio(audio + noise), {"snr_db": snr_db}


def add_clipping(audio: np.ndarray, sr: int, severity: str, rng: np.random.Generator) -> tuple[np.ndarray, dict[str, Any]]:
    """Hard-clip the waveform at severity-dependent thresholds."""
    # Fixed absolute thresholds changed only one or two samples in high-crest-
    # factor speech. Select the saturation point from active samples instead so
    # every labelled clip contains a measurable, severity-graded plateau.
    absolute = np.abs(audio)
    peak = float(np.max(absolute)) if absolute.size else 0.0
    active = absolute[absolute >= max(peak * 0.04, 1e-4)]
    quantile = {"low": 0.985, "medium": 0.95, "high": 0.88}[severity]
    threshold = float(np.quantile(active, quantile)) if active.size else peak
    threshold = max(threshold, 1e-4)
    clipped = np.clip(audio, -threshold, threshold)
    clipped_ratio = float(np.mean(absolute > threshold)) if absolute.size else 0.0
    return normalize_audio(clipped), {
        "threshold": threshold,
        "active_quantile": quantile,
        "clipped_sample_ratio": clipped_ratio,
    }


def add_frequency_drift(
    audio: np.ndarray,
    sr: int,
    severity: str,
    rng: np.random.Generator,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Apply a stable time-varying resampling effect to simulate drift."""
    max_shift_seconds = {"low": 0.0015, "medium": 0.004, "high": 0.008}[severity]
    drift_rate_hz = {"low": 0.35, "medium": 0.55, "high": 0.85}[severity]
    n = audio.size
    t = np.arange(n, dtype=np.float32) / float(sr)
    phase = rng.uniform(0, 2 * np.pi)
    shift_samples = max_shift_seconds * sr * np.sin(2 * np.pi * drift_rate_hz * t + phase)
    source_index = np.clip(np.arange(n, dtype=np.float32) + shift_samples, 0, n - 1)
    drifted = np.interp(source_index, np.arange(n), audio).astype(np.float32)
    return normalize_audio(drifted), {
        "max_shift_seconds": max_shift_seconds,
        "drift_rate_hz": drift_rate_hz,
    }


def add_fading(audio: np.ndarray, sr: int, severity: str, rng: np.random.Generator) -> tuple[np.ndarray, dict[str, Any]]:
    """Apply slow amplitude fading and short dropouts."""
    depth = {"low": 0.56, "medium": 0.72, "high": 0.84}[severity]
    dropout_count = {"low": 4, "medium": 6, "high": 9}[severity]
    t = np.arange(audio.size, dtype=np.float32) / float(sr)
    rate = rng.uniform(0.25, 0.75)
    phase = rng.uniform(0, 2 * np.pi)
    envelope = 1.0 - depth * (0.5 + 0.5 * np.sin(2 * np.pi * rate * t + phase))
    faded = audio * envelope
    for _ in range(dropout_count):
        start = int(rng.integers(0, max(1, audio.size - int(0.12 * sr))))
        length = int(rng.uniform(0.07, 0.18) * sr)
        faded[start : start + length] *= rng.uniform(0.03, 0.18)
    return normalize_audio(faded), {"depth": depth, "dropout_count": dropout_count}


def add_band_limited(
    audio: np.ndarray,
    sr: int,
    severity: str,
    rng: np.random.Generator,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Apply Butterworth band limiting to mimic narrowband radio audio."""
    low_cut = {"low": 120.0, "medium": 220.0, "high": 300.0}[severity]
    high_cut = {"low": 3200.0, "medium": 2200.0, "high": 1450.0}[severity]
    nyquist = sr / 2.0
    low = max(20.0, low_cut) / nyquist
    high = min(high_cut, nyquist - 100.0) / nyquist
    sos = signal.butter(4, [low, high], btype="bandpass", output="sos")
    filtered = signal.sosfiltfilt(sos, audio).astype(np.float32)
    return normalize_audio(filtered), {"low_cut_hz": low_cut, "high_cut_hz": high_cut}


def add_hum_interference(
    audio: np.ndarray,
    sr: int,
    severity: str,
    rng: np.random.Generator,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Add low-frequency and tonal hum interference."""
    amplitude = {"low": 0.025, "medium": 0.055, "high": 0.09}[severity]
    frequencies = {"low": [50.0], "medium": [50.0, 100.0], "high": [50.0, 100.0, 400.0]}[severity]
    t = np.arange(audio.size, dtype=np.float32) / float(sr)
    hum = np.zeros_like(audio, dtype=np.float32)
    for frequency in frequencies:
        phase = rng.uniform(0, 2 * np.pi)
        hum += amplitude * np.sin(2 * np.pi * frequency * t + phase)
    return normalize_audio(audio + hum), {"amplitude": amplitude, "frequencies_hz": frequencies}


FAULT_FUNCTIONS: dict[str, Callable[[np.ndarray, int, str, np.random.Generator], tuple[np.ndarray, dict[str, Any]]]] = {
    "noise": add_noise,
    "clipping": add_clipping,
    "frequency_drift": add_frequency_drift,
    "fading": add_fading,
    "band_limited": add_band_limited,
    "hum_interference": add_hum_interference,
}


def generate_fault_dataset(
    run: RunContext,
    config: AppConfig,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    stop_requested: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Generate deterministic faulty audio from current-run healthy clips."""
    ensure_reproducibility(config.dataset.random_seed)
    rng = np.random.default_rng(config.dataset.random_seed)
    healthy_files = sorted(run.healthy_clips_dir.glob("*.wav"))
    if not healthy_files:
        raise FileNotFoundError(f"No healthy clips found in {run.healthy_clips_dir}")

    max_per_class = config.dataset.max_clips_per_class
    selected_healthy_files = healthy_files if max_per_class is None else healthy_files[:max_per_class]
    severity_cycle = config.dataset.fault_severities
    metadata: list[dict[str, Any]] = []
    total_outputs = len(selected_healthy_files) * (len(FAULT_FUNCTIONS) + 1)
    completed = 0
    progress_interval = max(1, total_outputs // 500)

    def report_progress(class_name: str) -> None:
        if progress_callback is not None and (completed % progress_interval == 0 or completed == total_outputs):
            progress_callback(
                {
                    "event": "dataset_progress",
                    "stage": "faults",
                    "class_name": class_name,
                    "current": completed,
                    "total": total_outputs,
                    "message": f"Generated {completed:,}/{total_outputs:,} labeled class-audio files",
                }
            )

    healthy_out_dir = run.faults_dir / "healthy"
    for count, source_file in enumerate(selected_healthy_files, start=1):
        if stop_requested is not None and stop_requested():
            raise RuntimeError("Fault generation was cancelled.")
        target = healthy_out_dir / f"healthy_{count:06d}_{safe_stem(source_file)}.wav"
        ensure_run_parent(run, target)
        shutil.copy2(source_file, target)
        info = sf.info(str(target))
        metadata.append(
            {
                "output_file": str(target),
                "source_file": str(source_file),
                "class_name": "healthy",
                "severity": "none",
                "parameters": "{}",
                "sample_rate": info.samplerate,
                "duration_seconds": round(info.frames / info.samplerate, 6),
            }
        )
        completed += 1
        report_progress("healthy")

    for class_name, fault_function in FAULT_FUNCTIONS.items():
        class_dir = run.faults_dir / class_name
        for count, source_file in enumerate(tqdm(selected_healthy_files, desc=f"Fault {class_name}"), start=1):
            if stop_requested is not None and stop_requested():
                raise RuntimeError("Fault generation was cancelled.")
            audio, sr = sf.read(str(source_file), dtype="float32")
            if audio.ndim > 1:
                audio = np.mean(audio, axis=1)
            severity = severity_cycle[(count - 1) % len(severity_cycle)]
            fault_audio, parameters = fault_function(audio.astype(np.float32), sr, severity, rng)
            output_file = class_dir / f"{class_name}_{count:06d}_{severity}_{safe_stem(source_file)}.wav"
            ensure_run_parent(run, output_file)
            sf.write(str(output_file), fault_audio, sr)
            metadata.append(
                {
                    "output_file": str(output_file),
                    "source_file": str(source_file),
                    "class_name": class_name,
                    "severity": severity,
                    "parameters": json.dumps(parameters),
                    "sample_rate": sr,
                    "duration_seconds": round(len(fault_audio) / sr, 6),
                }
            )
            completed += 1
            report_progress(class_name)

    path = save_csv(
        run,
        metadata,
        "metadata/faults_metadata.csv",
        fieldnames=[
            "output_file",
            "source_file",
            "class_name",
            "severity",
            "parameters",
            "sample_rate",
            "duration_seconds",
        ],
    )
    LOGGER.info("Generated %d class audio files", len(metadata))
    return {"generated_audio_files": len(metadata), "metadata_path": str(path)}


if __name__ == "__main__":
    config = load_config()
    run = create_run_context(config)
    setup_logging(run)
    prepare_healthy_clips(run, config)
    result = generate_fault_dataset(run, config)
    print(result)
