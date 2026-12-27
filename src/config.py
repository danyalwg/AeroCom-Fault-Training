from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any


CLASS_LABELS: tuple[str, ...] = (
    "healthy",
    "noise",
    "clipping",
    "frequency_drift",
    "fading",
    "band_limited",
    "hum_interference",
)


@dataclass(frozen=True)
class AudioSettings:
    """Audio preparation settings."""

    sample_rate: int = 8000
    mono: bool = True
    clip_duration_seconds: float = 3.0
    overlap_seconds: float = 0.0
    peak_normalization: float = 0.98
    minimum_clip_seconds: float = 0.5


@dataclass(frozen=True)
class FeatureSettings:
    """Spectrogram and feature extraction settings."""

    n_fft: int = 512
    hop_length: int = 128
    window: str = "hamming"
    image_size: tuple[int, int] = (224, 224)
    preview_dpi: int = 120
    mel_bins: int = 96
    mel_min_hz: float = 80.0
    mel_max_hz: float = 3800.0


@dataclass(frozen=True)
class TrainingSettings:
    """Model training settings."""

    train_split: float = 0.70
    validation_split: float = 0.15
    test_split: float = 0.15
    batch_size: int = 32
    epochs: int = 200
    learning_rate: float = 0.0003
    early_stopping_patience: int = 50
    weight_decay: float = 0.0001
    num_workers: int = 0
    default_model_name: str = "aerocom_resnet"
    use_ensemble: bool = True
    stft_weight: float = 0.58
    mel_weight: float = 0.34
    feature_weight: float = 0.08
    low_confidence_threshold: float = 0.45
    disagreement_threshold: float = 0.35
    min_delta: float = 0.0005
    gradient_clip_norm: float = 1.0
    scheduler_patience: int = 10
    scheduler_factor: float = 0.5
    target_accuracy: float = 0.90
    optimizer_name: str = "adamw"
    scheduler_name: str = "reduce_on_plateau"
    minimum_learning_rate: float = 0.000001
    label_smoothing: float = 0.05
    augmentation_probability: float = 0.35
    time_mask_fraction: float = 0.06
    frequency_mask_fraction: float = 0.05
    mixed_precision: bool = True
    gradient_accumulation_steps: int = 1
    monitor_metric: str = "macro_f1"
    source_group_split: bool = True
    group_split_candidates: int = 24
    feature_classifier: str = "auto"
    feature_tree_estimators: int = 400
    feature_max_leaf_nodes: int = 45
    feature_min_samples_leaf: int = 12
    enrich_legacy_features: bool = False
    calibrate_probabilities: bool = True
    train_healthy_clipping_cascade: bool = True
    minimum_samples_per_class: int = 30
    minimum_source_groups: int = 10


@dataclass(frozen=True)
class DatasetSettings:
    """Dataset discovery and synthetic generation settings."""

    dataset_name: str = "ZCU_CZ_ATC"
    audio_extensions: tuple[str, ...] = (".wav", ".flac", ".mp3", ".aiff", ".aif")
    compressed_extensions: tuple[str, ...] = (".rar", ".zip", ".7z", ".tar", ".gz")
    random_seed: int = 42
    max_source_files_for_preparation: int | None = None
    max_healthy_clips: int | None = None
    max_clips_per_class: int | None = None
    fault_severities: tuple[str, ...] = ("low", "medium", "high")


@dataclass(frozen=True)
class GuiSettings:
    """Desktop GUI settings."""

    app_title: str = "AeroCom Fault Detector"
    subtitle: str = "AI-Based Aeronautical Voice Fault Detection"
    width: int = 1280
    height: int = 820
    theme_name: str = "dark-diagnostic"


@dataclass(frozen=True)
class AppConfig:
    """Top-level project configuration."""

    project_root: Path
    data_root: Path
    dataset_source_path: Path
    dataset_path: Path
    runs_path: Path
    class_labels: tuple[str, ...]
    audio: AudioSettings
    features: FeatureSettings
    training: TrainingSettings
    dataset: DatasetSettings
    gui: GuiSettings

    @classmethod
    def default(cls, project_root: Path | None = None) -> "AppConfig":
        """Build default configuration for the current project root."""
        root = project_root or Path(__file__).resolve().parents[1]
        data_root = root / "data"
        dataset_settings = DatasetSettings()
        return cls(
            project_root=root,
            data_root=data_root,
            dataset_source_path=root / dataset_settings.dataset_name,
            dataset_path=data_root / "datasets" / dataset_settings.dataset_name,
            runs_path=root / "runs",
            class_labels=CLASS_LABELS,
            audio=AudioSettings(),
            features=FeatureSettings(),
            training=TrainingSettings(),
            dataset=dataset_settings,
            gui=GuiSettings(),
        )

    def to_serializable_dict(self) -> dict[str, Any]:
        """Return a JSON-safe representation of the configuration."""
        values = asdict(self)
        for key in ("project_root", "data_root", "dataset_source_path", "dataset_path", "runs_path"):
            values[key] = str(values[key])
        return values


def load_config(
    project_root: Path | None = None,
    epochs: int | None = None,
    max_clips_per_class: int | None = None,
    batch_size: int | None = None,
    learning_rate: float | None = None,
    early_stopping_patience: int | None = None,
    weight_decay: float | None = None,
    model_name: str | None = None,
    use_ensemble: bool | None = None,
    min_delta: float | None = None,
    gradient_clip_norm: float | None = None,
    scheduler_patience: int | None = None,
    scheduler_factor: float | None = None,
    target_accuracy: float | None = None,
    max_source_files: int | None = None,
    max_healthy_clips: int | None = None,
    optimizer_name: str | None = None,
    scheduler_name: str | None = None,
    minimum_learning_rate: float | None = None,
    label_smoothing: float | None = None,
    augmentation_probability: float | None = None,
    mixed_precision: bool | None = None,
    gradient_accumulation_steps: int | None = None,
    source_group_split: bool | None = None,
    feature_classifier: str | None = None,
    calibrate_probabilities: bool | None = None,
    train_healthy_clipping_cascade: bool | None = None,
    time_mask_fraction: float | None = None,
    frequency_mask_fraction: float | None = None,
    group_split_candidates: int | None = None,
    feature_tree_estimators: int | None = None,
    feature_max_leaf_nodes: int | None = None,
    feature_min_samples_leaf: int | None = None,
    enrich_legacy_features: bool | None = None,
    minimum_samples_per_class: int | None = None,
    minimum_source_groups: int | None = None,
    num_workers: int | None = None,
    train_split: float | None = None,
    validation_split: float | None = None,
    test_split: float | None = None,
    stft_weight: float | None = None,
    mel_weight: float | None = None,
    feature_weight: float | None = None,
) -> AppConfig:
    """Load default configuration with optional CLI overrides."""
    config = AppConfig.default(project_root)
    training_overrides: dict[str, Any] = {}
    if epochs is not None:
        training_overrides["epochs"] = epochs
    if batch_size is not None:
        training_overrides["batch_size"] = batch_size
    if learning_rate is not None:
        training_overrides["learning_rate"] = learning_rate
    if early_stopping_patience is not None:
        training_overrides["early_stopping_patience"] = early_stopping_patience
    if weight_decay is not None:
        training_overrides["weight_decay"] = weight_decay
    if model_name is not None:
        training_overrides["default_model_name"] = model_name
    if use_ensemble is not None:
        training_overrides["use_ensemble"] = use_ensemble
    if min_delta is not None:
        training_overrides["min_delta"] = min_delta
    if gradient_clip_norm is not None:
        training_overrides["gradient_clip_norm"] = gradient_clip_norm
    if scheduler_patience is not None:
        training_overrides["scheduler_patience"] = scheduler_patience
    if scheduler_factor is not None:
        training_overrides["scheduler_factor"] = scheduler_factor
    if target_accuracy is not None:
        training_overrides["target_accuracy"] = target_accuracy
    if optimizer_name is not None:
        training_overrides["optimizer_name"] = optimizer_name
    if scheduler_name is not None:
        training_overrides["scheduler_name"] = scheduler_name
    if minimum_learning_rate is not None:
        training_overrides["minimum_learning_rate"] = minimum_learning_rate
    if label_smoothing is not None:
        training_overrides["label_smoothing"] = label_smoothing
    if augmentation_probability is not None:
        training_overrides["augmentation_probability"] = augmentation_probability
    if mixed_precision is not None:
        training_overrides["mixed_precision"] = mixed_precision
    if gradient_accumulation_steps is not None:
        training_overrides["gradient_accumulation_steps"] = gradient_accumulation_steps
    if source_group_split is not None:
        training_overrides["source_group_split"] = source_group_split
    if feature_classifier is not None:
        training_overrides["feature_classifier"] = feature_classifier
    if calibrate_probabilities is not None:
        training_overrides["calibrate_probabilities"] = calibrate_probabilities
    if train_healthy_clipping_cascade is not None:
        training_overrides["train_healthy_clipping_cascade"] = train_healthy_clipping_cascade
    for key, value in (
        ("time_mask_fraction", time_mask_fraction),
        ("frequency_mask_fraction", frequency_mask_fraction),
        ("group_split_candidates", group_split_candidates),
        ("feature_tree_estimators", feature_tree_estimators),
        ("feature_max_leaf_nodes", feature_max_leaf_nodes),
        ("feature_min_samples_leaf", feature_min_samples_leaf),
        ("enrich_legacy_features", enrich_legacy_features),
        ("minimum_samples_per_class", minimum_samples_per_class),
        ("minimum_source_groups", minimum_source_groups),
        ("num_workers", num_workers),
        ("train_split", train_split),
        ("validation_split", validation_split),
        ("test_split", test_split),
        ("stft_weight", stft_weight),
        ("mel_weight", mel_weight),
        ("feature_weight", feature_weight),
    ):
        if value is not None:
            training_overrides[key] = value
    if training_overrides:
        config = replace(config, training=replace(config.training, **training_overrides))
    dataset_overrides: dict[str, Any] = {}
    if max_clips_per_class is not None:
        dataset_overrides["max_clips_per_class"] = max_clips_per_class if max_clips_per_class > 0 else None
    if max_source_files is not None:
        dataset_overrides["max_source_files_for_preparation"] = max_source_files if max_source_files > 0 else None
    if max_healthy_clips is not None:
        dataset_overrides["max_healthy_clips"] = max_healthy_clips if max_healthy_clips > 0 else None
    if dataset_overrides:
        config = replace(config, dataset=replace(config.dataset, **dataset_overrides))
    validate_config(config)
    return config


def validate_config(config: AppConfig) -> None:
    """Reject invalid settings before dataset work or model fitting begins."""
    training = config.training
    split_total = training.train_split + training.validation_split + training.test_split
    errors: list[str] = []
    if not all(value > 0 for value in (training.train_split, training.validation_split, training.test_split)):
        errors.append("Train, validation, and test splits must all be greater than zero.")
    if abs(split_total - 1.0) > 1e-6:
        errors.append(f"Train/validation/test splits must sum to 1.0, not {split_total:.6f}.")
    if training.epochs < 1 or training.batch_size < 1:
        errors.append("Epochs and batch size must be positive.")
    if training.learning_rate <= 0:
        errors.append("Learning rate must be greater than zero.")
    if training.weight_decay < 0 or training.min_delta < 0 or training.gradient_clip_norm < 0:
        errors.append("Weight decay, minimum improvement, and gradient clipping cannot be negative.")
    if not 0 < training.target_accuracy <= 1:
        errors.append("Reporting target must be greater than zero and no larger than one.")
    if not 0 < training.minimum_learning_rate <= training.learning_rate:
        errors.append("Minimum learning rate must be greater than zero and no larger than the initial learning rate.")
    if training.early_stopping_patience < 1 or training.scheduler_patience < 1:
        errors.append("Early-stopping and scheduler patience must be at least one.")
    if not 0 < training.scheduler_factor < 1:
        errors.append("Scheduler factor must be between zero and one.")
    if not 0 <= training.label_smoothing < 1:
        errors.append("Label smoothing must be in [0, 1).")
    if not 0 <= training.augmentation_probability <= 1:
        errors.append("Augmentation probability must be in [0, 1].")
    if not 0 <= training.time_mask_fraction <= 0.5 or not 0 <= training.frequency_mask_fraction <= 0.5:
        errors.append("Time and frequency mask fractions must be in [0, 0.5].")
    if training.gradient_accumulation_steps < 1:
        errors.append("Gradient accumulation steps must be at least one.")
    if training.num_workers < 0:
        errors.append("Data-loader workers cannot be negative.")
    if training.group_split_candidates < 4:
        errors.append("Group split candidates must be at least four.")
    if training.feature_tree_estimators < 10:
        errors.append("Tree estimators must be at least ten.")
    if training.feature_max_leaf_nodes < 2 or training.feature_min_samples_leaf < 1:
        errors.append("Feature-model leaf settings are invalid.")
    if training.minimum_samples_per_class < 1 or training.minimum_source_groups < 3:
        errors.append("Dataset quality thresholds are too small.")
    if any(value < 0 for value in (training.stft_weight, training.mel_weight, training.feature_weight)):
        errors.append("Ensemble starting weights cannot be negative.")
    if training.stft_weight + training.mel_weight + training.feature_weight <= 0:
        errors.append("At least one ensemble starting weight must be positive.")
    if not 0 <= training.low_confidence_threshold <= 1 or not 0 <= training.disagreement_threshold <= 1:
        errors.append("Confidence and disagreement thresholds must be in [0, 1].")
    if training.default_model_name not in {"aerocom_resnet", "resnet18", "custom_cnn"}:
        errors.append(f"Unsupported CNN architecture: {training.default_model_name}.")
    if training.optimizer_name not in {"adamw", "sgd"}:
        errors.append(f"Unsupported optimizer: {training.optimizer_name}.")
    if training.scheduler_name not in {"reduce_on_plateau", "cosine"}:
        errors.append(f"Unsupported scheduler: {training.scheduler_name}.")
    if training.feature_classifier not in {
        "auto",
        "hist_gradient_boosting",
        "extra_trees",
        "random_forest",
    }:
        errors.append(f"Unsupported feature classifier: {training.feature_classifier}.")
    if len(set(config.class_labels)) != len(config.class_labels) or len(config.class_labels) < 2:
        errors.append("Class labels must contain at least two unique values.")
    for name, value in (
        ("max source files", config.dataset.max_source_files_for_preparation),
        ("max healthy clips", config.dataset.max_healthy_clips),
        ("max clips per class", config.dataset.max_clips_per_class),
    ):
        if value is not None and value < 1:
            errors.append(f"{name.title()} must be positive or unlimited.")
    if errors:
        raise ValueError("Invalid configuration:\n- " + "\n- ".join(errors))


def ensure_reproducibility(seed: int) -> None:
    """Set deterministic seeds for supported libraries."""
    import random

    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except Exception:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except Exception:
        pass


if __name__ == "__main__":
    import json

    config = load_config()
    print(json.dumps(config.to_serializable_dict(), indent=2))
