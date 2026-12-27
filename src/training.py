from __future__ import annotations

import csv
import json
import hashlib
import logging
import math
import os
import re
import shutil
import time
import warnings
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Iterable

os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(max((os.cpu_count() or 2) - 1, 1)))

import joblib
import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy.optimize import minimize
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

if __name__ == "__main__" and __package__ is None:
    import sys

    sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.config import AppConfig, ensure_reproducibility, load_config
from src.features import ADVANCED_HANDCRAFTED_FEATURES, extract_enhanced_audio_feature_vector
from src.model_plots import generate_model_plot_package
from src.model import count_parameters, create_model, load_checkpoint, save_checkpoint
from src.run_manager import RunContext, create_run_context, save_csv, save_json, setup_logging


LOGGER = logging.getLogger(__name__)
ProgressCallback = Callable[[dict[str, Any]], None]
StopRequested = Callable[[], bool]

COMBINED_TRAINING_METRIC_FIELDS = [
    "feature_type",
    "candidate",
    "epoch",
    "learning_rate",
    "train_loss",
    "train_accuracy",
    "train_macro_f1",
    "train_precision_macro",
    "train_recall_macro",
    "train_auc_ovr_macro",
    "validation_loss",
    "validation_accuracy",
    "validation_balanced_accuracy",
    "validation_macro_f1",
    "validation_lowest_class_f1",
    "validation_precision_macro",
    "validation_recall_macro",
    "validation_auc_ovr_macro",
    "selection_score",
    "no_improve_count",
    "best_epoch",
]


def _emit(callback: ProgressCallback | None, **payload: Any) -> None:
    if callback is not None:
        callback(payload)


def _load_json_document(path: Path) -> Any:
    """Read JSON produced by Python or Windows tools that may include a UTF-8 BOM."""
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _path_key(value: str | Path) -> str:
    try:
        return str(Path(value).resolve()).replace("\\", "/").casefold()
    except (OSError, RuntimeError):
        return str(value).replace("\\", "/").casefold()


def _infer_source_token(value: str | Path) -> str:
    """Recover a source-recording token from legacy generated filenames."""
    stem = Path(value).stem
    class_names = "healthy|noise|clipping|frequency_drift|fading|band_limited|hum_interference"
    prefix = re.compile(rf"^(?:{class_names})_\d{{6}}_(?:(?:low|medium|high|none)_)?", re.IGNORECASE)
    previous = None
    while previous != stem:
        previous = stem
        stem = prefix.sub("", stem)
    stem = re.sub(r"_\d{3}$", "", stem)
    return stem or Path(value).name


def _fallback_group_id(record: dict[str, Any], image_path: Path) -> str:
    explicit = str(record.get("source_group", "")).strip()
    if explicit:
        return explicit
    source = str(record.get("source_file", "")).strip()
    token = _path_key(source) if source else _infer_source_token(record.get("audio_file") or image_path)
    return hashlib.sha1(token.encode("utf-8")).hexdigest()[:16]


@dataclass(slots=True)
class SampleRecord:
    image_path: Path
    class_name: str
    sample_id: str
    source_group: str
    audio_file: str = ""
    source_file: str = ""
    source_clip_index: str = ""
    severity: str = ""
    snr_db: str = ""
    fault_parameters: str = ""

    def metadata(self) -> dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "source_group": self.source_group,
            "audio_file": self.audio_file,
            "source_file": self.source_file,
            "source_clip_index": self.source_clip_index,
            "severity": self.severity,
            "snr_db": self.snr_db,
            "fault_parameters": self.fault_parameters,
        }


def _load_feature_manifest(root: Path, config: AppConfig, feature_type: str) -> list[SampleRecord]:
    """Load portable sample lineage for a spectrogram branch."""
    run_root = root.parents[1] if len(root.parents) >= 2 else root
    metadata_path = run_root / "metadata" / "features_metadata.csv"
    image_column = "mel_image_file" if feature_type == "mel" else "stft_image_file"
    records: list[SampleRecord] = []
    if metadata_path.exists():
        with metadata_path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames and image_column in reader.fieldnames:
                absolute_paths_valid: bool | None = None
                for row in reader:
                    class_name = str(row.get("class_name", ""))
                    raw_path = Path(str(row.get(image_column, "")))
                    if not class_name or not raw_path.name:
                        continue
                    if absolute_paths_valid is None:
                        absolute_paths_valid = raw_path.is_absolute() and raw_path.exists()
                    image_path = raw_path if absolute_paths_valid else root / class_name / raw_path.name
                    source_group = _fallback_group_id(row, image_path)
                    sample_id = str(row.get("sample_id", "")).strip()
                    if not sample_id:
                        token = f"{source_group}|{class_name}|{Path(str(row.get('audio_file') or image_path)).name}"
                        sample_id = hashlib.sha1(token.encode("utf-8")).hexdigest()[:20]
                    records.append(
                        SampleRecord(
                            image_path=image_path,
                            class_name=class_name,
                            sample_id=sample_id,
                            source_group=source_group,
                            audio_file=str(row.get("audio_file", "")),
                            source_file=str(row.get("source_file", "")),
                            source_clip_index=str(row.get("source_clip_index", "")),
                            severity=str(row.get("severity", "none" if class_name == "healthy" else "unknown")),
                            snr_db=str(row.get("snr_db", "")),
                            fault_parameters=str(row.get("fault_parameters", "")),
                        )
                    )
    if records:
        return records
    for class_name in config.class_labels:
        class_dir = root / class_name
        if not class_dir.exists():
            continue
        for image_path in sorted(class_dir.glob("*.png")):
            source_group = _fallback_group_id({}, image_path)
            token = f"{source_group}|{class_name}|{image_path.name}"
            records.append(
                SampleRecord(
                    image_path=image_path,
                    class_name=class_name,
                    sample_id=hashlib.sha1(token.encode("utf-8")).hexdigest()[:20],
                    source_group=source_group,
                    severity="none" if class_name == "healthy" else "unknown",
                )
            )
    return records


class SpectrogramFolderDataset(Dataset):
    """PyTorch dataset backed by class-named spectrogram folders."""

    def __init__(self, root: Path, config: AppConfig, feature_type: str = "stft") -> None:
        self.root = root
        self.config = config
        self.feature_type = feature_type
        self.label_to_index = {label: index for index, label in enumerate(config.class_labels)}
        self.samples: list[tuple[Path, int]] = []
        self.records = _load_feature_manifest(root, config, feature_type)
        for record in self.records:
            self.samples.append((record.image_path, self.label_to_index[record.class_name]))
        if not self.samples:
            raise FileNotFoundError(f"No spectrogram PNG files found in {root}")

    def __len__(self) -> int:
        """Return sample count."""
        return len(self.samples)

    def load_item(self, index: int, augment: bool = False) -> tuple[torch.Tensor, int]:
        """Load one grayscale image with optional conservative SpecAugment."""
        path, label = self.samples[index]
        with Image.open(path) as image:
            image = image.convert("L").resize(self.config.features.image_size)
            array = np.asarray(image, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(array.copy()).unsqueeze(0)
        settings = self.config.training
        if augment and settings.augmentation_probability > 0 and torch.rand(1).item() < settings.augmentation_probability:
            tensor = self._augment(tensor)
        return tensor, label

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        return self.load_item(index, augment=False)

    def _augment(self, tensor: torch.Tensor) -> torch.Tensor:
        """Apply mild masks and radiometric jitter without changing labels."""
        _, height, width = tensor.shape
        result = tensor.clone()
        gain = 0.92 + 0.16 * torch.rand(1).item()
        offset = (torch.rand(1).item() - 0.5) * 0.04
        result = torch.clamp(result * gain + offset, 0.0, 1.0)
        if self.config.training.time_mask_fraction > 0 and torch.rand(1).item() < 0.5:
            mask = max(1, int(width * self.config.training.time_mask_fraction * torch.rand(1).item()))
            start = int(torch.randint(0, max(1, width - mask + 1), (1,)).item())
            result[:, :, start : start + mask] = result.mean()
        if self.config.training.frequency_mask_fraction > 0 and torch.rand(1).item() < 0.5:
            mask = max(1, int(height * self.config.training.frequency_mask_fraction * torch.rand(1).item()))
            start = int(torch.randint(0, max(1, height - mask + 1), (1,)).item())
            result[:, start : start + mask, :] = result.mean()
        if torch.rand(1).item() < 0.35:
            result = torch.clamp(result + torch.randn_like(result) * 0.008, 0.0, 1.0)
        return result

    def labels(self) -> list[int]:
        """Return all sample labels."""
        return [label for _, label in self.samples]

    def groups(self) -> list[str]:
        return [record.source_group for record in self.records]


class SpectrogramSubset(Dataset):
    """Subset wrapper that enables augmentation only for training samples."""

    def __init__(self, dataset: SpectrogramFolderDataset, indices: Iterable[int], augment: bool = False) -> None:
        self.dataset = dataset
        self.indices = [int(index) for index in indices]
        self.augment = augment

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        return self.dataset.load_item(self.indices[index], augment=self.augment)


def _random_split_indices(total: int, config: AppConfig) -> tuple[list[int], list[int], list[int]]:
    """Create a deterministic random split when stratification is not possible."""
    if total < 3:
        raise ValueError("Training requires at least three samples.")
    rng = np.random.default_rng(config.dataset.random_seed)
    indices = np.arange(total)
    rng.shuffle(indices)
    train_count = max(1, int(round(total * config.training.train_split)))
    validation_count = max(1, int(round(total * config.training.validation_split)))
    if train_count + validation_count >= total:
        validation_count = 1
        train_count = max(1, total - 2)
    train_idx = indices[:train_count]
    val_idx = indices[train_count : train_count + validation_count]
    test_idx = indices[train_count + validation_count :]
    if test_idx.size == 0:
        test_idx = val_idx[-1:]
        val_idx = val_idx[:-1]
    if val_idx.size == 0:
        val_idx = train_idx[-1:]
        train_idx = train_idx[:-1]
    return train_idx.tolist(), val_idx.tolist(), test_idx.tolist()


def _split_score(
    labels: np.ndarray,
    selected: np.ndarray,
    target_fraction: float,
    class_count: int,
) -> float:
    overall = np.bincount(labels, minlength=class_count).astype(float)
    subset = np.bincount(labels[selected], minlength=class_count).astype(float)
    overall /= max(1.0, overall.sum())
    subset /= max(1.0, subset.sum())
    size_error = abs((len(selected) / max(1, len(labels))) - target_fraction)
    distribution_error = float(np.mean(np.abs(overall - subset)))
    present = overall > 0
    missing_penalty = float(np.sum((subset <= 0) & present)) * 2.0
    return size_error * 4.0 + distribution_error + missing_penalty


def _best_group_holdout(
    indices: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray,
    target_fraction: float,
    config: AppConfig,
    seed_offset: int,
) -> tuple[np.ndarray, np.ndarray]:
    candidates = max(16, int(config.training.group_split_candidates))
    best: tuple[float, np.ndarray, np.ndarray] | None = None
    local_labels = labels[indices]
    local_groups = groups[indices]
    unique_groups, group_codes = np.unique(local_groups, return_inverse=True)
    if unique_groups.size < 2:
        raise ValueError("A grouped holdout needs at least two independent source recordings.")
    group_sizes = np.bincount(group_codes, minlength=len(unique_groups))
    target_samples = max(1, int(round(len(indices) * target_fraction)))
    rng = np.random.default_rng(config.dataset.random_seed + seed_offset)
    for _ in range(candidates):
        order = rng.permutation(len(unique_groups))
        cumulative = np.cumsum(group_sizes[order])
        candidate_counts = cumulative[:-1]
        if candidate_counts.size == 0:
            continue
        cut = int(np.argmin(np.abs(candidate_counts - target_samples))) + 1
        holdout_groups = order[:cut]
        group_is_holdout = np.zeros(len(unique_groups), dtype=bool)
        group_is_holdout[holdout_groups] = True
        holdout_mask = group_is_holdout[group_codes]
        holdout_local = np.flatnonzero(holdout_mask)
        train_local = np.flatnonzero(~holdout_mask)
        score = _split_score(local_labels, holdout_local, target_fraction, len(config.class_labels))
        if best is None or score < best[0]:
            best = (score, indices[train_local], indices[holdout_local])
    if best is None:
        raise ValueError("Could not create a source-group holdout split.")
    return best[1], best[2]


def _group_split_indices(
    labels: list[int],
    groups: list[str],
    config: AppConfig,
) -> tuple[list[int], list[int], list[int]]:
    label_array = np.asarray(labels, dtype=int)
    group_array = np.asarray(groups, dtype=str)
    unique_groups = np.unique(group_array)
    if unique_groups.size < 3:
        raise ValueError(
            "Leakage-resistant training requires at least three independent source recordings. "
            f"Only {unique_groups.size} source group(s) were found."
        )
    indices = np.arange(len(labels))
    train_validation, test_idx = _best_group_holdout(
        indices,
        label_array,
        group_array,
        config.training.test_split,
        config,
        seed_offset=17,
    )
    validation_relative = config.training.validation_split / max(
        config.training.train_split + config.training.validation_split,
        1e-12,
    )
    train_idx, val_idx = _best_group_holdout(
        train_validation,
        label_array,
        group_array,
        validation_relative,
        config,
        seed_offset=43,
    )
    split_groups = [set(group_array[part]) for part in (train_idx, val_idx, test_idx)]
    if split_groups[0] & split_groups[1] or split_groups[0] & split_groups[2] or split_groups[1] & split_groups[2]:
        raise RuntimeError("Source leakage detected while constructing dataset splits.")
    return train_idx.tolist(), val_idx.tolist(), test_idx.tolist()


def split_indices(
    labels: list[int],
    config: AppConfig,
    groups: list[str] | None = None,
) -> tuple[list[int], list[int], list[int]]:
    """Split samples, preferring source-group isolation when lineage is available."""
    label_array = np.array(labels)
    indices = np.arange(len(labels))
    class_counts = np.bincount(label_array, minlength=len(config.class_labels))
    present_classes = np.sum(class_counts > 0)
    if present_classes < 2:
        raise ValueError("Training requires at least two classes.")

    if config.training.source_group_split and groups is not None:
        if len(groups) != len(labels):
            raise ValueError("Source-group metadata length does not match the sample count.")
        return _group_split_indices(labels, groups, config)

    stratify = label_array if np.all(class_counts[class_counts > 0] >= 2) else None
    if stratify is None:
        LOGGER.warning("Insufficient per-class samples for stratified split. Using random split.")
        return _random_split_indices(len(labels), config)
    try:
        train_idx, temp_idx, _y_train, y_temp = train_test_split(
            indices,
            label_array,
            test_size=config.training.validation_split + config.training.test_split,
            random_state=config.dataset.random_seed,
            stratify=stratify,
        )
        temp_counts = np.bincount(y_temp, minlength=len(config.class_labels))
        temp_stratify = y_temp if np.all(temp_counts[temp_counts > 0] >= 2) else None
        val_relative = config.training.validation_split / (
            config.training.validation_split + config.training.test_split
        )
        val_idx, test_idx = train_test_split(
            temp_idx,
            test_size=1.0 - val_relative,
            random_state=config.dataset.random_seed,
            stratify=temp_stratify,
        )
        return train_idx.tolist(), val_idx.tolist(), test_idx.tolist()
    except ValueError as exc:
        LOGGER.warning("Stratified split failed: %s. Using deterministic random split.", exc)
        return _random_split_indices(len(labels), config)


def build_group_split_map(dataset: SpectrogramFolderDataset, config: AppConfig) -> dict[str, str]:
    """Build one auditable group-to-split map shared by every ensemble branch."""
    groups = dataset.groups()
    train_idx, val_idx, test_idx = split_indices(dataset.labels(), config, groups)
    mapping: dict[str, str] = {}
    for split_name, indices in (("train", train_idx), ("validation", val_idx), ("test", test_idx)):
        for index in indices:
            group = groups[index]
            previous = mapping.setdefault(group, split_name)
            if previous != split_name:
                raise RuntimeError(f"Source group {group} was assigned to multiple splits.")
    return mapping


def split_dataset(
    dataset: SpectrogramFolderDataset,
    config: AppConfig,
    group_split_map: dict[str, str] | None = None,
) -> tuple[SpectrogramSubset, SpectrogramSubset, SpectrogramSubset]:
    """Split a dataset into aligned train, validation, and test subsets."""
    if group_split_map is None and not config.training.source_group_split:
        train_idx, val_idx, test_idx = split_indices(dataset.labels(), config)
        return (
            SpectrogramSubset(dataset, train_idx, augment=True),
            SpectrogramSubset(dataset, val_idx),
            SpectrogramSubset(dataset, test_idx),
        )
    mapping = group_split_map or build_group_split_map(dataset, config)
    indices = {"train": [], "validation": [], "test": []}
    for index, group in enumerate(dataset.groups()):
        split_name = mapping.get(group)
        if split_name not in indices:
            raise ValueError(f"No shared split assignment exists for source group {group}.")
        indices[split_name].append(index)
    if any(not values for values in indices.values()):
        raise ValueError("Train, validation, and test splits must all contain samples.")
    return (
        SpectrogramSubset(dataset, indices["train"], augment=True),
        SpectrogramSubset(dataset, indices["validation"]),
        SpectrogramSubset(dataset, indices["test"]),
    )


def class_weight_tensor(dataset: SpectrogramFolderDataset, subset: SpectrogramSubset, device: torch.device) -> torch.Tensor:
    """Create inverse-frequency class weights from the training split."""
    labels = [dataset.samples[index][1] for index in subset.indices]
    counts = np.bincount(labels, minlength=len(dataset.config.class_labels)).astype(np.float32)
    present = counts > 0
    weights = np.ones_like(counts, dtype=np.float32)
    if np.any(present):
        weights[present] = float(np.sum(counts[present])) / (float(np.sum(present)) * counts[present])
    for label, count in zip(dataset.config.class_labels, counts):
        if count == 0:
            LOGGER.warning("Training split has no %s samples.", label)
        elif count < 20:
            LOGGER.warning("Training split has only %d %s samples; validation may be unstable.", int(count), label)
    return torch.tensor(weights, dtype=torch.float32, device=device)


def safe_macro_auc(targets: list[int] | np.ndarray, probabilities: list[list[float]] | np.ndarray, class_count: int) -> float | None:
    """Return macro one-vs-rest AUC when it is mathematically defined."""
    target_array = np.asarray(targets)
    probability_array = np.asarray(probabilities, dtype=np.float64)
    if target_array.size == 0 or probability_array.size == 0:
        return None
    if probability_array.ndim != 2 or probability_array.shape[1] != class_count:
        return None
    if np.unique(target_array).size < 2:
        return None
    try:
        return float(
            roc_auc_score(
                target_array,
                probability_array,
                labels=list(range(class_count)),
                multi_class="ovr",
                average="macro",
            )
        )
    except ValueError:
        return None


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    gradient_clip_norm: float | None = None,
    scaler: Any | None = None,
    use_mixed_precision: bool = False,
    gradient_accumulation_steps: int = 1,
    stop_requested: StopRequested | None = None,
    progress_callback: ProgressCallback | None = None,
    progress_context: dict[str, Any] | None = None,
    progress_interval_seconds: float = 0.5,
) -> dict[str, Any]:
    """Run one train or evaluation epoch."""
    training = optimizer is not None
    model.train(training)
    losses: list[float] = []
    predictions: list[int] = []
    targets: list[int] = []
    probabilities: list[list[float]] = []
    running_loss_total = 0.0
    running_correct = 0
    running_samples = 0
    total_batches = len(loader)
    total_samples = len(loader.dataset)
    started_at = time.perf_counter()
    last_progress_at = 0.0
    context = dict(progress_context or {})
    accumulation = max(1, int(gradient_accumulation_steps))
    if training:
        optimizer.zero_grad(set_to_none=True)
    for batch_index, (inputs, labels) in enumerate(
        tqdm(loader, desc="Train" if training else "Eval", leave=False),
        start=1,
    ):
        if stop_requested is not None and stop_requested():
            raise RuntimeError("Training was cancelled by the user.")
        inputs = inputs.to(device, non_blocking=device.type == "cuda")
        if device.type == "cuda":
            inputs = inputs.contiguous(memory_format=torch.channels_last)
        labels = labels.to(device, non_blocking=device.type == "cuda")
        amp_enabled = bool(use_mixed_precision and device.type == "cuda")
        with torch.set_grad_enabled(training), torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=amp_enabled,
        ):
            logits = model(inputs)
            loss = criterion(logits, labels)
        if training:
            backward_loss = loss / accumulation
            if scaler is not None and amp_enabled:
                scaler.scale(backward_loss).backward()
            else:
                backward_loss.backward()
            should_step = batch_index % accumulation == 0 or batch_index == len(loader)
            if should_step:
                if scaler is not None and amp_enabled:
                    scaler.unscale_(optimizer)
                if gradient_clip_norm is not None and gradient_clip_norm > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_norm)
                if scaler is not None and amp_enabled:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)
        batch_loss = float(loss.detach().cpu())
        losses.append(batch_loss)
        running_loss_total += batch_loss
        batch_probabilities = torch.softmax(logits.detach(), dim=1).cpu()
        batch_predictions = torch.argmax(batch_probabilities, dim=1)
        batch_targets = labels.detach().cpu()
        probabilities.extend(batch_probabilities.tolist())
        predictions.extend(batch_predictions.tolist())
        targets.extend(batch_targets.tolist())
        running_correct += int((batch_predictions == batch_targets).sum().item())
        running_samples += int(batch_targets.numel())
        now = time.perf_counter()
        should_emit = (
            progress_callback is not None
            and (
                batch_index == 1
                or batch_index == total_batches
                or now - last_progress_at >= max(0.1, progress_interval_seconds)
            )
        )
        if should_emit:
            elapsed = max(now - started_at, 1e-6)
            batches_per_second = batch_index / elapsed
            eta_seconds = (
                max(0.0, (total_batches - batch_index) / batches_per_second)
                if batches_per_second > 0
                else None
            )
            phase = str(context.get("phase", "training" if training else "evaluation"))
            epoch = int(context.get("epoch", 0) or 0)
            epochs = int(context.get("epochs", 0) or 0)
            branch = str(context.get("branch", ""))
            _emit(
                progress_callback,
                event="batch_progress",
                branch=branch,
                phase=phase,
                epoch=epoch,
                epochs=epochs,
                batch=batch_index,
                batches=total_batches,
                current=batch_index,
                total=total_batches,
                samples_processed=running_samples,
                samples_total=total_samples,
                running_loss=running_loss_total / batch_index,
                running_accuracy=running_correct / max(running_samples, 1),
                batches_per_second=batches_per_second,
                elapsed_seconds=elapsed,
                eta_seconds=eta_seconds,
                learning_rate=context.get("learning_rate"),
                message=(
                    f"{branch.upper()} epoch {epoch}/{epochs} | "
                    f"{phase.title()} batch {batch_index}/{total_batches}"
                    if epoch and epochs
                    else f"{branch.upper()} {phase.title()} batch {batch_index}/{total_batches}"
                ),
            )
            last_progress_at = now

    accuracy = accuracy_score(targets, predictions) if targets else 0.0
    macro_f1 = f1_score(targets, predictions, average="macro", zero_division=0) if targets else 0.0
    macro_precision = precision_score(targets, predictions, average="macro", zero_division=0) if targets else 0.0
    macro_recall = recall_score(targets, predictions, average="macro", zero_division=0) if targets else 0.0
    macro_auc = safe_macro_auc(targets, probabilities, probabilities and len(probabilities[0]) or 0)
    return {
        "loss": float(np.mean(losses)) if losses else 0.0,
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1),
        "macro_precision": float(macro_precision),
        "macro_recall": float(macro_recall),
        "macro_auc": macro_auc,
        "predictions": predictions,
        "targets": targets,
        "probabilities": probabilities,
    }


def save_prediction_rows(
    run: RunContext,
    metrics: dict[str, Any],
    labels: list[str],
    relative_path: str,
    sample_metadata: list[dict[str, Any]] | None = None,
) -> Path:
    """Save targets, predictions, and probabilities for downstream plots."""
    rows: list[dict[str, Any]] = []
    probabilities = metrics.get("probabilities", []) or []
    for index, (target, prediction) in enumerate(zip(metrics.get("targets", []), metrics.get("predictions", []))):
        row: dict[str, Any] = {
            "sample_index": index,
            "actual_index": int(target),
            "actual_label": labels[int(target)] if int(target) < len(labels) else str(target),
            "predicted_index": int(prediction),
            "predicted_label": labels[int(prediction)] if int(prediction) < len(labels) else str(prediction),
        }
        if sample_metadata is not None and index < len(sample_metadata):
            row.update(sample_metadata[index])
        if index < len(probabilities):
            for class_index, label in enumerate(labels):
                row[f"probability_{label}"] = float(probabilities[index][class_index])
        rows.append(row)
    metadata_fields = sorted(
        {
            key
            for item in (sample_metadata or [])
            for key in item
            if key not in {"sample_index", "actual_index", "actual_label", "predicted_index", "predicted_label"}
        }
    )
    fieldnames = [
        "sample_index",
        "actual_index",
        "actual_label",
        "predicted_index",
        "predicted_label",
        *metadata_fields,
        *[f"probability_{label}" for label in labels],
    ]
    return save_csv(run, rows, relative_path, fieldnames=fieldnames)


def save_split_assignments(
    run: RunContext,
    relative_path: str,
    records: list[dict[str, Any]],
) -> Path:
    """Save auditable train/validation/test membership for one model branch."""
    preferred = [
        "branch",
        "split",
        "dataset_index",
        "sample_id",
        "class_name",
        "source_group",
        "source_file",
        "source_clip_index",
        "severity",
        "sample_path",
        "audio_file",
    ]
    extras = sorted({key for record in records for key in record if key not in preferred})
    return save_csv(
        run,
        records,
        relative_path,
        fieldnames=[*preferred, *extras],
    )


def dataset_quality_audit(
    dataset: SpectrogramFolderDataset,
    config: AppConfig,
    subsets: tuple[SpectrogramSubset, SpectrogramSubset, SpectrogramSubset],
) -> dict[str, Any]:
    """Return hard data-integrity checks before expensive training begins."""
    all_labels = np.asarray(dataset.labels(), dtype=int)
    totals = np.bincount(all_labels, minlength=len(config.class_labels))
    class_counts = {
        label: int(totals[index])
        for index, label in enumerate(config.class_labels)
    }
    groups = dataset.groups()
    group_sets = [set(groups[index] for index in subset.indices) for subset in subsets]
    split_class_counts: dict[str, dict[str, int]] = {}
    for split_name, subset in zip(("train", "validation", "test"), subsets):
        subset_labels = [dataset.samples[index][1] for index in subset.indices]
        counts = np.bincount(subset_labels, minlength=len(config.class_labels))
        split_class_counts[split_name] = {
            label: int(counts[index])
            for index, label in enumerate(config.class_labels)
        }
    overlaps = {
        "train_validation": sorted(group_sets[0] & group_sets[1]),
        "train_test": sorted(group_sets[0] & group_sets[2]),
        "validation_test": sorted(group_sets[1] & group_sets[2]),
    }
    warnings: list[str] = []
    for label, count in class_counts.items():
        if count < config.training.minimum_samples_per_class:
            warnings.append(
                f"{label} has {count} samples; at least {config.training.minimum_samples_per_class} are recommended."
            )
    unique_groups = len(set(groups))
    if unique_groups < config.training.minimum_source_groups:
        warnings.append(
            f"Only {unique_groups} independent source recordings were found; "
            f"at least {config.training.minimum_source_groups} are recommended."
        )
    leakage_free = not any(overlaps.values())
    if config.training.source_group_split and not leakage_free:
        raise RuntimeError("Source leakage audit failed; training was stopped before model fitting.")
    missing_split_classes = {
        split_name: [label for label, count in counts.items() if class_counts[label] > 0 and count == 0]
        for split_name, counts in split_class_counts.items()
    }
    if any(missing_split_classes.values()):
        details = "; ".join(
            f"{split_name}: {', '.join(labels)}"
            for split_name, labels in missing_split_classes.items()
            if labels
        )
        raise RuntimeError(f"Dataset split is missing represented classes ({details}).")
    if not config.training.source_group_split:
        warnings.append("Source-group isolation is disabled; derivatives may cross dataset splits.")
    return {
        "samples": len(dataset),
        "source_groups": unique_groups,
        "class_counts": class_counts,
        "split_samples": {
            "train": len(subsets[0]),
            "validation": len(subsets[1]),
            "test": len(subsets[2]),
        },
        "split_source_groups": {
            "train": len(group_sets[0]),
            "validation": len(group_sets[1]),
            "test": len(group_sets[2]),
        },
        "split_class_counts": split_class_counts,
        "source_overlap": overlaps,
        "leakage_free": leakage_free,
        "warnings": warnings,
    }


def _classification_summary(report: dict[str, Any], labels: list[str]) -> dict[str, float]:
    """Extract stable final metrics from a sklearn classification report."""
    macro = report.get("macro avg", {})
    weighted = report.get("weighted avg", {})
    return {
        "test_precision_macro": float(macro.get("precision", 0.0) or 0.0),
        "test_recall_macro": float(macro.get("recall", 0.0) or 0.0),
        "test_f1_macro": float(macro.get("f1-score", 0.0) or 0.0),
        "test_precision_weighted": float(weighted.get("precision", 0.0) or 0.0),
        "test_recall_weighted": float(weighted.get("recall", 0.0) or 0.0),
        "test_f1_weighted": float(weighted.get("f1-score", 0.0) or 0.0),
        "lowest_class_f1": min(float(report.get(label, {}).get("f1-score", 0.0) or 0.0) for label in labels),
    }


def train_cnn_model(
    run: RunContext,
    config: AppConfig,
    features_root: Path,
    feature_type: str,
    model_name: str,
    group_split_map: dict[str, str] | None = None,
    progress_callback: ProgressCallback | None = None,
    stop_requested: StopRequested | None = None,
    dataset_override: SpectrogramFolderDataset | None = None,
) -> dict[str, Any]:
    """Train one CNN branch and save branch-specific checkpoints."""
    dataset = dataset_override or SpectrogramFolderDataset(features_root, config, feature_type=feature_type)
    train_set, val_set, test_set = split_dataset(dataset, config, group_split_map)
    audit = dataset_quality_audit(dataset, config, (train_set, val_set, test_set))
    save_json(run, audit, f"reports/{feature_type}/dataset_quality_audit.json")
    _emit(
        progress_callback,
        event="dataset_audit",
        branch=feature_type,
        audit=audit,
        message=(
            f"{feature_type.upper()} data audit passed | {audit['samples']:,} samples | "
            f"{audit['source_groups']:,} source groups | source leakage: "
            f"{'none' if audit['leakage_free'] else 'possible'}"
        ),
    )
    for warning in audit["warnings"]:
        LOGGER.warning("%s dataset audit: %s", feature_type, warning)
    split_rows: list[dict[str, Any]] = []
    for split_name, subset in (("train", train_set), ("validation", val_set), ("test", test_set)):
        for dataset_index in subset.indices:
            sample_path, class_index = dataset.samples[int(dataset_index)]
            record = dataset.records[int(dataset_index)]
            split_rows.append(
                {
                    "branch": feature_type,
                    "split": split_name,
                    "dataset_index": int(dataset_index),
                    "sample_id": record.sample_id,
                    "class_name": config.class_labels[int(class_index)],
                    "source_group": record.source_group,
                    "source_file": record.source_file,
                    "source_clip_index": record.source_clip_index,
                    "severity": record.severity,
                    "sample_path": str(sample_path),
                    "audio_file": record.audio_file,
                }
            )
    save_split_assignments(run, f"reports/{feature_type}/split_assignments.csv", split_rows)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = create_model(config, model_name=model_name).to(device)
    if device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
        try:
            torch.set_float32_matmul_precision("high")
        except (AttributeError, RuntimeError):
            pass
    branch_model_dir = run.models_dir / feature_type
    branch_report_dir = run.reports_dir / feature_type
    branch_plot_dir = run.plots_dir / feature_type
    branch_export_dir = config.project_root / "data" / "models" / run.root.name / feature_type
    criterion = nn.CrossEntropyLoss(
        weight=class_weight_tensor(dataset, train_set, device),
        label_smoothing=max(0.0, min(0.2, config.training.label_smoothing)),
    )
    if config.training.optimizer_name == "sgd":
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=config.training.learning_rate,
            momentum=0.9,
            nesterov=True,
            weight_decay=config.training.weight_decay,
        )
    else:
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=config.training.learning_rate,
            weight_decay=config.training.weight_decay,
        )
    if config.training.scheduler_name == "cosine":
        scheduler: Any = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(1, config.training.epochs),
            eta_min=config.training.minimum_learning_rate,
        )
    else:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="max",
            patience=config.training.scheduler_patience,
            factor=config.training.scheduler_factor,
            min_lr=config.training.minimum_learning_rate,
            threshold=config.training.min_delta,
            threshold_mode="abs",
        )
    loader_generator = torch.Generator().manual_seed(config.dataset.random_seed)
    loader_options = {
        "num_workers": config.training.num_workers,
        "pin_memory": device.type == "cuda",
        "persistent_workers": config.training.num_workers > 0,
    }
    train_loader = DataLoader(
        train_set,
        batch_size=config.training.batch_size,
        shuffle=True,
        generator=loader_generator,
        **loader_options,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=config.training.batch_size,
        shuffle=False,
        **loader_options,
    )
    test_loader = DataLoader(
        test_set,
        batch_size=config.training.batch_size,
        shuffle=False,
        **loader_options,
    )

    amp_enabled = bool(config.training.mixed_precision and device.type == "cuda")
    try:
        scaler: Any | None = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    except (AttributeError, TypeError):
        scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled) if device.type == "cuda" else None

    rows: list[dict[str, Any]] = []
    best_f1 = -1.0
    best_epoch = 0
    stale_epochs = 0
    best_checkpoint = branch_model_dir / "best.pt"
    last_checkpoint = branch_model_dir / "last.pt"
    best_validation_loss = math.inf

    _emit(
        progress_callback,
        event="branch_started",
        branch=feature_type,
        model_name=model_name,
        device=str(device),
        samples=len(dataset),
        train_samples=len(train_set),
        validation_samples=len(val_set),
        test_samples=len(test_set),
        epochs=config.training.epochs,
        message=f"Training {feature_type.upper()} CNN on {device}",
    )

    for epoch in range(1, config.training.epochs + 1):
        learning_rate_used = float(optimizer.param_groups[0]["lr"])
        _emit(
            progress_callback,
            event="phase_started",
            branch=feature_type,
            phase="training",
            epoch=epoch,
            epochs=config.training.epochs,
            batches=len(train_loader),
            samples=len(train_set),
            message=(
                f"{feature_type.upper()} epoch {epoch}/{config.training.epochs} | "
                "preparing training batches"
            ),
        )
        train_metrics = run_epoch(
            model,
            train_loader,
            criterion,
            device,
            optimizer,
            gradient_clip_norm=config.training.gradient_clip_norm,
            scaler=scaler,
            use_mixed_precision=amp_enabled,
            gradient_accumulation_steps=config.training.gradient_accumulation_steps,
            stop_requested=stop_requested,
            progress_callback=progress_callback,
            progress_context={
                "branch": feature_type,
                "phase": "training",
                "epoch": epoch,
                "epochs": config.training.epochs,
                "learning_rate": learning_rate_used,
            },
        )
        _emit(
            progress_callback,
            event="phase_started",
            branch=feature_type,
            phase="validation",
            epoch=epoch,
            epochs=config.training.epochs,
            batches=len(val_loader),
            samples=len(val_set),
            message=(
                f"{feature_type.upper()} epoch {epoch}/{config.training.epochs} | "
                "validating the current checkpoint"
            ),
        )
        val_metrics = run_epoch(
            model,
            val_loader,
            criterion,
            device,
            stop_requested=stop_requested,
            progress_callback=progress_callback,
            progress_context={
                "branch": feature_type,
                "phase": "validation",
                "epoch": epoch,
                "epochs": config.training.epochs,
                "learning_rate": learning_rate_used,
            },
        )
        if config.training.scheduler_name == "cosine":
            scheduler.step()
        else:
            scheduler.step(val_metrics["macro_f1"])
        row = {
            "feature_type": feature_type,
            "epoch": epoch,
            "learning_rate": learning_rate_used,
            "train_loss": train_metrics["loss"],
            "train_accuracy": train_metrics["accuracy"],
            "train_macro_f1": train_metrics["macro_f1"],
            "train_precision_macro": train_metrics["macro_precision"],
            "train_recall_macro": train_metrics["macro_recall"],
            "train_auc_ovr_macro": train_metrics["macro_auc"],
            "validation_loss": val_metrics["loss"],
            "validation_accuracy": val_metrics["accuracy"],
            "validation_macro_f1": val_metrics["macro_f1"],
            "validation_precision_macro": val_metrics["macro_precision"],
            "validation_recall_macro": val_metrics["macro_recall"],
            "validation_auc_ovr_macro": val_metrics["macro_auc"],
            "no_improve_count": stale_epochs,
            "best_epoch": best_epoch,
        }
        LOGGER.info("%s epoch %d metrics: %s", feature_type, epoch, row)
        improved = val_metrics["macro_f1"] > best_f1 + config.training.min_delta
        tied_but_lower_loss = (
            abs(val_metrics["macro_f1"] - best_f1) <= config.training.min_delta
            and val_metrics["loss"] < best_validation_loss - 1e-6
        )
        if improved or tied_but_lower_loss:
            best_f1 = val_metrics["macro_f1"]
            best_validation_loss = val_metrics["loss"]
            best_epoch = epoch
            stale_epochs = 0
            row["no_improve_count"] = stale_epochs
            row["best_epoch"] = best_epoch
            save_checkpoint(
                best_checkpoint,
                model,
                config,
                dataset.label_to_index,
                row,
                model_name=model_name,
                feature_type=feature_type,
            )
        else:
            stale_epochs += 1
            row["no_improve_count"] = stale_epochs
            row["best_epoch"] = best_epoch
            if stale_epochs >= config.training.early_stopping_patience:
                LOGGER.info("Early stopping %s branch after epoch %d", feature_type, epoch)
                rows.append(row)
                _emit(
                    progress_callback,
                    event="epoch_complete",
                    branch=feature_type,
                    epoch=epoch,
                    epochs=config.training.epochs,
                    best_epoch=best_epoch,
                    stale_epochs=stale_epochs,
                    learning_rate=row["learning_rate"],
                    train_loss=row["train_loss"],
                    train_accuracy=row["train_accuracy"],
                    train_macro_f1=row["train_macro_f1"],
                    validation_loss=row["validation_loss"],
                    validation_accuracy=row["validation_accuracy"],
                    validation_macro_f1=row["validation_macro_f1"],
                    early_stopped=True,
                    message=(
                        f"{feature_type.upper()} stopped at epoch {epoch}; "
                        f"best validation F1 was {best_f1:.2%} at epoch {best_epoch}"
                    ),
                )
                break
        rows.append(row)
        _emit(
            progress_callback,
            event="epoch_complete",
            branch=feature_type,
            epoch=epoch,
            epochs=config.training.epochs,
            best_epoch=best_epoch,
            stale_epochs=stale_epochs,
            learning_rate=row["learning_rate"],
            train_loss=row["train_loss"],
            train_accuracy=row["train_accuracy"],
            train_macro_f1=row["train_macro_f1"],
            validation_loss=row["validation_loss"],
            validation_accuracy=row["validation_accuracy"],
            validation_macro_f1=row["validation_macro_f1"],
            message=(
                f"{feature_type.upper()} epoch {epoch}/{config.training.epochs} | "
                f"val F1 {row['validation_macro_f1']:.2%} | val accuracy {row['validation_accuracy']:.2%}"
            ),
        )

    if not rows:
        raise RuntimeError(f"{feature_type.upper()} training ended before completing an epoch.")
    save_checkpoint(
        last_checkpoint,
        model,
        config,
        dataset.label_to_index,
        rows[-1],
        model_name=model_name,
        feature_type=feature_type,
    )
    metric_path = save_csv(
        run,
        rows,
        f"reports/{feature_type}/training_metrics.csv",
        fieldnames=[
            "feature_type",
            "epoch",
            "learning_rate",
            "train_loss",
            "train_accuracy",
            "train_macro_f1",
            "train_precision_macro",
            "train_recall_macro",
            "train_auc_ovr_macro",
            "validation_loss",
            "validation_accuracy",
            "validation_macro_f1",
            "validation_precision_macro",
            "validation_recall_macro",
            "validation_auc_ovr_macro",
            "no_improve_count",
            "best_epoch",
        ],
    )
    best_model, _ = load_checkpoint(best_checkpoint, config, map_location=device)
    best_model.to(device)
    _emit(
        progress_callback,
        event="phase_started",
        branch=feature_type,
        phase="final test",
        epoch=best_epoch,
        epochs=config.training.epochs,
        batches=len(test_loader),
        samples=len(test_set),
        message=f"{feature_type.upper()} evaluating the best checkpoint on the untouched test split",
    )
    test_metrics = run_epoch(
        best_model,
        test_loader,
        criterion,
        device,
        progress_callback=progress_callback,
        progress_context={
            "branch": feature_type,
            "phase": "final test",
            "epoch": best_epoch,
            "epochs": config.training.epochs,
        },
    )
    _emit(
        progress_callback,
        event="phase_started",
        branch=feature_type,
        phase="validation export",
        epoch=best_epoch,
        epochs=config.training.epochs,
        batches=len(val_loader),
        samples=len(val_set),
        message=f"{feature_type.upper()} exporting validation probabilities for ensemble selection",
    )
    validation_metrics = run_epoch(
        best_model,
        val_loader,
        criterion,
        device,
        progress_callback=progress_callback,
        progress_context={
            "branch": feature_type,
            "phase": "validation export",
            "epoch": best_epoch,
            "epochs": config.training.epochs,
        },
    )
    report = classification_report(
        test_metrics["targets"],
        test_metrics["predictions"],
        labels=list(range(len(config.class_labels))),
        target_names=list(config.class_labels),
        zero_division=0,
        output_dict=True,
    )
    save_json(run, report, f"reports/{feature_type}/test_classification_report.json")
    metadata_keys = (
        "sample_id",
        "audio_file",
        "source_group",
        "source_file",
        "source_clip_index",
        "severity",
        "snr_db",
        "fault_parameters",
    )
    validation_prediction_path = save_prediction_rows(
        run,
        validation_metrics,
        list(config.class_labels),
        f"reports/{feature_type}/validation_predictions.csv",
        sample_metadata=[
            {
                "dataset_index": int(dataset_index),
                "sample_path": str(dataset.samples[int(dataset_index)][0]),
                **{
                    key: dataset.records[int(dataset_index)].metadata().get(key, "")
                    for key in metadata_keys
                },
            }
            for dataset_index in val_set.indices
        ],
    )
    prediction_path = save_prediction_rows(
        run,
        test_metrics,
        list(config.class_labels),
        f"reports/{feature_type}/test_predictions.csv",
        sample_metadata=[
            {
                "dataset_index": int(dataset_index),
                "sample_path": str(dataset.samples[int(dataset_index)][0]),
                **{
                    key: dataset.records[int(dataset_index)].metadata().get(key, "")
                    for key in metadata_keys
                },
            }
            for dataset_index in test_set.indices
        ],
    )
    summary = {
        "feature_type": feature_type,
        "features_dir": str(features_root),
        "device": str(device),
        "model_name": model_name,
        "trainable_parameters": count_parameters(model),
        "mixed_precision": amp_enabled,
        "augmentation_probability": config.training.augmentation_probability,
        "source_group_split": config.training.source_group_split,
        "dataset_quality_audit": audit,
        "best_checkpoint": str(best_checkpoint),
        "last_checkpoint": str(last_checkpoint),
        "best_epoch": best_epoch,
        "last_epoch": rows[-1]["epoch"] if rows else 0,
        "metrics_csv": str(metric_path),
        "branch_model_dir": str(branch_model_dir),
        "branch_report_dir": str(branch_report_dir),
        "branch_plot_dir": str(branch_plot_dir),
        "persistent_model_dir": str(branch_export_dir),
        "test_loss": test_metrics["loss"],
        "test_accuracy": test_metrics["accuracy"],
        "test_macro_f1": test_metrics["macro_f1"],
        "test_macro_auc": test_metrics["macro_auc"],
        "prediction_csv": str(prediction_path),
        "validation_prediction_csv": str(validation_prediction_path),
        "samples": len(dataset),
        "train_samples": len(train_set),
        "validation_samples": len(val_set),
        "test_samples": len(test_set),
    }
    summary.update(_classification_summary(report, list(config.class_labels)))
    save_json(run, summary, f"reports/{feature_type}/summary.json")
    branch_export_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_checkpoint, branch_export_dir / "best.pt")
    shutil.copy2(last_checkpoint, branch_export_dir / "last.pt")
    shutil.copy2(metric_path, branch_export_dir / "training_metrics.csv")
    _emit(
        progress_callback,
        event="branch_complete",
        branch=feature_type,
        best_epoch=best_epoch,
        test_accuracy=test_metrics["accuracy"],
        test_macro_f1=test_metrics["macro_f1"],
        message=(
            f"{feature_type.upper()} complete | test accuracy {test_metrics['accuracy']:.2%} | "
            f"test macro F1 {test_metrics['macro_f1']:.2%}"
        ),
    )
    return summary


def _align_class_probabilities(
    raw_probabilities: np.ndarray,
    classes: Iterable[int],
    class_count: int,
) -> np.ndarray:
    """Expand estimator probabilities into the configured class order."""
    aligned = np.zeros((raw_probabilities.shape[0], class_count), dtype=np.float64)
    for source_column, class_index in enumerate(classes):
        if 0 <= int(class_index) < class_count:
            aligned[:, int(class_index)] = raw_probabilities[:, source_column]
    row_sums = aligned.sum(axis=1, keepdims=True)
    empty_rows = row_sums[:, 0] <= 0
    if np.any(empty_rows):
        aligned[empty_rows, :] = 1.0 / class_count
        row_sums = aligned.sum(axis=1, keepdims=True)
    return aligned / np.maximum(row_sums, 1e-12)


def _tabular_metrics(
    targets: np.ndarray,
    probability_matrix: np.ndarray,
    class_count: int,
) -> dict[str, Any]:
    predictions = np.argmax(probability_matrix, axis=1)
    per_class_f1 = f1_score(
        targets,
        predictions,
        labels=list(range(class_count)),
        average=None,
        zero_division=0,
    )
    return {
        "loss": float(log_loss(targets, probability_matrix, labels=list(range(class_count)))),
        "accuracy": float(accuracy_score(targets, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(targets, predictions)),
        "macro_f1": float(f1_score(targets, predictions, average="macro", zero_division=0)),
        "lowest_class_f1": float(np.min(per_class_f1)) if len(per_class_f1) else 0.0,
        "macro_precision": float(precision_score(targets, predictions, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(targets, predictions, average="macro", zero_division=0)),
        "macro_auc": safe_macro_auc(targets, probability_matrix, class_count),
        "predictions": predictions.tolist(),
        "targets": targets.astype(int).tolist(),
        "probabilities": probability_matrix.tolist(),
    }


def _feature_selection_score(metrics: dict[str, Any]) -> float:
    """Favor balanced class performance rather than raw accuracy alone."""
    return float(
        0.65 * float(metrics["macro_f1"])
        + 0.20 * float(metrics["balanced_accuracy"])
        + 0.15 * float(metrics["lowest_class_f1"])
    )


def _feature_estimator(
    name: str,
    config: AppConfig,
    steps: int,
    *,
    warm_start: bool = False,
    early_stopping: bool = False,
) -> Any:
    """Build a supported feature classifier with deterministic settings."""
    if name == "hist_gradient_boosting":
        return HistGradientBoostingClassifier(
            learning_rate=0.045,
            max_iter=max(1, int(steps)),
            max_leaf_nodes=config.training.feature_max_leaf_nodes,
            min_samples_leaf=config.training.feature_min_samples_leaf,
            l2_regularization=0.02,
            class_weight="balanced",
            early_stopping=early_stopping,
            validation_fraction=0.12 if early_stopping else None,
            n_iter_no_change=max(5, min(config.training.early_stopping_patience, 25)),
            tol=config.training.min_delta,
            random_state=config.dataset.random_seed,
        )
    common = {
        "n_estimators": max(1, int(steps)),
        "class_weight": "balanced_subsample",
        "max_features": "sqrt",
        "min_samples_leaf": max(2, min(8, config.training.feature_min_samples_leaf // 2)),
        "n_jobs": -1,
        "random_state": config.dataset.random_seed,
        "warm_start": warm_start,
    }
    if name == "extra_trees":
        return ExtraTreesClassifier(**common)
    if name == "random_forest":
        return RandomForestClassifier(**common)
    raise ValueError(f"Unsupported feature classifier: {name}")


def _stratified_tuning_positions(labels: np.ndarray, maximum: int, seed: int) -> np.ndarray:
    """Select a deterministic class-balanced tuning subset without touching validation."""
    if len(labels) <= maximum:
        return np.arange(len(labels), dtype=int)
    rng = np.random.default_rng(seed)
    selected: list[np.ndarray] = []
    classes, counts = np.unique(labels, return_counts=True)
    allocations = np.maximum(1, np.floor(maximum * counts / counts.sum()).astype(int))
    while allocations.sum() > maximum:
        allocations[int(np.argmax(allocations))] -= 1
    for class_index, allocation in zip(classes, allocations):
        positions = np.flatnonzero(labels == class_index)
        selected.append(rng.choice(positions, size=min(int(allocation), len(positions)), replace=False))
    result = np.concatenate(selected)
    rng.shuffle(result)
    return result.astype(int)


def train_feature_classifier(
    run: RunContext,
    config: AppConfig,
    features_root: Path,
    group_split_map: dict[str, str] | None = None,
    progress_callback: ProgressCallback | None = None,
    stop_requested: StopRequested | None = None,
) -> dict[str, Any] | None:
    """Train the enhanced tabular branch with external validation selection."""
    feature_csv = features_root.parents[1] / "metadata" / "audio_features.csv"
    if not feature_csv.exists():
        LOGGER.warning("No audio_features.csv found; skipping tabular feature classifier.")
        return None
    frame = pd.read_csv(feature_csv)
    if frame.empty:
        LOGGER.warning("audio_features.csv is empty; skipping tabular feature classifier.")
        return None
    label_to_index = {label: index for index, label in enumerate(config.class_labels)}
    frame = frame[frame["class_name"].isin(label_to_index)]
    if frame["class_name"].nunique() < 2:
        LOGGER.warning("Need at least two classes for feature classifier; skipping.")
        return None
    missing_features = [name for name in ADVANCED_HANDCRAFTED_FEATURES if name not in frame.columns]
    if missing_features and not config.training.enrich_legacy_features:
        LOGGER.warning(
            "Processed dataset contains %d/%d enhanced feature columns. "
            "Training will use the available columns without reprocessing audio.",
            len(ADVANCED_HANDCRAFTED_FEATURES) - len(missing_features),
            len(ADVANCED_HANDCRAFTED_FEATURES),
        )
        missing_features = []
    if missing_features:
        LOGGER.info("Enriching legacy feature data with %d advanced measurements.", len(missing_features))
        enriched_rows: list[dict[str, float]] = []
        for position, (_, source_row) in enumerate(frame.iterrows(), start=1):
            if stop_requested is not None and stop_requested():
                raise RuntimeError("Training was cancelled by the user.")
            audio_path = Path(str(source_row.get("audio_file", "")))
            if audio_path.exists():
                try:
                    enriched_rows.append(extract_enhanced_audio_feature_vector(audio_path, config))
                except Exception as exc:
                    LOGGER.warning("Could not enrich %s: %s", audio_path, exc)
                    enriched_rows.append({})
            else:
                enriched_rows.append({})
            if position % 25 == 0 or position == len(frame):
                _emit(
                    progress_callback,
                    event="feature_enrichment",
                    branch="audio_features",
                    current=position,
                    total=len(frame),
                    message=f"Computing enhanced acoustic features {position:,}/{len(frame):,}",
                )
        for name in missing_features:
            frame[name] = [values.get(name, np.nan) for values in enriched_rows]
        save_csv(
            run,
            frame.to_dict(orient="records"),
            "metadata/enhanced_audio_features.csv",
            fieldnames=list(frame.columns),
        )

    feature_names = [name for name in ADVANCED_HANDCRAFTED_FEATURES if name in frame.columns]
    if not feature_names:
        raise ValueError("No recognized handcrafted feature columns were found.")
    x = frame[feature_names].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    y = frame["class_name"].map(label_to_index).astype(int).to_numpy()
    if "source_group" not in frame:
        frame["source_group"] = [
            hashlib.sha1(
                (_path_key(row.get("source_file")) if str(row.get("source_file", "")).strip() else _infer_source_token(row.get("audio_file", ""))).encode("utf-8")
            ).hexdigest()[:16]
            for _, row in frame.iterrows()
        ]
    if "sample_id" not in frame:
        frame["sample_id"] = ""
    for frame_index, source_row in frame.iterrows():
        if not str(source_row.get("sample_id", "")).strip():
            token = (
                f"{source_row.get('source_group', '')}|{source_row.get('class_name', '')}|"
                f"{Path(str(source_row.get('audio_file', ''))).name}"
            )
            frame.at[frame_index, "sample_id"] = hashlib.sha1(token.encode("utf-8")).hexdigest()[:20]
    groups = frame["source_group"].astype(str).tolist()
    if group_split_map is None:
        train_idx, val_idx, test_idx = split_indices(y.tolist(), config, groups)
    else:
        split_indices_by_name = {"train": [], "validation": [], "test": []}
        for index, group in enumerate(groups):
            split_name = group_split_map.get(group)
            if split_name not in split_indices_by_name:
                raise ValueError(f"No shared split assignment exists for feature row source group {group}.")
            split_indices_by_name[split_name].append(index)
        train_idx = split_indices_by_name["train"]
        val_idx = split_indices_by_name["validation"]
        test_idx = split_indices_by_name["test"]
    split_lookup = {"train": train_idx, "validation": val_idx, "test": test_idx}
    split_rows: list[dict[str, Any]] = []
    for split_name, indices in split_lookup.items():
        for dataset_index in indices:
            source_row = frame.iloc[int(dataset_index)]
            split_rows.append(
                {
                    "branch": "audio_features",
                    "split": split_name,
                    "dataset_index": int(dataset_index),
                    "sample_id": str(source_row.get("sample_id", "")),
                    "class_name": str(source_row["class_name"]),
                    "source_group": str(source_row.get("source_group", "")),
                    "source_file": str(source_row.get("source_file", "")),
                    "source_clip_index": str(source_row.get("source_clip_index", "")),
                    "severity": str(source_row.get("severity", "")),
                    "sample_path": str(source_row.get("stft_image_file", "")),
                    "audio_file": str(source_row.get("audio_file", "")),
                }
            )
    save_split_assignments(run, "reports/audio_features/split_assignments.csv", split_rows)
    branch_model_dir = run.models_dir / "audio_features"
    branch_report_dir = run.reports_dir / "audio_features"
    branch_plot_dir = run.plots_dir / "audio_features"
    branch_export_dir = config.project_root / "data" / "models" / run.root.name / "audio_features"
    preprocessor = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("variance", VarianceThreshold()),
        ]
    )
    x_train = preprocessor.fit_transform(x[train_idx])
    x_val = preprocessor.transform(x[val_idx])
    class_count = len(config.class_labels)
    tune_positions = _stratified_tuning_positions(
        y[train_idx],
        maximum=50_000,
        seed=config.dataset.random_seed,
    )
    x_tune = x_train[tune_positions]
    y_tune = y[train_idx][tune_positions]
    requested_classifier = config.training.feature_classifier
    candidate_names = (
        ["hist_gradient_boosting", "extra_trees", "random_forest"]
        if requested_classifier == "auto"
        else [requested_classifier]
    )
    candidate_results: list[dict[str, Any]] = []
    all_candidate_rows: list[dict[str, Any]] = []

    for candidate_name in candidate_names:
        if stop_requested is not None and stop_requested():
            raise RuntimeError("Training was cancelled by the user.")
        _emit(
            progress_callback,
            event="candidate_started",
            branch="audio_features",
            candidate=candidate_name,
            samples=len(tune_positions),
            message=f"Validating feature classifier candidate: {candidate_name.replace('_', ' ')}",
        )
        candidate_rows: list[dict[str, Any]] = []
        best_score = -math.inf
        best_step = 0
        best_metrics: dict[str, Any] = {}
        best_val_probabilities: np.ndarray | None = None
        stale_iterations = 0

        def record_iteration(
            step: int,
            total_steps: int,
            estimator: Any,
            train_raw: np.ndarray,
            validation_raw: np.ndarray,
            learning_rate: float,
        ) -> None:
            nonlocal best_score, best_step, best_metrics, best_val_probabilities, stale_iterations
            train_probabilities = _align_class_probabilities(train_raw, estimator.classes_, class_count)
            validation_probabilities = _align_class_probabilities(validation_raw, estimator.classes_, class_count)
            train_metrics = _tabular_metrics(y_tune, train_probabilities, class_count)
            validation_metrics = _tabular_metrics(y[val_idx], validation_probabilities, class_count)
            selection_score = _feature_selection_score(validation_metrics)
            if selection_score > best_score + config.training.min_delta:
                best_score = selection_score
                best_step = step
                best_metrics = validation_metrics
                best_val_probabilities = validation_probabilities.copy()
                stale_iterations = 0
            else:
                stale_iterations += 1
            row = {
                "feature_type": "audio_features",
                "candidate": candidate_name,
                "epoch": step,
                "learning_rate": learning_rate,
                "train_loss": train_metrics["loss"],
                "train_accuracy": train_metrics["accuracy"],
                "train_macro_f1": train_metrics["macro_f1"],
                "train_precision_macro": train_metrics["macro_precision"],
                "train_recall_macro": train_metrics["macro_recall"],
                "train_auc_ovr_macro": train_metrics["macro_auc"],
                "validation_loss": validation_metrics["loss"],
                "validation_accuracy": validation_metrics["accuracy"],
                "validation_balanced_accuracy": validation_metrics["balanced_accuracy"],
                "validation_macro_f1": validation_metrics["macro_f1"],
                "validation_lowest_class_f1": validation_metrics["lowest_class_f1"],
                "validation_precision_macro": validation_metrics["macro_precision"],
                "validation_recall_macro": validation_metrics["macro_recall"],
                "validation_auc_ovr_macro": validation_metrics["macro_auc"],
                "selection_score": selection_score,
                "no_improve_count": stale_iterations,
                "best_epoch": best_step,
            }
            candidate_rows.append(row)
            all_candidate_rows.append(row)
            _emit(
                progress_callback,
                event="iteration_complete",
                branch="audio_features",
                candidate=candidate_name,
                iteration=step,
                iterations=total_steps,
                best_iteration=best_step,
                train_loss=train_metrics["loss"],
                train_accuracy=train_metrics["accuracy"],
                validation_loss=validation_metrics["loss"],
                validation_accuracy=validation_metrics["accuracy"],
                validation_macro_f1=validation_metrics["macro_f1"],
                learning_rate=learning_rate,
                message=(
                    f"{candidate_name.replace('_', ' ').title()} step {step}/{total_steps} | "
                    f"val F1 {validation_metrics['macro_f1']:.2%} | "
                    f"lowest class F1 {validation_metrics['lowest_class_f1']:.2%}"
                ),
            )

        if candidate_name == "hist_gradient_boosting":
            candidate_model = _feature_estimator(
                candidate_name,
                config,
                config.training.epochs,
                early_stopping=True,
            )
            candidate_model.fit(x_tune, y_tune)
            if stop_requested is not None and stop_requested():
                raise RuntimeError("Training was cancelled by the user.")
            fitted_steps = int(getattr(candidate_model, "n_iter_", config.training.epochs))
            train_generator = candidate_model.staged_predict_proba(x_tune)
            validation_generator = candidate_model.staged_predict_proba(x_val)
            for step, (train_raw, validation_raw) in enumerate(
                zip(train_generator, validation_generator),
                start=1,
            ):
                record_iteration(
                    step,
                    fitted_steps,
                    candidate_model,
                    train_raw,
                    validation_raw,
                    float(candidate_model.learning_rate),
                )
        else:
            maximum_trees = max(25, int(config.training.feature_tree_estimators))
            checkpoints = sorted(
                {
                    min(maximum_trees, 25),
                    min(maximum_trees, 50),
                    min(maximum_trees, 100),
                    min(maximum_trees, 200),
                    maximum_trees,
                }
            )
            candidate_model = _feature_estimator(
                candidate_name,
                config,
                checkpoints[0],
                warm_start=True,
            )
            class_counts = np.bincount(y_tune, minlength=class_count).astype(np.float64)
            class_weights = np.ones(class_count, dtype=np.float64)
            present = class_counts > 0
            class_weights[present] = len(y_tune) / (float(np.sum(present)) * class_counts[present])
            sample_weights = class_weights[y_tune]
            candidate_model.set_params(class_weight=None)
            for step in checkpoints:
                if stop_requested is not None and stop_requested():
                    raise RuntimeError("Training was cancelled by the user.")
                candidate_model.n_estimators = step
                candidate_model.fit(x_tune, y_tune, sample_weight=sample_weights)
                record_iteration(
                    step,
                    maximum_trees,
                    candidate_model,
                    candidate_model.predict_proba(x_tune),
                    candidate_model.predict_proba(x_val),
                    0.0,
                )
        if best_val_probabilities is None or not candidate_rows:
            raise RuntimeError(f"Feature candidate {candidate_name} produced no validation predictions.")
        candidate_results.append(
            {
                "candidate": candidate_name,
                "best_step": int(best_step),
                "last_step": int(candidate_rows[-1]["epoch"]),
                "selection_score": float(best_score),
                "validation_accuracy": float(best_metrics["accuracy"]),
                "validation_balanced_accuracy": float(best_metrics["balanced_accuracy"]),
                "validation_macro_f1": float(best_metrics["macro_f1"]),
                "validation_lowest_class_f1": float(best_metrics["lowest_class_f1"]),
                "rows": candidate_rows,
                "validation_probabilities": best_val_probabilities,
            }
        )

    selected_candidate = max(
        candidate_results,
        key=lambda item: (
            item["selection_score"],
            item["validation_macro_f1"],
            item["validation_lowest_class_f1"],
        ),
    )
    selected_name = str(selected_candidate["candidate"])
    best_iteration = int(selected_candidate["best_step"])
    last_iteration = int(selected_candidate["last_step"])
    rows = list(selected_candidate["rows"])
    validation_probabilities = np.asarray(selected_candidate["validation_probabilities"], dtype=np.float64)
    comparison_rows = [
        {key: value for key, value in candidate.items() if key not in {"rows", "validation_probabilities"}}
        | {"selected": candidate is selected_candidate}
        for candidate in candidate_results
    ]
    candidate_comparison_path = save_csv(
        run,
        comparison_rows,
        "reports/audio_features/candidate_comparison.csv",
    )
    save_csv(
        run,
        all_candidate_rows,
        "reports/audio_features/candidate_history.csv",
    )
    metric_fields = [
        "feature_type",
        "candidate",
        "epoch",
        "learning_rate",
        "train_loss",
        "train_accuracy",
        "train_macro_f1",
        "train_precision_macro",
        "train_recall_macro",
        "train_auc_ovr_macro",
        "validation_loss",
        "validation_accuracy",
        "validation_balanced_accuracy",
        "validation_macro_f1",
        "validation_lowest_class_f1",
        "validation_precision_macro",
        "validation_recall_macro",
        "validation_auc_ovr_macro",
        "selection_score",
        "no_improve_count",
        "best_epoch",
    ]
    metric_path = save_csv(
        run,
        rows,
        "reports/audio_features/training_metrics.csv",
        fieldnames=metric_fields,
    )
    _emit(
        progress_callback,
        event="candidate_selected",
        branch="audio_features",
        candidate=selected_name,
        best_iteration=best_iteration,
        validation_macro_f1=selected_candidate["validation_macro_f1"],
        message=(
            f"Selected {selected_name.replace('_', ' ')} | validation macro F1 "
            f"{selected_candidate['validation_macro_f1']:.2%}"
        ),
    )

    final_preprocessor = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("variance", VarianceThreshold()),
        ]
    )
    x_final_train = final_preprocessor.fit_transform(x[train_idx])
    x_final_validation = final_preprocessor.transform(x[val_idx])
    best_base_classifier = _feature_estimator(selected_name, config, best_iteration)
    best_base_classifier.fit(x_final_train, y[train_idx])
    validation_counts = np.bincount(y[val_idx], minlength=class_count)
    can_calibrate = bool(
        config.training.calibrate_probabilities
        and np.all(validation_counts[validation_counts > 0] >= 2)
        and np.sum(validation_counts > 0) >= 2
    )

    def calibrate_fitted(estimator: Any) -> Any:
        if not can_calibrate:
            return estimator
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="The `cv='prefit'` option is deprecated")
            calibrated = CalibratedClassifierCV(
                estimator=estimator,
                method="sigmoid",
                cv="prefit",
            )
            calibrated.fit(x_final_validation, y[val_idx])
        return calibrated

    final_classifier = calibrate_fitted(best_base_classifier)
    pipeline = Pipeline(
        [
            ("impute", final_preprocessor.named_steps["impute"]),
            ("variance", final_preprocessor.named_steps["variance"]),
            ("classifier", final_classifier),
        ]
    )
    if last_iteration == best_iteration:
        last_pipeline = pipeline
    else:
        last_base_classifier = _feature_estimator(selected_name, config, last_iteration)
        last_base_classifier.fit(x_final_train, y[train_idx])
        last_classifier = calibrate_fitted(last_base_classifier)
        last_pipeline = Pipeline(
            [
                ("impute", final_preprocessor.named_steps["impute"]),
                ("variance", final_preprocessor.named_steps["variance"]),
                ("classifier", last_classifier),
            ]
        )
    test_probabilities = _align_class_probabilities(
        pipeline.predict_proba(x[test_idx]),
        pipeline.classes_,
        class_count,
    )
    test_metrics = _tabular_metrics(y[test_idx], test_probabilities, class_count)
    predictions = np.array(test_metrics["predictions"], dtype=int)
    accuracy = accuracy_score(y[test_idx], predictions)
    macro_f1 = f1_score(y[test_idx], predictions, average="macro", zero_division=0)
    report = classification_report(
        y[test_idx],
        predictions,
        labels=list(range(len(config.class_labels))),
        target_names=list(config.class_labels),
        zero_division=0,
        output_dict=True,
    )
    classifier_path = branch_model_dir / "best.joblib"
    last_classifier_path = branch_model_dir / "last.joblib"
    classifier_path.parent.mkdir(parents=True, exist_ok=True)
    model_type = f"calibrated_{selected_name}" if can_calibrate else selected_name
    best_metric_row = next(
        (row for row in rows if int(row.get("epoch", 0)) == best_iteration),
        rows[-1] if rows else {},
    )
    bundle_common = {
        "class_labels": list(config.class_labels),
        "feature_names": list(feature_names),
        "label_to_index": label_to_index,
        "model_type": model_type,
        "training_config": {
            "requested_classifier": requested_classifier,
            "selected_classifier": selected_name,
            "selected_iteration": best_iteration,
            "last_iteration": last_iteration,
            "candidate_tuning_samples": int(len(tune_positions)),
            "learning_rate": 0.045 if selected_name == "hist_gradient_boosting" else 0.0,
            "max_leaf_nodes": config.training.feature_max_leaf_nodes,
            "min_samples_leaf": config.training.feature_min_samples_leaf,
            "tree_estimators": config.training.feature_tree_estimators,
            "calibrated": can_calibrate,
            "calibration_method": "validation_holdout_sigmoid" if can_calibrate else "none",
        },
    }
    joblib.dump(
        {
            **bundle_common,
            "pipeline": pipeline,
            "metrics": best_metric_row,
            "checkpoint_role": "validation_selected_best",
        },
        classifier_path,
    )
    joblib.dump(
        {
            **bundle_common,
            "pipeline": last_pipeline,
            "metrics": rows[-1] if rows else {},
            "checkpoint_role": "last_fitted_iteration",
        },
        last_classifier_path,
    )
    save_json(run, report, "reports/audio_features/classification_report.json")
    validation_metrics = _tabular_metrics(y[val_idx], validation_probabilities, class_count)
    metadata_fields = (
        "sample_id",
        "audio_file",
        "source_group",
        "source_file",
        "source_clip_index",
        "severity",
        "snr_db",
        "fault_parameters",
    )
    validation_prediction_path = save_prediction_rows(
        run,
        validation_metrics,
        list(config.class_labels),
        "reports/audio_features/validation_predictions.csv",
        sample_metadata=[
            {
                "dataset_index": int(dataset_index),
                "sample_path": str(frame.iloc[int(dataset_index)].get("stft_image_file", "")),
                **{
                    key: str(frame.iloc[int(dataset_index)].get(key, ""))
                    for key in metadata_fields
                },
            }
            for dataset_index in val_idx
        ],
    )
    prediction_path = save_prediction_rows(
        run,
        test_metrics,
        list(config.class_labels),
        "reports/audio_features/test_predictions.csv",
        sample_metadata=[
            {
                "dataset_index": int(dataset_index),
                "sample_path": str(frame.iloc[int(dataset_index)].get("stft_image_file", "")),
                **{
                    key: str(frame.iloc[int(dataset_index)].get(key, ""))
                    for key in metadata_fields
                },
            }
            for dataset_index in test_idx
        ],
    )
    summary = {
        "model_path": str(classifier_path),
        "last_model_path": str(last_classifier_path),
        "feature_csv": str(feature_csv),
        "metrics_csv": str(metric_path),
        "branch_model_dir": str(branch_model_dir),
        "branch_report_dir": str(branch_report_dir),
        "branch_plot_dir": str(branch_plot_dir),
        "persistent_model_dir": str(branch_export_dir),
        "model_type": bundle_common["model_type"],
        "requested_classifier": requested_classifier,
        "selected_classifier": selected_name,
        "candidate_comparison_csv": str(candidate_comparison_path),
        "candidate_tuning_samples": int(len(tune_positions)),
        "feature_count": len(feature_names),
        "feature_names": list(feature_names),
        "probability_calibrated": can_calibrate,
        "source_group_split": config.training.source_group_split,
        "best_iteration": best_iteration,
        "last_iteration": last_iteration,
        "test_accuracy": float(accuracy),
        "test_macro_f1": float(macro_f1),
        "test_macro_auc": test_metrics["macro_auc"],
        "prediction_csv": str(prediction_path),
        "validation_prediction_csv": str(validation_prediction_path),
        "samples": int(len(frame)),
        "train_samples": len(train_idx),
        "validation_samples": len(val_idx),
        "test_samples": len(test_idx),
    }
    summary.update(_classification_summary(report, list(config.class_labels)))
    save_json(run, summary, "reports/audio_features/summary.json")
    branch_export_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(classifier_path, branch_export_dir / "best.joblib")
    shutil.copy2(last_classifier_path, branch_export_dir / "last.joblib")
    shutil.copy2(metric_path, branch_export_dir / "training_metrics.csv")
    _emit(
        progress_callback,
        event="branch_complete",
        branch="audio_features",
        best_iteration=best_iteration,
        test_accuracy=float(accuracy),
        test_macro_f1=float(macro_f1),
        message=(
            f"Enhanced feature model complete | test accuracy {accuracy:.2%} | "
            f"test macro F1 {macro_f1:.2%}"
        ),
    )
    return summary


def _aligned_prediction_frame(
    branch_summaries: list[tuple[str, dict[str, Any]]],
    labels: list[str],
    prediction_key: str,
) -> tuple[pd.DataFrame, list[str]]:
    """Align branch probability rows by immutable sample id."""
    merged: pd.DataFrame | None = None
    branch_keys: list[str] = []
    for branch_key, summary in branch_summaries:
        path_text = str(summary.get(prediction_key, ""))
        if not path_text or not Path(path_text).exists():
            continue
        frame = pd.read_csv(path_text).fillna("")
        if frame.empty:
            continue
        if "sample_id" not in frame or frame["sample_id"].astype(str).str.len().eq(0).all():
            frame["sample_id"] = [
                hashlib.sha1(
                    f"{row.get('source_group', '')}|{row.get('actual_label', '')}|{Path(str(row.get('audio_file', ''))).name}".encode("utf-8")
                ).hexdigest()[:20]
                for _, row in frame.iterrows()
            ]
        keep = ["sample_id", "actual_label", *[f"probability_{label}" for label in labels]]
        if merged is None:
            for optional in ("source_group", "source_file", "audio_file", "severity", "snr_db"):
                if optional in frame:
                    keep.append(optional)
        selected = frame[keep].drop_duplicates(["sample_id", "actual_label"]).copy()
        selected = selected.rename(
            columns={f"probability_{label}": f"{branch_key}__{label}" for label in labels}
        )
        merged = selected if merged is None else merged.merge(selected, on=["sample_id", "actual_label"], how="inner")
        branch_keys.append(branch_key)
    return (merged if merged is not None else pd.DataFrame()), branch_keys


def _normalize_probability_rows(probabilities: np.ndarray) -> np.ndarray:
    """Return finite non-negative probabilities whose rows sum exactly to one."""
    normalized = np.nan_to_num(
        np.asarray(probabilities, dtype=np.float64),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    normalized = np.clip(normalized, 0.0, None)
    row_sums = normalized.sum(axis=1, keepdims=True)
    empty = row_sums[:, 0] <= 0.0
    if np.any(empty):
        normalized[empty, :] = 1.0 / max(normalized.shape[1], 1)
        row_sums = normalized.sum(axis=1, keepdims=True)
    return normalized / row_sums


def _fusion_feature_matrix(
    frame: pd.DataFrame,
    labels: list[str],
    branch_keys: list[str],
    weights: list[float],
) -> tuple[np.ndarray, np.ndarray]:
    member_vectors = [
        _normalize_probability_rows(
            frame[[f"{branch_key}__{label}" for label in labels]].to_numpy(dtype=np.float64)
        )
        for branch_key in branch_keys
    ]
    normalized = np.asarray(weights[: len(member_vectors)], dtype=np.float64)
    normalized = normalized / max(float(normalized.sum()), 1e-12)
    combined = _normalize_probability_rows(
        np.average(np.stack(member_vectors, axis=0), axis=0, weights=normalized)
    )
    blocks = [*member_vectors, combined]
    columns = [*blocks]
    for probabilities in blocks:
        sorted_probabilities = np.sort(probabilities, axis=1)
        maximum = sorted_probabilities[:, -1]
        margin = sorted_probabilities[:, -1] - sorted_probabilities[:, -2]
        entropy = -np.sum(probabilities * np.log(np.maximum(probabilities, 1e-8)), axis=1)
        clipping_minus_healthy = probabilities[:, 2] - probabilities[:, 0]
        columns.extend(
            [
                maximum[:, None],
                margin[:, None],
                entropy[:, None],
                clipping_minus_healthy[:, None],
            ]
        )
    return np.hstack(columns).astype(np.float32), combined


def _configured_branch_weights(config: AppConfig, branch_keys: list[str]) -> list[float]:
    configured = {
        "stft": config.training.stft_weight,
        "mel": config.training.mel_weight,
        "audio_features": config.training.feature_weight,
    }
    values = np.asarray([configured.get(key, 1.0) for key in branch_keys], dtype=np.float64)
    values /= max(float(values.sum()), 1e-12)
    return values.tolist()


def _evaluation_contract(config: AppConfig) -> dict[str, Any]:
    """Persist the exact deterministic split policy used to produce test metrics."""
    return {
        "random_seed": int(config.dataset.random_seed),
        "train_split": float(config.training.train_split),
        "validation_split": float(config.training.validation_split),
        "test_split": float(config.training.test_split),
        "source_group_split": bool(config.training.source_group_split),
        "group_split_candidates": int(config.training.group_split_candidates),
    }


def _config_from_evaluation_contract(config: AppConfig, contract: dict[str, Any] | None) -> AppConfig:
    """Restore a packaged split contract while retaining runtime-only settings."""
    if not contract:
        return config
    training = replace(
        config.training,
        train_split=float(contract.get("train_split", config.training.train_split)),
        validation_split=float(contract.get("validation_split", config.training.validation_split)),
        test_split=float(contract.get("test_split", config.training.test_split)),
        source_group_split=bool(contract.get("source_group_split", config.training.source_group_split)),
        group_split_candidates=int(
            contract.get("group_split_candidates", config.training.group_split_candidates)
        ),
    )
    dataset = replace(
        config.dataset,
        random_seed=int(contract.get("random_seed", config.dataset.random_seed)),
    )
    return replace(config, training=training, dataset=dataset)


def _checkpoint_evaluation_contract(checkpoint: dict[str, Any]) -> dict[str, Any]:
    saved = checkpoint.get("config") or {}
    training = saved.get("training") or {}
    dataset = saved.get("dataset") or {}
    return {
        "random_seed": dataset.get("random_seed", 42),
        "train_split": training.get("train_split", 0.70),
        "validation_split": training.get("validation_split", 0.15),
        "test_split": training.get("test_split", 0.15),
        "source_group_split": training.get("source_group_split", True),
        "group_split_candidates": training.get("group_split_candidates", 24),
    }


def select_ensemble_weights(
    run: RunContext,
    config: AppConfig,
    branch_summaries: list[tuple[str, dict[str, Any]]],
    progress_callback: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Select branch weights on validation predictions without consulting the test set."""
    labels = list(config.class_labels)
    validation, branch_keys = _aligned_prediction_frame(
        branch_summaries,
        labels,
        "validation_prediction_csv",
    )
    configured = _configured_branch_weights(config, branch_keys)
    if validation.empty or len(branch_keys) < 2:
        summary = {
            "method": "configured_fallback",
            "branch_order": branch_keys,
            "configured_weights": configured,
            "selected_weights": configured,
            "reason": "At least two aligned validation branches are required for weight optimization.",
        }
        save_json(run, summary, "reports/ensemble/weight_selection.json")
        return summary

    targets = validation["actual_label"].map({label: index for index, label in enumerate(labels)}).to_numpy(dtype=int)
    branch_vectors = [
        _normalize_probability_rows(
            validation[[f"{branch_key}__{label}" for label in labels]].to_numpy(dtype=np.float64)
        )
        for branch_key in branch_keys
    ]

    def combine(weights: np.ndarray) -> np.ndarray:
        normalized = np.asarray(weights, dtype=np.float64)
        normalized /= max(float(normalized.sum()), 1e-12)
        return _normalize_probability_rows(
            np.average(np.stack(branch_vectors, axis=0), axis=0, weights=normalized)
        )

    def metrics(weights: np.ndarray) -> dict[str, float]:
        probabilities = combine(weights)
        predictions = np.argmax(probabilities, axis=1)
        return {
            "log_loss": float(log_loss(targets, probabilities, labels=list(range(len(labels))))),
            "accuracy": float(accuracy_score(targets, predictions)),
            "macro_f1": float(
                f1_score(
                    targets,
                    predictions,
                    labels=list(range(len(labels))),
                    average="macro",
                    zero_division=0,
                )
            ),
            "balanced_accuracy": float(balanced_accuracy_score(targets, predictions)),
        }

    initial = np.asarray(configured, dtype=np.float64)
    minimum_weight = 0.02 if len(branch_keys) * 0.02 < 1.0 else 0.0
    result = minimize(
        lambda values: metrics(np.asarray(values))["log_loss"],
        initial,
        method="SLSQP",
        bounds=[(minimum_weight, 1.0) for _ in branch_keys],
        constraints={"type": "eq", "fun": lambda values: float(np.sum(values) - 1.0)},
        options={"maxiter": 200, "ftol": 1e-10},
    )
    candidate = np.asarray(result.x if result.success else initial, dtype=np.float64)
    candidate /= max(float(candidate.sum()), 1e-12)
    configured_metrics = metrics(initial)
    candidate_metrics = metrics(candidate)
    improves_f1 = candidate_metrics["macro_f1"] > configured_metrics["macro_f1"] + 1e-6
    preserves_f1 = candidate_metrics["macro_f1"] >= configured_metrics["macro_f1"] - 0.002
    improves_loss = candidate_metrics["log_loss"] < configured_metrics["log_loss"] - 1e-6
    use_optimized = bool(result.success and preserves_f1 and (improves_f1 or improves_loss))
    selected = candidate if use_optimized else initial
    summary = {
        "method": "validation_optimized" if use_optimized else "configured_retained",
        "optimizer_success": bool(result.success),
        "optimizer_message": str(result.message),
        "validation_samples": int(len(validation)),
        "branch_order": branch_keys,
        "configured_weights": configured,
        "optimized_weights": candidate.tolist(),
        "selected_weights": selected.tolist(),
        "configured_validation_metrics": configured_metrics,
        "optimized_validation_metrics": candidate_metrics,
        "selection_guard": "Optimized weights must preserve macro F1 within 0.2 percentage points.",
    }
    save_json(run, summary, "reports/ensemble/weight_selection.json")
    _emit(
        progress_callback,
        event="ensemble_weights_selected",
        weights={key: float(value) for key, value in zip(branch_keys, selected)},
        message=(
            f"Ensemble weights selected on validation data: "
            + ", ".join(f"{key} {value:.1%}" for key, value in zip(branch_keys, selected))
        ),
    )
    return summary


def train_healthy_clipping_cascade(
    run: RunContext,
    config: AppConfig,
    branch_summaries: list[tuple[str, dict[str, Any]]],
    ensemble_weights: dict[str, float] | None = None,
    progress_callback: ProgressCallback | None = None,
) -> dict[str, Any] | None:
    """Train a leakage-safe binary gate from validation branch outputs."""
    if not config.training.train_healthy_clipping_cascade or len(branch_summaries) < 2:
        return None
    labels = list(config.class_labels)
    validation, validation_keys = _aligned_prediction_frame(
        branch_summaries,
        labels,
        "validation_prediction_csv",
    )
    test, test_keys = _aligned_prediction_frame(branch_summaries, labels, "prediction_csv")
    if validation.empty or test.empty or validation_keys != test_keys:
        LOGGER.warning("Cascade skipped because branch predictions could not be aligned.")
        return None
    configured_weights = ensemble_weights or {
        "stft": config.training.stft_weight,
        "mel": config.training.mel_weight,
        "audio_features": config.training.feature_weight,
    }
    weights = [configured_weights.get(key, 1.0) for key in validation_keys]
    x_validation, validation_combined = _fusion_feature_matrix(validation, labels, validation_keys, weights)
    x_test, test_combined = _fusion_feature_matrix(test, labels, test_keys, weights)
    focus_mask = validation["actual_label"].isin(["healthy", "clipping"]).to_numpy()
    focus_targets = validation.loc[focus_mask, "actual_label"].map({"healthy": 0, "clipping": 1}).to_numpy(dtype=int)
    if focus_mask.sum() < 20 or np.unique(focus_targets).size < 2:
        LOGGER.warning("Cascade skipped because validation has too few healthy/clipping samples.")
        return None
    def create_cascade_model() -> Pipeline:
        return Pipeline(
            [
                ("scale", StandardScaler()),
                (
                    "classifier",
                    LogisticRegression(
                        C=0.75,
                        class_weight="balanced",
                        max_iter=2500,
                        random_state=config.dataset.random_seed,
                    ),
                ),
            ]
        )

    focus_positions = np.flatnonzero(focus_mask)
    focus_validation = validation.loc[focus_mask].reset_index(drop=True)
    local_indices = np.arange(len(focus_targets))
    source_groups = (
        focus_validation["source_group"].astype(str).to_numpy()
        if "source_group" in focus_validation
        else np.asarray([f"sample_{index}" for index in local_indices])
    )
    if np.unique(source_groups).size >= 3:
        fit_indices, selection_indices = _best_group_holdout(
            local_indices,
            focus_targets,
            source_groups,
            target_fraction=0.25,
            config=config,
            seed_offset=91,
        )
    else:
        fit_indices, selection_indices = train_test_split(
            local_indices,
            test_size=0.25,
            random_state=config.dataset.random_seed,
            stratify=focus_targets,
        )
    if np.unique(focus_targets[fit_indices]).size < 2 or np.unique(focus_targets[selection_indices]).size < 2:
        LOGGER.warning("Cascade skipped because its validation holdout does not contain both focus classes.")
        return None

    candidate_model = create_cascade_model()
    candidate_model.fit(x_validation[focus_positions[fit_indices]], focus_targets[fit_indices])
    selection_rows = focus_positions[selection_indices]
    selection_actual = validation.iloc[selection_rows]["actual_label"].astype(str).to_numpy()
    selection_base_indices = np.argmax(validation_combined[selection_rows], axis=1)
    selection_cascade_indices = selection_base_indices.copy()
    selection_apply = np.isin(selection_base_indices, [labels.index("healthy"), labels.index("clipping")])
    if np.any(selection_apply):
        binary = candidate_model.predict(x_validation[selection_rows][selection_apply])
        selection_cascade_indices[selection_apply] = np.where(
            binary == 0,
            labels.index("healthy"),
            labels.index("clipping"),
        )
    selection_base = np.asarray([labels[index] for index in selection_base_indices])
    selection_cascade = np.asarray([labels[index] for index in selection_cascade_indices])
    selection_base_accuracy = float(accuracy_score(selection_actual, selection_base))
    selection_cascade_accuracy = float(accuracy_score(selection_actual, selection_cascade))
    selection_base_f1 = float(
        f1_score(selection_actual, selection_base, labels=["healthy", "clipping"], average="macro", zero_division=0)
    )
    selection_cascade_f1 = float(
        f1_score(selection_actual, selection_cascade, labels=["healthy", "clipping"], average="macro", zero_division=0)
    )
    retained = bool(
        selection_cascade_f1 >= selection_base_f1
        and selection_cascade_accuracy >= selection_base_accuracy - 0.002
    )
    model = create_cascade_model() if retained else candidate_model
    if retained:
        model.fit(x_validation[focus_mask], focus_targets)

    actual = test["actual_label"].astype(str).to_numpy()
    base_indices = np.argmax(test_combined, axis=1)
    cascaded_indices = base_indices.copy()
    apply_mask = np.isin(base_indices, [0, 2])
    if np.any(apply_mask):
        binary = model.predict(x_test[apply_mask])
        cascaded_indices[apply_mask] = np.where(binary == 0, 0, 2)
    base_predictions = np.asarray([labels[index] for index in base_indices])
    cascade_predictions = np.asarray([labels[index] for index in cascaded_indices])
    base_accuracy = float(accuracy_score(actual, base_predictions))
    cascade_accuracy = float(accuracy_score(actual, cascade_predictions))
    base_macro_f1 = float(f1_score(actual, base_predictions, labels=labels, average="macro", zero_division=0))
    cascade_macro_f1 = float(f1_score(actual, cascade_predictions, labels=labels, average="macro", zero_division=0))
    test_focus = np.isin(actual, ["healthy", "clipping"])
    base_focus_f1 = float(f1_score(actual[test_focus], base_predictions[test_focus], labels=["healthy", "clipping"], average="macro", zero_division=0))
    cascade_focus_f1 = float(f1_score(actual[test_focus], cascade_predictions[test_focus], labels=["healthy", "clipping"], average="macro", zero_division=0))
    summary = {
        "retained": retained,
        "retained_on": "source_isolated_validation_holdout",
        "validation_samples": int(focus_mask.sum()),
        "validation_fit_samples": int(len(fit_indices)),
        "validation_selection_samples": int(len(selection_indices)),
        "validation_fit_source_groups": int(len(set(source_groups[fit_indices]))),
        "validation_selection_source_groups": int(len(set(source_groups[selection_indices]))),
        "selection_base_accuracy": selection_base_accuracy,
        "selection_cascaded_accuracy": selection_cascade_accuracy,
        "selection_accuracy_gain": selection_cascade_accuracy - selection_base_accuracy,
        "selection_base_healthy_clipping_f1": selection_base_f1,
        "selection_cascaded_healthy_clipping_f1": selection_cascade_f1,
        "selection_healthy_clipping_f1_gain": selection_cascade_f1 - selection_base_f1,
        "test_samples": int(len(test)),
        "base_accuracy": base_accuracy,
        "cascaded_accuracy": cascade_accuracy,
        "accuracy_gain": cascade_accuracy - base_accuracy,
        "base_macro_f1": base_macro_f1,
        "cascaded_macro_f1": cascade_macro_f1,
        "macro_f1_gain": cascade_macro_f1 - base_macro_f1,
        "base_healthy_clipping_f1": base_focus_f1,
        "cascaded_healthy_clipping_f1": cascade_focus_f1,
        "healthy_clipping_f1_gain": cascade_focus_f1 - base_focus_f1,
        "branch_order": validation_keys,
    }
    save_json(run, summary, "reports/cascade/summary.json")
    comparison_rows = [
        {
            "sample_id": sample_id,
            "actual_label": target,
            "base_prediction": base,
            "cascade_prediction": corrected,
            "changed": base != corrected,
        }
        for sample_id, target, base, corrected in zip(
            test["sample_id"],
            actual,
            base_predictions,
            cascade_predictions,
        )
    ]
    cascade_prediction_path = save_csv(run, comparison_rows, "reports/cascade/test_predictions.csv")
    summary["prediction_csv"] = str(cascade_prediction_path)
    save_json(run, summary, "reports/cascade/summary.json")
    if not retained:
        LOGGER.info("Cascade rejected by its validation holdout: %s", summary)
        _emit(
            progress_callback,
            event="cascade_complete",
            retained=False,
            message="Healthy/clipping specialist was rejected by the source-isolated validation holdout.",
        )
        return summary
    path = run.models_dir / "cascade" / "healthy_clipping_cascade.joblib"
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": model,
            "class_labels": ["healthy", "clipping"],
            "branch_order": validation_keys,
            "feature_builder": "member_probabilities_plus_weighted_average_confidence",
            "metrics": summary,
        },
        path,
    )
    summary["model_path"] = str(path)
    save_json(run, summary, "reports/cascade/summary.json")
    _emit(
        progress_callback,
        event="cascade_complete",
        retained=True,
        macro_f1_gain=summary["macro_f1_gain"],
        message=(
            "Healthy/clipping specialist retained on validation | "
            f"holdout focus F1 gain {summary['selection_healthy_clipping_f1_gain']:+.2%}"
        ),
    )
    return summary


def summarize_saved_ensemble(
    run: RunContext,
    config: AppConfig,
    branch_summaries: list[tuple[str, dict[str, Any]]],
    selected_weights: dict[str, float],
    cascade_summary: dict[str, Any] | None,
) -> dict[str, Any]:
    """Save final untouched-test metrics for the system that will be published."""
    labels = list(config.class_labels)
    test_frame, branch_keys = _aligned_prediction_frame(branch_summaries, labels, "prediction_csv")
    if test_frame.empty:
        return {"available": False, "reason": "Branch test predictions could not be aligned."}
    weights = [selected_weights.get(key, 1.0) for key in branch_keys]
    _fusion_features, combined = _fusion_feature_matrix(test_frame, labels, branch_keys, weights)
    targets = test_frame["actual_label"].map({label: index for index, label in enumerate(labels)}).to_numpy(dtype=int)
    predictions = np.argmax(combined, axis=1)
    cascade_applied = False
    if cascade_summary and cascade_summary.get("retained") and cascade_summary.get("prediction_csv"):
        cascade_frame = pd.read_csv(cascade_summary["prediction_csv"]).fillna("")
        if {"sample_id", "cascade_prediction"}.issubset(cascade_frame.columns):
            correction = cascade_frame.drop_duplicates("sample_id").set_index("sample_id")["cascade_prediction"].to_dict()
            corrected_labels = [correction.get(sample_id, labels[prediction]) for sample_id, prediction in zip(test_frame["sample_id"], predictions)]
            predictions = np.asarray([labels.index(label) for label in corrected_labels], dtype=int)
            cascade_applied = True
    metrics = {
        "targets": targets.tolist(),
        "predictions": predictions.tolist(),
        "probabilities": combined.tolist(),
    }
    metadata_fields = [
        column
        for column in ("sample_id", "source_group", "source_file", "audio_file", "severity", "snr_db")
        if column in test_frame
    ]
    prediction_path = save_prediction_rows(
        run,
        metrics,
        labels,
        "reports/ensemble/test_predictions.csv",
        sample_metadata=test_frame[metadata_fields].to_dict(orient="records"),
    )
    report = classification_report(
        targets,
        predictions,
        labels=list(range(len(labels))),
        target_names=labels,
        zero_division=0,
        output_dict=True,
    )
    report_path = save_json(run, report, "reports/ensemble/classification_report.json")
    summary = {
        "available": True,
        "samples": int(len(test_frame)),
        "branch_order": branch_keys,
        "weights": {key: float(value) for key, value in zip(branch_keys, np.asarray(weights) / max(float(np.sum(weights)), 1e-12))},
        "cascade_applied": cascade_applied,
        "test_accuracy": float(accuracy_score(targets, predictions)),
        "test_balanced_accuracy": float(balanced_accuracy_score(targets, predictions)),
        "test_macro_f1": float(
            f1_score(targets, predictions, labels=list(range(len(labels))), average="macro", zero_division=0)
        ),
        "test_macro_precision": float(
            precision_score(targets, predictions, labels=list(range(len(labels))), average="macro", zero_division=0)
        ),
        "test_macro_recall": float(
            recall_score(targets, predictions, labels=list(range(len(labels))), average="macro", zero_division=0)
        ),
        "test_macro_auc": safe_macro_auc(targets.tolist(), combined.tolist(), len(labels)),
        "test_log_loss": float(log_loss(targets, combined, labels=list(range(len(labels))))),
        "prediction_csv": str(prediction_path),
        "classification_report": str(report_path),
    }
    save_json(run, summary, "reports/ensemble/summary.json")
    return summary


def write_ensemble_manifest(
    run: RunContext,
    config: AppConfig,
    stft_summary: dict[str, Any],
    mel_summary: dict[str, Any] | None,
    feature_summary: dict[str, Any] | None,
    cascade_summary: dict[str, Any] | None = None,
    selected_weights: dict[str, float] | None = None,
    weight_selection: dict[str, Any] | None = None,
) -> Path:
    """Write an ensemble manifest that inference can load directly."""
    weights = selected_weights or {
        "stft": config.training.stft_weight,
        "mel": config.training.mel_weight,
        "audio_features": config.training.feature_weight,
    }
    members: list[dict[str, Any]] = [
        {
            "name": "STFT CNN",
            "kind": "cnn",
            "feature_type": "stft",
            "path": stft_summary["best_checkpoint"],
            "weight": weights.get("stft", config.training.stft_weight),
        }
    ]
    if mel_summary is not None:
        members.append(
            {
                "name": "Mel CNN",
                "kind": "cnn",
                "feature_type": "mel",
                "path": mel_summary["best_checkpoint"],
                "weight": weights.get("mel", config.training.mel_weight),
            }
        )
    if feature_summary is not None:
        members.append(
            {
                "name": "Enhanced Feature Classifier",
                "kind": "tabular",
                "feature_type": "handcrafted_enhanced",
                "path": feature_summary["model_path"],
                "weight": weights.get("audio_features", config.training.feature_weight),
            }
        )
    manifest: dict[str, Any] = {
        "type": "aerocom_cascaded_ensemble" if cascade_summary and cascade_summary.get("retained") else "aerocom_ensemble",
        "class_labels": list(config.class_labels),
        "members": members,
        "low_confidence_threshold": config.training.low_confidence_threshold,
        "disagreement_threshold": config.training.disagreement_threshold,
        "weight_selection": weight_selection or {"method": "configured"},
        "evaluation_contract": _evaluation_contract(config),
    }
    if cascade_summary and cascade_summary.get("retained") and cascade_summary.get("model_path"):
        manifest["cascade"] = {
            "kind": "healthy_clipping_binary_gate",
            "path": cascade_summary["model_path"],
            "apply_when_base_prediction_in": ["healthy", "clipping"],
            "feature_builder": "member_probabilities_plus_weighted_average_confidence",
        }
        manifest["cascade_summary"] = cascade_summary
    return save_json(run, manifest, "models/ensemble_manifest.json")


def _publish_portable_model_bundle(
    config: AppConfig,
    run: RunContext,
    destination: Path,
    manifest_path: Path,
    label_mapping_path: Path,
    training_summary_path: Path,
    metric_path: Path,
) -> Path:
    """Stage and atomically replace one self-contained published model bundle."""
    models_root = (config.project_root / "data" / "models").resolve()
    resolved_destination = destination.resolve()
    if models_root not in resolved_destination.parents:
        raise ValueError(f"Published model destination escapes the model store: {destination}")
    models_root.mkdir(parents=True, exist_ok=True)
    staging = models_root / f".{destination.name}.{run.root.name}.staging"
    backup = models_root / f".{destination.name}.{run.root.name}.backup"
    for temporary in (staging, backup):
        if temporary.exists():
            shutil.rmtree(temporary)
    try:
        staging.mkdir()
        portable_manifest = _load_json_document(manifest_path)
        for member in portable_manifest.get("members", []):
            source_path = Path(member["path"]).resolve()
            if run.root.resolve() not in source_path.parents or not source_path.is_file():
                raise ValueError(f"Model member is not a saved artifact from the active run: {source_path}")
            branch_name = source_path.parent.name
            branch_target = staging / branch_name / source_path.name
            branch_target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source_path, branch_target)
            member["path"] = str(Path(branch_name) / source_path.name)
        if portable_manifest.get("cascade"):
            source_path = Path(portable_manifest["cascade"]["path"]).resolve()
            if run.root.resolve() not in source_path.parents or not source_path.is_file():
                raise ValueError(f"Cascade artifact is not a saved artifact from the active run: {source_path}")
            cascade_target = staging / "cascade" / source_path.name
            cascade_target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source_path, cascade_target)
            portable_manifest["cascade"]["path"] = str(Path("cascade") / source_path.name)
        (staging / "ensemble_manifest.json").write_text(
            json.dumps(portable_manifest, indent=2),
            encoding="utf-8",
        )
        shutil.copy2(label_mapping_path, staging / "label_mapping.json")
        shutil.copy2(training_summary_path, staging / "training_summary.json")
        shutil.copy2(metric_path, staging / "training_metrics.csv")

        if resolved_destination.exists():
            resolved_destination.rename(backup)
        staging.rename(resolved_destination)
    except Exception:
        if not resolved_destination.exists() and backup.exists():
            backup.rename(resolved_destination)
        raise
    finally:
        if staging.exists():
            shutil.rmtree(staging)
        if backup.exists():
            shutil.rmtree(backup)
    return resolved_destination


def _save_combined_training_metrics(
    run: RunContext,
    branch_summaries: list[tuple[str, dict[str, Any]]],
) -> Path:
    """Merge heterogeneous branch histories without dropping feature-model fields."""
    rows: list[dict[str, Any]] = []
    for _branch_key, summary in branch_summaries:
        metric_value = summary.get("metrics_csv")
        if not metric_value:
            continue
        metric_path = Path(metric_value)
        if not metric_path.is_file():
            raise FileNotFoundError(f"Branch training metrics not found: {metric_path}")
        rows.extend(pd.read_csv(metric_path, encoding="utf-8-sig").to_dict(orient="records"))
    if not rows:
        raise RuntimeError("No branch training metrics were available for final packaging.")
    extra_fields = sorted(
        {
            key
            for row in rows
            for key in row
            if key not in COMBINED_TRAINING_METRIC_FIELDS
        }
    )
    return save_csv(
        run,
        rows,
        "reports/training_metrics.csv",
        fieldnames=COMBINED_TRAINING_METRIC_FIELDS + extra_fields,
    )


def _finalize_training_package(
    run: RunContext,
    config: AppConfig,
    branch_summaries: list[tuple[str, dict[str, Any]]],
    weight_selection: dict[str, Any],
    selected_weights: dict[str, float],
    cascade_summary: dict[str, Any] | None,
    ensemble_summary: dict[str, Any],
    label_mapping_path: Path,
    shared_split_path: Path,
    progress_callback: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Create reports, plots, and portable bundles from already-trained branches."""
    summary_by_branch = dict(branch_summaries)
    stft_summary = summary_by_branch["stft"]
    mel_summary = summary_by_branch.get("mel")
    feature_summary = summary_by_branch.get("audio_features")
    manifest_path = write_ensemble_manifest(
        run,
        config,
        stft_summary,
        mel_summary,
        feature_summary,
        cascade_summary,
        selected_weights=selected_weights,
        weight_selection=weight_selection,
    )
    metric_path = _save_combined_training_metrics(run, branch_summaries)
    summary: dict[str, Any] = {
        "training_mode": "ensemble" if config.training.use_ensemble else "single_model",
        "target_accuracy": config.training.target_accuracy,
        "label_mapping": str(label_mapping_path),
        "ensemble_manifest": str(manifest_path),
        "best_checkpoint": str(stft_summary["best_checkpoint"]),
        "last_checkpoint": str(stft_summary["last_checkpoint"]),
        "metrics_csv": str(metric_path),
        "shared_split_assignments": str(shared_split_path),
        "stft_branch": stft_summary,
        "mel_branch": mel_summary,
        "audio_feature_branch": feature_summary,
        "ensemble_weight_selection": weight_selection,
        "ensemble_weights": selected_weights,
        "ensemble": ensemble_summary,
        "cascade": cascade_summary,
    }
    branch_scores = [
        float(stft_summary.get("test_accuracy", 0.0)),
        float(mel_summary.get("test_accuracy", 0.0)) if mel_summary else 0.0,
        float(feature_summary.get("test_accuracy", 0.0)) if feature_summary else 0.0,
    ]
    summary["best_branch_test_accuracy"] = max(branch_scores)
    summary["final_system_test_accuracy"] = float(
        ensemble_summary.get("test_accuracy", summary["best_branch_test_accuracy"])
    )
    summary["final_system_test_macro_f1"] = float(ensemble_summary.get("test_macro_f1", 0.0))
    summary["target_accuracy_met"] = summary["final_system_test_accuracy"] >= config.training.target_accuracy
    model_store = config.project_root / "data" / "models" / run.root.name
    latest_store = config.project_root / "data" / "models" / "latest"
    summary["persistent_model_store"] = str(model_store)
    summary["latest_model_store"] = str(latest_store)
    training_summary_path = save_json(run, summary, "reports/training_summary.json")
    _emit(
        progress_callback,
        event="finalization_started",
        message="Generating final training plots, workbook, and presentation reports",
    )
    summary["model_plot_package"] = generate_model_plot_package(
        run,
        config,
        summary,
        progress_callback=progress_callback,
    )
    training_summary_path = save_json(run, summary, "reports/training_summary.json")
    for folder in (model_store, latest_store):
        _publish_portable_model_bundle(
            config,
            run,
            folder,
            manifest_path,
            label_mapping_path,
            training_summary_path,
            metric_path,
        )
    _emit(
        progress_callback,
        event="training_complete",
        best_branch_test_accuracy=summary["best_branch_test_accuracy"],
        final_system_test_accuracy=summary["final_system_test_accuracy"],
        target_accuracy_met=summary["target_accuracy_met"],
        manifest=str(manifest_path),
        message=(
            f"Training package complete | final system test accuracy "
            f"{summary['final_system_test_accuracy']:.2%}"
        ),
    )
    return summary


def finalize_saved_training_run(
    run: RunContext,
    config: AppConfig,
    progress_callback: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Resume final packaging for a run whose model branches already completed."""
    LOGGER.info("Resuming saved training finalization without retraining: %s", run.root)
    _emit(
        progress_callback,
        event="resume_started",
        message=f"Resuming finalization for {run.root.name}; trained models will not run again",
    )
    required_summaries = {
        "stft": run.reports_dir / "stft" / "summary.json",
        "mel": run.reports_dir / "mel" / "summary.json",
        "audio_features": run.reports_dir / "audio_features" / "summary.json",
    }
    missing = [str(path) for path in required_summaries.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Cannot resume finalization because completed branch summaries are missing: "
            + ", ".join(missing)
        )
    branch_summaries = [
        (branch, _load_json_document(path))
        for branch, path in required_summaries.items()
    ]
    weight_selection_path = run.reports_dir / "ensemble" / "weight_selection.json"
    if not weight_selection_path.is_file():
        raise FileNotFoundError(f"Ensemble weight selection not found: {weight_selection_path}")
    weight_selection = _load_json_document(weight_selection_path)
    selected_weights = {
        branch_key: float(weight)
        for branch_key, weight in zip(
            weight_selection.get("branch_order", []),
            weight_selection.get("selected_weights", []),
        )
    }
    cascade_path = run.reports_dir / "cascade" / "summary.json"
    cascade_summary = _load_json_document(cascade_path) if cascade_path.is_file() else None
    ensemble_summary = summarize_saved_ensemble(
        run,
        config,
        branch_summaries,
        selected_weights,
        cascade_summary,
    )
    label_mapping_path = run.models_dir / "label_mapping.json"
    if not label_mapping_path.is_file():
        label_mapping_path = save_json(
            run,
            {label: index for index, label in enumerate(config.class_labels)},
            "models/label_mapping.json",
        )
    shared_split_path = run.reports_dir / "dataset_split_assignments.csv"
    if not shared_split_path.is_file():
        raise FileNotFoundError(f"Shared split assignments not found: {shared_split_path}")
    summary = _finalize_training_package(
        run,
        config,
        branch_summaries,
        weight_selection,
        selected_weights,
        cascade_summary,
        ensemble_summary,
        label_mapping_path,
        shared_split_path,
        progress_callback=progress_callback,
    )
    LOGGER.info(
        "Recovered training run complete | final test accuracy %.2f%% | macro F1 %.2f%% | plots %s",
        100.0 * float(summary["final_system_test_accuracy"]),
        100.0 * float(summary["final_system_test_macro_f1"]),
        summary.get("model_plot_package", {}).get("plot_count", 0),
    )
    return summary


def train_model_on_features(
    run: RunContext,
    config: AppConfig,
    features_dir: Path | None = None,
    progress_callback: ProgressCallback | None = None,
    stop_requested: StopRequested | None = None,
) -> dict[str, Any]:
    """Train STFT/Mel CNN branches and a tabular classifier, then save an ensemble."""
    ensure_reproducibility(config.dataset.random_seed)
    stft_root = features_dir or run.spectrograms_dir
    mel_root = stft_root.parent / "mel_spectrograms"
    numeric_feature_csv = stft_root.parents[1] / "metadata" / "audio_features.csv"
    if config.training.use_ensemble:
        missing_inputs = []
        if not mel_root.exists() or not any(mel_root.glob("*/*.png")):
            missing_inputs.append("Mel spectrograms")
        if not numeric_feature_csv.is_file():
            missing_inputs.append("audio_features.csv")
        if missing_inputs:
            raise FileNotFoundError(
                "Full ensemble training requires aligned STFT, Mel, and numeric features. Missing: "
                + ", ".join(missing_inputs)
            )
    label_mapping = {label: index for index, label in enumerate(config.class_labels)}
    label_mapping_path = save_json(run, label_mapping, "models/label_mapping.json")
    reference_dataset = SpectrogramFolderDataset(stft_root, config, feature_type="stft")
    if config.training.source_group_split:
        group_split_map: dict[str, str] | None = build_group_split_map(reference_dataset, config)
        sample_split_names = [group_split_map[record.source_group] for record in reference_dataset.records]
        split_message = (
            f"Leakage-free split ready: {len(reference_dataset):,} samples from "
            f"{len(group_split_map):,} source recordings"
        )
    else:
        train_idx, val_idx, test_idx = split_indices(reference_dataset.labels(), config)
        split_by_index = {
            **{index: "train" for index in train_idx},
            **{index: "validation" for index in val_idx},
            **{index: "test" for index in test_idx},
        }
        group_split_map = None
        sample_split_names = [split_by_index[index] for index in range(len(reference_dataset))]
        split_message = (
            f"Sample-level split ready for {len(reference_dataset):,} samples. "
            "Source isolation is disabled; reported metrics may be optimistic."
        )
    shared_split_rows = [
        {
            "branch": "shared",
            "split": sample_split_names[index],
            "dataset_index": index,
            "sample_id": record.sample_id,
            "class_name": record.class_name,
            "source_group": record.source_group,
            "source_file": record.source_file,
            "source_clip_index": record.source_clip_index,
            "severity": record.severity,
            "sample_path": str(record.image_path),
            "audio_file": record.audio_file,
        }
        for index, record in enumerate(reference_dataset.records)
    ]
    shared_split_path = save_split_assignments(
        run,
        "reports/dataset_split_assignments.csv",
        shared_split_rows,
    )
    _emit(
        progress_callback,
        event="training_started",
        branches=3 if config.training.use_ensemble else 1,
        samples=len(reference_dataset),
        source_groups=len(set(reference_dataset.groups())),
        source_group_split=config.training.source_group_split,
        message=split_message,
    )

    model_name = config.training.default_model_name
    stft_summary = train_cnn_model(
        run,
        config,
        stft_root,
        "stft",
        model_name,
        group_split_map=group_split_map,
        progress_callback=progress_callback,
        stop_requested=stop_requested,
        dataset_override=reference_dataset,
    )
    del reference_dataset
    mel_summary = (
        train_cnn_model(
            run,
            config,
            mel_root,
            "mel",
            model_name,
            group_split_map=group_split_map,
            progress_callback=progress_callback,
            stop_requested=stop_requested,
        )
        if config.training.use_ensemble and mel_root.exists() and any(mel_root.glob("*/*.png"))
        else None
    )
    feature_summary = (
        train_feature_classifier(
            run,
            config,
            stft_root,
            group_split_map=group_split_map,
            progress_callback=progress_callback,
            stop_requested=stop_requested,
        )
        if config.training.use_ensemble
        else None
    )
    if config.training.use_ensemble and (mel_summary is None or feature_summary is None):
        raise RuntimeError("Full ensemble training stopped because one or more required model branches could not be fitted.")
    branch_summaries = [("stft", stft_summary)]
    if mel_summary:
        branch_summaries.append(("mel", mel_summary))
    if feature_summary:
        branch_summaries.append(("audio_features", feature_summary))
    weight_selection = select_ensemble_weights(
        run,
        config,
        branch_summaries,
        progress_callback=progress_callback,
    )
    selected_weights = {
        branch_key: float(weight)
        for branch_key, weight in zip(
            weight_selection.get("branch_order", []),
            weight_selection.get("selected_weights", []),
        )
    }
    cascade_summary = train_healthy_clipping_cascade(
        run,
        config,
        branch_summaries,
        ensemble_weights=selected_weights,
        progress_callback=progress_callback,
    )
    ensemble_summary = summarize_saved_ensemble(
        run,
        config,
        branch_summaries,
        selected_weights,
        cascade_summary,
    )
    return _finalize_training_package(
        run,
        config,
        branch_summaries,
        weight_selection,
        selected_weights,
        cascade_summary,
        ensemble_summary,
        label_mapping_path,
        shared_split_path,
        progress_callback=progress_callback,
    )


def _evaluate_single_checkpoint(
    run: RunContext,
    config: AppConfig,
    checkpoint_path: Path,
    features_root: Path,
    progress_callback: ProgressCallback | None = None,
    stop_requested: StopRequested | None = None,
) -> dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, checkpoint = load_checkpoint(checkpoint_path, config, map_location=device)
    checkpoint_labels = list(checkpoint.get("class_labels") or config.class_labels)
    if checkpoint_labels != list(config.class_labels):
        raise ValueError("The checkpoint class order does not match this application's configured classes.")
    evaluation_config = _config_from_evaluation_contract(
        config,
        _checkpoint_evaluation_contract(checkpoint),
    )
    feature_type = str(checkpoint.get("feature_type", "stft"))
    selected_root = features_root if feature_type == "stft" else features_root.parent / "mel_spectrograms"
    dataset = SpectrogramFolderDataset(selected_root, evaluation_config, feature_type=feature_type)
    _train_idx, _validation_idx, test_idx = split_indices(
        dataset.labels(),
        evaluation_config,
        dataset.groups() if evaluation_config.training.source_group_split else None,
    )
    subset = SpectrogramSubset(dataset, test_idx, augment=False)
    loader = DataLoader(
        subset,
        batch_size=config.training.batch_size,
        shuffle=False,
        num_workers=config.training.num_workers,
        pin_memory=device.type == "cuda",
    )
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    _emit(
        progress_callback,
        event="evaluation_started",
        current=0,
        total=1,
        message=f"Evaluating {feature_type.upper()} checkpoint on {len(subset):,} untouched test samples",
    )
    metrics = run_epoch(model, loader, criterion, device, stop_requested=stop_requested)
    report = classification_report(
        metrics["targets"],
        metrics["predictions"],
        labels=list(range(len(config.class_labels))),
        target_names=list(config.class_labels),
        zero_division=0,
        output_dict=True,
    )
    report_path = save_json(run, report, "reports/evaluation/classification_report.json")
    prediction_path = save_prediction_rows(
        run,
        metrics,
        list(config.class_labels),
        "reports/evaluation/test_predictions.csv",
        sample_metadata=[
            {
                "sample_id": dataset.records[index].sample_id,
                "source_group": dataset.records[index].source_group,
                "source_file": dataset.records[index].source_file,
                "severity": dataset.records[index].severity,
                "sample_path": str(dataset.records[index].image_path),
            }
            for index in test_idx
        ],
    )
    summary = {
        "evaluation_mode": "single_checkpoint",
        "checkpoint": str(checkpoint_path),
        "feature_type": feature_type,
        "features_dir": str(selected_root),
        "samples": len(subset),
        "loss": metrics["loss"],
        "accuracy": metrics["accuracy"],
        "balanced_accuracy": float(balanced_accuracy_score(metrics["targets"], metrics["predictions"])),
        "macro_f1": metrics["macro_f1"],
        "macro_precision": metrics["macro_precision"],
        "macro_recall": metrics["macro_recall"],
        "macro_auc": metrics["macro_auc"],
        "classification_report": str(report_path),
        "prediction_csv": str(prediction_path),
        "evaluation_contract": _evaluation_contract(evaluation_config),
    }
    _emit(
        progress_callback,
        event="evaluation_complete",
        current=1,
        total=1,
        message=f"Checkpoint verification complete | accuracy {summary['accuracy']:.2%} | macro F1 {summary['macro_f1']:.2%}",
    )
    return summary


def _resolve_bundle_path(manifest_path: Path, value: str | Path) -> Path:
    """Resolve portable manifest paths while rejecting missing artifacts."""
    candidate = Path(value)
    if not candidate.is_absolute():
        candidate = manifest_path.parent / candidate
    candidate = candidate.resolve()
    if not candidate.is_file():
        raise FileNotFoundError(f"Model bundle artifact is missing: {candidate}")
    return candidate


def _feature_frame_with_sample_ids(frame: pd.DataFrame) -> pd.DataFrame:
    """Fill legacy numeric-feature sample identifiers deterministically."""
    result = frame.fillna("").copy()
    if "source_group" not in result:
        result["source_group"] = [
            hashlib.sha1(
                (_path_key(row.get("source_file")) if str(row.get("source_file", "")).strip() else _infer_source_token(row.get("audio_file", ""))).encode("utf-8")
            ).hexdigest()[:16]
            for _, row in result.iterrows()
        ]
    if "sample_id" not in result:
        result["sample_id"] = ""
    for frame_index, source_row in result.iterrows():
        if not str(source_row.get("sample_id", "")).strip():
            token = (
                f"{source_row.get('source_group', '')}|{source_row.get('class_name', '')}|"
                f"{Path(str(source_row.get('audio_file', ''))).name}"
            )
            result.at[frame_index, "sample_id"] = hashlib.sha1(token.encode("utf-8")).hexdigest()[:20]
    return result.drop_duplicates("sample_id", keep="first")


def _evaluate_ensemble_manifest(
    run: RunContext,
    config: AppConfig,
    manifest_path: Path,
    features_root: Path,
    progress_callback: ProgressCallback | None = None,
    stop_requested: StopRequested | None = None,
) -> dict[str, Any]:
    """Evaluate every packaged branch on one aligned, source-isolated test split."""
    manifest = _load_json_document(manifest_path)
    labels = list(config.class_labels)
    if list(manifest.get("class_labels") or labels) != labels:
        raise ValueError("The selected ensemble class order does not match this application's configured classes.")
    members = list(manifest.get("members") or [])
    if not members:
        raise ValueError(f"No model members were found in ensemble manifest: {manifest_path}")

    evaluation_config = _config_from_evaluation_contract(
        config,
        manifest.get("evaluation_contract") or {},
    )

    reference = SpectrogramFolderDataset(features_root, evaluation_config, feature_type="stft")
    _train_idx, _validation_idx, reference_test_idx = split_indices(
        reference.labels(),
        evaluation_config,
        reference.groups() if evaluation_config.training.source_group_split else None,
    )
    reference_by_id = {reference.records[index].sample_id: index for index in reference_test_idx}
    common_ids = set(reference_by_id)
    prepared: list[dict[str, Any]] = []
    feature_csv = features_root.parents[1] / "metadata" / "audio_features.csv"

    for member in members:
        kind = str(member.get("kind", "cnn"))
        feature_type = str(member.get("feature_type", "stft"))
        branch_key = "audio_features" if kind == "tabular" else feature_type
        model_path = _resolve_bundle_path(manifest_path, str(member.get("path", "")))
        item: dict[str, Any] = {
            "member": member,
            "kind": kind,
            "feature_type": feature_type,
            "branch_key": branch_key,
            "model_path": model_path,
        }
        if kind == "cnn":
            branch_root = features_root if feature_type == "stft" else features_root.parent / "mel_spectrograms"
            branch_dataset = SpectrogramFolderDataset(branch_root, evaluation_config, feature_type=feature_type)
            index_by_id = {record.sample_id: index for index, record in enumerate(branch_dataset.records)}
            common_ids &= set(index_by_id)
            item.update({"dataset": branch_dataset, "index_by_id": index_by_id})
        elif kind == "tabular":
            if not feature_csv.is_file():
                raise FileNotFoundError(f"Numeric feature table required by the ensemble is missing: {feature_csv}")
            frame = _feature_frame_with_sample_ids(pd.read_csv(feature_csv))
            row_by_id = {str(row["sample_id"]): index for index, row in frame.iterrows()}
            common_ids &= set(row_by_id)
            item.update({"frame": frame, "row_by_id": row_by_id})
        else:
            raise ValueError(f"Unsupported ensemble member kind: {kind}")
        prepared.append(item)

    ordered_ids = [reference.records[index].sample_id for index in reference_test_idx if reference.records[index].sample_id in common_ids]
    if not ordered_ids:
        raise ValueError("No aligned test samples exist across the selected STFT, Mel, and numeric feature branches.")
    dropped = len(reference_test_idx) - len(ordered_ids)
    if dropped:
        LOGGER.warning("Ensemble evaluation excluded %d test samples missing from at least one branch.", dropped)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    member_probabilities: list[np.ndarray] = []
    member_weights: list[float] = []
    member_summaries: list[dict[str, Any]] = []
    probability_frame = pd.DataFrame(
        {
            "sample_id": ordered_ids,
            "actual_label": [reference.records[reference_by_id[sample_id]].class_name for sample_id in ordered_ids],
        }
    )
    targets = np.asarray([config.class_labels.index(value) for value in probability_frame["actual_label"]], dtype=int)

    _emit(
        progress_callback,
        event="evaluation_started",
        current=0,
        total=len(prepared),
        message=f"Verifying {len(prepared)} ensemble branches on {len(ordered_ids):,} aligned test samples",
    )
    for position, item in enumerate(prepared, start=1):
        if stop_requested is not None and stop_requested():
            raise RuntimeError("Model evaluation was cancelled by the user.")
        member = item["member"]
        if item["kind"] == "cnn":
            branch_dataset = item["dataset"]
            branch_indices = [item["index_by_id"][sample_id] for sample_id in ordered_ids]
            loader = DataLoader(
                SpectrogramSubset(branch_dataset, branch_indices, augment=False),
                batch_size=config.training.batch_size,
                shuffle=False,
                num_workers=config.training.num_workers,
                pin_memory=device.type == "cuda",
            )
            model, checkpoint = load_checkpoint(item["model_path"], evaluation_config, map_location=device)
            source_labels = list(checkpoint.get("class_labels") or labels)
            if set(source_labels) != set(labels):
                raise ValueError(f"Class labels in {item['model_path']} do not match the selected dataset.")
            model.to(device)
            branch_metrics = run_epoch(
                model,
                loader,
                nn.CrossEntropyLoss(),
                device,
                stop_requested=stop_requested,
            )
            raw = np.asarray(branch_metrics["probabilities"], dtype=np.float64)
            probabilities = np.column_stack([raw[:, source_labels.index(label)] for label in labels])
        else:
            bundle = joblib.load(item["model_path"])
            pipeline = bundle.get("pipeline", bundle)
            frame = item["frame"]
            selected_rows = frame.loc[[item["row_by_id"][sample_id] for sample_id in ordered_ids]]
            feature_names = list(bundle.get("feature_names") or [])
            if not feature_names:
                raise ValueError(f"Feature-name metadata is missing from {item['model_path']}.")
            missing = [name for name in feature_names if name not in selected_rows.columns]
            if missing:
                raise ValueError(f"Numeric feature table is missing {len(missing)} model inputs; regenerate features before evaluation.")
            x_values = selected_rows[feature_names].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
            probabilities = _align_class_probabilities(
                np.asarray(pipeline.predict_proba(x_values), dtype=np.float64),
                pipeline.classes_,
                len(labels),
            )
        predictions = np.argmax(probabilities, axis=1)
        member_probabilities.append(probabilities)
        member_weights.append(float(member.get("weight", 1.0)))
        branch_key = str(item["branch_key"])
        for class_index, label in enumerate(labels):
            probability_frame[f"{branch_key}__{label}"] = probabilities[:, class_index]
        member_summaries.append(
            {
                "name": str(member.get("name", branch_key)),
                "feature_type": str(item["feature_type"]),
                "weight": float(member.get("weight", 1.0)),
                "accuracy": float(accuracy_score(targets, predictions)),
                "macro_f1": float(f1_score(targets, predictions, labels=list(range(len(labels))), average="macro", zero_division=0)),
                "checkpoint": str(item["model_path"]),
            }
        )
        _emit(
            progress_callback,
            event="evaluation_branch",
            current=position,
            total=len(prepared),
            branch=branch_key,
            message=f"Verified {member_summaries[-1]['name']} | macro F1 {member_summaries[-1]['macro_f1']:.2%}",
        )

    normalized_weights = np.asarray(member_weights, dtype=np.float64)
    normalized_weights /= max(float(normalized_weights.sum()), 1e-12)
    combined = _normalize_probability_rows(
        np.average(np.stack(member_probabilities, axis=0), axis=0, weights=normalized_weights)
    )
    predictions = np.argmax(combined, axis=1)
    cascade_applied = 0
    cascade = manifest.get("cascade") or {}
    if cascade.get("path"):
        cascade_bundle = joblib.load(_resolve_bundle_path(manifest_path, str(cascade["path"])))
        branch_order = list(cascade_bundle.get("branch_order") or [item["branch_key"] for item in prepared])
        available_keys = {str(item["branch_key"]) for item in prepared}
        if all(branch_key in available_keys for branch_key in branch_order):
            weight_by_key = {
                str(item["branch_key"]): float(item["member"].get("weight", 1.0))
                for item in prepared
            }
            cascade_x, _ = _fusion_feature_matrix(
                probability_frame,
                labels,
                branch_order,
                [weight_by_key[branch_key] for branch_key in branch_order],
            )
            apply_mask = np.isin(predictions, [labels.index("healthy"), labels.index("clipping")])
            if np.any(apply_mask):
                binary = cascade_bundle["model"].predict(cascade_x[apply_mask])
                predictions[apply_mask] = np.where(binary == 0, labels.index("healthy"), labels.index("clipping"))
                cascade_applied = int(np.sum(apply_mask))

    metrics = {
        "targets": targets.tolist(),
        "predictions": predictions.tolist(),
        "probabilities": combined.tolist(),
        "loss": float(log_loss(targets, combined, labels=list(range(len(labels))))),
        "accuracy": float(accuracy_score(targets, predictions)),
        "macro_f1": float(f1_score(targets, predictions, labels=list(range(len(labels))), average="macro", zero_division=0)),
        "macro_precision": float(precision_score(targets, predictions, labels=list(range(len(labels))), average="macro", zero_division=0)),
        "macro_recall": float(recall_score(targets, predictions, labels=list(range(len(labels))), average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(targets, predictions)),
        "macro_auc": safe_macro_auc(targets.tolist(), combined.tolist(), len(labels)),
    }
    sample_metadata = [
        {
            "sample_id": sample_id,
            "source_group": reference.records[reference_by_id[sample_id]].source_group,
            "source_file": reference.records[reference_by_id[sample_id]].source_file,
            "severity": reference.records[reference_by_id[sample_id]].severity,
            "sample_path": str(reference.records[reference_by_id[sample_id]].image_path),
        }
        for sample_id in ordered_ids
    ]
    prediction_path = save_prediction_rows(
        run,
        metrics,
        labels,
        "reports/evaluation/ensemble_test_predictions.csv",
        sample_metadata=sample_metadata,
    )
    report = classification_report(
        targets,
        predictions,
        labels=list(range(len(labels))),
        target_names=labels,
        zero_division=0,
        output_dict=True,
    )
    report_path = save_json(run, report, "reports/evaluation/ensemble_classification_report.json")
    summary = {
        "evaluation_mode": "full_ensemble",
        "checkpoint": str(manifest_path),
        "features_dir": str(features_root),
        "samples": len(ordered_ids),
        "excluded_unaligned_samples": dropped,
        "source_group_split": evaluation_config.training.source_group_split,
        "evaluation_contract": _evaluation_contract(evaluation_config),
        "loss": metrics["loss"],
        "accuracy": metrics["accuracy"],
        "balanced_accuracy": metrics["balanced_accuracy"],
        "macro_f1": metrics["macro_f1"],
        "macro_precision": metrics["macro_precision"],
        "macro_recall": metrics["macro_recall"],
        "macro_auc": metrics["macro_auc"],
        "members": member_summaries,
        "normalized_weights": {
            str(item["member"].get("name", item["branch_key"])): float(weight)
            for item, weight in zip(prepared, normalized_weights)
        },
        "cascade_applied_samples": cascade_applied,
        "classification_report": str(report_path),
        "prediction_csv": str(prediction_path),
    }
    _emit(
        progress_callback,
        event="evaluation_complete",
        current=len(prepared),
        total=len(prepared),
        message=f"Full ensemble verification complete | accuracy {summary['accuracy']:.2%} | macro F1 {summary['macro_f1']:.2%}",
    )
    return summary


def evaluate_model_on_features(
    run: RunContext,
    config: AppConfig,
    checkpoint_path: Path,
    features_dir: Path | None = None,
    progress_callback: ProgressCallback | None = None,
    stop_requested: StopRequested | None = None,
) -> dict[str, Any]:
    """Evaluate a checkpoint or every member of an ensemble on an untouched split."""
    features_root = features_dir or run.spectrograms_dir
    if checkpoint_path.name == "ensemble_manifest.json" or checkpoint_path.suffix.lower() == ".json":
        summary = _evaluate_ensemble_manifest(
            run,
            config,
            checkpoint_path,
            features_root,
            progress_callback=progress_callback,
            stop_requested=stop_requested,
        )
    else:
        summary = _evaluate_single_checkpoint(
            run,
            config,
            checkpoint_path,
            features_root,
            progress_callback=progress_callback,
            stop_requested=stop_requested,
        )
    save_json(run, summary, "reports/evaluation_summary.json")
    return summary


if __name__ == "__main__":
    config = load_config()
    run = create_run_context(config)
    setup_logging(run)
    features_dir = run.spectrograms_dir
    if not any(features_dir.glob("*/*.png")):
        latest: Path | None = None
        if config.runs_path.exists():
            for child in sorted(config.runs_path.iterdir(), reverse=True):
                candidate = child / "features" / "spectrograms"
                if candidate.exists() and any(candidate.glob("*/*.png")):
                    latest = candidate
                    break
        if latest is not None:
            features_dir = latest
    if not any(features_dir.glob("*/*.png")):
        raise SystemExit(
            f"No features found at {features_dir}. Run main.py --full-pipeline "
            "or pass a feature folder through main.py --train --features-dir."
        )
    result = train_model_on_features(run, config, features_dir)
    print(result)
