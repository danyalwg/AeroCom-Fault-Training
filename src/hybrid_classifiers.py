from __future__ import annotations

import json
import logging
import math
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

from src.config import AppConfig
from src.features import ADVANCED_HANDCRAFTED_FEATURES
from src.run_manager import RunContext, ensure_run_directory, save_json


LOGGER = logging.getLogger(__name__)


ProgressCallback = Callable[[dict[str, Any]], None]
StopCallback = Callable[[], bool]


METADATA_COLUMNS = {
    "sample_id",
    "source_group",
    "source_file",
    "source_clip_index",
    "audio_file",
    "stft_image_file",
    "mel_image_file",
    "class_name",
    "severity",
    "fault_parameters",
    "split",
}


@dataclass(frozen=True)
class SplitData:
    train: np.ndarray
    validation: np.ndarray
    test: np.ndarray


def _emit(callback: ProgressCallback | None, **payload: Any) -> None:
    if callback is not None:
        callback(payload)


def _stop_if_requested(stop_requested: StopCallback | None) -> None:
    if stop_requested is not None and stop_requested():
        raise RuntimeError("Hybrid classifier training was cancelled.")


def _safe_name(label: str) -> str:
    return label.replace("/", "_").replace("\\", "_").replace(" ", "_").lower()


def _display_name(label: str) -> str:
    return label.replace("_", " ").title()


def _numeric_feature_columns(frame: pd.DataFrame) -> list[str]:
    preferred = [name for name in ADVANCED_HANDCRAFTED_FEATURES if name in frame.columns]
    if preferred:
        return preferred
    numeric = frame.select_dtypes(include=[np.number]).columns
    return [name for name in numeric if name not in METADATA_COLUMNS]


def _read_audio_features(features_dir: Path) -> tuple[pd.DataFrame, Path, Path]:
    run_root = features_dir.parents[1] if len(features_dir.parents) >= 2 else features_dir
    csv_path = run_root / "metadata" / "audio_features.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(f"Enhanced feature table not found: {csv_path}")
    frame = pd.read_csv(csv_path, encoding="utf-8-sig")
    if "class_name" not in frame.columns:
        raise ValueError("audio_features.csv must contain a class_name column.")
    return frame, csv_path, run_root


def _split_indices(frame: pd.DataFrame, config: AppConfig) -> SplitData:
    indices = np.arange(len(frame), dtype=int)
    seed = int(config.dataset.random_seed)
    train_share = float(config.training.train_split)
    validation_share = float(config.training.validation_split)
    test_share = float(config.training.test_split)
    if "source_group" in frame.columns and frame["source_group"].notna().nunique() >= 3:
        groups = frame["source_group"].fillna(frame["sample_id"] if "sample_id" in frame else frame.index).astype(str).to_numpy()
        holdout_share = validation_share + test_share
        first = GroupShuffleSplit(n_splits=1, test_size=holdout_share, random_state=seed)
        train_idx, holdout_idx = next(first.split(indices, frame["class_name"].astype(str), groups))
        holdout_groups = groups[holdout_idx]
        test_within_holdout = test_share / max(holdout_share, 1e-9)
        second = GroupShuffleSplit(n_splits=1, test_size=test_within_holdout, random_state=seed + 17)
        val_rel, test_rel = next(second.split(holdout_idx, frame.iloc[holdout_idx]["class_name"].astype(str), holdout_groups))
        return SplitData(
            train=np.sort(train_idx),
            validation=np.sort(holdout_idx[val_rel]),
            test=np.sort(holdout_idx[test_rel]),
        )
    labels = frame["class_name"].astype(str).to_numpy()
    train_idx, holdout_idx = train_test_split(
        indices,
        train_size=train_share,
        random_state=seed,
        stratify=labels if len(set(labels)) > 1 else None,
    )
    holdout_labels = labels[holdout_idx]
    validation_ratio = validation_share / max(validation_share + test_share, 1e-9)
    validation_idx, test_idx = train_test_split(
        holdout_idx,
        train_size=validation_ratio,
        random_state=seed + 17,
        stratify=holdout_labels if len(set(holdout_labels)) > 1 else None,
    )
    return SplitData(train=np.sort(train_idx), validation=np.sort(validation_idx), test=np.sort(test_idx))


def _candidate_models(config: AppConfig, seed: int) -> dict[str, Pipeline]:
    estimators = max(80, min(int(config.training.feature_tree_estimators), 900))
    forest_estimators = max(80, min(estimators, 500))
    min_leaf = max(1, int(config.training.feature_min_samples_leaf))
    max_leaf = max(8, int(config.training.feature_max_leaf_nodes))
    return {
        "logistic_regression": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "model",
                    LogisticRegression(
                        max_iter=1200,
                        class_weight="balanced",
                        solver="lbfgs",
                        random_state=seed,
                    ),
                ),
            ]
        ),
        "hist_gradient_boosting": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    HistGradientBoostingClassifier(
                        max_iter=max(400, min(estimators * 3, 1200)),
                        learning_rate=0.03,
                        max_leaf_nodes=max(64, min(max_leaf * 3, 160)),
                        min_samples_leaf=max(8, min_leaf),
                        l2_regularization=0.15,
                        early_stopping=True,
                        validation_fraction=0.12,
                        random_state=seed,
                    ),
                ),
            ]
        ),
        "extra_trees": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    ExtraTreesClassifier(
                        n_estimators=estimators,
                        max_features="sqrt",
                        min_samples_leaf=min_leaf,
                        class_weight="balanced",
                        n_jobs=-1,
                        random_state=seed,
                    ),
                ),
            ]
        ),
        "random_forest": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=forest_estimators,
                        max_features="sqrt",
                        min_samples_leaf=min_leaf,
                        class_weight="balanced_subsample",
                        n_jobs=-1,
                        random_state=seed,
                    ),
                ),
            ]
        ),
    }


def _predict_probability(model: Pipeline, x_values: np.ndarray) -> np.ndarray:
    probabilities = model.predict_proba(x_values)
    if probabilities.shape[1] == 1:
        return np.zeros(len(x_values), dtype=float)
    return probabilities[:, 1].astype(float)


def _select_threshold(y_true: np.ndarray, probabilities: np.ndarray) -> tuple[float, list[dict[str, float]]]:
    precision, recall, thresholds = precision_recall_curve(y_true, probabilities)
    rows: list[dict[str, float]] = []
    best_threshold = 0.5
    best_score = -1.0
    for index, threshold in enumerate(thresholds):
        threshold = float(threshold)
        predicted = probabilities >= threshold
        score = float(f1_score(y_true, predicted, zero_division=0))
        rows.append(
            {
                "threshold": threshold,
                "precision": float(precision[index]),
                "recall": float(recall[index]),
                "f1": score,
            }
        )
        if 0.08 <= threshold <= 0.92 and score > best_score:
            best_score = score
            best_threshold = threshold
    return float(best_threshold), rows


def _binary_metrics(y_true: np.ndarray, probabilities: np.ndarray, threshold: float) -> dict[str, float]:
    predicted = probabilities >= threshold
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true,
        predicted,
        average="binary",
        zero_division=0,
    )
    try:
        auc = float(roc_auc_score(y_true, probabilities))
    except ValueError:
        auc = 0.0
    try:
        average_precision = float(average_precision_score(y_true, probabilities))
    except ValueError:
        average_precision = 0.0
    try:
        brier = float(brier_score_loss(y_true, probabilities))
    except ValueError:
        brier = 0.0
    return {
        "accuracy": float(accuracy_score(y_true, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, predicted)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "roc_auc": auc,
        "average_precision": average_precision,
        "brier_score": brier,
        "threshold": float(threshold),
        "positive_support": int(np.sum(y_true == 1)),
        "negative_support": int(np.sum(y_true == 0)),
    }


def _validation_score(metrics: dict[str, float]) -> float:
    return (
        0.42 * metrics["f1"]
        + 0.24 * metrics["balanced_accuracy"]
        + 0.20 * metrics["average_precision"]
        + 0.10 * metrics["roc_auc"]
        - 0.04 * metrics["brier_score"]
    )


def _plot_confusion_matrix(y_true: np.ndarray, probability: np.ndarray, threshold: float, fault: str, output: Path) -> None:
    labels = [f"Not {_display_name(fault)}", _display_name(fault)]
    matrix = confusion_matrix(y_true, probability >= threshold, labels=[0, 1])
    normalized = matrix.astype(float) / np.maximum(matrix.sum(axis=1, keepdims=True), 1.0)
    fig, ax = plt.subplots(figsize=(6.2, 5.0), dpi=140)
    image = ax.imshow(normalized, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks([0, 1], labels=labels, rotation=15, ha="right")
    ax.set_yticks([0, 1], labels=labels)
    ax.set_title(f"{_display_name(fault)} Classifier - Normalized Confusion Matrix")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    for row in range(2):
        for col in range(2):
            ax.text(col, row, f"{normalized[row, col]:.1%}\n({matrix[row, col]})", ha="center", va="center", color="black")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(output)
    plt.close(fig)


def _plot_precision_recall(y_true: np.ndarray, probability: np.ndarray, fault: str, output: Path) -> None:
    precision, recall, _ = precision_recall_curve(y_true, probability)
    ap = average_precision_score(y_true, probability) if len(set(y_true)) > 1 else 0.0
    fig, ax = plt.subplots(figsize=(6.2, 4.4), dpi=140)
    ax.plot(recall, precision, color="#0f9d8f", linewidth=2.3)
    ax.set_title(f"{_display_name(fault)} Precision-Recall Curve")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.25)
    ax.text(0.04, 0.08, f"Average precision: {ap:.3f}", transform=ax.transAxes, fontsize=10)
    fig.tight_layout()
    fig.savefig(output)
    plt.close(fig)


def _plot_roc(y_true: np.ndarray, probability: np.ndarray, fault: str, output: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.2, 4.4), dpi=140)
    if len(set(y_true)) > 1:
        fpr, tpr, _ = roc_curve(y_true, probability)
        auc = roc_auc_score(y_true, probability)
        ax.plot(fpr, tpr, color="#3b82f6", linewidth=2.3, label=f"AUC {auc:.3f}")
    ax.plot([0, 1], [0, 1], color="#6b7280", linestyle="--", linewidth=1)
    ax.set_title(f"{_display_name(fault)} ROC Curve")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(output)
    plt.close(fig)


def _plot_confidence_distribution(y_true: np.ndarray, probability: np.ndarray, fault: str, output: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.2, 4.4), dpi=140)
    ax.hist(probability[y_true == 0], bins=24, alpha=0.72, label=f"Not {_display_name(fault)}", color="#94a3b8")
    ax.hist(probability[y_true == 1], bins=24, alpha=0.72, label=_display_name(fault), color="#22c7b8")
    ax.set_title(f"{_display_name(fault)} Probability Distribution")
    ax.set_xlabel("Predicted probability")
    ax.set_ylabel("Test samples")
    ax.set_xlim(0, 1)
    ax.grid(alpha=0.18)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output)
    plt.close(fig)


def _plot_calibration(y_true: np.ndarray, probability: np.ndarray, fault: str, output: Path) -> dict[str, float]:
    bins = np.linspace(0, 1, 11)
    bin_ids = np.digitize(probability, bins, right=True)
    xs: list[float] = []
    ys: list[float] = []
    counts: list[int] = []
    ece = 0.0
    for bin_index in range(1, len(bins)):
        mask = bin_ids == bin_index
        if not np.any(mask):
            continue
        confidence = float(np.mean(probability[mask]))
        accuracy = float(np.mean(y_true[mask]))
        count = int(mask.sum())
        xs.append(confidence)
        ys.append(accuracy)
        counts.append(count)
        ece += (count / len(y_true)) * abs(accuracy - confidence)
    fig, ax = plt.subplots(figsize=(6.2, 4.4), dpi=140)
    ax.plot([0, 1], [0, 1], color="#6b7280", linestyle="--", linewidth=1)
    ax.plot(xs, ys, marker="o", color="#0f9d8f", linewidth=2.0)
    ax.set_title(f"{_display_name(fault)} Reliability Diagram")
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed positive rate")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.25)
    ax.text(0.04, 0.88, f"ECE: {ece:.3f}", transform=ax.transAxes, fontsize=10)
    fig.tight_layout()
    fig.savefig(output)
    plt.close(fig)
    return {"expected_calibration_error": float(ece)}


def _plot_threshold_sweep(rows: list[dict[str, float]], fault: str, output: Path) -> None:
    frame = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(6.4, 4.6), dpi=140)
    if not frame.empty:
        ax.plot(frame["threshold"], frame["precision"], label="Precision", color="#3b82f6")
        ax.plot(frame["threshold"], frame["recall"], label="Recall", color="#f59e0b")
        ax.plot(frame["threshold"], frame["f1"], label="F1", color="#22c7b8", linewidth=2.2)
    ax.set_title(f"{_display_name(fault)} Threshold Sweep")
    ax.set_xlabel("Decision threshold")
    ax.set_ylabel("Validation score")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output)
    plt.close(fig)


def _plot_feature_importance(rows: list[dict[str, Any]], fault: str, output: Path) -> None:
    frame = pd.DataFrame(rows).sort_values("importance", ascending=False).head(18)
    fig, ax = plt.subplots(figsize=(7.0, 5.6), dpi=140)
    if not frame.empty:
        ax.barh(frame["feature"][::-1], frame["importance"][::-1], color="#22c7b8")
    ax.set_title(f"{_display_name(fault)} Permutation Feature Importance")
    ax.set_xlabel("Validation F1 decrease")
    ax.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    fig.savefig(output)
    plt.close(fig)


def _plot_combined_bar(summary: pd.DataFrame, metric: str, title: str, output: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.4, 4.8), dpi=140)
    values = summary[metric].astype(float).to_numpy()
    labels = [_display_name(label) for label in summary["fault"].astype(str)]
    ax.bar(labels, values, color="#22c7b8")
    ax.set_title(title)
    ax.set_ylabel(metric.replace("_", " ").title())
    ax.set_ylim(0, 1.02 if values.size and np.nanmax(values) <= 1 else None)
    ax.tick_params(axis="x", rotation=20)
    ax.grid(axis="y", alpha=0.22)
    for index, value in enumerate(values):
        suffix = "%" if value <= 1 else ""
        label = f"{value:.1%}" if value <= 1 else f"{value:.0f}"
        ax.text(index, value + 0.015, label, ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    fig.savefig(output)
    plt.close(fig)


def _plot_probability_correlation(probability_frame: pd.DataFrame, output: Path) -> None:
    labels = [column.replace("probability_", "") for column in probability_frame.columns if column.startswith("probability_")]
    if len(labels) < 2:
        return
    values = probability_frame[[f"probability_{label}" for label in labels]].corr().fillna(0.0).to_numpy()
    fig, ax = plt.subplots(figsize=(7.0, 5.8), dpi=140)
    image = ax.imshow(values, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(labels)), [_display_name(label) for label in labels], rotation=25, ha="right")
    ax.set_yticks(range(len(labels)), [_display_name(label) for label in labels])
    ax.set_title("Per-Fault Classifier Probability Correlation")
    for row in range(len(labels)):
        for col in range(len(labels)):
            ax.text(col, row, f"{values[row, col]:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(output)
    plt.close(fig)


def _feature_importance(
    model: Pipeline,
    x_validation: np.ndarray,
    y_validation: np.ndarray,
    feature_names: list[str],
    seed: int,
) -> list[dict[str, Any]]:
    if len(x_validation) == 0 or len(set(y_validation)) < 2:
        return []
    limit = min(len(x_validation), 1500)
    rng = np.random.default_rng(seed)
    sample_indices = rng.choice(len(x_validation), size=limit, replace=False) if len(x_validation) > limit else np.arange(len(x_validation))
    try:
        result = permutation_importance(
            model,
            x_validation[sample_indices],
            y_validation[sample_indices],
            n_repeats=3,
            scoring="f1",
            random_state=seed,
            n_jobs=-1,
        )
    except Exception as exc:  # pragma: no cover - defensive path for sklearn/model edge cases
        LOGGER.warning("Permutation importance failed: %s", exc)
        return []
    return [
        {
            "feature": feature_names[index],
            "importance": float(result.importances_mean[index]),
            "importance_std": float(result.importances_std[index]),
        }
        for index in np.argsort(result.importances_mean)[::-1]
    ]


def _write_workbook(
    workbook_path: Path,
    sheets: dict[str, pd.DataFrame],
) -> None:
    engine = "xlsxwriter"
    try:
        with pd.ExcelWriter(workbook_path, engine=engine) as writer:
            for sheet_name, frame in sheets.items():
                clean = sheet_name[:31].replace("/", "_").replace("\\", "_")
                frame.to_excel(writer, sheet_name=clean, index=False)
    except ModuleNotFoundError:
        with pd.ExcelWriter(workbook_path, engine="openpyxl") as writer:
            for sheet_name, frame in sheets.items():
                clean = sheet_name[:31].replace("/", "_").replace("\\", "_")
                frame.to_excel(writer, sheet_name=clean, index=False)


def _copy_manifest_to_latest(config: AppConfig, manifest: Path, model_root: Path) -> Path:
    latest_root = config.project_root / "data" / "models" / "latest" / "hybrid_classifiers"
    latest_root.mkdir(parents=True, exist_ok=True)
    for path in model_root.glob("*/*.joblib"):
        relative = path.relative_to(model_root)
        destination = latest_root / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, destination)
    destination_manifest = latest_root / "hybrid_classifier_manifest.json"
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    for classifier in payload.get("classifiers", []):
        model_path = Path(str(classifier.get("model_path", "")))
        try:
            classifier["model_path"] = str(model_path.relative_to(model_root))
        except ValueError:
            classifier["model_path"] = str(model_path.name)
    destination_manifest.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return destination_manifest


def train_fault_classifier_suite(
    run: RunContext,
    config: AppConfig,
    features_dir: Path | None,
    progress_callback: ProgressCallback | None = None,
    stop_requested: StopCallback | None = None,
    target_faults: tuple[str, ...] | None = None,
    publish: bool = True,
    candidate_names: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """Train one lightweight binary classifier per fault using enhanced acoustic features."""
    selected_features = features_dir or run.spectrograms_dir
    selected_features = selected_features.resolve()
    frame, feature_csv, source_run_root = _read_audio_features(selected_features)
    feature_names = _numeric_feature_columns(frame)
    if not feature_names:
        raise ValueError("No numeric acoustic feature columns were found for hybrid classifier training.")

    class_names = frame["class_name"].astype(str).to_numpy()
    fault_labels = [label for label in config.class_labels if label != "healthy" and label in set(class_names)]
    if target_faults is not None:
        requested = {str(label) for label in target_faults}
        unknown = requested.difference(fault_labels)
        if unknown:
            raise ValueError(f"Requested fault classifiers are not present in the feature table: {sorted(unknown)}")
        fault_labels = [label for label in fault_labels if label in requested]
    if not fault_labels:
        raise ValueError("No fault classes were found in audio_features.csv.")

    x_all = frame[feature_names].replace([np.inf, -np.inf], np.nan).to_numpy(dtype=float)
    split = _split_indices(frame, config)
    x_train, x_val, x_test = x_all[split.train], x_all[split.validation], x_all[split.test]
    labels_train, labels_val, labels_test = class_names[split.train], class_names[split.validation], class_names[split.test]
    seed = int(config.dataset.random_seed)
    candidate_templates = _candidate_models(config, seed)
    if candidate_names is not None:
        requested_candidates = {str(name) for name in candidate_names}
        unknown_candidates = requested_candidates.difference(candidate_templates)
        if unknown_candidates:
            raise ValueError(f"Unknown hybrid classifier candidates: {sorted(unknown_candidates)}")
        candidate_templates = {
            name: model for name, model in candidate_templates.items() if name in requested_candidates
        }
    total_jobs = len(fault_labels) * len(candidate_templates)
    current_job = 0
    plot_root = ensure_run_directory(run, run.plots_dir / "hybrid_classifiers")
    report_root = ensure_run_directory(run, run.reports_dir / "hybrid_classifiers")
    model_root = ensure_run_directory(run, run.models_dir / "hybrid_classifiers")

    split_summary = pd.DataFrame(
        [
            {"split": "train", "samples": len(split.train), "source_groups": frame.iloc[split.train].get("source_group", pd.Series(dtype=str)).nunique()},
            {"split": "validation", "samples": len(split.validation), "source_groups": frame.iloc[split.validation].get("source_group", pd.Series(dtype=str)).nunique()},
            {"split": "test", "samples": len(split.test), "source_groups": frame.iloc[split.test].get("source_group", pd.Series(dtype=str)).nunique()},
        ]
    )
    _emit(
        progress_callback,
        event="training_started",
        message=f"Hybrid classifier suite ready: {len(frame):,} samples, {len(feature_names):,} numeric features, {len(fault_labels)} fault classifiers",
        samples=len(frame),
        source_groups=int(frame["source_group"].nunique()) if "source_group" in frame.columns else 0,
    )
    _emit(
        progress_callback,
        event="branch_started",
        branch="hybrid",
        samples=len(frame),
        train_samples=len(split.train),
        message="Training one binary classifier for each fault class",
    )

    candidate_rows: list[dict[str, Any]] = []
    metric_rows: list[dict[str, Any]] = []
    threshold_rows: list[dict[str, Any]] = []
    prediction_rows: list[dict[str, Any]] = []
    feature_importance_rows: list[dict[str, Any]] = []
    classifiers: list[dict[str, Any]] = []
    probability_table = pd.DataFrame(
        {
            "sample_id": frame.iloc[split.test].get("sample_id", pd.Series(split.test.astype(str))).astype(str).to_numpy(),
            "class_name": labels_test,
        }
    )

    for fault_index, fault in enumerate(fault_labels, start=1):
        _stop_if_requested(stop_requested)
        y_train = (labels_train == fault).astype(int)
        y_val = (labels_val == fault).astype(int)
        y_test = (labels_test == fault).astype(int)
        if y_train.sum() < 2 or y_val.sum() < 1 or y_test.sum() < 1:
            raise ValueError(f"Not enough positive samples to train {fault}: train={y_train.sum()}, val={y_val.sum()}, test={y_test.sum()}")
        best_model: Pipeline | None = None
        best_candidate = ""
        best_threshold = 0.5
        best_score = -math.inf
        best_validation_metrics: dict[str, float] = {}
        best_threshold_rows: list[dict[str, float]] = []

        for candidate_name, template in candidate_templates.items():
            _stop_if_requested(stop_requested)
            current_job += 1
            _emit(
                progress_callback,
                event="candidate_started",
                branch="hybrid",
                candidate=f"{_display_name(fault)} / {candidate_name.replace('_', ' ').title()}",
                samples=len(split.train),
                current=current_job,
                total=total_jobs,
                message=f"{_display_name(fault)} classifier | fitting {candidate_name.replace('_', ' ')} ({current_job}/{total_jobs})",
            )
            model = clone(template)
            model.fit(x_train, y_train)
            validation_probability = _predict_probability(model, x_val)
            threshold, candidate_threshold_rows = _select_threshold(y_val, validation_probability)
            validation_metrics = _binary_metrics(y_val, validation_probability, threshold)
            score = _validation_score(validation_metrics)
            row = {
                "fault": fault,
                "candidate": candidate_name,
                "selected": False,
                "selection_score": score,
                **{f"validation_{key}": value for key, value in validation_metrics.items()},
            }
            candidate_rows.append(row)
            _emit(
                progress_callback,
                event="iteration_complete",
                branch="hybrid",
                iteration=current_job,
                iterations=total_jobs,
                validation_loss=max(0.0, 1.0 - validation_metrics["average_precision"]),
                validation_accuracy=validation_metrics["accuracy"],
                validation_macro_f1=validation_metrics["f1"],
                best_iteration=current_job,
                learning_rate=0.0,
                message=f"{_display_name(fault)} {candidate_name.replace('_', ' ')} | val F1 {validation_metrics['f1']:.2%} | AUC {validation_metrics['roc_auc']:.2%}",
            )
            if score > best_score:
                best_model = model
                best_candidate = candidate_name
                best_threshold = threshold
                best_score = score
                best_validation_metrics = validation_metrics
                best_threshold_rows = candidate_threshold_rows

        if best_model is None:
            raise RuntimeError(f"No classifier candidate could be trained for {fault}.")
        for row in candidate_rows:
            if row["fault"] == fault and row["candidate"] == best_candidate:
                row["selected"] = True
        for row in best_threshold_rows:
            threshold_rows.append({"fault": fault, **row})

        validation_importance = _feature_importance(best_model, x_val, y_val, feature_names, seed + fault_index)
        for item in validation_importance:
            feature_importance_rows.append({"fault": fault, **item})

        test_probability = _predict_probability(best_model, x_test)
        test_metrics = _binary_metrics(y_test, test_probability, best_threshold)
        test_metrics.update(
            {
                "fault": fault,
                "selected_candidate": best_candidate,
                "validation_selection_score": best_score,
                **{f"selected_validation_{key}": value for key, value in best_validation_metrics.items()},
            }
        )
        metric_rows.append(test_metrics)
        probability_table[f"probability_{fault}"] = test_probability

        fault_report_dir = ensure_run_directory(run, report_root / _safe_name(fault))
        fault_plot_dir = ensure_run_directory(run, plot_root / _safe_name(fault))
        fault_model_dir = ensure_run_directory(run, model_root / _safe_name(fault))
        predictions = pd.DataFrame(
            {
                "sample_id": frame.iloc[split.test].get("sample_id", pd.Series(split.test.astype(str))).astype(str).to_numpy(),
                "class_name": labels_test,
                "target_fault": fault,
                "y_true": y_test,
                "probability": test_probability,
                "prediction": (test_probability >= best_threshold).astype(int),
                "threshold": best_threshold,
            }
        )
        predictions.to_csv(fault_report_dir / "test_predictions.csv", index=False, encoding="utf-8")
        for record in predictions.to_dict("records"):
            prediction_rows.append(record)

        _plot_confusion_matrix(y_test, test_probability, best_threshold, fault, fault_plot_dir / "normalized_confusion_matrix.png")
        _plot_precision_recall(y_test, test_probability, fault, fault_plot_dir / "precision_recall_curve.png")
        _plot_roc(y_test, test_probability, fault, fault_plot_dir / "roc_curve.png")
        _plot_confidence_distribution(y_test, test_probability, fault, fault_plot_dir / "confidence_distribution.png")
        calibration = _plot_calibration(y_test, test_probability, fault, fault_plot_dir / "calibration_reliability.png")
        _plot_threshold_sweep(best_threshold_rows, fault, fault_plot_dir / "threshold_sweep.png")
        _plot_feature_importance([row for row in feature_importance_rows if row["fault"] == fault], fault, fault_plot_dir / "permutation_feature_importance.png")
        test_metrics.update(calibration)

        model_path = fault_model_dir / "best.joblib"
        bundle = {
            "type": "aerocom_binary_fault_classifier",
            "target_fault": fault,
            "selected_candidate": best_candidate,
            "threshold": best_threshold,
            "feature_names": feature_names,
            "model": best_model,
            "validation_metrics": best_validation_metrics,
            "test_metrics": test_metrics,
            "source_feature_csv": str(feature_csv),
            "source_processed_run": str(source_run_root),
        }
        joblib.dump(bundle, model_path)
        classifiers.append(
            {
                "fault": fault,
                "display_name": _display_name(fault),
                "model_path": str(model_path),
                "selected_candidate": best_candidate,
                "threshold": best_threshold,
                "test_f1": test_metrics["f1"],
                "test_accuracy": test_metrics["accuracy"],
                "test_roc_auc": test_metrics["roc_auc"],
                "test_average_precision": test_metrics["average_precision"],
            }
        )
        _emit(
            progress_callback,
            event="branch_complete",
            branch="hybrid",
            test_macro_f1=test_metrics["f1"],
            message=f"{_display_name(fault)} classifier complete | test F1 {test_metrics['f1']:.2%} | threshold {best_threshold:.3f}",
        )

    metric_frame = pd.DataFrame(metric_rows)
    candidate_frame = pd.DataFrame(candidate_rows)
    threshold_frame = pd.DataFrame(threshold_rows)
    prediction_frame = pd.DataFrame(prediction_rows)
    importance_frame = pd.DataFrame(feature_importance_rows)
    probability_table.to_csv(report_root / "test_probabilities_all_faults.csv", index=False, encoding="utf-8")
    metric_frame.to_csv(report_root / "per_fault_test_metrics.csv", index=False, encoding="utf-8")
    candidate_frame.to_csv(report_root / "candidate_validation_metrics.csv", index=False, encoding="utf-8")

    combined_plot_dir = ensure_run_directory(run, plot_root / "combined")
    _plot_combined_bar(metric_frame, "f1", "Per-Fault Test F1", combined_plot_dir / "test_f1_by_fault.png")
    _plot_combined_bar(metric_frame, "roc_auc", "Per-Fault ROC AUC", combined_plot_dir / "test_auc_by_fault.png")
    _plot_combined_bar(metric_frame.rename(columns={"threshold": "selected_threshold"}), "selected_threshold", "Selected Decision Thresholds", combined_plot_dir / "selected_thresholds.png")
    _plot_combined_bar(metric_frame, "positive_support", "Positive Test Support by Fault", combined_plot_dir / "positive_support_by_fault.png")
    _plot_combined_bar(metric_frame, "expected_calibration_error", "Expected Calibration Error by Fault", combined_plot_dir / "calibration_error_by_fault.png")
    _plot_probability_correlation(probability_table, combined_plot_dir / "fault_probability_correlation.png")

    workbook_path = report_root / "hybrid_classifier_training_data.xlsx"
    _write_workbook(
        workbook_path,
        {
            "Summary": pd.DataFrame(
                [
                    {
                        "fault_classifiers": len(classifiers),
                        "samples": len(frame),
                        "numeric_features": len(feature_names),
                        "macro_test_f1": float(metric_frame["f1"].mean()),
                        "macro_test_auc": float(metric_frame["roc_auc"].mean()),
                        "source_feature_csv": str(feature_csv),
                    }
                ]
            ),
            "Per_Fault_Test_Metrics": metric_frame,
            "Candidate_Validation": candidate_frame,
            "Threshold_Sweeps": threshold_frame,
            "Test_Predictions": prediction_frame,
            "Test_Probabilities": probability_table,
            "Feature_Importance": importance_frame,
            "Split_Summary": split_summary,
        },
    )
    manifest = {
        "type": "aerocom_hybrid_fault_classifier_suite",
        "version": 1,
        "source_feature_csv": str(feature_csv),
        "source_processed_run": str(source_run_root),
        "feature_names": feature_names,
        "healthy_class": "healthy",
        "classifiers": classifiers,
        "reports": {
            "workbook": str(workbook_path),
            "per_fault_metrics": str(report_root / "per_fault_test_metrics.csv"),
            "candidate_validation": str(report_root / "candidate_validation_metrics.csv"),
            "test_probabilities": str(report_root / "test_probabilities_all_faults.csv"),
        },
        "plots": {
            "root": str(plot_root),
            "combined": str(combined_plot_dir),
        },
    }
    manifest_path = save_json(run, manifest, "models/hybrid_classifiers/hybrid_classifier_manifest.json")
    latest_manifest = _copy_manifest_to_latest(config, manifest_path, model_root) if publish else None
    summary = {
        "training_mode": "hybrid_fault_classifiers",
        "target_accuracy": config.training.target_accuracy,
        "target_accuracy_met": bool(float(metric_frame["f1"].mean()) >= config.training.target_accuracy),
        "final_system_test_accuracy": float(metric_frame["accuracy"].mean()),
        "final_system_test_macro_f1": float(metric_frame["f1"].mean()),
        "fault_classifiers": classifiers,
        "feature_count": len(feature_names),
        "sample_count": len(frame),
        "source_feature_csv": str(feature_csv),
        "manifest": str(manifest_path),
        "published_manifest": str(latest_manifest) if latest_manifest is not None else "",
        "workbook": str(workbook_path),
        "plot_root": str(plot_root),
        "model_plot_package": {
            "plot_count": len(list(plot_root.rglob("*.png"))),
            "workbook": str(workbook_path),
            "root": str(plot_root),
        },
    }
    save_json(run, summary, "reports/hybrid_classifier_training_summary.json")
    _emit(
        progress_callback,
        event="training_complete",
        message=f"Hybrid classifier suite complete | macro test F1 {summary['final_system_test_macro_f1']:.2%}",
        current=total_jobs,
        total=total_jobs,
    )
    LOGGER.info("Hybrid classifier suite complete: %s", manifest_path)
    return summary
