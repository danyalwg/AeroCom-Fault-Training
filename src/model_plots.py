from __future__ import annotations

import itertools
import json
import math
from pathlib import Path
from typing import Any, Callable

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold, StratifiedKFold, learning_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import label_binarize
from sklearn.decomposition import PCA

from src.config import AppConfig
from src.features import HANDCRAFTED_FEATURES
from src.run_manager import RunContext, ensure_run_parent, save_json


MODEL_SPECS: tuple[dict[str, str], ...] = (
    {
        "key": "stft",
        "name": "STFT CNN",
        "folder": "STFT_CNN",
        "step_label": "Epoch",
        "report": "test_classification_report.json",
    },
    {
        "key": "mel",
        "name": "Mel CNN",
        "folder": "Mel_CNN",
        "step_label": "Epoch",
        "report": "test_classification_report.json",
    },
    {
        "key": "audio_features",
        "name": "Enhanced Feature Classifier",
        "folder": "Enhanced_Feature_Classifier",
        "step_label": "Boosting iteration",
        "report": "classification_report.json",
    },
)

COLORS = {
    "train": "#0F766E",
    "validation": "#2563EB",
    "test": "#EA580C",
    "ensemble": "#7C3AED",
    "muted": "#64748B",
    "danger": "#DC2626",
    "healthy": "#14B8A6",
}


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.is_file():
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except (OSError, ValueError, pd.errors.ParserError):
        return pd.DataFrame()


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError, json.JSONDecodeError):
        return {}


def _finite(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    return result if math.isfinite(result) else default


def _normal_path(value: Any) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    return str(Path(text)).replace("\\", "/").lower()


def _sample_key(row: pd.Series) -> str:
    sample_id = str(row.get("sample_id", "") or "").strip()
    if sample_id:
        return sample_id
    audio = str(row.get("audio_file", "") or "").strip()
    if audio:
        return Path(audio).name.lower()
    sample = str(row.get("sample_path", "") or "").strip()
    if sample:
        return Path(sample).name.lower()
    return f"sample_{int(row.get('dataset_index', row.get('sample_index', 0))):08d}"


def _style(ax: plt.Axes, title: str, xlabel: str = "", ylabel: str = "") -> None:
    ax.set_title(title, fontsize=13, fontweight="bold", color="#0F172A", pad=12)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.22)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _save(fig: plt.Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def _annotate_best_validation(
    ax: plt.Axes,
    step: pd.Series,
    values: pd.Series,
    metric: str,
    step_label: str,
) -> None:
    """Mark the best validation value on a training curve."""
    points = pd.DataFrame(
        {
            "step": pd.to_numeric(step, errors="coerce"),
            "value": pd.to_numeric(values, errors="coerce"),
        }
    ).dropna()
    if points.empty:
        return

    best_index = points["value"].idxmin() if metric == "loss" else points["value"].idxmax()
    best_step = float(points.loc[best_index, "step"])
    best_value = float(points.loc[best_index, "value"])
    midpoint = float(points["step"].min() + points["step"].max()) / 2.0
    horizontal_offset = -18 if best_step > midpoint else 18
    vertical_offset = 34 if metric == "loss" else -38
    horizontal_alignment = "right" if horizontal_offset < 0 else "left"
    step_text = str(int(best_step)) if best_step.is_integer() else f"{best_step:g}"
    value_text = f"{best_value:.4f}" if metric == "loss" else f"{best_value:.2%}"
    metric_text = metric.replace("_", " ").title()

    ax.scatter(
        [best_step],
        [best_value],
        s=58,
        color=COLORS["danger"],
        edgecolor="white",
        linewidth=1.2,
        zorder=5,
    )
    ax.annotate(
        f"Best validation {metric_text}: {value_text}\n{step_label} {step_text}",
        xy=(best_step, best_value),
        xytext=(horizontal_offset, vertical_offset),
        textcoords="offset points",
        ha=horizontal_alignment,
        va="center",
        fontsize=9,
        fontweight="bold",
        color="#7F1D1D",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#FFF7ED", "edgecolor": "#FDBA74", "alpha": 0.96},
        arrowprops={"arrowstyle": "->", "color": COLORS["danger"], "linewidth": 1.5},
        zorder=6,
    )


def _status_plot(path: Path, title: str, message: str) -> Path:
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.axis("off")
    ax.set_title(title, fontsize=14, fontweight="bold", pad=18)
    ax.text(0.5, 0.5, message, ha="center", va="center", wrap=True, fontsize=11, color=COLORS["muted"])
    return _save(fig, path)


def _probability_columns(frame: pd.DataFrame, labels: list[str]) -> list[str]:
    return [f"probability_{label}" for label in labels if f"probability_{label}" in frame.columns]


def _load_metadata(run: RunContext) -> tuple[pd.DataFrame, dict[str, str]]:
    faults = _read_csv(run.metadata_dir / "faults_metadata.csv")
    clips = _read_csv(run.metadata_dir / "clips_metadata.csv")
    features = _read_csv(run.metadata_dir / "features_metadata.csv")
    image_to_audio: dict[str, str] = {}
    for _, row in features.iterrows():
        audio = str(row.get("audio_file", "") or "")
        for key in ("stft_image_file", "mel_image_file"):
            image = str(row.get(key, "") or "")
            if image:
                image_to_audio[_normal_path(image)] = audio
                image_to_audio[Path(image).name.lower()] = audio

    clip_sources = {
        _normal_path(row.get("output_file", "")): str(row.get("source_file", "") or "")
        for _, row in clips.iterrows()
    }
    rows: list[dict[str, Any]] = []
    for _, row in faults.iterrows():
        output = str(row.get("output_file", "") or "")
        source = str(row.get("source_file", "") or "")
        original_source = clip_sources.get(_normal_path(source), source)
        parameters: dict[str, Any] = {}
        try:
            parameters = json.loads(str(row.get("parameters", "{}") or "{}"))
        except (TypeError, ValueError, json.JSONDecodeError):
            pass
        rows.append(
            {
                "audio_file": output,
                "audio_key": _normal_path(output),
                "audio_name": Path(output).name.lower(),
                "class_name": str(row.get("class_name", "") or ""),
                "severity": str(row.get("severity", "unknown") or "unknown"),
                "source_file": original_source,
                "source_id": Path(original_source).stem or "unknown",
                "duration_seconds": _finite(row.get("duration_seconds"), np.nan),
                "snr_db": _finite(parameters.get("snr_db"), np.nan),
                "fault_parameters": json.dumps(parameters, sort_keys=True),
            }
        )
    metadata = pd.DataFrame(rows)
    return metadata, image_to_audio


def _load_branches(run: RunContext, config: AppConfig) -> list[dict[str, Any]]:
    labels = list(config.class_labels)
    metadata, image_to_audio = _load_metadata(run)
    by_audio_path = {row["audio_key"]: row for _, row in metadata.iterrows()} if not metadata.empty else {}
    by_audio_name = {row["audio_name"]: row for _, row in metadata.iterrows()} if not metadata.empty else {}
    branches: list[dict[str, Any]] = []
    for spec in MODEL_SPECS:
        report_dir = run.reports_dir / spec["key"]
        history = _read_csv(report_dir / "training_metrics.csv")
        predictions = _read_csv(report_dir / "test_predictions.csv")
        splits = _read_csv(report_dir / "split_assignments.csv")
        report = _read_json(report_dir / spec["report"])
        if not predictions.empty:
            predictions.insert(0, "model", spec["name"])
            if "audio_file" not in predictions:
                predictions["audio_file"] = ""
            for index, row in predictions.iterrows():
                if not str(row.get("audio_file", "") or "").strip():
                    sample_path = str(row.get("sample_path", "") or "")
                    predictions.at[index, "audio_file"] = image_to_audio.get(
                        _normal_path(sample_path), image_to_audio.get(Path(sample_path).name.lower(), "")
                    )
            predictions["sample_key"] = predictions.apply(_sample_key, axis=1)
            for field in ("severity", "source_file", "source_id", "duration_seconds", "snr_db", "fault_parameters"):
                values: list[Any] = []
                for _, row in predictions.iterrows():
                    existing = row.get(field, "")
                    if field == "source_id" and str(row.get("source_group", "") or "").strip():
                        values.append(str(row.get("source_group")))
                        continue
                    if str(existing or "").strip() and str(existing).lower() not in {"nan", "unknown"}:
                        values.append(existing)
                        continue
                    audio = str(row.get("audio_file", "") or "")
                    meta = by_audio_path.get(_normal_path(audio))
                    if meta is None:
                        meta = by_audio_name.get(Path(audio).name.lower())
                    values.append(meta.get(field, np.nan if field in {"duration_seconds", "snr_db"} else "unknown") if meta is not None else (np.nan if field in {"duration_seconds", "snr_db"} else "unknown"))
                predictions[field] = values
            for column in _probability_columns(predictions, labels):
                predictions[column] = pd.to_numeric(predictions[column], errors="coerce").fillna(0.0)
        if not history.empty:
            history.insert(0, "model", spec["name"])
            history["step_type"] = spec["step_label"]
        if not splits.empty:
            splits["model"] = spec["name"]
            if "audio_file" not in splits:
                splits["audio_file"] = ""
            if "sample_path" in splits:
                for index, row in splits.iterrows():
                    if not str(row.get("audio_file", "") or "").strip():
                        sample_path = str(row.get("sample_path", "") or "")
                        splits.at[index, "audio_file"] = image_to_audio.get(
                            _normal_path(sample_path), image_to_audio.get(Path(sample_path).name.lower(), "")
                        )
            source_ids: list[str] = []
            for _, row in splits.iterrows():
                if str(row.get("source_group", "") or "").strip():
                    source_ids.append(str(row.get("source_group")))
                    continue
                audio = str(row.get("audio_file", "") or "")
                meta = by_audio_path.get(_normal_path(audio))
                if meta is None:
                    meta = by_audio_name.get(Path(audio).name.lower())
                source_ids.append(str(meta.get("source_id", "unknown")) if meta is not None else "unknown")
            splits["source_id"] = source_ids
            splits["sample_key"] = splits.apply(_sample_key, axis=1)
        branches.append(
            {
                "spec": spec,
                "history": history,
                "predictions": predictions,
                "splits": splits,
                "report": report,
                "available": not predictions.empty,
            }
        )
    return branches


def _classification_tables(predictions: pd.DataFrame, labels: list[str], model_name: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if predictions.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    actual = predictions["actual_label"].astype(str)
    predicted = predictions["predicted_label"].astype(str)
    matrix = confusion_matrix(actual, predicted, labels=labels)
    row_sums = matrix.sum(axis=1, keepdims=True)
    normalized = np.divide(matrix, row_sums, out=np.zeros_like(matrix, dtype=float), where=row_sums != 0)
    precision, recall, f1, support = precision_recall_fscore_support(actual, predicted, labels=labels, zero_division=0)
    per_class = pd.DataFrame(
        {
            "model": model_name,
            "class_name": labels,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support.astype(int),
        }
    )
    raw = pd.DataFrame(matrix, index=labels, columns=labels).reset_index(names="actual_class")
    raw.insert(0, "model", model_name)
    norm = pd.DataFrame(normalized, index=labels, columns=labels).reset_index(names="actual_class")
    norm.insert(0, "model", model_name)
    return per_class, raw, norm


def _overall_metrics(predictions: pd.DataFrame, labels: list[str], model_name: str) -> dict[str, Any]:
    actual = predictions["actual_label"].astype(str)
    predicted = predictions["predicted_label"].astype(str)
    result: dict[str, Any] = {
        "model": model_name,
        "accuracy": accuracy_score(actual, predicted),
        "macro_f1": f1_score(actual, predicted, labels=labels, average="macro", zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(actual, predicted),
        "macro_auc_ovr": np.nan,
        "samples": len(predictions),
    }
    probability_columns = _probability_columns(predictions, labels)
    if len(probability_columns) == len(labels):
        try:
            y = label_binarize(actual, classes=labels)
            result["macro_auc_ovr"] = roc_auc_score(y, predictions[probability_columns], average="macro", multi_class="ovr")
        except ValueError:
            pass
    return result


def _training_plots(branch: dict[str, Any], root: Path, tables: dict[str, pd.DataFrame]) -> list[Path]:
    spec = branch["spec"]
    history = branch["history"].copy()
    folder = root / "01_Training" / spec["folder"]
    if history.empty:
        return []
    step = pd.to_numeric(history.get("epoch"), errors="coerce")
    generated: list[Path] = []
    for metric, ylabel, filename in (
        ("accuracy", "Accuracy", "01_training_validation_accuracy.png"),
        ("loss", "Loss", "02_training_validation_loss.png"),
        ("macro_f1", "Macro F1", "03_training_validation_macro_f1.png"),
    ):
        fig, ax = plt.subplots(figsize=(9, 5))
        training_values = pd.to_numeric(history.get(f"train_{metric}", np.nan), errors="coerce")
        validation_values = pd.to_numeric(history.get(f"validation_{metric}", np.nan), errors="coerce")
        ax.plot(step, training_values, label="Training", color=COLORS["train"], linewidth=2)
        ax.plot(step, validation_values, label="Validation", color=COLORS["validation"], linewidth=2)
        _annotate_best_validation(ax, step, validation_values, metric, spec["step_label"])
        _style(ax, f"{spec['name']} - Training and Validation {ylabel}", spec["step_label"], ylabel)
        ax.legend()
        generated.append(_save(fig, folder / filename))

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.step(step, pd.to_numeric(history.get("learning_rate"), errors="coerce"), where="post", color=COLORS["ensemble"], linewidth=2)
    _style(ax, f"{spec['name']} - Learning Rate Schedule", spec["step_label"], "Learning rate")
    generated.append(_save(fig, folder / "04_learning_rate_schedule.png"))

    gap = pd.DataFrame(
        {
            "model": spec["name"],
            "step": step,
            "accuracy_gap": pd.to_numeric(history.get("train_accuracy"), errors="coerce") - pd.to_numeric(history.get("validation_accuracy"), errors="coerce"),
            "macro_f1_gap": pd.to_numeric(history.get("train_macro_f1"), errors="coerce") - pd.to_numeric(history.get("validation_macro_f1"), errors="coerce"),
        }
    )
    tables[f"Gap_{spec['key']}"] = gap
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.axhline(0, color="#94A3B8", linewidth=1)
    ax.plot(step, gap["accuracy_gap"], label="Accuracy gap", color=COLORS["test"], linewidth=2)
    ax.plot(step, gap["macro_f1_gap"], label="Macro F1 gap", color=COLORS["danger"], linewidth=2)
    _style(ax, f"{spec['name']} - Generalization Gap", spec["step_label"], "Training minus validation")
    ax.legend()
    generated.append(_save(fig, folder / "05_generalization_gap.png"))

    validation_f1 = pd.to_numeric(history.get("validation_macro_f1"), errors="coerce")
    best_index = validation_f1.idxmax() if validation_f1.notna().any() else history.index[-1]
    best_step = int(_finite(history.loc[best_index, "epoch"]))
    stopped_step = int(_finite(step.max()))
    stop_table = pd.DataFrame([{"model": spec["name"], "step_type": spec["step_label"], "best_step": best_step, "stopped_step": stopped_step}])
    tables[f"Stopping_{spec['key']}"] = stop_table
    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(["Best step", "Stopped step"], [best_step, stopped_step], color=[COLORS["validation"], COLORS["muted"]])
    ax.bar_label(bars, fmt="%.0f")
    _style(ax, f"{spec['name']} - Best vs Early-Stopping Step", "", spec["step_label"])
    generated.append(_save(fig, folder / "06_best_step_vs_stopped_step.png"))
    return generated


def _test_plots(branch: dict[str, Any], root: Path, labels: list[str], tables: dict[str, pd.DataFrame]) -> list[Path]:
    spec = branch["spec"]
    predictions = branch["predictions"]
    if predictions.empty:
        return []
    folder = root / "02_Test_Set" / spec["folder"]
    per_class, raw_matrix, norm_matrix = _classification_tables(predictions, labels, spec["name"])
    overall = pd.DataFrame([_overall_metrics(predictions, labels, spec["name"])])
    tables[f"PerClass_{spec['key']}"] = per_class
    tables[f"Confusion_{spec['key']}"] = raw_matrix
    tables[f"NormConf_{spec['key']}"] = norm_matrix
    tables[f"Summary_{spec['key']}"] = overall
    generated: list[Path] = []

    matrix_values = norm_matrix[labels].to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(8.5, 7))
    image = ax.imshow(matrix_values, vmin=0, vmax=1, cmap="Blues")
    ax.set_xticks(range(len(labels)), [label.replace("_", " ").title() for label in labels], rotation=35, ha="right")
    ax.set_yticks(range(len(labels)), [label.replace("_", " ").title() for label in labels])
    for row in range(len(labels)):
        for col in range(len(labels)):
            value = matrix_values[row, col]
            ax.text(col, row, f"{value:.0%}", ha="center", va="center", color="white" if value > 0.5 else "#0F172A", fontsize=8)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("Actual class")
    ax.set_title(f"{spec['name']} - Normalized Test Confusion Matrix", fontweight="bold")
    fig.colorbar(image, ax=ax, label="Share of actual class")
    generated.append(_save(fig, folder / "01_normalized_confusion_matrix.png"))

    fig, ax = plt.subplots(figsize=(11, 5.5))
    x = np.arange(len(labels))
    width = 0.25
    for offset, metric, color in ((-width, "precision", COLORS["train"]), (0, "recall", COLORS["validation"]), (width, "f1", COLORS["test"])):
        ax.bar(x + offset, per_class[metric], width, label=metric.replace("f1", "F1").title(), color=color)
    ax.set_xticks(x, [label.replace("_", " ").title() for label in labels], rotation=25, ha="right")
    ax.set_ylim(0, 1.05)
    _style(ax, f"{spec['name']} - Per-Class Precision, Recall and F1", "Class", "Score")
    ax.legend(ncol=3)
    generated.append(_save(fig, folder / "02_per_class_precision_recall_f1.png"))

    metric_names = ["accuracy", "macro_f1", "balanced_accuracy", "macro_auc_ovr"]
    metric_values = [overall.iloc[0][name] for name in metric_names]
    fig, ax = plt.subplots(figsize=(8.5, 5))
    bars = ax.bar([name.replace("_", " ").title().replace("Ovr", "OvR") for name in metric_names], metric_values, color=[COLORS["train"], COLORS["test"], COLORS["validation"], COLORS["ensemble"]])
    ax.set_ylim(0, 1.05)
    ax.bar_label(bars, labels=[f"{value:.1%}" if pd.notna(value) else "N/A" for value in metric_values])
    _style(ax, f"{spec['name']} - Final Test Metrics", "", "Score")
    generated.append(_save(fig, folder / "03_final_test_metric_summary.png"))

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar([label.replace("_", " ").title() for label in labels], per_class["support"], color=COLORS["validation"])
    ax.bar_label(bars, fontsize=8)
    ax.tick_params(axis="x", rotation=25)
    _style(ax, f"{spec['name']} - Test Class Support", "Class", "Samples")
    generated.append(_save(fig, folder / "04_class_support.png"))

    actual = predictions["actual_label"].astype(str)
    predicted = predictions["predicted_label"].astype(str)
    confusions = pd.DataFrame({"actual_class": actual, "predicted_class": predicted})
    confusions = confusions[confusions["actual_class"] != confusions["predicted_class"]]
    confusions = confusions.value_counts().reset_index(name="count").head(12)
    confusions.insert(0, "model", spec["name"])
    tables[f"Misclass_{spec['key']}"] = confusions
    if confusions.empty:
        generated.append(_status_plot(folder / "05_top_misclassification_pairs.png", f"{spec['name']} - Top Misclassifications", "No test-set misclassifications were recorded."))
    else:
        labels_text = [f"{row.actual_class} -> {row.predicted_class}" for row in confusions.itertuples()]
        fig, ax = plt.subplots(figsize=(10, 5.5))
        ax.barh(labels_text[::-1], confusions["count"].to_numpy()[::-1], color=COLORS["danger"])
        _style(ax, f"{spec['name']} - Top Test Misclassification Pairs", "Count", "Actual -> predicted")
        generated.append(_save(fig, folder / "05_top_misclassification_pairs.png"))
    return generated


def _build_ensemble(
    branches: list[dict[str, Any]],
    config: AppConfig,
    summary: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    labels = list(config.class_labels)
    available = [branch for branch in branches if not branch["predictions"].empty]
    if not available:
        return pd.DataFrame(), pd.DataFrame()
    configured_by_key = {
        "stft": config.training.stft_weight,
        "mel": config.training.mel_weight,
        "audio_features": config.training.feature_weight,
    }
    selected_by_key = dict((summary or {}).get("ensemble_weights") or configured_by_key)
    prepared: list[pd.DataFrame] = []
    weights: list[float] = []
    for branch in available:
        spec = branch["spec"]
        frame = branch["predictions"].copy()
        columns = ["sample_key", "actual_label", "severity", "source_file", "source_id", "duration_seconds", "snr_db", "fault_parameters"]
        columns += _probability_columns(frame, labels)
        frame = frame[[column for column in columns if column in frame]].drop_duplicates(["sample_key", "actual_label"])
        frame = frame.rename(columns={f"probability_{label}": f"{spec['key']}__{label}" for label in labels})
        prepared.append(frame)
        weights.append(float(selected_by_key.get(spec["key"], configured_by_key[spec["key"]])))
    merged = prepared[0]
    for frame in prepared[1:]:
        metadata_columns = [column for column in ("severity", "source_file", "source_id", "duration_seconds", "snr_db", "fault_parameters") if column in frame]
        merged = merged.merge(frame.drop(columns=metadata_columns, errors="ignore"), on=["sample_key", "actual_label"], how="inner")
    if merged.empty:
        return pd.DataFrame(), pd.DataFrame()
    normalized_weights = np.asarray(weights, dtype=float)
    normalized_weights /= normalized_weights.sum()
    ensemble = merged[[column for column in ("sample_key", "actual_label", "severity", "source_file", "source_id", "duration_seconds", "snr_db", "fault_parameters") if column in merged]].copy()
    for label in labels:
        vectors = []
        for branch in available:
            column = f"{branch['spec']['key']}__{label}"
            vectors.append(pd.to_numeric(merged[column], errors="coerce").fillna(0.0).to_numpy())
        ensemble[f"probability_{label}"] = np.average(np.vstack(vectors), axis=0, weights=normalized_weights)
    probability_matrix = ensemble[[f"probability_{label}" for label in labels]].to_numpy()
    predicted_indices = np.argmax(probability_matrix, axis=1)
    ensemble["predicted_label"] = [labels[index] for index in predicted_indices]
    ensemble["confidence"] = probability_matrix.max(axis=1)
    ensemble["correct"] = ensemble["predicted_label"] == ensemble["actual_label"]
    for branch in available:
        key = branch["spec"]["key"]
        branch_matrix = merged[[f"{key}__{label}" for label in labels]].to_numpy()
        ensemble[f"prediction_{key}"] = [labels[index] for index in np.argmax(branch_matrix, axis=1)]
    cascade_summary = (summary or {}).get("cascade") or {}
    cascade_prediction_path = Path(str(cascade_summary.get("prediction_csv", "")))
    if cascade_summary.get("retained") and cascade_prediction_path.is_file():
        cascade_predictions = _read_csv(cascade_prediction_path)
        if {"sample_id", "cascade_prediction"}.issubset(cascade_predictions.columns):
            correction = (
                cascade_predictions.drop_duplicates("sample_id")
                .set_index("sample_id")["cascade_prediction"]
                .astype(str)
                .to_dict()
            )
            ensemble["base_predicted_label"] = ensemble["predicted_label"]
            ensemble["predicted_label"] = [
                correction.get(str(sample_key), predicted)
                for sample_key, predicted in zip(ensemble["sample_key"], ensemble["predicted_label"])
            ]
            ensemble["correct"] = ensemble["predicted_label"] == ensemble["actual_label"]
    selection_method = str(((summary or {}).get("ensemble_weight_selection") or {}).get("method", "configured"))
    weight_table = pd.DataFrame(
        {
            "model": [branch["spec"]["name"] for branch in available],
            "configured_weight": [configured_by_key[branch["spec"]["key"]] for branch in available],
            "selected_weight": weights,
            "normalized_weight": normalized_weights,
            "selection_method": selection_method,
        }
    )
    return ensemble, weight_table


def _ensemble_plots(branches: list[dict[str, Any]], ensemble: pd.DataFrame, weights: pd.DataFrame, root: Path, config: AppConfig, tables: dict[str, pd.DataFrame], summary: dict[str, Any]) -> list[Path]:
    if ensemble.empty:
        return []
    labels = list(config.class_labels)
    folder = root / "03_Ensemble"
    generated: list[Path] = []
    per_class, raw_matrix, norm_matrix = _classification_tables(ensemble, labels, "Final Ensemble")
    overall_rows = [_overall_metrics(branch["predictions"], labels, branch["spec"]["name"]) for branch in branches if not branch["predictions"].empty]
    overall_rows.append(_overall_metrics(ensemble, labels, "Final Ensemble"))
    overall = pd.DataFrame(overall_rows)
    tables["Ensemble_Predictions"] = ensemble
    tables["Ensemble_Per_Class"] = per_class
    tables["Ensemble_Confusion"] = raw_matrix
    tables["Ensemble_Summary"] = overall
    tables["Ensemble_Weights"] = weights

    values = norm_matrix[labels].to_numpy(float)
    fig, ax = plt.subplots(figsize=(8.5, 7))
    image = ax.imshow(values, vmin=0, vmax=1, cmap="Purples")
    ax.set_xticks(range(len(labels)), [label.replace("_", " ").title() for label in labels], rotation=35, ha="right")
    ax.set_yticks(range(len(labels)), [label.replace("_", " ").title() for label in labels])
    for row in range(len(labels)):
        for col in range(len(labels)):
            ax.text(col, row, f"{values[row, col]:.0%}", ha="center", va="center", color="white" if values[row, col] > 0.5 else "#0F172A", fontsize=8)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("Actual class")
    ax.set_title("Final Ensemble - Normalized Test Confusion Matrix", fontweight="bold")
    fig.colorbar(image, ax=ax, label="Share of actual class")
    generated.append(_save(fig, folder / "01_final_ensemble_confusion_matrix.png"))

    fig, ax = plt.subplots(figsize=(10, 5.5))
    x = np.arange(len(overall))
    width = 0.25
    for offset, metric, color in ((-width, "accuracy", COLORS["train"]), (0, "macro_f1", COLORS["test"]), (width, "balanced_accuracy", COLORS["validation"])):
        ax.bar(x + offset, overall[metric], width, label=metric.replace("_", " ").title(), color=color)
    ax.set_xticks(x, overall["model"], rotation=20, ha="right")
    ax.set_ylim(0, 1.05)
    _style(ax, "Individual Models vs Final Ensemble", "Model", "Test score")
    ax.legend(ncol=3)
    generated.append(_save(fig, folder / "02_individual_models_vs_ensemble.png"))

    fig, ax = plt.subplots(figsize=(11, 5.5))
    x = np.arange(len(labels))
    width = 0.25
    for offset, metric, color in ((-width, "precision", COLORS["train"]), (0, "recall", COLORS["validation"]), (width, "f1", COLORS["test"])):
        ax.bar(x + offset, per_class[metric], width, label=metric.replace("f1", "F1").title(), color=color)
    ax.set_xticks(x, [label.replace("_", " ").title() for label in labels], rotation=25, ha="right")
    ax.set_ylim(0, 1.05)
    _style(ax, "Final Ensemble - Per-Class Precision, Recall and F1", "Class", "Score")
    ax.legend(ncol=3)
    generated.append(_save(fig, folder / "03_ensemble_per_class_metrics.png"))

    fig, ax = plt.subplots(figsize=(8.5, 5))
    bars = ax.bar(weights["model"], weights["normalized_weight"], color=[COLORS["train"], COLORS["validation"], COLORS["test"]][: len(weights)])
    ax.set_ylim(0, 1)
    ax.bar_label(bars, labels=[f"{value:.1%}" for value in weights["normalized_weight"]])
    ax.tick_params(axis="x", rotation=15)
    _style(ax, "Ensemble Weight Contribution", "Model branch", "Normalized contribution")
    generated.append(_save(fig, folder / "04_ensemble_weight_contribution.png"))

    prediction_columns = [column for column in ensemble if column.startswith("prediction_")]
    names = [next(branch["spec"]["name"] for branch in branches if branch["spec"]["key"] == column.removeprefix("prediction_")) for column in prediction_columns]
    agreement = np.zeros((len(names), len(names)), dtype=float)
    for row, left in enumerate(prediction_columns):
        for col, right in enumerate(prediction_columns):
            agreement[row, col] = float(np.mean(ensemble[left] == ensemble[right]))
    agreement_table = pd.DataFrame(agreement, index=names, columns=names).reset_index(names="model")
    tables["Model_Agreement"] = agreement_table
    fig, ax = plt.subplots(figsize=(7.5, 6))
    image = ax.imshow(agreement, vmin=0, vmax=1, cmap="YlGnBu")
    ax.set_xticks(range(len(names)), names, rotation=25, ha="right")
    ax.set_yticks(range(len(names)), names)
    for row in range(len(names)):
        for col in range(len(names)):
            ax.text(col, row, f"{agreement[row, col]:.1%}", ha="center", va="center")
    ax.set_title("Model Agreement and Disagreement Matrix", fontweight="bold")
    fig.colorbar(image, ax=ax, label="Prediction agreement")
    generated.append(_save(fig, folder / "05_model_agreement_matrix.png"))

    ablation_rows: list[dict[str, Any]] = []
    available = [branch for branch in branches if not branch["predictions"].empty]
    for size in range(1, len(available) + 1):
        for combination in itertools.combinations(available, size):
            combo_keys = [branch["spec"]["key"] for branch in combination]
            combo_names = [branch["spec"]["name"] for branch in combination]
            combo_weights = [float(weights.loc[weights["model"] == name, "normalized_weight"].iloc[0]) for name in combo_names]
            matrix = np.zeros((len(ensemble), len(labels)), dtype=float)
            for branch, weight in zip(combination, combo_weights):
                source = branch["predictions"].drop_duplicates(["sample_key", "actual_label"]).set_index(["sample_key", "actual_label"])
                source = source.reindex(pd.MultiIndex.from_frame(ensemble[["sample_key", "actual_label"]]))
                matrix += source[[f"probability_{label}" for label in labels]].to_numpy() * weight
            matrix /= max(sum(combo_weights), 1e-12)
            predicted = np.asarray(labels)[np.argmax(matrix, axis=1)]
            ablation_rows.append(
                {
                    "combination": " + ".join(combo_names),
                    "member_count": size,
                    "accuracy": accuracy_score(ensemble["actual_label"], predicted),
                    "macro_f1": f1_score(ensemble["actual_label"], predicted, labels=labels, average="macro", zero_division=0),
                }
            )
    ablation = pd.DataFrame(ablation_rows).sort_values(["member_count", "macro_f1"])
    tables["Ensemble_Ablation"] = ablation
    fig, ax = plt.subplots(figsize=(11, 6))
    y = np.arange(len(ablation))
    ax.barh(y - 0.18, ablation["accuracy"], 0.36, label="Accuracy", color=COLORS["validation"])
    ax.barh(y + 0.18, ablation["macro_f1"], 0.36, label="Macro F1", color=COLORS["test"])
    ax.set_yticks(y, ablation["combination"])
    ax.set_xlim(0, 1.02)
    _style(ax, "Ensemble Ablation Study", "Test score", "Model combination")
    ax.legend()
    generated.append(_save(fig, folder / "06_ensemble_ablation_study.png"))

    cascade_summary = summary.get("cascade") if isinstance(summary.get("cascade"), dict) else {}
    if not cascade_summary:
        cascade_summary = _read_json(root.parents[1] / "reports" / "cascade" / "summary.json")
    required = {
        "base_accuracy",
        "cascaded_accuracy",
        "base_macro_f1",
        "cascaded_macro_f1",
        "base_healthy_clipping_f1",
        "cascaded_healthy_clipping_f1",
    }
    if required.issubset(cascade_summary):
        cascade_rows = [
            {
                "system": "Base ensemble",
                "accuracy": float(cascade_summary["base_accuracy"]),
                "macro_f1": float(cascade_summary["base_macro_f1"]),
                "healthy_clipping_f1": float(cascade_summary["base_healthy_clipping_f1"]),
                "retained": bool(cascade_summary.get("retained")),
            },
            {
                "system": "With specialist",
                "accuracy": float(cascade_summary["cascaded_accuracy"]),
                "macro_f1": float(cascade_summary["cascaded_macro_f1"]),
                "healthy_clipping_f1": float(cascade_summary["cascaded_healthy_clipping_f1"]),
                "retained": bool(cascade_summary.get("retained")),
            },
        ]
        cascade_table = pd.DataFrame(cascade_rows)
        tables["Cascade_Comparison"] = cascade_table
        fig, ax = plt.subplots(figsize=(9, 5.5))
        x = np.arange(len(cascade_table))
        width = 0.25
        ax.bar(x - width, cascade_table["accuracy"], width, label="Accuracy", color=COLORS["validation"])
        ax.bar(x, cascade_table["macro_f1"], width, label="Macro F1", color=COLORS["test"])
        ax.bar(
            x + width,
            cascade_table["healthy_clipping_f1"],
            width,
            label="Healthy / clipping F1",
            color=COLORS["ensemble"],
        )
        ax.set_xticks(x, cascade_table["system"])
        ax.set_ylim(0, 1.05)
        _style(ax, "Cascade Before / After Comparison", "System", "Untouched test score")
        ax.legend()
        generated.append(_save(fig, folder / "07_cascade_before_after.png"))
    else:
        tables["Cascade_Comparison"] = pd.DataFrame()
        generated.append(
            _status_plot(
                folder / "07_cascade_before_after.png",
                "Cascade Before / After Comparison",
                "No complete untouched-test before/after metrics were recorded, so no comparison was inferred.",
            )
        )
    return generated


def _calibration_table(predictions: pd.DataFrame, labels: list[str], model_name: str, bins: int = 10) -> tuple[pd.DataFrame, float, float]:
    probability_columns = [f"probability_{label}" for label in labels]
    probabilities = predictions[probability_columns].to_numpy(float)
    confidence = probabilities.max(axis=1)
    predicted = np.asarray(labels)[np.argmax(probabilities, axis=1)]
    correct = predicted == predictions["actual_label"].astype(str).to_numpy()
    edges = np.linspace(0, 1, bins + 1)
    rows: list[dict[str, Any]] = []
    ece = 0.0
    for index in range(bins):
        lower, upper = edges[index], edges[index + 1]
        mask = (confidence >= lower) & (confidence < upper if index < bins - 1 else confidence <= upper)
        count = int(mask.sum())
        accuracy = float(correct[mask].mean()) if count else np.nan
        mean_confidence = float(confidence[mask].mean()) if count else np.nan
        if count:
            ece += count / len(confidence) * abs(accuracy - mean_confidence)
        rows.append({"model": model_name, "bin": index + 1, "lower": lower, "upper": upper, "count": count, "mean_confidence": mean_confidence, "empirical_accuracy": accuracy})
    targets = label_binarize(predictions["actual_label"], classes=labels)
    brier = float(np.mean(np.sum((probabilities - targets) ** 2, axis=1)))
    return pd.DataFrame(rows), float(ece), brier


def _reliability_plots(branches: list[dict[str, Any]], ensemble: pd.DataFrame, root: Path, config: AppConfig, tables: dict[str, pd.DataFrame]) -> list[Path]:
    labels = list(config.class_labels)
    candidates = [(branch["spec"]["name"], branch["predictions"]) for branch in branches if not branch["predictions"].empty]
    if not ensemble.empty:
        candidates.append(("Final Ensemble", ensemble))
    if not candidates:
        return []
    folder = root / "04_Probability_Reliability"
    calibration_frames: list[pd.DataFrame] = []
    score_rows: list[dict[str, Any]] = []
    for name, frame in candidates:
        calibration, ece, brier = _calibration_table(frame, labels, name)
        calibration_frames.append(calibration)
        score_rows.append({"model": name, "expected_calibration_error": ece, "multiclass_brier_score": brier})
    calibration_all = pd.concat(calibration_frames, ignore_index=True)
    scores = pd.DataFrame(score_rows)
    tables["Calibration_Bins"] = calibration_all
    tables["Reliability_Scores"] = scores
    generated: list[Path] = []

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot([0, 1], [0, 1], linestyle="--", color="#94A3B8", label="Perfect calibration")
    for name, _frame in candidates:
        data = calibration_all[(calibration_all["model"] == name) & calibration_all["count"].gt(0)]
        ax.plot(data["mean_confidence"], data["empirical_accuracy"], marker="o", linewidth=1.8, label=name)
    _style(ax, "Calibration / Reliability Diagram", "Mean predicted confidence", "Empirical accuracy")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(fontsize=8)
    generated.append(_save(fig, folder / "01_calibration_reliability_diagram.png"))

    primary_name, primary = candidates[-1]
    probabilities = primary[[f"probability_{label}" for label in labels]].to_numpy(float)
    confidence = probabilities.max(axis=1)
    predicted = np.asarray(labels)[np.argmax(probabilities, axis=1)]
    correct = predicted == primary["actual_label"].astype(str).to_numpy()
    confidence_table = pd.DataFrame({"model": primary_name, "confidence": confidence, "correct": correct})
    tables["Confidence_Distribution"] = confidence_table
    fig, ax = plt.subplots(figsize=(9, 5))
    bins = np.linspace(0, 1, 21)
    ax.hist(confidence[correct], bins=bins, alpha=0.7, label="Correct", color=COLORS["train"])
    ax.hist(confidence[~correct], bins=bins, alpha=0.7, label="Incorrect", color=COLORS["danger"])
    _style(ax, f"{primary_name} - Confidence for Correct vs Incorrect Predictions", "Maximum class probability", "Samples")
    ax.legend()
    generated.append(_save(fig, folder / "02_confidence_correct_vs_incorrect.png"))

    y_binary = label_binarize(primary["actual_label"], classes=labels)
    pr_rows: list[dict[str, Any]] = []
    fig, ax = plt.subplots(figsize=(9, 6))
    for index, label in enumerate(labels):
        precision, recall, thresholds = precision_recall_curve(y_binary[:, index], probabilities[:, index])
        average_precision = average_precision_score(y_binary[:, index], probabilities[:, index])
        ax.plot(recall, precision, linewidth=1.7, label=f"{label.replace('_', ' ').title()} (AP {average_precision:.2f})")
        for point, (precision_value, recall_value) in enumerate(zip(precision, recall)):
            pr_rows.append({"model": primary_name, "class_name": label, "point": point, "precision": precision_value, "recall": recall_value, "threshold": thresholds[point] if point < len(thresholds) else np.nan, "average_precision": average_precision})
    tables["Precision_Recall_Curves"] = pd.DataFrame(pr_rows)
    _style(ax, f"{primary_name} - Per-Class Precision-Recall Curves", "Recall", "Precision")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.legend(fontsize=8, loc="lower left")
    generated.append(_save(fig, folder / "03_per_class_precision_recall_curves.png"))

    entropy = -np.sum(probabilities * np.log2(np.maximum(probabilities, 1e-12)), axis=1)
    entropy /= math.log2(len(labels))
    entropy_table = pd.DataFrame({"model": primary_name, "normalized_entropy": entropy, "correct": correct, "actual_label": primary["actual_label"].to_numpy()})
    tables["Prediction_Entropy"] = entropy_table
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(entropy[correct], bins=20, alpha=0.7, label="Correct", color=COLORS["train"])
    ax.hist(entropy[~correct], bins=20, alpha=0.7, label="Incorrect", color=COLORS["danger"])
    _style(ax, f"{primary_name} - Prediction Entropy", "Normalized entropy (0 certain, 1 uncertain)", "Samples")
    ax.legend()
    generated.append(_save(fig, folder / "04_prediction_entropy_distribution.png"))

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].bar(scores["model"], scores["expected_calibration_error"], color=COLORS["test"])
    axes[1].bar(scores["model"], scores["multiclass_brier_score"], color=COLORS["ensemble"])
    for axis, title, ylabel in ((axes[0], "Expected Calibration Error", "ECE (lower is better)"), (axes[1], "Multiclass Brier Score", "Brier score (lower is better)")):
        axis.set_title(title, fontweight="bold")
        axis.set_ylabel(ylabel)
        axis.tick_params(axis="x", rotation=20)
        axis.grid(True, axis="y", alpha=0.2)
    generated.append(_save(fig, folder / "05_brier_score_and_ece.png"))
    return generated


def _robustness_group(frame: pd.DataFrame, group: str, labels: list[str], minimum: int = 1) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    if frame.empty or group not in frame:
        return pd.DataFrame()
    for value, subset in frame.dropna(subset=[group]).groupby(group, observed=False):
        if len(subset) < minimum:
            continue
        rows.append({group: value, "samples": len(subset), "accuracy": accuracy_score(subset["actual_label"], subset["predicted_label"]), "macro_f1": f1_score(subset["actual_label"], subset["predicted_label"], labels=labels, average="macro", zero_division=0)})
    return pd.DataFrame(rows)


def _dataset_robustness_plots(branches: list[dict[str, Any]], ensemble: pd.DataFrame, root: Path, run: RunContext, config: AppConfig, tables: dict[str, pd.DataFrame]) -> list[Path]:
    folder = root / "05_Dataset_Robustness"
    labels = list(config.class_labels)
    generated: list[Path] = []
    splits = next((branch["splits"] for branch in branches if not branch["splits"].empty), pd.DataFrame())
    if not splits.empty:
        split_counts = splits.groupby(["split", "class_name"]).size().reset_index(name="samples")
        tables["Split_Class_Distribution"] = split_counts
        pivot = split_counts.pivot(index="class_name", columns="split", values="samples").fillna(0).reindex(labels).fillna(0)
        fig, ax = plt.subplots(figsize=(11, 5.5))
        pivot.plot(kind="bar", ax=ax, color=[COLORS["train"], COLORS["test"], COLORS["validation"]][: len(pivot.columns)])
        _style(ax, "Train / Validation / Test Class Distribution", "Class", "Samples")
        ax.tick_params(axis="x", rotation=25)
        generated.append(_save(fig, folder / "01_split_class_distribution.png"))

    severity = _robustness_group(ensemble[ensemble.get("severity", "unknown").astype(str).str.lower().ne("none")] if not ensemble.empty and "severity" in ensemble else pd.DataFrame(), "severity", labels)
    tables["Performance_by_Severity"] = severity
    if severity.empty:
        generated.append(_status_plot(folder / "02_performance_by_fault_severity.png", "Performance by Fault Severity", "Severity metadata was not available for aligned test predictions."))
    else:
        fig, ax = plt.subplots(figsize=(8, 5))
        x = np.arange(len(severity))
        ax.bar(x - 0.18, severity["accuracy"], 0.36, label="Accuracy", color=COLORS["validation"])
        ax.bar(x + 0.18, severity["macro_f1"], 0.36, label="Macro F1", color=COLORS["test"])
        ax.set_xticks(x, severity["severity"].astype(str).str.title())
        ax.set_ylim(0, 1.05)
        _style(ax, "Final Ensemble - Performance by Fault Severity", "Severity", "Score")
        ax.legend()
        generated.append(_save(fig, folder / "02_performance_by_fault_severity.png"))

    source = _robustness_group(ensemble, "source_id", labels, minimum=3)
    if not source.empty:
        source = source.sort_values("samples", ascending=False).head(15)
    tables["Performance_by_Source"] = source
    if source.empty:
        generated.append(_status_plot(folder / "03_performance_by_audio_source.png", "Performance by Audio Source", "Source metadata was not available or no source had enough test samples."))
    else:
        fig, ax = plt.subplots(figsize=(11, 6))
        ax.barh(source["source_id"].astype(str)[::-1], source["accuracy"][::-1], color=COLORS["validation"])
        ax.set_xlim(0, 1.02)
        _style(ax, "Final Ensemble - Performance by Audio Source", "Accuracy", "Source recording")
        generated.append(_save(fig, folder / "03_performance_by_audio_source.png"))

    snr_frame = ensemble[pd.to_numeric(ensemble.get("snr_db"), errors="coerce").notna()].copy() if not ensemble.empty and "snr_db" in ensemble else pd.DataFrame()
    snr = _robustness_group(snr_frame, "snr_db", labels)
    tables["Performance_by_SNR"] = snr
    if snr.empty:
        generated.append(_status_plot(folder / "04_performance_by_snr.png", "Performance by Signal-to-Noise Ratio", "SNR metadata applies to generated noise samples and was not available in the aligned test set."))
    else:
        snr = snr.sort_values("snr_db")
        fig, ax = plt.subplots(figsize=(8.5, 5))
        ax.plot(snr["snr_db"], snr["accuracy"], marker="o", label="Accuracy", color=COLORS["validation"])
        ax.plot(snr["snr_db"], snr["macro_f1"], marker="o", label="Macro F1", color=COLORS["test"])
        ax.set_ylim(0, 1.05)
        _style(ax, "Final Ensemble - Performance by SNR", "SNR (dB)", "Score")
        ax.legend()
        generated.append(_save(fig, folder / "04_performance_by_snr.png"))

    duration = pd.DataFrame()
    if not ensemble.empty and "duration_seconds" in ensemble and pd.to_numeric(ensemble["duration_seconds"], errors="coerce").notna().any():
        duration_frame = ensemble.copy()
        duration_frame["duration_bin"] = pd.cut(pd.to_numeric(duration_frame["duration_seconds"], errors="coerce"), bins=min(5, max(1, duration_frame["duration_seconds"].nunique())), duplicates="drop")
        duration = _robustness_group(duration_frame, "duration_bin", labels)
        if not duration.empty:
            duration["duration_bin"] = duration["duration_bin"].astype(str)
    tables["Performance_by_Duration"] = duration
    if duration.empty:
        generated.append(_status_plot(folder / "05_performance_by_clip_duration.png", "Performance by Clip Duration", "All evaluated clips have one standardized duration, so no duration comparison is mathematically available."))
    else:
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.plot(duration["duration_bin"], duration["accuracy"], marker="o", label="Accuracy", color=COLORS["validation"])
        ax.plot(duration["duration_bin"], duration["macro_f1"], marker="o", label="Macro F1", color=COLORS["test"])
        ax.set_ylim(0, 1.05)
        ax.tick_params(axis="x", rotation=20)
        _style(ax, "Final Ensemble - Performance by Clip Duration", "Duration range (seconds)", "Score")
        ax.legend()
        generated.append(_save(fig, folder / "05_performance_by_clip_duration.png"))

    learning_data = pd.DataFrame()
    feature_branch = next((branch for branch in branches if branch["spec"]["key"] == "audio_features" and not branch["predictions"].empty), None)
    feature_summary = _read_json(run.reports_dir / "audio_features" / "summary.json")
    feature_csv = Path(str(feature_summary.get("feature_csv", run.metadata_dir / "audio_features.csv")))
    model_path = run.models_dir / "audio_features" / "best.joblib"
    if feature_branch is not None and feature_csv.is_file() and model_path.is_file():
        feature_frame = _read_csv(feature_csv)
        try:
            bundle = joblib.load(model_path)
            names = list(bundle.get("feature_names") or HANDCRAFTED_FEATURES)
            usable = feature_frame.dropna(subset=["class_name"]).copy()
            if len(usable) > 20_000:
                per_class = max(1, 20_000 // max(1, usable["class_name"].nunique()))
                sampled_groups = []
                for _class_name, group in usable.groupby("class_name", observed=False):
                    sampled_groups.append(
                        group.sample(
                            min(len(group), per_class),
                            random_state=config.dataset.random_seed,
                        )
                    )
                usable = pd.concat(sampled_groups, ignore_index=True)
            training_config = bundle.get("training_config") or {}
            selected_name = str(training_config.get("selected_classifier", "hist_gradient_boosting"))
            selected_step = max(1, int(training_config.get("selected_iteration", 50) or 50))
            if selected_name == "extra_trees":
                estimator: Any = ExtraTreesClassifier(
                    n_estimators=selected_step,
                    class_weight="balanced_subsample",
                    max_features="sqrt",
                    n_jobs=-1,
                    random_state=config.dataset.random_seed,
                )
            elif selected_name == "random_forest":
                estimator = RandomForestClassifier(
                    n_estimators=selected_step,
                    class_weight="balanced_subsample",
                    max_features="sqrt",
                    n_jobs=-1,
                    random_state=config.dataset.random_seed,
                )
            else:
                estimator = HistGradientBoostingClassifier(
                    learning_rate=0.045,
                    max_iter=selected_step,
                    max_leaf_nodes=config.training.feature_max_leaf_nodes,
                    min_samples_leaf=config.training.feature_min_samples_leaf,
                    class_weight="balanced",
                    early_stopping=False,
                    random_state=config.dataset.random_seed,
                )
            learning_pipeline = Pipeline(
                [
                    ("impute", SimpleImputer(strategy="median")),
                    ("variance", VarianceThreshold()),
                    ("classifier", estimator),
                ]
            )
            groups = usable["source_group"].astype(str) if "source_group" in usable else None
            cv: Any = (
                GroupKFold(n_splits=3)
                if groups is not None and groups.nunique() >= 3
                else StratifiedKFold(n_splits=3, shuffle=True, random_state=config.dataset.random_seed)
            )
            sizes, train_scores, validation_scores = learning_curve(
                learning_pipeline,
                usable[names].astype(float),
                usable["class_name"].astype(str),
                groups=groups,
                train_sizes=np.linspace(0.2, 1.0, 5),
                cv=cv,
                scoring="f1_macro",
                n_jobs=1,
                shuffle=True,
                random_state=config.dataset.random_seed,
            )
            learning_data = pd.DataFrame(
                {
                    "selected_classifier": selected_name,
                    "source_group_cv": isinstance(cv, GroupKFold),
                    "available_samples": len(feature_frame),
                    "curve_sample_size": len(usable),
                    "training_samples": sizes,
                    "train_macro_f1_mean": train_scores.mean(axis=1),
                    "train_macro_f1_std": train_scores.std(axis=1),
                    "validation_macro_f1_mean": validation_scores.mean(axis=1),
                    "validation_macro_f1_std": validation_scores.std(axis=1),
                }
            )
        except Exception:
            learning_data = pd.DataFrame()
    tables["Learning_Curve"] = learning_data
    if learning_data.empty:
        generated.append(_status_plot(folder / "06_learning_curve_by_dataset_size.png", "Learning Curve by Dataset Size", "A leakage-free learning curve requires the trained feature pipeline and feature table from this run."))
    else:
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.plot(learning_data["training_samples"], learning_data["train_macro_f1_mean"], marker="o", label="Training", color=COLORS["train"])
        ax.plot(learning_data["training_samples"], learning_data["validation_macro_f1_mean"], marker="o", label="Cross-validation", color=COLORS["validation"])
        ax.fill_between(learning_data["training_samples"], learning_data["validation_macro_f1_mean"] - learning_data["validation_macro_f1_std"], learning_data["validation_macro_f1_mean"] + learning_data["validation_macro_f1_std"], color=COLORS["validation"], alpha=0.15)
        ax.set_ylim(0, 1.05)
        _style(ax, "Enhanced Feature Classifier - Learning Curve by Dataset Size", "Training samples", "Macro F1")
        ax.legend()
        generated.append(_save(fig, folder / "06_learning_curve_by_dataset_size.png"))

    leakage_rows: list[dict[str, Any]] = []
    if not splits.empty and "source_id" in splits:
        audit = splits.copy()
        audit = audit[audit["source_id"].astype(str).str.lower().ne("unknown")]
        split_sources = {name: set(group["source_id"].dropna().astype(str)) for name, group in audit.groupby("split")}
        for left, right in itertools.combinations(sorted(split_sources), 2):
            overlap = split_sources[left] & split_sources[right]
            leakage_rows.append({"split_pair": f"{left} vs {right}", "left_sources": len(split_sources[left]), "right_sources": len(split_sources[right]), "overlapping_sources": len(overlap), "overlap_rate": len(overlap) / max(1, min(len(split_sources[left]), len(split_sources[right])))})
    leakage = pd.DataFrame(leakage_rows)
    tables["Source_Leakage_Audit"] = leakage
    if leakage.empty:
        generated.append(_status_plot(folder / "07_source_leakage_audit.png", "Source Leakage Audit", "Original source identifiers were unavailable for split-level leakage analysis."))
    else:
        fig, ax = plt.subplots(figsize=(8.5, 5))
        bars = ax.bar(leakage["split_pair"], leakage["overlapping_sources"], color=np.where(leakage["overlapping_sources"].gt(0), COLORS["danger"], COLORS["train"]))
        ax.bar_label(bars)
        _style(ax, "Source Leakage Audit", "Split comparison", "Overlapping original sources")
        generated.append(_save(fig, folder / "07_source_leakage_audit.png"))
    return generated


def _feature_model_plots(branches: list[dict[str, Any]], root: Path, run: RunContext, config: AppConfig, tables: dict[str, pd.DataFrame]) -> list[Path]:
    folder = root / "06_Feature_Model"
    feature_summary = _read_json(run.reports_dir / "audio_features" / "summary.json")
    feature_csv = Path(str(feature_summary.get("feature_csv", run.metadata_dir / "audio_features.csv")))
    model_path = run.models_dir / "audio_features" / "best.joblib"
    frame = _read_csv(feature_csv)
    if frame.empty or not model_path.is_file():
        return [_status_plot(folder / f"{index:02d}_{name}.png", title, "The feature table and trained feature model are required for this plot.") for index, name, title in (
            (1, "permutation_feature_importance", "Permutation Feature Importance"),
            (2, "shap_feature_summary", "SHAP Feature Summary"),
            (3, "feature_distribution_by_class", "Feature Distribution by Class"),
            (4, "feature_correlation_heatmap", "Feature Correlation Heatmap"),
            (5, "pca_projection", "Two-Dimensional PCA Projection"),
        )]
    try:
        bundle = joblib.load(model_path)
        pipeline = bundle["pipeline"]
        feature_names = list(bundle.get("feature_names") or HANDCRAFTED_FEATURES)
        label_to_index = dict(bundle.get("label_to_index") or {})
        usable = frame.dropna(subset=["class_name"]).copy()
        x = usable[feature_names].astype(float)
        y = usable["class_name"].astype(str)
    except Exception:
        return [_status_plot(folder / "01_permutation_feature_importance.png", "Feature Model Diagnostics", "The saved feature model could not be loaded for explanation.")]
    tables["Feature_Values"] = usable[[column for column in ("audio_file", "class_name", *feature_names) if column in usable]]
    generated: list[Path] = []

    test_predictions = next((branch["predictions"] for branch in branches if branch["spec"]["key"] == "audio_features"), pd.DataFrame())
    if not test_predictions.empty and "audio_file" in test_predictions:
        test_names = {Path(str(value)).name.lower() for value in test_predictions["audio_file"]}
        test_mask = usable["audio_file"].map(lambda value: Path(str(value)).name.lower() in test_names)
        x_eval, y_eval = x[test_mask], y[test_mask]
    else:
        x_eval, y_eval = x, y
    if len(x_eval) > 2000:
        sample = x_eval.sample(2000, random_state=config.dataset.random_seed)
        y_eval = y_eval.loc[sample.index]
        x_eval = sample
    y_eval_encoded = y_eval.map(label_to_index)
    valid_eval = y_eval_encoded.notna()
    x_eval = x_eval.loc[valid_eval]
    y_eval_encoded = y_eval_encoded.loc[valid_eval].astype(int)
    importance = permutation_importance(
        pipeline,
        x_eval.to_numpy(),
        y_eval_encoded.to_numpy(),
        scoring="f1_macro",
        n_repeats=5,
        random_state=config.dataset.random_seed,
        n_jobs=1,
    )
    importance_table = pd.DataFrame(
        {
            "feature": feature_names,
            "importance_mean": importance.importances_mean,
            "importance_std": importance.importances_std,
        }
    ).sort_values("importance_mean", ascending=False)
    tables["Feature_Importance"] = importance_table
    top = importance_table.head(15).sort_values("importance_mean")
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(top["feature"], top["importance_mean"], xerr=top["importance_std"], color=COLORS["train"], alpha=0.85)
    _style(ax, "Enhanced Feature Classifier - Permutation Importance", "Decrease in macro F1 after permutation", "Feature")
    generated.append(_save(fig, folder / "01_permutation_feature_importance.png"))

    shap_table = pd.DataFrame()
    try:
        import shap

        shap_sample = x_eval.sample(min(300, len(x_eval)), random_state=config.dataset.random_seed)
        background = x.sample(min(80, len(x)), random_state=config.dataset.random_seed)
        explainer = shap.Explainer(pipeline.predict_proba, background)
        values = explainer(shap_sample, max_evals=max(2 * len(feature_names) + 1, 100))
        shap_values = np.asarray(values.values)
        if shap_values.ndim == 3:
            mean_abs = np.mean(np.abs(shap_values), axis=(0, 2))
        else:
            mean_abs = np.mean(np.abs(shap_values), axis=0)
        shap_table = pd.DataFrame({"feature": feature_names, "mean_absolute_shap": mean_abs}).sort_values("mean_absolute_shap", ascending=False)
        top_shap = shap_table.head(15).sort_values("mean_absolute_shap")
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.barh(top_shap["feature"], top_shap["mean_absolute_shap"], color=COLORS["ensemble"])
        _style(ax, "Enhanced Feature Classifier - SHAP Feature Summary", "Mean absolute SHAP value", "Feature")
        generated.append(_save(fig, folder / "02_shap_feature_summary.png"))
    except Exception as exc:
        generated.append(_status_plot(folder / "02_shap_feature_summary.png", "SHAP Feature Summary", f"SHAP explanation could not be calculated: {type(exc).__name__}. The workbook records no fabricated SHAP values."))
    tables["SHAP_Summary"] = shap_table

    selected_features = importance_table.head(min(6, len(importance_table)))["feature"].tolist()
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for axis, feature in zip(axes.flat, selected_features):
        groups = [usable.loc[usable["class_name"] == label, feature].dropna().to_numpy() for label in config.class_labels]
        axis.boxplot(groups, tick_labels=[label.replace("_", " ").title() for label in config.class_labels], showfliers=False)
        axis.set_title(feature.replace("_", " ").title(), fontsize=10, fontweight="bold")
        axis.tick_params(axis="x", rotation=35, labelsize=7)
        axis.grid(True, axis="y", alpha=0.2)
    for axis in axes.flat[len(selected_features):]:
        axis.axis("off")
    fig.suptitle("Most Important Feature Distributions by Class", fontsize=14, fontweight="bold")
    generated.append(_save(fig, folder / "03_feature_distribution_by_class.png"))

    correlation = x.corr()
    tables["Feature_Correlation"] = correlation.reset_index(names="feature")
    fig, ax = plt.subplots(figsize=(11, 9))
    image = ax.imshow(correlation.to_numpy(), vmin=-1, vmax=1, cmap="coolwarm")
    ax.set_xticks(range(len(feature_names)), feature_names, rotation=75, ha="right", fontsize=7)
    ax.set_yticks(range(len(feature_names)), feature_names, fontsize=7)
    ax.set_title("Enhanced Feature Classifier - Feature Correlation", fontweight="bold")
    fig.colorbar(image, ax=ax, label="Pearson correlation")
    generated.append(_save(fig, folder / "04_feature_correlation_heatmap.png"))

    transformed = pipeline.named_steps["impute"].transform(x)
    if "variance" in pipeline.named_steps:
        transformed = pipeline.named_steps["variance"].transform(transformed)
    projection = PCA(n_components=2, random_state=config.dataset.random_seed).fit_transform(transformed)
    pca_table = pd.DataFrame({"pca_1": projection[:, 0], "pca_2": projection[:, 1], "class_name": y.to_numpy()})
    tables["PCA_Projection"] = pca_table
    fig, ax = plt.subplots(figsize=(9, 6))
    for label in config.class_labels:
        subset = pca_table[pca_table["class_name"] == label]
        ax.scatter(subset["pca_1"], subset["pca_2"], s=12, alpha=0.55, label=label.replace("_", " ").title())
    _style(ax, "Enhanced Acoustic Features - Two-Dimensional PCA", "Principal component 1", "Principal component 2")
    ax.legend(fontsize=8, markerscale=1.5)
    generated.append(_save(fig, folder / "05_pca_projection.png"))
    return generated


def _write_workbook(run: RunContext, config: AppConfig, tables: dict[str, pd.DataFrame], generated: list[Path], root: Path) -> Path:
    workbook_path = ensure_run_parent(run, "reports/model_training_reproducibility.xlsx")
    dictionary_rows = [
        {"sheet": "Training_History", "purpose": "Every recorded CNN epoch and feature-model boosting iteration."},
        {"sheet": "Split_Assignments", "purpose": "Auditable train, validation, and test membership for each model branch."},
        {"sheet": "Test_Predictions", "purpose": "Per-sample actual class, predicted class, probabilities, and audio metadata."},
        {"sheet": "Ensemble_Predictions", "purpose": "Aligned weighted ensemble probabilities and final predictions."},
        {"sheet": "Per_Class_Metrics", "purpose": "Precision, recall, F1, and support used by test and ensemble plots."},
        {"sheet": "Confusion_Matrices", "purpose": "Raw and normalized confusion values for every model."},
        {"sheet": "Calibration_Bins", "purpose": "Confidence bins, empirical accuracy, Brier score, and ECE source data."},
        {"sheet": "Precision_Recall", "purpose": "Per-class precision-recall points and thresholds."},
        {"sheet": "Ensemble_Summary", "purpose": "Final standalone-model and ensemble test metrics."},
        {"sheet": "Ensemble_Weights", "purpose": "Configured and normalized branch contributions."},
        {"sheet": "Cascade_Comparison", "purpose": "Base/cascade availability and before-after metrics when recorded."},
        {"sheet": "Confidence_Dist", "purpose": "Per-sample confidence and correctness behind the confidence histogram."},
        {"sheet": "Prediction_Entropy", "purpose": "Per-sample normalized entropy and correctness."},
        {"sheet": "Robustness", "purpose": "Severity, source, SNR, duration, learning-curve, and leakage audit data."},
        {"sheet": "Feature_Values", "purpose": "Raw handcrafted measurements used by the feature classifier."},
        {"sheet": "Feature_Candidates", "purpose": "Validation comparison and full tuning history for supported feature classifiers."},
        {"sheet": "Feature_Importance", "purpose": "Permutation and SHAP summary values."},
        {"sheet": "Plot_Index", "purpose": "Relative paths and categories for every generated PNG."},
    ]
    history = pd.concat([frame for key, frame in tables.items() if key.startswith("History_") and not frame.empty], ignore_index=True) if any(key.startswith("History_") and not frame.empty for key, frame in tables.items()) else pd.DataFrame()
    splits = pd.concat([frame for key, frame in tables.items() if key.startswith("Splits_") and not frame.empty], ignore_index=True) if any(key.startswith("Splits_") and not frame.empty for key, frame in tables.items()) else pd.DataFrame()
    tests = pd.concat([frame for key, frame in tables.items() if key.startswith("Predictions_") and not frame.empty], ignore_index=True) if any(key.startswith("Predictions_") and not frame.empty for key, frame in tables.items()) else pd.DataFrame()
    per_class = pd.concat([frame for key, frame in tables.items() if key.startswith("PerClass_") and not frame.empty] + ([tables["Ensemble_Per_Class"]] if "Ensemble_Per_Class" in tables and not tables["Ensemble_Per_Class"].empty else []), ignore_index=True) if any(key.startswith("PerClass_") and not frame.empty for key, frame in tables.items()) or ("Ensemble_Per_Class" in tables and not tables["Ensemble_Per_Class"].empty) else pd.DataFrame()
    confusion_parts: list[pd.DataFrame] = []
    for key, frame in tables.items():
        if (key.startswith("Confusion_") or key.startswith("NormConf_")) and not frame.empty:
            item = frame.copy()
            item.insert(1, "matrix_type", "normalized" if key.startswith("NormConf_") else "raw")
            confusion_parts.append(item)
    if "Ensemble_Confusion" in tables and not tables["Ensemble_Confusion"].empty:
        item = tables["Ensemble_Confusion"].copy()
        item.insert(1, "matrix_type", "raw")
        confusion_parts.append(item)
    confusion_all = pd.concat(confusion_parts, ignore_index=True) if confusion_parts else pd.DataFrame()
    robustness_keys = ["Performance_by_Severity", "Performance_by_Source", "Performance_by_SNR", "Performance_by_Duration", "Learning_Curve", "Source_Leakage_Audit"]
    robustness_parts = []
    for key in robustness_keys:
        frame = tables.get(key, pd.DataFrame())
        if not frame.empty:
            item = frame.copy()
            item.insert(0, "analysis", key)
            robustness_parts.append(item)
    robustness = pd.concat(robustness_parts, ignore_index=True, sort=False) if robustness_parts else pd.DataFrame()
    plot_index = pd.DataFrame(
        {
            "category": [path.relative_to(root).parts[0] for path in generated],
            "plot_name": [path.stem.replace("_", " ").title() for path in generated],
            "relative_path": [str(path.relative_to(root)) for path in generated],
        }
    )
    export = {
        "Data_Dictionary": pd.DataFrame(dictionary_rows),
        "Run_Config": pd.DataFrame([config.to_serializable_dict()]),
        "Training_History": history,
        "Split_Assignments": splits,
        "Test_Predictions": tests,
        "Ensemble_Predictions": tables.get("Ensemble_Predictions", pd.DataFrame()),
        "Per_Class_Metrics": per_class,
        "Confusion_Matrices": confusion_all,
        "Calibration_Bins": tables.get("Calibration_Bins", pd.DataFrame()),
        "Reliability_Scores": tables.get("Reliability_Scores", pd.DataFrame()),
        "Precision_Recall": tables.get("Precision_Recall_Curves", pd.DataFrame()),
        "Ensemble_Summary": tables.get("Ensemble_Summary", pd.DataFrame()),
        "Ensemble_Weights": tables.get("Ensemble_Weights", pd.DataFrame()),
        "Ensemble_Ablation": tables.get("Ensemble_Ablation", pd.DataFrame()),
        "Model_Agreement": tables.get("Model_Agreement", pd.DataFrame()),
        "Cascade_Comparison": tables.get("Cascade_Comparison", pd.DataFrame()),
        "Confidence_Dist": tables.get("Confidence_Distribution", pd.DataFrame()),
        "Prediction_Entropy": tables.get("Prediction_Entropy", pd.DataFrame()),
        "Robustness": robustness,
        "Feature_Values": tables.get("Feature_Values", pd.DataFrame()),
        "Feature_Candidates": tables.get("Feature_Candidates", pd.DataFrame()),
        "Feature_Importance": tables.get("Feature_Importance", pd.DataFrame()),
        "SHAP_Summary": tables.get("SHAP_Summary", pd.DataFrame()),
        "Feature_Correlation": tables.get("Feature_Correlation", pd.DataFrame()),
        "PCA_Projection": tables.get("PCA_Projection", pd.DataFrame()),
        "Plot_Index": plot_index,
    }
    with pd.ExcelWriter(workbook_path, engine="xlsxwriter") as writer:
        workbook = writer.book
        header = workbook.add_format({"bold": True, "font_color": "white", "bg_color": "#0F766E", "border": 0, "align": "center"})
        percent = workbook.add_format({"num_format": "0.00%"})
        for sheet_name, frame in export.items():
            safe_name = sheet_name[:31]
            output = frame if not frame.empty else pd.DataFrame({"status": ["No applicable data was recorded for this run."]})
            output.to_excel(writer, sheet_name=safe_name, index=False)
            worksheet = writer.sheets[safe_name]
            worksheet.freeze_panes(1, 0)
            worksheet.autofilter(0, 0, max(0, len(output)), max(0, len(output.columns) - 1))
            worksheet.set_row(0, 24, header)
            for index, column in enumerate(output.columns):
                width = min(48, max(12, len(str(column)) + 2, int(output[column].astype(str).str.len().quantile(0.90)) + 2 if len(output) else 12))
                cell_format = percent if any(token in str(column).lower() for token in ("accuracy", "precision", "recall", "f1", "weight", "rate", "confidence", "error")) else None
                worksheet.set_column(index, index, width, cell_format)
    return workbook_path


def generate_model_plot_package(
    run: RunContext,
    config: AppConfig,
    summary: dict[str, Any] | None = None,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Generate the requested evidence-backed plot suite and reproducibility workbook."""
    def report(current: int, total: int, message: str) -> None:
        if progress_callback is not None:
            progress_callback(
                {
                    "event": "plot_progress",
                    "current": current,
                    "total": total,
                    "message": message,
                }
            )

    root = run.plots_dir / "model_training_report"
    index_path = root / "plot_index.txt"
    workbook_path = run.reports_dir / "model_training_reproducibility.xlsx"
    existing_plots = sorted(root.rglob("*.png")) if root.is_dir() else []
    if (
        index_path.is_file()
        and workbook_path.is_file()
        and workbook_path.stat().st_size > 0
        and existing_plots
    ):
        payload = {
            "plot_root": str(root),
            "plot_index": str(index_path),
            "plot_count": len(existing_plots),
            "plots": [str(path) for path in existing_plots],
            "workbook": str(workbook_path),
            "workbook_sheets": 26,
        }
        save_json(run, payload, "reports/model_plot_package.json")
        report(8, 8, f"Reused {len(existing_plots)} completed plots and the reproducibility workbook")
        return payload

    report(0, 8, "Loading saved training and test evidence")
    branches = _load_branches(run, config)
    tables: dict[str, pd.DataFrame] = {}
    for branch in branches:
        key = branch["spec"]["key"]
        tables[f"History_{key}"] = branch["history"]
        tables[f"Splits_{key}"] = branch["splits"]
        tables[f"Predictions_{key}"] = branch["predictions"]
    candidate_comparison = _read_csv(run.reports_dir / "audio_features" / "candidate_comparison.csv")
    candidate_history = _read_csv(run.reports_dir / "audio_features" / "candidate_history.csv")
    candidate_parts: list[pd.DataFrame] = []
    if not candidate_comparison.empty:
        comparison = candidate_comparison.copy()
        comparison.insert(0, "record_type", "candidate_summary")
        candidate_parts.append(comparison)
    if not candidate_history.empty:
        history = candidate_history.copy()
        history.insert(0, "record_type", "candidate_iteration")
        candidate_parts.append(history)
    tables["Feature_Candidates"] = (
        pd.concat(candidate_parts, ignore_index=True, sort=False)
        if candidate_parts
        else pd.DataFrame()
    )
    generated: list[Path] = []
    for branch in branches:
        generated.extend(_training_plots(branch, root, tables))
        generated.extend(_test_plots(branch, root, list(config.class_labels), tables))
    report(1, 8, "Generated individual training and test-set plots")
    ensemble, weights = _build_ensemble(branches, config, summary)
    generated.extend(_ensemble_plots(branches, ensemble, weights, root, config, tables, summary or {}))
    report(2, 8, "Generated ensemble comparison, ablation, and cascade plots")
    generated.extend(_reliability_plots(branches, ensemble, root, config, tables))
    report(3, 8, "Generated calibration and confidence-reliability plots")
    generated.extend(_dataset_robustness_plots(branches, ensemble, root, run, config, tables))
    report(5, 8, "Generated dataset robustness and leakage plots")
    generated.extend(_feature_model_plots(branches, root, run, config, tables))
    report(6, 8, "Generated feature-importance and projection plots")

    index_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "AeroCom Model Training Evidence Package",
        f"Run: {run.root.name}",
        f"Plots generated: {len(generated)}",
        "",
        *[str(path.relative_to(root)) for path in generated],
    ]
    index_path.write_text("\n".join(lines), encoding="utf-8")
    report(7, 8, "Writing reproducibility workbook")
    workbook_path = _write_workbook(run, config, tables, generated, root)
    payload = {
        "plot_root": str(root),
        "plot_index": str(index_path),
        "plot_count": len(generated),
        "plots": [str(path) for path in generated],
        "workbook": str(workbook_path),
        "workbook_sheets": 26,
    }
    save_json(run, payload, "reports/model_plot_package.json")
    report(8, 8, f"Saved {len(generated)} plots and the reproducibility workbook")
    return payload
