from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any, Callable

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QIcon, QPalette
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QStackedWidget,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QToolButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from src.config import DatasetSettings, TrainingSettings


COLORS = {
    "canvas": "#07101c",
    "sidebar": "#081525",
    "panel": "#0e1928",
    "panel_alt": "#0a1421",
    "border": "#263b55",
    "border_soft": "#1b3049",
    "text": "#f4f7fb",
    "muted": "#9bb8d6",
    "accent": "#22c7b8",
    "accent_dark": "#103d3a",
    "accent_soft": "#dff5ff",
    "blue": "#63a9ff",
    "warning": "#ffb454",
    "danger": "#ff7085",
    "success": "#55ddb1",
}


PARAMETER_HELP: dict[str, tuple[str, str]] = {
    "epochs": (
        "Maximum training steps",
        "Maximum passes over the training split for each CNN. Early stopping can finish sooner. "
        "Use 200 for a full reference run and rely on early stopping if validation macro F1 stops improving.",
    ),
    "batch_size": (
        "Batch size",
        "Samples processed before one optimizer update. Larger values can improve GPU throughput but use more memory. "
        "Use 16 or 32 on modest GPUs and increase only after confirming memory headroom.",
    ),
    "learning_rate": (
        "Learning rate",
        "Optimizer step size. A value that is too high produces unstable validation loss; one that is too low learns slowly. "
        "0.0003 is a conservative AdamW starting point for the included residual CNN.",
    ),
    "early_stopping_patience": (
        "Early-stopping patience",
        "Number of steps without a meaningful validation macro-F1 improvement before stopping. "
        "The best checkpoint is retained independently from the last checkpoint.",
    ),
    "weight_decay": (
        "Weight decay",
        "AdamW or SGD regularization that discourages unnecessarily large weights. Increase it when training performance "
        "continues improving while validation performance degrades.",
    ),
    "min_delta": (
        "Minimum improvement",
        "Smallest validation macro-F1 gain counted as real progress. Larger values stop sooner; very small values can treat noise as improvement.",
    ),
    "gradient_clip_norm": (
        "Gradient clipping",
        "Maximum gradient norm before an optimizer step. It protects against unstable updates. Set to 0 only when clipping is intentionally disabled.",
    ),
    "scheduler_patience": (
        "Scheduler patience",
        "Validation steps without improvement before Reduce-on-Plateau lowers the learning rate.",
    ),
    "scheduler_factor": (
        "Scheduler reduction factor",
        "Multiplier applied to the learning rate after a plateau. 0.5 halves it; smaller values react more aggressively.",
    ),
    "target_accuracy": (
        "Target accuracy",
        "Reporting target only. It does not fabricate, force, or stop at this score; final test results remain independently measured.",
    ),
    "max_clips_per_class": (
        "Fault samples per class",
        "Optional preparation limit for each class. Zero means unlimited and uses every available healthy clip.",
    ),
    "max_healthy_clips": (
        "Healthy clip limit",
        "Optional cap on generated healthy clips. Zero means unlimited. Limits are useful only for fast development runs.",
    ),
    "max_source_files": (
        "Source recording limit",
        "Optional cap on original recordings processed. Zero means unlimited. Full training should normally remain unlimited.",
    ),
    "model_name": (
        "Spectrogram architecture",
        "Architecture shared by STFT and Mel branches. AeroCom ResNet is the balanced default; ResNet18 is larger; "
        "Custom CNN is faster for smoke tests.",
    ),
    "use_ensemble": (
        "Ensemble package",
        "When enabled, training runs STFT CNN, Mel CNN, the numeric feature classifier, and an optional healthy/clipping specialist.",
    ),
    "optimizer_name": (
        "Optimizer",
        "AdamW is the reliable default for this spectrogram task. SGD can generalize well but normally needs more tuning and more epochs.",
    ),
    "scheduler_name": (
        "Learning-rate scheduler",
        "Reduce-on-Plateau reacts to validation macro F1. Cosine annealing follows a predetermined smooth decay.",
    ),
    "minimum_learning_rate": (
        "Minimum learning rate",
        "Lower bound used by the scheduler so training does not decay into ineffective near-zero updates.",
    ),
    "label_smoothing": (
        "Label smoothing",
        "Softens hard class targets to reduce overconfidence. Values around 0.03-0.08 are typical; excessive smoothing can hide class boundaries.",
    ),
    "augmentation_probability": (
        "Spectrogram augmentation",
        "Probability of applying conservative gain, noise, time masking, or frequency masking to a training image. "
        "Validation and test images are never augmented.",
    ),
    "mixed_precision": (
        "Mixed precision",
        "Uses CUDA automatic mixed precision when a compatible NVIDIA GPU is available, reducing memory use and normally improving throughput.",
    ),
    "gradient_accumulation_steps": (
        "Gradient accumulation",
        "Number of mini-batches combined before one optimizer update. Use values above 1 to simulate a larger batch on a memory-limited GPU.",
    ),
    "source_group_split": (
        "Source-isolated split",
        "Keeps every derivative of an original recording in exactly one of train, validation, or test. Disabling it risks data leakage.",
    ),
    "feature_classifier": (
        "Numeric feature classifier",
        "Selects the tree-based classifier for engineered acoustic measurements. Auto compares supported candidates on validation macro F1.",
    ),
    "calibrate_probabilities": (
        "Probability calibration",
        "Fits sigmoid calibration for the numeric branch when enough samples exist, making reported probabilities more interpretable.",
    ),
    "train_healthy_clipping_cascade": (
        "Healthy/clipping specialist",
        "Trains a small second-stage model for the most difficult healthy-versus-clipping boundary. "
        "It is selected on a source-isolated validation holdout; untouched test data is used only for final reporting.",
    ),
    "time_mask_fraction": (
        "Maximum time mask",
        "Largest horizontal spectrogram region that training augmentation may hide. Small masks improve time-shift robustness; large masks can remove the fault itself.",
    ),
    "frequency_mask_fraction": (
        "Maximum frequency mask",
        "Largest vertical spectrogram region that training augmentation may hide. Keep this conservative because band-limited and hum classes depend on frequency structure.",
    ),
    "train_split": (
        "Training share",
        "Fraction of independent source recordings used to fit models. Training, validation, and test shares must sum exactly to 1.0.",
    ),
    "validation_split": (
        "Validation share",
        "Fraction used for checkpoint selection, early stopping, feature-model comparison, calibration, and ensemble-weight selection. It is never used for final reporting.",
    ),
    "test_split": (
        "Test share",
        "Untouched source-isolated fraction used once for final metrics. Increasing it improves metric certainty but leaves less data for model fitting.",
    ),
    "group_split_candidates": (
        "Split search candidates",
        "Number of deterministic source-group partitions compared for class balance. More candidates improve split quality with a small setup-time cost.",
    ),
    "num_workers": (
        "Data-loader workers",
        "Parallel image-loading processes. Zero is the safest Windows setting. Increase gradually only when storage and CPU can feed the GPU reliably.",
    ),
    "minimum_samples_per_class": (
        "Minimum samples per class",
        "Quality-gate threshold used to warn about underrepresented labels before expensive training begins.",
    ),
    "minimum_source_groups": (
        "Minimum source groups",
        "Quality-gate threshold for independent original recordings. More source diversity matters more than many derivatives of the same recording.",
    ),
    "feature_tree_estimators": (
        "Maximum tree estimators",
        "Upper tree count tested for Random Forest and Extra Trees. More trees stabilize predictions but increase fitting time and model size.",
    ),
    "feature_max_leaf_nodes": (
        "Maximum leaf nodes",
        "Complexity limit for histogram gradient boosting. Lower values regularize; higher values can model finer nonlinear feature interactions.",
    ),
    "feature_min_samples_leaf": (
        "Minimum samples per leaf",
        "Regularization shared by feature classifiers. Larger leaves reduce memorization; very large values can erase minority-class boundaries.",
    ),
    "enrich_legacy_features": (
        "Enrich legacy feature CSV",
        "Computes missing advanced acoustic measurements from source audio before training. Enable only for older processed datasets because it can take substantial time.",
    ),
    "stft_weight": (
        "Initial STFT weight",
        "Starting contribution for validation-only ensemble-weight optimization. The published weight may differ when optimization improves calibration without reducing macro F1.",
    ),
    "mel_weight": (
        "Initial Mel weight",
        "Starting contribution of the Mel CNN before validation-only weight optimization.",
    ),
    "feature_weight": (
        "Initial feature weight",
        "Starting contribution of the engineered-feature classifier before validation-only weight optimization.",
    ),
}


def _label(text: str, role: str = "body") -> QLabel:
    widget = QLabel(text)
    widget.setProperty("role", role)
    widget.setWordWrap(role in {"subtitle", "muted"})
    return widget


def _set_status(widget: QWidget, state: str) -> None:
    widget.setProperty("state", state)
    widget.style().unpolish(widget)
    widget.style().polish(widget)
    widget.update()


class Panel(QFrame):
    def __init__(self, title: str = "", subtitle: str = "", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("panel")
        self.body = QVBoxLayout(self)
        self.body.setContentsMargins(20, 18, 20, 18)
        self.body.setSpacing(12)
        if title:
            self.body.addWidget(_label(title, "sectionTitle"))
        if subtitle:
            self.body.addWidget(_label(subtitle, "subtitle"))


class MetricTile(QFrame):
    def __init__(self, title: str, value: str = "--", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("metricTile")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 10, 14, 10)
        layout.setSpacing(2)
        self.title_label = _label(title, "metricLabel")
        self.value_label = _label(value, "metricValue")
        layout.addWidget(self.title_label)
        layout.addWidget(self.value_label)

    def set_value(self, value: Any) -> None:
        self.value_label.setText(str(value))


class DistributionWidget(QWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.layout = QVBoxLayout(self)
        self.layout.setContentsMargins(0, 0, 0, 0)
        self.layout.setSpacing(7)
        self.placeholder = _label("Run dataset analysis to populate this view.", "muted")
        self.layout.addWidget(self.placeholder)
        self.rows: list[QWidget] = []

    def set_values(self, values: dict[str, Any]) -> None:
        for row in self.rows:
            self.layout.removeWidget(row)
            row.deleteLater()
        self.rows.clear()
        self.placeholder.setVisible(not bool(values))
        numeric = {str(key): int(value) for key, value in values.items() if str(value).isdigit()}
        maximum = max(numeric.values(), default=1)
        for name, count in sorted(numeric.items(), key=lambda item: item[1], reverse=True)[:5]:
            row = QWidget()
            row_layout = QHBoxLayout(row)
            row_layout.setContentsMargins(0, 0, 0, 0)
            row_layout.setSpacing(8)
            name_label = _label(name, "small")
            name_label.setMinimumWidth(64)
            bar = QProgressBar()
            bar.setRange(0, maximum)
            bar.setValue(count)
            bar.setTextVisible(False)
            bar.setFixedHeight(8)
            count_label = _label(f"{count:,}", "smallStrong")
            count_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            count_label.setFixedWidth(54)
            row_layout.addWidget(name_label)
            row_layout.addWidget(bar, 1)
            row_layout.addWidget(count_label)
            self.layout.addWidget(row)
            self.rows.append(row)
        self.layout.addStretch(1)


class PipelineStage(QFrame):
    def __init__(
        self,
        number: int,
        title: str,
        description: str,
        button_text: str,
        clicked: Callable[[], None],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("stagePanel")
        self.setProperty("state", "idle")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(10)
        heading = QHBoxLayout()
        number_label = QLabel(str(number))
        number_label.setObjectName("stepNumber")
        number_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        number_label.setFixedSize(32, 32)
        heading.addWidget(number_label)
        heading.addWidget(_label(title, "sectionTitle"), 1)
        layout.addLayout(heading)
        description_label = _label(description, "subtitle")
        description_label.setMinimumHeight(40)
        layout.addWidget(description_label)
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.setFormat("Waiting")
        layout.addWidget(self.progress)
        self.detail = _label("Not started", "muted")
        self.detail.setMinimumHeight(38)
        layout.addWidget(self.detail)
        layout.addStretch(1)
        self.action = QPushButton(button_text)
        self.action.clicked.connect(clicked)
        layout.addWidget(self.action)

    def update_progress(self, current: int, total: int, detail: str) -> None:
        if total > 0:
            percent = min(100, max(0, round(current * 100 / total)))
            self.progress.setRange(0, 100)
            self.progress.setValue(percent)
            self.progress.setFormat(f"{percent}%")
            _set_status(self, "complete" if current >= total else "running")
        else:
            self.progress.setRange(0, 0)
            self.progress.setFormat("")
            _set_status(self, "running")
        self.detail.setText(detail)

    def set_complete(self, detail: str) -> None:
        self.progress.setRange(0, 100)
        self.progress.setValue(100)
        self.progress.setFormat("Complete")
        self.detail.setText(detail)
        _set_status(self, "complete")


class BranchTile(QFrame):
    def __init__(self, name: str, detail: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("branchTile")
        self.setProperty("state", "idle")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 11, 14, 11)
        layout.setSpacing(3)
        self.name = _label(name, "smallStrong")
        self.status = _label("Waiting", "metricValue")
        self.detail = _label(detail, "small")
        layout.addWidget(self.name)
        layout.addWidget(self.status)
        layout.addWidget(self.detail)

    def set_state(self, status: str, detail: str = "", state: str = "running") -> None:
        self.status.setText(status)
        if detail:
            self.detail.setText(detail)
        _set_status(self, state)


class InfoDialog(QDialog):
    def __init__(self, title: str, body: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setModal(True)
        self.setMinimumWidth(480)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 22, 24, 22)
        layout.setSpacing(14)
        layout.addWidget(_label(title, "pageTitle"))
        layout.addWidget(_label(body, "subtitle"))
        close_button = QPushButton("Close")
        close_button.clicked.connect(self.accept)
        layout.addWidget(close_button, 0, Qt.AlignmentFlag.AlignRight)


class AeroComMainWindow(QMainWindow):
    setup_data_requested = Signal()
    dataset_folder_selected = Signal(str)
    analyze_dataset_requested = Signal()
    prepare_dataset_requested = Signal()
    generate_faults_requested = Signal()
    generate_features_requested = Signal()
    train_model_requested = Signal()
    train_stft_requested = Signal()
    train_mel_requested = Signal()
    train_features_requested = Signal()
    train_hybrid_classifiers_requested = Signal()
    processed_dataset_selected = Signal(str)
    processed_datasets_refresh_requested = Signal()
    evaluate_requested = Signal()
    open_run_folder_requested = Signal()
    export_json_requested = Signal()
    export_csv_requested = Signal()
    model_selected = Signal(str)
    cancel_requested = Signal()

    NAVIGATION = ("Dataset", "Model Training", "Reports", "Logs")

    def __init__(self, app_mode: str = "trainer") -> None:
        super().__init__()
        if app_mode != "trainer":
            raise ValueError("The dataset application supports trainer mode only.")
        self.setWindowTitle("AeroCom - Dataset and Model Studio")
        self.setMinimumSize(1180, 720)
        self.resize(1500, 900)
        self.training_defaults = TrainingSettings()
        self.dataset_defaults = DatasetSettings()
        self.training_controls: dict[str, QWidget] = {}
        self.buttons: dict[str, QPushButton] = {}
        self._button_permissions: dict[str, bool] = {}
        self._busy = False
        self._log_entries: list[str] = []
        self._run_folder: Path | None = None
        self._latest_result: dict[str, Any] | None = None
        self._build_ui()
        self._apply_theme()
        self.reset_training_parameters()
        self.sidebar.setCurrentRow(0)

    def _build_ui(self) -> None:
        root = QWidget()
        root.setObjectName("root")
        self.setCentralWidget(root)
        outer = QHBoxLayout(root)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        sidebar_frame = QFrame()
        sidebar_frame.setObjectName("sidebar")
        sidebar_frame.setFixedWidth(236)
        sidebar_layout = QVBoxLayout(sidebar_frame)
        sidebar_layout.setContentsMargins(22, 24, 22, 22)
        sidebar_layout.setSpacing(18)
        self.brand_label = _label("AeroCom Studio", "brand")
        sidebar_layout.addWidget(self.brand_label)
        sidebar_layout.addWidget(_label("Dataset engineering and model training", "subtitle"))
        self.sidebar = QListWidget()
        self.sidebar.setObjectName("navigation")
        self.sidebar.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.sidebar.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.sidebar.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.sidebar.setSpacing(8)
        for text in self.NAVIGATION:
            item = QListWidgetItem(text)
            item.setSizeHint(QSize(188, 52))
            self.sidebar.addItem(item)
        sidebar_layout.addWidget(self.sidebar, 1)
        self.sidebar_run = _label("Run not initialized", "small")
        self.sidebar_run.setWordWrap(True)
        sidebar_layout.addWidget(self.sidebar_run)
        outer.addWidget(sidebar_frame)

        content = QWidget()
        content_layout = QVBoxLayout(content)
        content_layout.setContentsMargins(28, 18, 28, 18)
        content_layout.setSpacing(14)
        top_bar = QHBoxLayout()
        self.page_title = _label("Dataset", "pageTitle")
        top_bar.addWidget(self.page_title)
        top_bar.addStretch(1)
        self.global_progress = QProgressBar()
        self.global_progress.setFixedWidth(230)
        self.global_progress.setVisible(False)
        top_bar.addWidget(self.global_progress)
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.setObjectName("dangerButton")
        self.cancel_button.setVisible(False)
        self.cancel_button.clicked.connect(self.cancel_requested.emit)
        top_bar.addWidget(self.cancel_button)
        self.status_label = QLabel("Ready")
        self.status_label.setObjectName("statusPill")
        self.status_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.status_label.setMinimumWidth(92)
        top_bar.addWidget(self.status_label)
        content_layout.addLayout(top_bar)

        self.stack = QStackedWidget()
        self.stack.addWidget(self._build_dataset_page())
        self.stack.addWidget(self._build_training_page())
        self.stack.addWidget(self._build_reports_page())
        self.stack.addWidget(self._build_logs_page())
        content_layout.addWidget(self.stack, 1)
        outer.addWidget(content, 1)

        self.sidebar.currentRowChanged.connect(self._change_page)

    def _build_dataset_page(self) -> QWidget:
        tabs = QTabWidget()
        tabs.setObjectName("primaryTabs")
        tabs.addTab(self._build_dataset_source_tab(), "Source and Audit")
        tabs.addTab(self._build_dataset_pipeline_tab(), "Preparation Pipeline")
        tabs.addTab(self._build_processed_dataset_tab(), "Processed Datasets")
        self.dataset_tabs = tabs
        return tabs

    def _build_dataset_source_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 14, 0, 0)
        layout.setSpacing(14)

        top = QHBoxLayout()
        top.setSpacing(14)
        source = Panel("Dataset Source", "Select any folder containing supported audio files.")
        self.dataset_path_label = _label("No dataset selected", "path")
        self.dataset_path_label.setMinimumHeight(54)
        self.dataset_path_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        source.body.addWidget(self.dataset_path_label)
        source_actions = QHBoxLayout()
        select_button = self._register_button("select_dataset", "Select Folder")
        select_button.clicked.connect(self._select_dataset_folder)
        analyze_button = self._register_button("analyze_dataset", "Analyze Dataset", primary=True)
        analyze_button.clicked.connect(self.analyze_dataset_requested.emit)
        setup_button = self._register_button("setup_data", "Index for Processing")
        setup_button.clicked.connect(self.setup_data_requested.emit)
        source_actions.addWidget(select_button)
        source_actions.addWidget(analyze_button)
        source_actions.addWidget(setup_button)
        source.body.addLayout(source_actions)
        self.dataset_status_label = _label("Select a source folder to begin.", "statusText")
        source.body.addWidget(self.dataset_status_label)
        top.addWidget(source, 5)

        overview = Panel("Dataset Overview", "Measured from the selected source; no assumptions are used.")
        metric_grid = QGridLayout()
        metric_grid.setSpacing(8)
        metric_specs = (
            ("audio_files", "Audio files"),
            ("duration", "Total duration"),
            ("average", "Average length"),
            ("estimated_clips", "Est. 3 s clips"),
            ("size", "Dataset size"),
            ("readable", "Readable files"),
            ("unreadable", "Unreadable"),
            ("archives", "Archives found"),
        )
        self.dataset_metrics: dict[str, MetricTile] = {}
        for index, (key, title) in enumerate(metric_specs):
            tile = MetricTile(title)
            self.dataset_metrics[key] = tile
            metric_grid.addWidget(tile, index // 4, index % 4)
        overview.body.addLayout(metric_grid)
        top.addWidget(overview, 7)
        layout.addLayout(top, 5)

        distributions = QHBoxLayout()
        distributions.setSpacing(14)
        self.dataset_distributions: dict[str, DistributionWidget] = {}
        for key, title, subtitle in (
            ("extensions", "File Types", "Audio containers found"),
            ("sample_rates", "Sample Rates", "Native source frequencies"),
            ("channels", "Channel Layout", "Mono and multi-channel files"),
        ):
            panel = Panel(title, subtitle)
            widget = DistributionWidget()
            panel.body.addWidget(widget, 1)
            self.dataset_distributions[key] = widget
            distributions.addWidget(panel, 1)
        layout.addLayout(distributions, 4)

        self.dataset_latest_summary = _label("Analysis results and unreadable-file warnings will appear here.", "footerNote")
        layout.addWidget(self.dataset_latest_summary)
        return page

    def _build_dataset_pipeline_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 14, 0, 0)
        layout.setSpacing(14)
        stages = QHBoxLayout()
        stages.setSpacing(14)
        self.pipeline_stages: dict[str, PipelineStage] = {}
        stage_specs = (
            (
                "prepare",
                1,
                "Healthy Clips",
                "Standardize sample rate, channels, duration, and level while preserving source lineage.",
                "Prepare Healthy Clips",
                self.prepare_dataset_requested.emit,
            ),
            (
                "faults",
                2,
                "Fault Classes",
                "Generate balanced low, medium, and high synthetic examples for every configured fault class.",
                "Generate Fault Audio",
                self.generate_faults_requested.emit,
            ),
            (
                "features",
                3,
                "Feature Set",
                "Create aligned STFT, Mel, and enhanced acoustic features with immutable sample IDs.",
                "Generate All Features",
                self.generate_features_requested.emit,
            ),
        )
        for key, number, title, description, action, callback in stage_specs:
            stage = PipelineStage(number, title, description, action, callback)
            self.pipeline_stages[key] = stage
            stages.addWidget(stage, 1)
        self.buttons["prepare_dataset"] = self.pipeline_stages["prepare"].action
        self.buttons["generate_faults"] = self.pipeline_stages["faults"].action
        self.buttons["generate_features"] = self.pipeline_stages["features"].action
        for key in ("prepare_dataset", "generate_faults", "generate_features"):
            self._button_permissions[key] = True
        layout.addLayout(stages, 7)

        bottom = QHBoxLayout()
        bottom.setSpacing(14)
        policy = Panel("Processing Policy", "Full-data defaults protect training quality.")
        policy_grid = QGridLayout()
        policy_grid.setHorizontalSpacing(18)
        for row, (title, value) in enumerate(
            (
                ("Source recordings", "Unlimited"),
                ("Healthy clips", "Unlimited"),
                ("Samples per class", "Unlimited"),
                ("Source lineage", "Preserved in every artifact"),
            )
        ):
            policy_grid.addWidget(_label(title, "small"), row, 0)
            value_label = _label(value, "smallStrong")
            value_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            policy_grid.addWidget(value_label, row, 1)
        policy.body.addLayout(policy_grid)
        bottom.addWidget(policy, 1)
        result = Panel("Latest Step Result", "The completed stage summary is saved with the run.")
        self.step_result_label = _label("No preparation stage has completed in this run.", "body")
        self.step_result_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        result.body.addWidget(self.step_result_label, 1)
        bottom.addWidget(result, 2)
        layout.addLayout(bottom, 3)
        return page

    def _build_processed_dataset_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 14, 0, 0)
        layout.setSpacing(14)
        selector = Panel("Training Dataset", "Reuse a completed feature set without repeating preparation.")
        selector_row = QHBoxLayout()
        self.processed_dataset_combo = QComboBox()
        self.processed_dataset_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.processed_dataset_combo.setMinimumContentsLength(48)
        self.processed_dataset_combo.currentIndexChanged.connect(self._emit_processed_dataset)
        refresh = self._register_button("refresh_processed", "Refresh")
        refresh.clicked.connect(self.processed_datasets_refresh_requested.emit)
        browse = QPushButton("Browse")
        browse.clicked.connect(self._browse_processed_dataset)
        selector_row.addWidget(self.processed_dataset_combo, 1)
        selector_row.addWidget(browse)
        selector_row.addWidget(refresh)
        selector.body.addLayout(selector_row)
        self.processed_status_label = _label("No processed dataset discovered.", "statusText")
        selector.body.addWidget(self.processed_status_label)
        layout.addWidget(selector)

        capabilities = QHBoxLayout()
        capabilities.setSpacing(14)
        self.processed_capabilities: dict[str, MetricTile] = {}
        for key, title in (
            ("stft", "STFT images"),
            ("mel", "Mel images"),
            ("numeric", "Enhanced features"),
            ("split", "Source-safe split"),
        ):
            tile = MetricTile(title, "Waiting")
            self.processed_capabilities[key] = tile
            capabilities.addWidget(tile, 1)
        layout.addLayout(capabilities)

        workflow = Panel("Next Step", "The selected feature set becomes the explicit input for model training.")
        workflow_layout = QHBoxLayout()
        copy = _label(
            "Select a dataset with STFT, Mel, and numeric features for the complete ensemble. "
            "Individual branch actions remain available when only part of the feature set exists.",
            "subtitle",
        )
        continue_button = QPushButton("Continue to Model Training")
        continue_button.setObjectName("primaryButton")
        continue_button.clicked.connect(lambda: self.sidebar.setCurrentRow(1))
        workflow_layout.addWidget(copy, 1)
        workflow_layout.addWidget(continue_button)
        workflow.body.addLayout(workflow_layout)
        layout.addWidget(workflow)
        layout.addStretch(1)
        return page

    def _build_training_page(self) -> QWidget:
        tabs = QTabWidget()
        tabs.setObjectName("primaryTabs")
        tabs.addTab(self._build_training_configuration_tab(), "Configuration")
        tabs.addTab(self._build_live_training_tab(), "Live Progress")
        tabs.addTab(self._build_data_audit_tab(), "Data Audit")
        self.training_tabs = tabs
        return tabs

    def _build_training_configuration_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 14, 0, 0)
        layout.setSpacing(12)

        dataset_panel = Panel("Processed Training Input", "The exact feature folder used by every selected branch.")
        dataset_row = QHBoxLayout()
        self.training_dataset_combo = QComboBox()
        self.training_dataset_combo.setMinimumContentsLength(50)
        self.training_dataset_combo.currentIndexChanged.connect(self._emit_training_dataset)
        refresh = QPushButton("Refresh")
        refresh.clicked.connect(self.processed_datasets_refresh_requested.emit)
        browse = QPushButton("Browse")
        browse.clicked.connect(self._browse_processed_dataset)
        self.training_dataset_status = _label("No processed feature set selected.", "statusText")
        dataset_row.addWidget(self.training_dataset_combo, 3)
        dataset_row.addWidget(browse)
        dataset_row.addWidget(refresh)
        dataset_row.addWidget(self.training_dataset_status, 4)
        dataset_panel.body.addLayout(dataset_row)
        layout.addWidget(dataset_panel)

        parameter_tabs = QTabWidget()
        parameter_tabs.setObjectName("parameterTabs")
        parameter_tabs.addTab(self._build_basic_parameters(), "Training")
        parameter_tabs.addTab(self._build_optimizer_parameters(), "Optimization")
        parameter_tabs.addTab(self._build_robustness_parameters(), "Robustness")
        parameter_tabs.addTab(self._build_data_parameters(), "Data Split")
        parameter_tabs.addTab(self._build_feature_model_parameters(), "Feature Model")
        parameter_tabs.tabBar().setExpanding(True)
        parameter_tabs.tabBar().setUsesScrollButtons(False)
        self.parameter_tabs = parameter_tabs
        layout.addWidget(parameter_tabs, 1)

        action_bar = QFrame()
        action_bar.setObjectName("actionBar")
        actions = QHBoxLayout(action_bar)
        actions.setContentsMargins(14, 12, 14, 12)
        actions.setSpacing(10)
        train_ensemble = self._register_button("model_train_action", "Train Full Ensemble", primary=True)
        train_ensemble.clicked.connect(self.train_model_requested.emit)
        train_stft = self._register_button("train_stft", "STFT Only")
        train_stft.clicked.connect(self.train_stft_requested.emit)
        train_mel = self._register_button("train_mel", "Mel Only")
        train_mel.clicked.connect(self.train_mel_requested.emit)
        train_features = self._register_button("train_features", "Feature Model Only")
        train_features.clicked.connect(self.train_features_requested.emit)
        train_hybrid = self._register_button("train_hybrid_classifiers", "Hybrid Classifiers")
        train_hybrid.clicked.connect(self.train_hybrid_classifiers_requested.emit)
        reset = QPushButton("Reset Defaults")
        reset.clicked.connect(self.reset_training_parameters)
        actions.addWidget(train_ensemble, 2)
        actions.addWidget(train_stft)
        actions.addWidget(train_mel)
        actions.addWidget(train_features)
        actions.addWidget(train_hybrid)
        actions.addStretch(1)
        actions.addWidget(reset)
        layout.addWidget(action_bar)
        return page

    def _build_basic_parameters(self) -> QWidget:
        controls = (
            ("epochs", "Maximum epochs", self._spin(1, 5000, 200)),
            ("batch_size", "Batch size", self._spin(1, 1024, 32)),
            ("learning_rate", "Learning rate", self._double(0.0000001, 1.0, 0.0003, 7, 0.0001)),
            ("early_stopping_patience", "Early-stop patience", self._spin(1, 1000, 50)),
            ("model_name", "CNN architecture", self._combo(("aerocom_resnet", "resnet18", "custom_cnn"))),
            ("target_accuracy", "Reporting target", self._double(0.01, 1.0, 0.90, 3, 0.01)),
        )
        return self._parameter_grid(controls)

    def _build_optimizer_parameters(self) -> QWidget:
        controls = (
            ("optimizer_name", "Optimizer", self._combo(("adamw", "sgd"))),
            ("scheduler_name", "LR scheduler", self._combo(("reduce_on_plateau", "cosine"))),
            ("minimum_learning_rate", "Minimum LR", self._double(0.00000001, 0.1, 0.000001, 8, 0.000001)),
            ("scheduler_patience", "Scheduler patience", self._spin(1, 500, 10)),
            ("scheduler_factor", "Scheduler factor", self._double(0.05, 0.95, 0.5, 3, 0.05)),
            ("weight_decay", "Weight decay", self._double(0.0, 0.1, 0.0001, 7, 0.0001)),
            ("gradient_clip_norm", "Gradient clip norm", self._double(0.0, 100.0, 1.0, 3, 0.1)),
            ("gradient_accumulation_steps", "Accumulation steps", self._spin(1, 64, 1)),
        )
        return self._parameter_grid(controls)

    def _build_robustness_parameters(self) -> QWidget:
        controls = (
            ("label_smoothing", "Label smoothing", self._double(0.0, 0.4, 0.05, 3, 0.01)),
            ("augmentation_probability", "Augmentation probability", self._double(0.0, 1.0, 0.35, 2, 0.05)),
            ("time_mask_fraction", "Maximum time mask", self._double(0.0, 0.5, 0.06, 3, 0.01)),
            ("frequency_mask_fraction", "Maximum frequency mask", self._double(0.0, 0.5, 0.05, 3, 0.01)),
            ("mixed_precision", "CUDA mixed precision", self._check(True)),
            ("min_delta", "Minimum improvement", self._double(0.0, 0.2, 0.0005, 6, 0.0001)),
        )
        return self._parameter_grid(controls)

    def _build_data_parameters(self) -> QWidget:
        controls = (
            ("source_group_split", "Source-isolated split", self._check(True)),
            ("train_split", "Training share", self._double(0.05, 0.90, 0.70, 3, 0.01)),
            ("validation_split", "Validation share", self._double(0.05, 0.45, 0.15, 3, 0.01)),
            ("test_split", "Test share", self._double(0.05, 0.45, 0.15, 3, 0.01)),
            ("group_split_candidates", "Split search candidates", self._spin(4, 500, 24)),
            ("num_workers", "Data-loader workers", self._spin(0, 32, 0)),
            ("minimum_samples_per_class", "Minimum samples per class", self._spin(1, 100000, 30)),
            ("minimum_source_groups", "Minimum source groups", self._spin(3, 100000, 10)),
            ("max_source_files", "Source file limit", self._unlimited_spin()),
            ("max_healthy_clips", "Healthy clip limit", self._unlimited_spin()),
            ("max_clips_per_class", "Per-class clip limit", self._unlimited_spin()),
        )
        return self._parameter_grid(controls)

    def _build_feature_model_parameters(self) -> QWidget:
        controls = (
            ("feature_classifier", "Classifier selection", self._combo(("auto", "hist_gradient_boosting", "extra_trees", "random_forest"))),
            ("feature_tree_estimators", "Maximum tree estimators", self._spin(10, 5000, 400)),
            ("feature_max_leaf_nodes", "Maximum leaf nodes", self._spin(2, 10000, 45)),
            ("feature_min_samples_leaf", "Minimum samples per leaf", self._spin(1, 10000, 12)),
            ("calibrate_probabilities", "Calibrate probabilities", self._check(True)),
            ("enrich_legacy_features", "Enrich legacy feature CSV", self._check(False)),
            ("train_healthy_clipping_cascade", "Healthy/clipping specialist", self._check(True)),
            ("stft_weight", "Initial STFT weight", self._double(0.0, 1.0, 0.58, 3, 0.05)),
            ("mel_weight", "Initial Mel weight", self._double(0.0, 1.0, 0.34, 3, 0.05)),
            ("feature_weight", "Initial feature weight", self._double(0.0, 1.0, 0.08, 3, 0.05)),
        )
        return self._parameter_grid(controls)

    def _parameter_grid(self, controls: tuple[tuple[str, str, QWidget], ...]) -> QWidget:
        page = QWidget()
        grid = QGridLayout(page)
        grid.setContentsMargins(14, 14, 14, 14)
        grid.setHorizontalSpacing(18)
        grid.setVerticalSpacing(10)
        rows = (len(controls) + 1) // 2
        for index, (key, title, control) in enumerate(controls):
            row = index % rows
            column = (index // rows) * 2
            cell = self._parameter_cell(key, title, control)
            grid.addWidget(cell, row, column, 1, 2)
            self.training_controls[key] = control
        for column in range(4):
            grid.setColumnStretch(column, 1)
        grid.setRowStretch(rows, 1)
        return page

    def _parameter_cell(self, key: str, title: str, control: QWidget) -> QWidget:
        cell = QFrame()
        cell.setObjectName("parameterCell")
        layout = QHBoxLayout(cell)
        layout.setContentsMargins(12, 7, 8, 7)
        layout.setSpacing(8)
        title_label = _label(title, "smallStrong")
        title_label.setMinimumWidth(148)
        info = QToolButton()
        info.setObjectName("infoButton")
        info.setText("i")
        info.setToolTip(f"Explain {title.lower()}")
        info.clicked.connect(lambda _checked=False, name=key: self._show_parameter_help(name))
        control.setMinimumWidth(128)
        layout.addWidget(title_label)
        layout.addWidget(control, 1)
        layout.addWidget(info)
        return cell

    def _build_live_training_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 14, 0, 0)
        layout.setSpacing(12)
        branches = QHBoxLayout()
        branches.setSpacing(10)
        self.branch_tiles = {
            "stft": BranchTile("STFT CNN", "Frequency texture"),
            "mel": BranchTile("Mel CNN", "Perceptual frequency bands"),
            "audio_features": BranchTile("Feature Model", "Engineered acoustics"),
            "cascade": BranchTile("Specialist", "Healthy vs clipping"),
            "hybrid": BranchTile("Hybrid Faults", "One classifier per fault"),
        }
        for tile in self.branch_tiles.values():
            branches.addWidget(tile, 1)
        layout.addLayout(branches)

        progress_panel = Panel(
            "Active Training Step",
            "Batch activity, running metrics, throughput, and ETA update continuously inside each epoch.",
        )
        self.training_message = _label("Waiting for training to begin.", "statusText")
        progress_panel.body.addWidget(self.training_message)
        self.training_progress = QProgressBar()
        self.training_progress.setRange(0, 100)
        self.training_progress.setValue(0)
        progress_panel.body.addWidget(self.training_progress)
        activity_row = QHBoxLayout()
        activity_row.setSpacing(18)
        self.training_phase_label = _label("Phase: Idle", "smallStrong")
        self.training_sample_label = _label("Samples: --", "small")
        self.training_throughput_label = _label("Throughput: --", "small")
        self.training_eta_label = _label("ETA: --", "smallStrong")
        activity_row.addWidget(self.training_phase_label)
        activity_row.addWidget(self.training_sample_label)
        activity_row.addStretch(1)
        activity_row.addWidget(self.training_throughput_label)
        activity_row.addWidget(self.training_eta_label)
        progress_panel.body.addLayout(activity_row)
        metrics = QHBoxLayout()
        self.live_metrics: dict[str, MetricTile] = {}
        for key, title in (
            ("step", "Step"),
            ("train_loss", "Train loss"),
            ("train_accuracy", "Train accuracy"),
            ("validation_loss", "Validation loss"),
            ("validation_accuracy", "Validation accuracy"),
            ("validation_macro_f1", "Validation macro F1"),
        ):
            tile = MetricTile(title)
            self.live_metrics[key] = tile
            metrics.addWidget(tile, 1)
        progress_panel.body.addLayout(metrics)
        layout.addWidget(progress_panel)

        detail_row = QVBoxLayout()
        detail_row.setSpacing(12)
        table_panel = Panel("Epoch and Iteration History")
        self.training_table = QTableWidget(0, 9)
        self.training_table.setHorizontalHeaderLabels(
            ["Branch", "Step", "Tr Loss", "Tr Acc", "Val Loss", "Val Acc", "Val F1", "LR", "Best"]
        )
        self.training_table.verticalHeader().setVisible(False)
        self.training_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.training_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        header = self.training_table.horizontalHeader()
        for column in range(self.training_table.columnCount()):
            header.setSectionResizeMode(column, QHeaderView.ResizeMode.ResizeToContents)
        header.setMinimumSectionSize(58)
        header.setStretchLastSection(True)
        self.training_table.setAlternatingRowColors(True)
        table_panel.body.addWidget(self.training_table, 1)
        detail_row.addWidget(table_panel, 3)
        log_panel = Panel("Live Event Stream")
        self.training_event_log = QPlainTextEdit()
        self.training_event_log.setReadOnly(True)
        self.training_event_log.setMaximumBlockCount(300)
        log_panel.body.addWidget(self.training_event_log, 1)
        detail_row.addWidget(log_panel, 1)
        layout.addLayout(detail_row, 1)
        return page

    def _build_data_audit_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 14, 0, 0)
        layout.setSpacing(14)
        metrics = QHBoxLayout()
        self.audit_metrics: dict[str, MetricTile] = {}
        for key, title in (
            ("samples", "Samples"),
            ("groups", "Source groups"),
            ("train", "Train split"),
            ("validation", "Validation split"),
            ("test", "Test split"),
            ("leakage", "Source leakage"),
        ):
            tile = MetricTile(title)
            self.audit_metrics[key] = tile
            metrics.addWidget(tile, 1)
        layout.addLayout(metrics)
        split = Panel("Split Contract", "One immutable source-group assignment is shared by STFT, Mel, and numeric branches.")
        self.audit_summary = _label(
            "The audit runs before optimization. Training is blocked if original source recordings cross split boundaries.",
            "body",
        )
        split.body.addWidget(self.audit_summary)
        layout.addWidget(split)
        warnings = Panel("Quality Gate", "Actionable warnings are reported before a long training run begins.")
        self.audit_warnings = QTextEdit()
        self.audit_warnings.setReadOnly(True)
        self.audit_warnings.setHtml(
            "<p>No audit has run yet.</p><p>Minimum class samples, source diversity, split coverage, and leakage will be checked.</p>"
        )
        warnings.body.addWidget(self.audit_warnings, 1)
        layout.addWidget(warnings, 1)
        return page

    def _build_reports_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(14)
        metrics = QHBoxLayout()
        self.report_metrics: dict[str, MetricTile] = {}
        for key, title in (
            ("mode", "Training mode"),
            ("best_accuracy", "Final test accuracy"),
            ("target", "Target status"),
            ("plots", "Generated plots"),
            ("workbook", "Analysis workbook"),
        ):
            tile = MetricTile(title)
            self.report_metrics[key] = tile
            metrics.addWidget(tile, 1)
        layout.addLayout(metrics)

        middle = QHBoxLayout()
        middle.setSpacing(14)
        artifact_panel = Panel("Run Artifacts", "Best and last checkpoints, reports, plots, and reproducibility files.")
        self.artifact_tree = QTreeWidget()
        self.artifact_tree.setHeaderLabels(["Artifact", "Location"])
        self.artifact_tree.header().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.artifact_tree.header().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        artifact_panel.body.addWidget(self.artifact_tree, 1)
        middle.addWidget(artifact_panel, 7)
        summary_panel = Panel("Latest Result", "Final branch and ensemble outcomes from the active run.")
        self.report_summary = QTextEdit()
        self.report_summary.setReadOnly(True)
        self.report_summary.setHtml("<p>No training result is available in this run.</p>")
        summary_panel.body.addWidget(self.report_summary, 1)
        middle.addWidget(summary_panel, 5)
        layout.addLayout(middle, 1)

        action_bar = QFrame()
        action_bar.setObjectName("actionBar")
        action_layout = QVBoxLayout(action_bar)
        action_layout.setContentsMargins(12, 10, 12, 10)
        action_layout.setSpacing(8)
        model_row = QHBoxLayout()
        model_row.setSpacing(8)
        export_row = QHBoxLayout()
        export_row.setSpacing(8)
        open_run = self._register_button("open_run", "Open Run Folder", primary=True)
        open_run.clicked.connect(self.open_run_folder_requested.emit)
        evaluate = self._register_button("evaluate", "Verify Selected Model")
        evaluate.clicked.connect(self.evaluate_requested.emit)
        export_json = self._register_button("export_json", "Export Latest JSON")
        export_json.clicked.connect(self.export_json_requested.emit)
        export_csv = self._register_button("export_csv", "Export Latest CSV")
        export_csv.clicked.connect(self.export_csv_requested.emit)
        self.model_combo = QComboBox()
        self.model_combo.setMinimumWidth(300)
        self.model_combo.currentTextChanged.connect(self.model_selected.emit)
        model_row.addWidget(_label("Model", "smallStrong"))
        model_row.addWidget(self.model_combo, 1)
        model_row.addWidget(evaluate)
        export_row.addStretch(1)
        export_row.addWidget(export_json)
        export_row.addWidget(export_csv)
        export_row.addWidget(open_run)
        action_layout.addLayout(model_row)
        action_layout.addLayout(export_row)
        layout.addWidget(action_bar)
        return page

    def _build_logs_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)
        toolbar = QHBoxLayout()
        self.log_level_filter = QComboBox()
        self.log_level_filter.addItems(["All levels", "Errors", "Warnings", "Information"])
        self.log_level_filter.currentIndexChanged.connect(self._render_logs)
        self.log_search = QLineEdit()
        self.log_search.setPlaceholderText("Filter log messages")
        self.log_search.textChanged.connect(self._render_logs)
        clear_button = QPushButton("Clear View")
        clear_button.clicked.connect(self._clear_logs)
        copy_button = QPushButton("Copy Visible")
        copy_button.clicked.connect(lambda: QApplication.clipboard().setText(self.log_view.toPlainText()))
        toolbar.addWidget(self.log_level_filter)
        toolbar.addWidget(self.log_search, 1)
        toolbar.addWidget(copy_button)
        toolbar.addWidget(clear_button)
        layout.addLayout(toolbar)
        self.log_view = QTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.document().setMaximumBlockCount(3000)
        layout.addWidget(self.log_view, 1)
        return page

    def _register_button(self, key: str, text: str, primary: bool = False) -> QPushButton:
        button = QPushButton(text)
        if primary:
            button.setObjectName("primaryButton")
        self.buttons[key] = button
        self._button_permissions[key] = True
        return button

    @staticmethod
    def _spin(minimum: int, maximum: int, value: int) -> QSpinBox:
        control = QSpinBox()
        control.setRange(minimum, maximum)
        control.setValue(value)
        control.setAccelerated(True)
        return control

    @staticmethod
    def _unlimited_spin() -> QSpinBox:
        control = QSpinBox()
        control.setRange(0, 10_000_000)
        control.setSpecialValueText("Unlimited")
        control.setValue(0)
        control.setAccelerated(True)
        return control

    @staticmethod
    def _double(
        minimum: float,
        maximum: float,
        value: float,
        decimals: int,
        step: float,
        suffix: str = "",
    ) -> QDoubleSpinBox:
        control = QDoubleSpinBox()
        control.setRange(minimum, maximum)
        control.setDecimals(decimals)
        control.setSingleStep(step)
        control.setValue(value)
        if suffix:
            control.setSuffix(suffix)
        return control

    @staticmethod
    def _combo(values: tuple[str, ...]) -> QComboBox:
        control = QComboBox()
        control.addItems(values)
        return control

    @staticmethod
    def _check(checked: bool) -> QCheckBox:
        control = QCheckBox()
        control.setChecked(checked)
        return control

    def _show_parameter_help(self, key: str) -> None:
        title, body = PARAMETER_HELP.get(key, (key.replace("_", " ").title(), "No additional guidance is available."))
        InfoDialog(title, body, self).exec()

    def _select_dataset_folder(self) -> None:
        selected = QFileDialog.getExistingDirectory(self, "Select audio dataset folder")
        if selected:
            self.dataset_folder_selected.emit(selected)

    def _emit_processed_dataset(self, index: int) -> None:
        if index < 0:
            return
        path = self.processed_dataset_combo.itemData(index)
        if path:
            self.processed_dataset_selected.emit(str(path))

    def _browse_processed_dataset(self) -> None:
        selected = QFileDialog.getExistingDirectory(
            self,
            "Select a processed run, features folder, or STFT spectrogram folder",
        )
        if selected:
            self.processed_dataset_selected.emit(selected)

    def _emit_training_dataset(self, index: int) -> None:
        if index < 0:
            return
        path = self.training_dataset_combo.itemData(index)
        if path:
            self.processed_dataset_selected.emit(str(path))

    def _change_page(self, index: int) -> None:
        if index < 0:
            return
        self.stack.setCurrentIndex(index)
        self.page_title.setText(self.NAVIGATION[index])

    def _apply_theme(self) -> None:
        app = QApplication.instance()
        if app is not None:
            app.setFont(QFont("Arial", 10))
            palette = QPalette()
            palette.setColor(QPalette.ColorRole.Window, QColor(COLORS["canvas"]))
            palette.setColor(QPalette.ColorRole.WindowText, QColor(COLORS["text"]))
            palette.setColor(QPalette.ColorRole.Base, QColor(COLORS["panel_alt"]))
            palette.setColor(QPalette.ColorRole.Text, QColor(COLORS["text"]))
            app.setPalette(palette)
        self.setStyleSheet(
            f"""
            QWidget {{
                color: {COLORS['text']};
                background: transparent;
                font-family: Arial;
                font-size: 14px;
            }}
            QWidget#root {{ background: {COLORS['canvas']}; }}
            QFrame#sidebar {{
                background: {COLORS['sidebar']};
                border-right: 1px solid {COLORS['border_soft']};
            }}
            QLabel[role="brand"] {{ font-size: 22px; font-weight: 700; color: {COLORS['text']}; }}
            QLabel[role="pageTitle"] {{ font-size: 25px; font-weight: 700; }}
            QLabel[role="sectionTitle"] {{ font-size: 18px; font-weight: 700; }}
            QLabel[role="subtitle"], QLabel[role="muted"] {{ color: {COLORS['muted']}; }}
            QLabel[role="small"] {{ font-size: 12px; color: {COLORS['muted']}; }}
            QLabel[role="smallStrong"] {{ font-size: 12px; font-weight: 700; }}
            QLabel[role="metricLabel"] {{ font-size: 11px; color: {COLORS['muted']}; }}
            QLabel[role="metricValue"] {{ font-size: 18px; font-weight: 700; }}
            QLabel[role="path"] {{
                background: {COLORS['panel_alt']}; border: 1px solid {COLORS['border']};
                border-radius: 8px; padding: 10px; color: {COLORS['text']};
            }}
            QLabel[role="statusText"] {{ color: {COLORS['accent']}; font-weight: 600; }}
            QLabel[role="footerNote"] {{
                background: {COLORS['panel_alt']}; border: 1px solid {COLORS['border_soft']};
                border-radius: 7px; padding: 9px 12px; color: {COLORS['muted']};
            }}
            QLabel#statusPill {{
                background: {COLORS['accent_dark']}; color: {COLORS['success']};
                border: 1px solid {COLORS['accent']}; border-radius: 8px;
                padding: 7px 12px; font-weight: 700;
            }}
            QFrame#panel, QFrame#stagePanel {{
                background: {COLORS['panel']}; border: 1px solid {COLORS['border']}; border-radius: 10px;
            }}
            QFrame#stagePanel[state="running"] {{ border-color: {COLORS['accent']}; }}
            QFrame#stagePanel[state="complete"] {{ border-color: {COLORS['success']}; }}
            QFrame#metricTile, QFrame#branchTile {{
                background: {COLORS['panel_alt']}; border: 1px solid {COLORS['border_soft']}; border-radius: 7px;
            }}
            QFrame#branchTile[state="running"] {{ border-color: {COLORS['accent']}; }}
            QFrame#branchTile[state="complete"] {{ border-color: {COLORS['success']}; }}
            QFrame#branchTile[state="warning"] {{ border-color: {COLORS['warning']}; }}
            QFrame#parameterCell {{
                background: {COLORS['panel']}; border: 1px solid {COLORS['border_soft']}; border-radius: 7px;
            }}
            QFrame#actionBar {{
                background: {COLORS['panel']}; border: 1px solid {COLORS['border']}; border-radius: 9px;
            }}
            QLabel#stepNumber {{
                background: {COLORS['accent_dark']}; border: 1px solid {COLORS['accent']};
                border-radius: 8px; color: {COLORS['accent']}; font-weight: 700;
            }}
            QListWidget#navigation {{ border: 0; background: transparent; outline: 0; }}
            QListWidget#navigation::item {{
                min-height: 48px; padding: 0 16px; border-radius: 9px; color: {COLORS['muted']}; font-weight: 600;
            }}
            QListWidget#navigation::item:hover {{ background: {COLORS['panel']}; color: {COLORS['text']}; }}
            QListWidget#navigation::item:selected {{
                background: {COLORS['accent_soft']}; color: #06121c; font-weight: 700;
            }}
            QTabWidget::pane {{ border: 0; background: transparent; top: -1px; }}
            QTabBar::tab {{
                background: {COLORS['panel_alt']}; color: {COLORS['muted']};
                border: 1px solid {COLORS['border_soft']}; padding: 10px 18px; min-width: 120px;
            }}
            QTabBar::tab:first {{ border-top-left-radius: 8px; border-bottom-left-radius: 8px; }}
            QTabBar::tab:last {{ border-top-right-radius: 8px; border-bottom-right-radius: 8px; }}
            QTabBar::tab:selected {{
                background: {COLORS['accent_dark']}; color: {COLORS['text']}; border-color: {COLORS['accent']}; font-weight: 700;
            }}
            QPushButton {{
                background: #1a2a3f; border: 1px solid #35506f; border-radius: 8px;
                padding: 9px 15px; min-height: 20px; font-weight: 600;
            }}
            QPushButton:hover {{ background: #223751; border-color: {COLORS['blue']}; }}
            QPushButton:pressed {{ background: #152438; }}
            QPushButton:disabled {{ color: #60758e; border-color: #20344b; background: #101c2a; }}
            QPushButton#primaryButton {{ background: #139f92; border-color: {COLORS['accent']}; color: white; }}
            QPushButton#primaryButton:hover {{ background: #18b2a4; }}
            QPushButton#dangerButton {{ background: #3b1c28; border-color: {COLORS['danger']}; color: #ffdce2; }}
            QToolButton#infoButton {{
                background: #17304a; color: {COLORS['accent_soft']}; border: 1px solid #486987;
                border-radius: 11px; min-width: 22px; max-width: 22px; min-height: 22px; max-height: 22px; font-weight: 700;
            }}
            QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QPlainTextEdit, QTextEdit, QTableWidget, QTreeWidget {{
                background: {COLORS['panel_alt']}; border: 1px solid {COLORS['border']};
                border-radius: 7px; padding: 7px 9px; selection-background-color: {COLORS['accent_dark']};
            }}
            QComboBox, QSpinBox, QDoubleSpinBox {{ min-height: 22px; }}
            QComboBox::drop-down, QSpinBox::up-button, QSpinBox::down-button,
            QDoubleSpinBox::up-button, QDoubleSpinBox::down-button {{
                border-left: 1px solid {COLORS['border_soft']}; width: 24px;
            }}
            QCheckBox {{ spacing: 9px; }}
            QCheckBox::indicator {{
                width: 20px; height: 20px; border-radius: 5px; border: 1px solid #486987; background: {COLORS['panel_alt']};
            }}
            QCheckBox::indicator:checked {{ background: {COLORS['accent']}; border-color: {COLORS['accent']}; }}
            QProgressBar {{
                background: #071321; border: 1px solid {COLORS['border']}; border-radius: 5px;
                min-height: 10px; text-align: center; color: white; font-size: 11px; font-weight: 700;
            }}
            QProgressBar::chunk {{ background: {COLORS['accent']}; border-radius: 4px; }}
            QHeaderView::section {{
                background: #13243a; color: {COLORS['muted']}; border: 0; border-bottom: 1px solid {COLORS['border']};
                padding: 7px; font-weight: 700;
            }}
            QTableWidget {{ gridline-color: {COLORS['border_soft']}; alternate-background-color: #0c1725; }}
            QTreeWidget::item {{ min-height: 28px; }}
            QScrollBar:vertical {{ background: transparent; width: 10px; margin: 2px; }}
            QScrollBar::handle:vertical {{ background: #35506f; border-radius: 5px; min-height: 30px; }}
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
            QToolTip {{ background: #13243a; color: white; border: 1px solid {COLORS['border']}; padding: 6px; }}
            """
        )

    def get_training_parameters(self) -> dict[str, Any]:
        def spin_value(name: str) -> int:
            return int(self.training_controls[name].value())  # type: ignore[attr-defined]

        def optional_spin(name: str) -> int | None:
            value = spin_value(name)
            return value if value > 0 else None

        def double_value(name: str) -> float:
            return float(self.training_controls[name].value())  # type: ignore[attr-defined]

        def checked(name: str) -> bool:
            return bool(self.training_controls[name].isChecked())  # type: ignore[attr-defined]

        def current(name: str) -> str:
            return str(self.training_controls[name].currentText())  # type: ignore[attr-defined]

        return {
            "epochs": spin_value("epochs"),
            "batch_size": spin_value("batch_size"),
            "learning_rate": double_value("learning_rate"),
            "early_stopping_patience": spin_value("early_stopping_patience"),
            "weight_decay": double_value("weight_decay"),
            "min_delta": double_value("min_delta"),
            "gradient_clip_norm": double_value("gradient_clip_norm"),
            "scheduler_patience": spin_value("scheduler_patience"),
            "scheduler_factor": double_value("scheduler_factor"),
            "target_accuracy": double_value("target_accuracy"),
            "max_clips_per_class": optional_spin("max_clips_per_class"),
            "max_healthy_clips": optional_spin("max_healthy_clips"),
            "max_source_files": optional_spin("max_source_files"),
            "model_name": current("model_name"),
            "use_ensemble": True,
            "optimizer_name": current("optimizer_name"),
            "scheduler_name": current("scheduler_name"),
            "minimum_learning_rate": double_value("minimum_learning_rate"),
            "label_smoothing": double_value("label_smoothing"),
            "augmentation_probability": double_value("augmentation_probability"),
            "time_mask_fraction": double_value("time_mask_fraction"),
            "frequency_mask_fraction": double_value("frequency_mask_fraction"),
            "mixed_precision": checked("mixed_precision"),
            "gradient_accumulation_steps": spin_value("gradient_accumulation_steps"),
            "source_group_split": checked("source_group_split"),
            "feature_classifier": current("feature_classifier"),
            "calibrate_probabilities": checked("calibrate_probabilities"),
            "train_healthy_clipping_cascade": checked("train_healthy_clipping_cascade"),
            "group_split_candidates": spin_value("group_split_candidates"),
            "feature_tree_estimators": spin_value("feature_tree_estimators"),
            "feature_max_leaf_nodes": spin_value("feature_max_leaf_nodes"),
            "feature_min_samples_leaf": spin_value("feature_min_samples_leaf"),
            "enrich_legacy_features": checked("enrich_legacy_features"),
            "minimum_samples_per_class": spin_value("minimum_samples_per_class"),
            "minimum_source_groups": spin_value("minimum_source_groups"),
            "num_workers": spin_value("num_workers"),
            "train_split": double_value("train_split"),
            "validation_split": double_value("validation_split"),
            "test_split": double_value("test_split"),
            "stft_weight": double_value("stft_weight"),
            "mel_weight": double_value("mel_weight"),
            "feature_weight": double_value("feature_weight"),
        }

    def reset_training_parameters(self) -> None:
        defaults: dict[str, Any] = {
            "epochs": self.training_defaults.epochs,
            "batch_size": self.training_defaults.batch_size,
            "learning_rate": self.training_defaults.learning_rate,
            "early_stopping_patience": self.training_defaults.early_stopping_patience,
            "weight_decay": self.training_defaults.weight_decay,
            "min_delta": self.training_defaults.min_delta,
            "gradient_clip_norm": self.training_defaults.gradient_clip_norm,
            "scheduler_patience": self.training_defaults.scheduler_patience,
            "scheduler_factor": self.training_defaults.scheduler_factor,
            "target_accuracy": self.training_defaults.target_accuracy,
            "max_clips_per_class": self.dataset_defaults.max_clips_per_class or 0,
            "max_healthy_clips": self.dataset_defaults.max_healthy_clips or 0,
            "max_source_files": self.dataset_defaults.max_source_files_for_preparation or 0,
            "model_name": self.training_defaults.default_model_name,
            "optimizer_name": self.training_defaults.optimizer_name,
            "scheduler_name": self.training_defaults.scheduler_name,
            "minimum_learning_rate": self.training_defaults.minimum_learning_rate,
            "label_smoothing": self.training_defaults.label_smoothing,
            "augmentation_probability": self.training_defaults.augmentation_probability,
            "time_mask_fraction": self.training_defaults.time_mask_fraction,
            "frequency_mask_fraction": self.training_defaults.frequency_mask_fraction,
            "mixed_precision": self.training_defaults.mixed_precision,
            "gradient_accumulation_steps": self.training_defaults.gradient_accumulation_steps,
            "source_group_split": self.training_defaults.source_group_split,
            "feature_classifier": self.training_defaults.feature_classifier,
            "calibrate_probabilities": self.training_defaults.calibrate_probabilities,
            "train_healthy_clipping_cascade": self.training_defaults.train_healthy_clipping_cascade,
            "group_split_candidates": self.training_defaults.group_split_candidates,
            "feature_tree_estimators": self.training_defaults.feature_tree_estimators,
            "feature_max_leaf_nodes": self.training_defaults.feature_max_leaf_nodes,
            "feature_min_samples_leaf": self.training_defaults.feature_min_samples_leaf,
            "enrich_legacy_features": self.training_defaults.enrich_legacy_features,
            "minimum_samples_per_class": self.training_defaults.minimum_samples_per_class,
            "minimum_source_groups": self.training_defaults.minimum_source_groups,
            "num_workers": self.training_defaults.num_workers,
            "train_split": self.training_defaults.train_split,
            "validation_split": self.training_defaults.validation_split,
            "test_split": self.training_defaults.test_split,
            "stft_weight": self.training_defaults.stft_weight,
            "mel_weight": self.training_defaults.mel_weight,
            "feature_weight": self.training_defaults.feature_weight,
        }
        for name, value in defaults.items():
            control = self.training_controls.get(name)
            if isinstance(control, (QSpinBox, QDoubleSpinBox)):
                control.setValue(value)
            elif isinstance(control, QCheckBox):
                control.setChecked(bool(value))
            elif isinstance(control, QComboBox):
                index = control.findText(str(value))
                if index >= 0:
                    control.setCurrentIndex(index)

    def set_available_models(self, choices: list[str], selected: str = "") -> None:
        self.model_combo.blockSignals(True)
        self.model_combo.clear()
        self.model_combo.addItems(choices)
        if selected:
            index = self.model_combo.findText(selected)
            if index >= 0:
                self.model_combo.setCurrentIndex(index)
        self.model_combo.blockSignals(False)

    def set_available_processed_datasets(self, choices: list[dict[str, str]], selected: str = "") -> None:
        for combo in (self.processed_dataset_combo, self.training_dataset_combo):
            combo.blockSignals(True)
            combo.clear()
            for choice in choices:
                combo.addItem(choice.get("label", Path(choice.get("path", "")).name), choice.get("path", ""))
            selected_index = next(
                (index for index in range(combo.count()) if str(combo.itemData(index)) == selected),
                0 if combo.count() else -1,
            )
            if selected_index >= 0:
                combo.setCurrentIndex(selected_index)
            combo.blockSignals(False)

    def set_busy(self, busy: bool, message: str = "") -> None:
        self._busy = busy
        self.status_label.setText(message or ("Working" if busy else "Ready"))
        self.status_label.setToolTip(message)
        self.cancel_button.setVisible(busy)
        self.global_progress.setVisible(busy)
        if busy and self.global_progress.maximum() != 0:
            self.global_progress.setRange(0, 0)
        for key, button in self.buttons.items():
            button.setEnabled((not busy) and self._button_permissions.get(key, True))
        if not busy:
            self.global_progress.setRange(0, 100)
            self.global_progress.setValue(0)
            self.global_progress.setVisible(False)

    def set_button_enabled(self, name: str, enabled: bool) -> None:
        self._button_permissions[name] = bool(enabled)
        if name in self.buttons:
            self.buttons[name].setEnabled(bool(enabled) and not self._busy)

    def set_dataset_source(self, path: Path) -> None:
        self.dataset_path_label.setText(str(path))
        self.dataset_path_label.setToolTip(str(path))

    def set_dataset_status(self, text: str, ready: bool) -> None:
        self.dataset_status_label.setText(text)
        _set_status(self.dataset_status_label, "complete" if ready else "warning")

    def set_model_status(self, text: str, ready: bool) -> None:
        if self._latest_result is None:
            self.report_metrics["mode"].set_value("Model ready" if ready else "Not selected")
        self.report_metrics["mode"].setToolTip(text)

    def set_processed_dataset_status(self, text: str, ready: bool) -> None:
        self.processed_status_label.setText(text)
        self.training_dataset_status.setText(text)
        _set_status(self.processed_status_label, "complete" if ready else "warning")
        _set_status(self.training_dataset_status, "complete" if ready else "warning")

    def set_processed_dataset_capabilities(self, info: dict[str, Any]) -> None:
        """Show branch readiness from inspected files rather than optimistic labels."""
        self.processed_capabilities["stft"].set_value("Ready" if info.get("stft_ready") else "Missing")
        self.processed_capabilities["mel"].set_value("Ready" if info.get("mel_ready") else "Missing")
        numeric_count = int(info.get("numeric_feature_count", 0) or 0)
        numeric_total = int(info.get("numeric_feature_total", 0) or 0)
        numeric_tier = str(info.get("numeric_tier", "Missing"))
        self.processed_capabilities["numeric"].set_value(
            f"{numeric_tier} ({numeric_count}/{numeric_total})" if numeric_total else "Missing"
        )
        self.processed_capabilities["split"].set_value(
            "Reusable" if info.get("split_ready") else "Built at training"
        )

    def set_run_folder(self, path: Path) -> None:
        self._run_folder = Path(path)
        self.sidebar_run.setText(f"Active run\n{self._run_folder.name}")
        self.sidebar_run.setToolTip(str(self._run_folder))

    def set_dataset_analysis(self, result: dict[str, Any]) -> None:
        duration_hours = float(result.get("total_duration_hours", 0.0) or 0.0)
        average_seconds = float(result.get("average_duration_seconds", 0.0) or 0.0)
        metrics = {
            "audio_files": f"{int(result.get('audio_files', 0)):,}",
            "duration": f"{duration_hours:.2f} h",
            "average": f"{average_seconds:.2f} s",
            "estimated_clips": f"{int(result.get('estimated_3_second_clips', 0)):,}",
            "size": f"{float(result.get('total_size_mb', 0.0)):.1f} MB",
            "readable": f"{int(result.get('readable_audio_files', 0)):,}",
            "unreadable": f"{int(result.get('unreadable_audio_files', 0)):,}",
            "archives": f"{int(result.get('compressed_files_found', 0)):,}",
        }
        for key, value in metrics.items():
            self.dataset_metrics[key].set_value(value)
        for key in ("extensions", "sample_rates", "channels"):
            self.dataset_distributions[key].set_values(result.get(key, {}) or {})
        self.dataset_latest_summary.setText(
            f"Analyzed {metrics['audio_files']} files. Duration range: "
            f"{float(result.get('minimum_duration_seconds', 0.0)):.2f} to "
            f"{float(result.get('maximum_duration_seconds', 0.0)):.2f} seconds. "
            f"Estimated output: {metrics['estimated_clips']} standardized clips."
        )

    def set_dataset_progress(self, stage: str, current: int, total: int, detail: str) -> None:
        stage_widget = self.pipeline_stages.get(stage)
        if stage_widget is not None:
            stage_widget.update_progress(current, total, detail)

    def set_step_result(self, message: str, result: dict[str, Any]) -> None:
        self._latest_result = result
        compact = []
        for key, value in result.items():
            if isinstance(value, (str, int, float, bool)) and not str(key).endswith("path"):
                compact.append(f"{str(key).replace('_', ' ').title()}: {value}")
        self.step_result_label.setText("\n".join(compact[:7]) or f"{message} completed successfully.")
        lowered = message.lower()
        if "preparing" in lowered:
            self.pipeline_stages["prepare"].set_complete(
                f"{int(result.get('healthy_clips', 0)):,} healthy clips; {int(result.get('skipped_files', 0)):,} skipped"
            )
        elif "fault" in lowered:
            self.pipeline_stages["faults"].set_complete(
                f"{int(result.get('generated_audio_files', 0)):,} labeled class-audio files"
            )
        elif "feature" in lowered and "training" not in lowered:
            self.pipeline_stages["features"].set_complete(
                f"{int(result.get('stft_spectrogram_images', 0)):,} aligned STFT, Mel, and numeric samples"
            )
            self.processed_capabilities["stft"].set_value("Ready")
            self.processed_capabilities["mel"].set_value("Ready")
            self.processed_capabilities["numeric"].set_value("Ready")

    def set_training_summary(self, result: dict[str, Any]) -> None:
        self._latest_result = result
        self.report_metrics["mode"].set_value(str(result.get("training_mode", "Complete")).replace("_", " ").title())
        best_accuracy = float(
            result.get("final_system_test_accuracy", result.get("best_branch_test_accuracy", 0.0)) or 0.0
        )
        self.report_metrics["best_accuracy"].set_value(f"{best_accuracy:.2%}")
        self.report_metrics["target"].set_value("Met" if result.get("target_accuracy_met") else "Not met")
        plot_package = result.get("model_plot_package") or {}
        self.report_metrics["plots"].set_value(str(plot_package.get("plot_count", 0)))
        self.report_metrics["workbook"].set_value("Ready" if plot_package.get("workbook") else "Not generated")
        if result.get("training_mode") == "hybrid_fault_classifiers":
            classifier_lines = []
            for classifier in result.get("fault_classifiers", []) or []:
                if not isinstance(classifier, dict):
                    continue
                classifier_lines.append(
                    f"<li><b>{html.escape(str(classifier.get('display_name', classifier.get('fault', 'Fault'))))}</b>: "
                    f"{html.escape(str(classifier.get('selected_candidate', '--')).replace('_', ' ').title())}, "
                    f"test F1 {float(classifier.get('test_f1', 0.0)):.2%}, "
                    f"AUC {float(classifier.get('test_roc_auc', 0.0)):.2%}, "
                    f"threshold {float(classifier.get('threshold', 0.0)):.3f}</li>"
                )
            self.report_summary.setHtml(
                f"<p><b>Hybrid per-fault classifier suite</b><br>"
                f"Samples: {int(result.get('sample_count', 0)):,} &nbsp; "
                f"Numeric features: {int(result.get('feature_count', 0)):,}<br>"
                f"Average test accuracy: {float(result.get('final_system_test_accuracy', 0.0)):.2%} &nbsp; "
                f"Average test F1: {float(result.get('final_system_test_macro_f1', 0.0)):.2%}</p>"
                f"<ul>{''.join(classifier_lines)}</ul>"
                f"<p><b>Workbook</b><br>{html.escape(str(result.get('workbook', '--')))}</p>"
                f"<p><b>Manifest</b><br>{html.escape(str(result.get('manifest', '--')))}</p>"
            )
            self._populate_artifacts(result)
            return
        branch_lines = []
        single_branch = result.get("summary") if isinstance(result.get("summary"), dict) else None
        if single_branch is not None:
            branch_key = str(result.get("branch", "model"))
            title = {
                "stft": "STFT CNN",
                "mel": "Mel CNN",
                "handcrafted": "Enhanced Feature Classifier",
            }.get(branch_key, branch_key.replace("_", " ").title())
            branch_lines.append(
                f"<p><b>{html.escape(title)}</b><br>Test accuracy: "
                f"{float(single_branch.get('test_accuracy', 0.0)):.2%} &nbsp; Macro F1: "
                f"{float(single_branch.get('test_macro_f1', 0.0)):.2%} &nbsp; Best step: "
                f"{single_branch.get('best_epoch', single_branch.get('best_iteration', '--'))}</p>"
            )
        for key, title in (
            ("stft_branch", "STFT CNN"),
            ("mel_branch", "Mel CNN"),
            ("audio_feature_branch", "Feature model"),
        ):
            branch = result.get(key)
            if not isinstance(branch, dict):
                continue
            branch_lines.append(
                f"<p><b>{html.escape(title)}</b><br>Test accuracy: {float(branch.get('test_accuracy', 0.0)):.2%} &nbsp; "
                f"Macro F1: {float(branch.get('test_macro_f1', 0.0)):.2%} &nbsp; "
                f"Best step: {branch.get('best_epoch', branch.get('best_iteration', '--'))}</p>"
            )
        cascade = result.get("cascade") or {}
        cascade_line = "Retained" if cascade.get("retained") else "Not retained"
        ensemble = result.get("ensemble") or {}
        weights = result.get("ensemble_weights") or {}
        weight_line = ", ".join(
            f"{str(name).replace('_', ' ').title()} {float(value):.1%}" for name, value in weights.items()
        ) or "Configured defaults"
        if single_branch is not None:
            self.report_summary.setHtml(
                "".join(branch_lines)
                + "<p>This run trained one selected branch. No ensemble or specialist result was produced.</p>"
            )
        else:
            self.report_summary.setHtml(
                "".join(branch_lines)
                + f"<p><b>Final ensemble</b><br>Test accuracy: {float(ensemble.get('test_accuracy', 0.0)):.2%} &nbsp; "
                + f"Macro F1: {float(ensemble.get('test_macro_f1', 0.0)):.2%}<br>Weights: {html.escape(weight_line)}</p>"
                + f"<p><b>Healthy/clipping specialist</b><br>{cascade_line}</p>"
                + f"<p><b>Manifest</b><br>{html.escape(str(result.get('ensemble_manifest', '--')))}</p>"
            )
        self._populate_artifacts(result)

    def set_evaluation_summary(self, result: dict[str, Any]) -> None:
        """Present checkpoint verification without pretending a new model was trained."""
        self._latest_result = result
        mode = str(result.get("evaluation_mode", "verification")).replace("_", " ").title()
        self.report_metrics["mode"].set_value(mode)
        self.report_metrics["best_accuracy"].set_value(f"{float(result.get('accuracy', 0.0)):.2%}")
        self.report_metrics["target"].set_value("Verification")
        self.report_metrics["plots"].set_value("--")
        self.report_metrics["workbook"].set_value("Not generated")
        members = result.get("members") or []
        member_lines = "".join(
            f"<li><b>{html.escape(str(member.get('name', 'Model')))}</b>: accuracy "
            f"{float(member.get('accuracy', 0.0)):.2%}, macro F1 {float(member.get('macro_f1', 0.0)):.2%}</li>"
            for member in members
            if isinstance(member, dict)
        )
        member_section = f"<p><b>Verified members</b></p><ul>{member_lines}</ul>" if member_lines else ""
        self.report_summary.setHtml(
            f"<p><b>{html.escape(mode)}</b><br>Samples: {int(result.get('samples', 0)):,}<br>"
            f"Accuracy: {float(result.get('accuracy', 0.0)):.2%} &nbsp; "
            f"Balanced accuracy: {float(result.get('balanced_accuracy', 0.0)):.2%} &nbsp; "
            f"Macro F1: {float(result.get('macro_f1', 0.0)):.2%}</p>"
            + member_section
            + f"<p><b>Checkpoint</b><br>{html.escape(str(result.get('checkpoint', '--')))}</p>"
        )
        self._populate_artifacts(result)

    def _populate_artifacts(self, result: dict[str, Any]) -> None:
        self.artifact_tree.clear()
        categories: dict[str, list[tuple[str, str]]] = {
            "Models": [],
            "Reports": [],
            "Plots and data": [],
        }

        def collect(name: str, value: Any) -> None:
            if not isinstance(value, str) or not value:
                return
            suffix = Path(value).suffix.lower()
            if suffix in {".pt", ".pth", ".joblib", ".json"} and "model" in name.lower():
                categories["Models"].append((name, value))
            elif suffix in {".png", ".xlsx"} or "plot" in name.lower() or "workbook" in name.lower():
                categories["Plots and data"].append((name, value))
            elif suffix in {".csv", ".json", ".txt"}:
                categories["Reports"].append((name, value))

        def walk(prefix: str, value: Any) -> None:
            if isinstance(value, dict):
                for key, child in value.items():
                    walk(f"{prefix} / {key}" if prefix else str(key), child)
            else:
                collect(prefix, value)

        walk("", result)
        for category, entries in categories.items():
            root = QTreeWidgetItem([category, ""])
            self.artifact_tree.addTopLevelItem(root)
            for name, path in entries[:30]:
                root.addChild(QTreeWidgetItem([name.replace("_", " ").title(), path]))
            root.setExpanded(True)

    def set_task_progress(self, payload: dict[str, Any]) -> None:
        event = str(payload.get("event", ""))
        message = str(payload.get("message", ""))
        current = int(payload.get("current", payload.get("epoch", payload.get("iteration", 0))) or 0)
        total = int(payload.get("total", payload.get("epochs", payload.get("iterations", 0))) or 0)
        if self._busy:
            if total > 0:
                self.global_progress.setRange(0, total)
                self.global_progress.setValue(min(current, total))
                self.global_progress.setFormat(f"{current:,} / {total:,}")
            else:
                self.global_progress.setRange(0, 0)
        if message:
            self.training_message.setText(message)
            if event != "batch_progress":
                self.training_event_log.appendPlainText(message)
        if event in {"dataset_progress", "feature_progress"}:
            self.set_dataset_progress(str(payload.get("stage", "features")), current, total, message)
        elif event == "training_started":
            self.training_tabs.setCurrentIndex(1)
            samples = int(payload.get("samples", 0) or 0)
            groups = int(payload.get("source_groups", 0) or 0)
            self.audit_metrics["samples"].set_value(f"{samples:,}")
            self.audit_metrics["groups"].set_value(f"{groups:,}")
            self.audit_metrics["leakage"].set_value("Blocked")
            self.audit_summary.setText(message)
        elif event == "dataset_audit":
            audit = payload.get("audit") or {}
            split_samples = audit.get("split_samples") or {}
            self.audit_metrics["samples"].set_value(f"{int(audit.get('samples', 0)):,}")
            self.audit_metrics["groups"].set_value(f"{int(audit.get('source_groups', 0)):,}")
            self.audit_metrics["train"].set_value(f"{int(split_samples.get('train', 0)):,}")
            self.audit_metrics["validation"].set_value(f"{int(split_samples.get('validation', 0)):,}")
            self.audit_metrics["test"].set_value(f"{int(split_samples.get('test', 0)):,}")
            self.audit_metrics["leakage"].set_value("None" if audit.get("leakage_free") else "Possible")
            warnings_list = list(audit.get("warnings") or [])
            if warnings_list:
                self.audit_warnings.setHtml(
                    "<h3>Quality warnings</h3><ul>"
                    + "".join(f"<li>{html.escape(str(item))}</li>" for item in warnings_list)
                    + "</ul>"
                )
            else:
                self.audit_warnings.setHtml("<h3>Quality gate passed</h3><p>No blocking integrity issue was found.</p>")
        elif event == "branch_started":
            branch = str(payload.get("branch", ""))
            tile = self.branch_tiles.get(branch)
            if tile:
                tile.set_state("Training", f"{int(payload.get('samples', 0)):,} samples", "running")
            self.training_progress.setRange(0, 0)
            self.training_phase_label.setText("Phase: Initializing")
            self.training_sample_label.setText(f"Samples: {int(payload.get('train_samples', 0)):,} training")
            self.training_throughput_label.setText("Throughput: starting")
            self.training_eta_label.setText("ETA: calculating")
        elif event == "phase_started":
            self._handle_training_phase_started(payload)
        elif event == "batch_progress":
            self._handle_batch_progress(payload)
        elif event == "candidate_started":
            candidate = str(payload.get("candidate", "feature classifier")).replace("_", " ").title()
            branch = str(payload.get("branch", "audio_features"))
            tile = self.branch_tiles.get(branch, self.branch_tiles["audio_features"])
            tile.set_state(
                "Comparing",
                candidate,
                "running",
            )
            self.training_progress.setRange(0, 0)
            self.training_phase_label.setText(f"Phase: {candidate}")
            self.training_sample_label.setText(f"Samples: {int(payload.get('samples', 0)):,}")
            self.training_throughput_label.setText("Estimator fitting")
            self.training_eta_label.setText("ETA: calculating")
        elif event in {"epoch_complete", "iteration_complete"}:
            self._handle_training_step(payload)
        elif event == "candidate_selected":
            candidate = str(payload.get("candidate", "feature classifier")).replace("_", " ").title()
            branch = str(payload.get("branch", "audio_features"))
            tile = self.branch_tiles.get(branch, self.branch_tiles["audio_features"])
            tile.set_state(
                "Selected",
                f"{candidate} | validation F1 {self._metric_percent(payload.get('validation_macro_f1'))}",
                "running",
            )
        elif event == "feature_enrichment":
            self.training_progress.setRange(0, max(total, 1))
            self.training_progress.setValue(current)
        elif event == "branch_complete":
            branch = str(payload.get("branch", ""))
            tile = self.branch_tiles.get(branch)
            if tile:
                tile.set_state(
                    "Complete",
                    f"Test F1 {float(payload.get('test_macro_f1', 0.0)):.1%}",
                    "complete",
                )
            self.training_progress.setRange(0, 100)
            self.training_progress.setValue(100)
            self.training_progress.setFormat("Branch complete")
            self.training_phase_label.setText("Phase: Complete")
            self.training_eta_label.setText("ETA: 00:00")
        elif event == "cascade_complete":
            retained = bool(payload.get("retained"))
            self.branch_tiles["cascade"].set_state(
                "Retained" if retained else "Rejected",
                "Selected on isolated validation holdout",
                "complete" if retained else "warning",
            )
        elif event == "ensemble_weights_selected":
            weights = payload.get("weights") or {}
            summary = " | ".join(
                f"{str(key).replace('audio_features', 'Feature').upper()} {float(value):.1%}"
                for key, value in weights.items()
            )
            self.training_message.setText(f"Validation-selected ensemble weights | {summary}")
        elif event == "evaluation_started":
            self.training_tabs.setCurrentIndex(1)
            self.training_message.setText(message or "Verifying selected model")
        elif event == "evaluation_branch":
            branch = str(payload.get("branch", ""))
            tile = self.branch_tiles.get(branch)
            if tile:
                tile.set_state("Verified", message, "complete")
        elif event == "evaluation_complete":
            self.training_progress.setRange(0, max(total, 1))
            self.training_progress.setValue(max(current, total))
            self.training_message.setText(message or "Model verification complete")
        elif event == "plot_progress":
            self.training_message.setText(message or "Generating analysis package")
        elif event == "training_complete":
            self.training_progress.setRange(0, 100)
            self.training_progress.setValue(100)
            self.training_progress.setFormat("Training complete")
            self.training_phase_label.setText("Phase: Complete")
            self.training_eta_label.setText("ETA: 00:00")
        elif event in {"failed", "cancelled"}:
            self.training_message.setText(message or event.title())

    def _handle_training_phase_started(self, payload: dict[str, Any]) -> None:
        branch = str(payload.get("branch", ""))
        phase = str(payload.get("phase", "training")).replace("_", " ").title()
        epoch = int(payload.get("epoch", 0) or 0)
        epochs = int(payload.get("epochs", 0) or 0)
        batches = int(payload.get("batches", 0) or 0)
        samples = int(payload.get("samples", 0) or 0)
        self.training_progress.setRange(0, 0)
        self.training_phase_label.setText(f"Phase: {phase}")
        self.training_sample_label.setText(f"Samples: {samples:,}")
        self.training_throughput_label.setText("Throughput: loading first batch")
        self.training_eta_label.setText("ETA: calculating")
        if epoch and epochs:
            self.live_metrics["step"].set_value(f"{epoch}/{epochs}")
        tile = self.branch_tiles.get(branch)
        if tile:
            tile.set_state(
                f"Epoch {epoch}/{epochs}" if epoch and epochs else phase,
                f"{phase} | {batches:,} batches",
                "running",
            )

    def _handle_batch_progress(self, payload: dict[str, Any]) -> None:
        branch = str(payload.get("branch", ""))
        phase_key = str(payload.get("phase", "training"))
        phase = phase_key.replace("_", " ").title()
        epoch = int(payload.get("epoch", 0) or 0)
        epochs = int(payload.get("epochs", 0) or 0)
        batch = int(payload.get("batch", 0) or 0)
        batches = max(1, int(payload.get("batches", 1) or 1))
        samples_processed = int(payload.get("samples_processed", 0) or 0)
        samples_total = int(payload.get("samples_total", 0) or 0)
        throughput = float(payload.get("batches_per_second", 0.0) or 0.0)
        eta_seconds = payload.get("eta_seconds")
        self.training_progress.setRange(0, batches)
        self.training_progress.setValue(min(batch, batches))
        self.training_progress.setFormat(
            f"{phase} {batch:,}/{batches:,} | {batch / batches:.0%} | ETA {self._format_duration(eta_seconds)}"
        )
        self.training_phase_label.setText(
            f"Phase: {phase} | Epoch {epoch}/{epochs}" if epoch and epochs else f"Phase: {phase}"
        )
        self.training_sample_label.setText(
            f"Samples: {samples_processed:,}/{samples_total:,}"
            if samples_total
            else f"Samples: {samples_processed:,}"
        )
        self.training_throughput_label.setText(f"Throughput: {throughput:.2f} batches/s")
        self.training_eta_label.setText(f"ETA: {self._format_duration(eta_seconds)}")
        self.live_metrics["step"].set_value(
            f"{epoch}/{epochs}" if epoch and epochs else f"{batch}/{batches}"
        )
        running_loss = self._metric_number(payload.get("running_loss"))
        running_accuracy = self._metric_percent(payload.get("running_accuracy"))
        if phase_key == "training":
            self.live_metrics["train_loss"].set_value(running_loss)
            self.live_metrics["train_accuracy"].set_value(running_accuracy)
        else:
            self.live_metrics["validation_loss"].set_value(running_loss)
            self.live_metrics["validation_accuracy"].set_value(running_accuracy)
        tile = self.branch_tiles.get(branch)
        if tile:
            tile.set_state(
                f"Epoch {epoch}/{epochs}" if epoch and epochs else phase,
                f"{phase} batch {batch}/{batches}",
                "running",
            )

    @staticmethod
    def _format_duration(value: Any) -> str:
        try:
            seconds = max(0, int(round(float(value))))
        except (TypeError, ValueError):
            return "--"
        hours, remainder = divmod(seconds, 3600)
        minutes, seconds = divmod(remainder, 60)
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}" if hours else f"{minutes:02d}:{seconds:02d}"

    def _handle_training_step(self, payload: dict[str, Any]) -> None:
        branch = str(payload.get("branch", ""))
        is_iteration = "iteration" in payload
        step = int(payload.get("iteration", payload.get("epoch", 0)) or 0)
        total = int(payload.get("iterations", payload.get("epochs", 1)) or 1)
        best = int(payload.get("best_iteration", payload.get("best_epoch", 0)) or 0)
        self.training_progress.setRange(0, max(total, 1))
        self.training_progress.setValue(step)
        self.training_progress.setFormat(
            f"{'Iteration' if is_iteration else 'Epoch'} {step} / {total} - best {best or '--'}"
        )
        values = {
            "step": f"{step}/{total}",
            "train_loss": self._metric_number(payload.get("train_loss")),
            "train_accuracy": self._metric_percent(payload.get("train_accuracy")),
            "validation_loss": self._metric_number(payload.get("validation_loss")),
            "validation_accuracy": self._metric_percent(payload.get("validation_accuracy")),
            "validation_macro_f1": self._metric_percent(payload.get("validation_macro_f1")),
        }
        for key, value in values.items():
            self.live_metrics[key].set_value(value)
        self.training_phase_label.setText(
            "Phase: Iteration complete" if is_iteration else "Phase: Epoch complete"
        )
        self.training_sample_label.setText("Samples: complete")
        self.training_throughput_label.setText("Throughput: --")
        self.training_eta_label.setText("ETA: next step" if is_iteration else "ETA: next epoch")
        tile = self.branch_tiles.get(branch)
        if tile:
            tile.set_state(
                f"{step}/{total}",
                f"Val F1 {self._metric_percent(payload.get('validation_macro_f1'))}",
                "running",
            )
        row = self.training_table.rowCount()
        self.training_table.insertRow(row)
        row_values = (
            branch.replace("audio_features", "Feature").upper(),
            str(step),
            self._metric_number(payload.get("train_loss")),
            self._metric_percent(payload.get("train_accuracy")),
            self._metric_number(payload.get("validation_loss")),
            self._metric_percent(payload.get("validation_accuracy")),
            self._metric_percent(payload.get("validation_macro_f1")),
            f"{float(payload.get('learning_rate', 0.0) or 0.0):.2e}",
            str(best or "--"),
        )
        for column, value in enumerate(row_values):
            item = QTableWidgetItem(value)
            item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            self.training_table.setItem(row, column, item)
        self.training_table.scrollToBottom()

    @staticmethod
    def _metric_number(value: Any) -> str:
        try:
            return f"{float(value):.4f}"
        except (TypeError, ValueError):
            return "--"

    @staticmethod
    def _metric_percent(value: Any) -> str:
        try:
            return f"{float(value):.2%}"
        except (TypeError, ValueError):
            return "--"

    def append_log(self, text: str) -> None:
        clean = str(text).strip()
        if not clean:
            return
        self._log_entries.append(clean)
        if len(self._log_entries) > 5000:
            self._log_entries = self._log_entries[-5000:]
        self._render_logs()

    def _render_logs(self) -> None:
        if not hasattr(self, "log_view"):
            return
        query = self.log_search.text().strip().lower() if hasattr(self, "log_search") else ""
        mode = self.log_level_filter.currentText() if hasattr(self, "log_level_filter") else "All levels"
        rendered: list[str] = []
        for entry in self._log_entries:
            upper = entry.upper()
            if mode == "Errors" and "ERROR" not in upper and "TRACEBACK" not in upper:
                continue
            if mode == "Warnings" and "WARNING" not in upper:
                continue
            if mode == "Information" and any(token in upper for token in ("ERROR", "WARNING", "TRACEBACK")):
                continue
            if query and query not in entry.lower():
                continue
            color = COLORS["danger"] if "ERROR" in upper or "TRACEBACK" in upper else COLORS["warning"] if "WARNING" in upper else COLORS["muted"]
            escaped = html.escape(entry).replace("\n", "<br>")
            rendered.append(f'<div style="margin: 0 0 8px 0; color: {color};">{escaped}</div>')
        self.log_view.setHtml("".join(rendered))
        self.log_view.moveCursor(self.log_view.textCursor().MoveOperation.End)

    def _clear_logs(self) -> None:
        self._log_entries.clear()
        self.log_view.clear()


if __name__ == "__main__":
    app = QApplication.instance() or QApplication([])
    window = AeroComMainWindow()
    window.show()
    app.exec()
