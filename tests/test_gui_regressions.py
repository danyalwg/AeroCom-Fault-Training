from __future__ import annotations

import os
import unittest
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

from PySide6.QtWidgets import QApplication, QScrollArea, QTabWidget

from src.gui import AeroComMainWindow


def app() -> QApplication:
    return QApplication.instance() or QApplication([])


class TrainerGuiRegressionTests(unittest.TestCase):
    def setUp(self) -> None:
        app()
        self.window = AeroComMainWindow("trainer")
        self.window.resize(1360, 840)
        self.window.show()
        app().processEvents()

    def tearDown(self) -> None:
        self.window.close()
        self.window.deleteLater()
        app().processEvents()

    def test_sidebar_contains_only_functional_trainer_sections(self) -> None:
        labels = [self.window.sidebar.item(index).text() for index in range(self.window.sidebar.count())]
        self.assertEqual(labels, ["Dataset", "Model Training", "Reports", "Logs"])
        self.assertNotIn("Dashboard", labels)
        self.assertNotIn("Settings", labels)

    def test_training_workflow_keeps_all_controls_and_actions(self) -> None:
        expected_controls = {
            "epochs",
            "batch_size",
            "learning_rate",
            "early_stopping_patience",
            "weight_decay",
            "min_delta",
            "gradient_clip_norm",
            "scheduler_patience",
            "scheduler_factor",
            "target_accuracy",
            "max_clips_per_class",
            "max_healthy_clips",
            "max_source_files",
            "model_name",
            "optimizer_name",
            "scheduler_name",
            "minimum_learning_rate",
            "label_smoothing",
            "augmentation_probability",
            "mixed_precision",
            "gradient_accumulation_steps",
            "source_group_split",
            "feature_classifier",
            "calibrate_probabilities",
            "train_healthy_clipping_cascade",
            "time_mask_fraction",
            "frequency_mask_fraction",
            "group_split_candidates",
            "feature_tree_estimators",
            "feature_max_leaf_nodes",
            "feature_min_samples_leaf",
            "enrich_legacy_features",
            "minimum_samples_per_class",
            "minimum_source_groups",
            "num_workers",
            "train_split",
            "validation_split",
            "test_split",
            "stft_weight",
            "mel_weight",
            "feature_weight",
        }
        self.assertEqual(set(self.window.training_controls), expected_controls)
        for name in ("model_train_action", "train_stft", "train_mel", "train_features"):
            self.assertIn(name, self.window.buttons)

        emitted: list[bool] = []
        self.window.train_model_requested.connect(lambda: emitted.append(True))
        self.window.buttons["model_train_action"].click()
        self.assertEqual(emitted, [True])

        self.window.set_button_enabled("model_train_action", False)
        self.assertFalse(self.window.buttons["model_train_action"].isEnabled())

    def test_train_models_separates_configuration_and_live_progress(self) -> None:
        self.window.sidebar.setCurrentRow(1)
        app().processEvents()
        model_tabs = self.window.stack.currentWidget()
        self.assertIsInstance(model_tabs, QTabWidget)
        self.assertEqual(
            [model_tabs.tabText(index) for index in range(model_tabs.count())],
            ["Configuration", "Live Progress", "Data Audit"],
        )
        model_tabs.setCurrentIndex(0)
        current = model_tabs.currentWidget()
        parameter_tabs = [tabs for tabs in current.findChildren(QTabWidget) if tabs.objectName() == "parameterTabs"]
        self.assertEqual(len(parameter_tabs), 1)
        self.assertEqual(
            [parameter_tabs[0].tabText(index) for index in range(parameter_tabs[0].count())],
            ["Training", "Optimization", "Robustness", "Data Split", "Feature Model"],
        )
        self.assertFalse(parameter_tabs[0].tabBar().usesScrollButtons())
        self.assertLessEqual(
            parameter_tabs[0].tabBar().tabRect(parameter_tabs[0].count() - 1).right(),
            parameter_tabs[0].width(),
        )

    def test_sidebar_brand_is_not_clipped_at_minimum_window_size(self) -> None:
        self.window.resize(self.window.minimumSize())
        app().processEvents()
        self.assertEqual(self.window.brand_label.text(), "AeroCom Studio")
        self.assertGreaterEqual(self.window.brand_label.width(), 190)

    def test_live_training_headers_remain_readable_at_minimum_size(self) -> None:
        self.window.resize(self.window.minimumSize())
        self.window.sidebar.setCurrentRow(1)
        app().processEvents()
        model_tabs = self.window.stack.currentWidget()
        model_tabs.setCurrentIndex(1)
        app().processEvents()
        header = self.window.training_table.horizontalHeader()
        for column in range(self.window.training_table.columnCount()):
            label = self.window.training_table.horizontalHeaderItem(column).text()
            required = header.fontMetrics().horizontalAdvance(label) + 12
            self.assertGreaterEqual(header.sectionSize(column), required, label)

    def test_batch_progress_updates_live_metrics_without_flooding_history(self) -> None:
        self.window.sidebar.setCurrentRow(1)
        app().processEvents()
        model_tabs = self.window.stack.currentWidget()
        model_tabs.setCurrentIndex(1)
        app().processEvents()
        self.window.set_task_progress(
            {
                "event": "phase_started",
                "branch": "stft",
                "phase": "training",
                "epoch": 2,
                "epochs": 20,
                "batches": 80,
                "samples": 2560,
                "message": "STFT epoch 2/20 | preparing training batches",
            }
        )
        self.assertEqual(self.window.training_progress.maximum(), 0)
        self.window.set_task_progress(
            {
                "event": "batch_progress",
                "branch": "stft",
                "phase": "training",
                "epoch": 2,
                "epochs": 20,
                "batch": 24,
                "batches": 80,
                "current": 24,
                "total": 80,
                "samples_processed": 768,
                "samples_total": 2560,
                "running_loss": 0.4231,
                "running_accuracy": 0.8125,
                "batches_per_second": 1.75,
                "eta_seconds": 32.0,
                "message": "STFT epoch 2/20 | Training batch 24/80",
            }
        )

        self.assertEqual(self.window.training_progress.maximum(), 80)
        self.assertEqual(self.window.training_progress.value(), 24)
        self.assertIn("24/80", self.window.training_progress.text())
        self.assertEqual(self.window.live_metrics["train_loss"].value_label.text(), "0.4231")
        self.assertEqual(self.window.live_metrics["train_accuracy"].value_label.text(), "81.25%")
        self.assertEqual(self.window.training_eta_label.text(), "ETA: 00:32")
        self.assertIn("1.75 batches/s", self.window.training_throughput_label.text())
        self.assertEqual(self.window.training_table.rowCount(), 0)
        self.assertNotIn("Training batch 24/80", self.window.training_event_log.toPlainText())

    def test_report_actions_do_not_overlap_at_minimum_size(self) -> None:
        self.window.resize(self.window.minimumSize())
        self.window.sidebar.setCurrentRow(2)
        app().processEvents()
        names = ("evaluate", "export_json", "export_csv", "open_run")
        rectangles = {}
        for name in names:
            button = self.window.buttons[name]
            self.assertTrue(button.isVisible(), name)
            rectangles[name] = button.geometry().translated(button.parentWidget().mapTo(self.window, button.pos()) - button.pos())
        for index, first in enumerate(names):
            for second in names[index + 1 :]:
                self.assertFalse(rectangles[first].intersects(rectangles[second]), f"{first} overlaps {second}")

    def test_defaults_are_loaded_from_training_configuration(self) -> None:
        parameters = self.window.get_training_parameters()
        self.assertEqual(parameters["learning_rate"], 0.0003)
        self.assertEqual(parameters["early_stopping_patience"], 50)
        self.assertTrue(parameters["source_group_split"])
        self.assertTrue(parameters["mixed_precision"])
        self.assertIsNone(parameters["max_clips_per_class"])

    def test_individual_training_and_verification_reports_are_not_rendered_as_ensembles(self) -> None:
        self.window.set_training_summary(
            {
                "training_mode": "stft_only",
                "target_accuracy_met": False,
                "final_system_test_accuracy": 0.81,
                "summary": {
                    "test_accuracy": 0.81,
                    "test_macro_f1": 0.79,
                    "best_epoch": 12,
                },
                "branch": "stft",
            }
        )
        self.assertEqual(self.window.report_metrics["best_accuracy"].value_label.text(), "81.00%")
        self.assertIn("one selected branch", self.window.report_summary.toPlainText())
        self.assertNotIn("Final ensemble", self.window.report_summary.toPlainText())
        self.window.set_model_status("Ready", True)
        self.assertEqual(self.window.report_metrics["mode"].value_label.text(), "Stft Only")

        self.window.set_evaluation_summary(
            {
                "evaluation_mode": "single_checkpoint",
                "samples": 120,
                "accuracy": 0.84,
                "balanced_accuracy": 0.82,
                "macro_f1": 0.80,
                "checkpoint": "stft/best.pt",
            }
        )
        self.assertEqual(self.window.report_metrics["best_accuracy"].value_label.text(), "84.00%")
        self.assertIn("Balanced accuracy: 82.00%", self.window.report_summary.toPlainText())

    def test_dataset_pages_do_not_hide_horizontal_overflow(self) -> None:
        self.window.sidebar.setCurrentRow(0)
        app().processEvents()
        tabs = self.window.stack.currentWidget()
        self.assertIsInstance(tabs, QTabWidget)
        for index in range(tabs.count()):
            tabs.setCurrentIndex(index)
            app().processEvents()
            page = tabs.currentWidget()
            scrolls = ([page] if isinstance(page, QScrollArea) else []) + page.findChildren(QScrollArea)
            for scroll in scrolls:
                self.assertEqual(
                    scroll.horizontalScrollBar().maximum(),
                    0,
                    f"{tabs.tabText(index)} exceeds the available canvas width",
                )

    def test_retained_model_bundle_contains_all_trained_members(self) -> None:
        root = Path(__file__).resolve().parents[1] / "data" / "models" / "latest"
        expected = (
            "ensemble_manifest.json",
            "stft/best.pt",
            "mel/best.pt",
            "audio_features/best.joblib",
            "cascade/healthy_clipping_cascade.joblib",
        )
        for relative in expected:
            self.assertTrue((root / relative).is_file(), relative)


if __name__ == "__main__":
    unittest.main()
