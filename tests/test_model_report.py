from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import load_workbook

from src.config import AppConfig
from src.model_plots import generate_model_plot_package
from src.run_manager import create_run_context, save_csv, save_json


class ModelReportRegressionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.config = AppConfig.default(self.root)
        self.run = create_run_context(self.config)
        self.labels = list(self.config.class_labels)
        self._seed_complete_report_data()

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def _seed_complete_report_data(self) -> None:
        rng = np.random.default_rng(42)
        histories = []
        for step in range(1, 7):
            histories.append(
                {
                    "feature_type": "synthetic",
                    "epoch": step,
                    "learning_rate": 0.001 if step < 5 else 0.0005,
                    "train_loss": 1.2 / step,
                    "train_accuracy": 0.50 + step * 0.06,
                    "train_macro_f1": 0.47 + step * 0.06,
                    "validation_loss": 1.35 / step,
                    "validation_accuracy": 0.47 + step * 0.055,
                    "validation_macro_f1": 0.44 + step * 0.055,
                }
            )
        fault_rows = []
        prediction_sets: dict[str, list[dict[str, object]]] = {"stft": [], "mel": [], "audio_features": []}
        split_rows: dict[str, list[dict[str, object]]] = {"stft": [], "mel": [], "audio_features": []}
        for sample_index in range(56):
            actual_index = sample_index % len(self.labels)
            actual = self.labels[actual_index]
            audio_file = self.run.root / "audio" / "faults" / actual / f"sample_{sample_index:03d}.wav"
            severity = ("low", "medium", "high")[sample_index % 3] if actual != "healthy" else "none"
            parameters = "{\"snr_db\": 15.0}" if actual == "noise" else "{}"
            fault_rows.append(
                {
                    "output_file": str(audio_file),
                    "source_file": str(self.root / "sources" / f"source_{sample_index % 8}.wav"),
                    "class_name": actual,
                    "severity": severity,
                    "parameters": parameters,
                    "sample_rate": 8000,
                    "duration_seconds": 2.5 + (sample_index % 4) * 0.25,
                }
            )
            for branch_index, branch in enumerate(prediction_sets):
                probabilities = rng.uniform(0.01, 0.08, len(self.labels))
                probabilities[actual_index] += 0.62 - branch_index * 0.04
                if sample_index % (11 + branch_index) == 0:
                    probabilities[(actual_index + 1) % len(self.labels)] += 0.7
                probabilities /= probabilities.sum()
                predicted_index = int(np.argmax(probabilities))
                row: dict[str, object] = {
                    "sample_index": sample_index,
                    "dataset_index": sample_index,
                    "sample_path": str(self.run.root / "features" / branch / f"sample_{sample_index:03d}.png"),
                    "audio_file": str(audio_file),
                    "actual_index": actual_index,
                    "actual_label": actual,
                    "predicted_index": predicted_index,
                    "predicted_label": self.labels[predicted_index],
                }
                row.update({f"probability_{label}": float(probabilities[index]) for index, label in enumerate(self.labels)})
                prediction_sets[branch].append(row)
                split_rows[branch].append(
                    {
                        "branch": branch,
                        "split": ("train", "validation", "test")[sample_index % 3],
                        "dataset_index": sample_index,
                        "class_name": actual,
                        "sample_path": row["sample_path"],
                        "audio_file": str(audio_file),
                    }
                )
        save_csv(self.run, fault_rows, "metadata/faults_metadata.csv")
        for branch, predictions in prediction_sets.items():
            save_csv(self.run, histories, f"reports/{branch}/training_metrics.csv")
            save_csv(self.run, predictions, f"reports/{branch}/test_predictions.csv")
            save_csv(self.run, split_rows[branch], f"reports/{branch}/split_assignments.csv")
            report_name = "classification_report.json" if branch == "audio_features" else "test_classification_report.json"
            save_json(self.run, {}, f"reports/{branch}/{report_name}")

    def test_complete_report_has_requested_tree_and_workbook(self) -> None:
        package = generate_model_plot_package(self.run, self.config, {"ensemble_manifest": ""})
        self.assertEqual(package["plot_count"], 57)
        plot_root = Path(package["plot_root"])
        for folder in (
            "01_Training",
            "02_Test_Set",
            "03_Ensemble",
            "04_Probability_Reliability",
            "05_Dataset_Robustness",
            "06_Feature_Model",
        ):
            self.assertTrue((plot_root / folder).is_dir(), folder)
        workbook_path = Path(package["workbook"])
        self.assertTrue(workbook_path.is_file())
        workbook = load_workbook(workbook_path, read_only=True)
        self.assertEqual(len(workbook.sheetnames), 26)
        expected = {
            "Data_Dictionary",
            "Training_History",
            "Split_Assignments",
            "Test_Predictions",
            "Ensemble_Predictions",
            "Calibration_Bins",
            "Precision_Recall",
            "Ensemble_Ablation",
            "Ensemble_Weights",
            "Confidence_Dist",
            "Prediction_Entropy",
            "Feature_Candidates",
            "Robustness",
            "Plot_Index",
        }
        self.assertTrue(expected.issubset(set(workbook.sheetnames)))
        workbook.close()


if __name__ == "__main__":
    unittest.main()
