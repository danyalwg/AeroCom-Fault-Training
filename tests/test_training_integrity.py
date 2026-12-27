from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from PIL import Image

from src.config import AppConfig, validate_config
from src.features import ADVANCED_HANDCRAFTED_FEATURES
from src.run_manager import create_run_context, save_csv
from src.training import (
    _config_from_evaluation_contract,
    _evaluation_contract,
    _group_split_indices,
    _load_json_document,
    _publish_portable_model_bundle,
    _save_combined_training_metrics,
    select_ensemble_weights,
    train_cnn_model,
    train_feature_classifier,
)


class TrainingIntegrityTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.config = AppConfig.default(self.root)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_grouped_split_is_deterministic_balanced_and_leakage_free(self) -> None:
        labels: list[int] = []
        groups: list[str] = []
        for source in range(30):
            for class_index in range(len(self.config.class_labels)):
                labels.append(class_index)
                groups.append(f"source_{source:03d}")
        first = _group_split_indices(labels, groups, self.config)
        second = _group_split_indices(labels, groups, self.config)
        self.assertEqual(first, second)
        split_groups = [{groups[index] for index in split} for split in first]
        self.assertFalse(split_groups[0] & split_groups[1])
        self.assertFalse(split_groups[0] & split_groups[2])
        self.assertFalse(split_groups[1] & split_groups[2])
        for split in first:
            self.assertEqual(set(labels[index] for index in split), set(range(len(self.config.class_labels))))

    def test_auto_feature_model_selects_candidate_and_saves_reproducible_artifacts(self) -> None:
        training = replace(
            self.config.training,
            epochs=4,
            early_stopping_patience=3,
            feature_classifier="auto",
            feature_tree_estimators=25,
            feature_min_samples_leaf=2,
            calibrate_probabilities=True,
        )
        config = replace(self.config, training=training)
        run = create_run_context(config)
        rng = np.random.default_rng(7)
        rows: list[dict[str, object]] = []
        split_map: dict[str, str] = {}
        for source in range(12):
            source_group = f"source_{source:03d}"
            split_map[source_group] = "train" if source < 8 else "validation" if source < 10 else "test"
            for class_index, class_name in enumerate(config.class_labels):
                row: dict[str, object] = {
                    "sample_id": f"{source_group}_{class_name}",
                    "source_group": source_group,
                    "source_file": str(self.root / "sources" / f"{source_group}.wav"),
                    "audio_file": str(self.root / "audio" / class_name / f"{source_group}.wav"),
                    "class_name": class_name,
                    "severity": "none" if class_name == "healthy" else "medium",
                }
                for feature_index, feature_name in enumerate(ADVANCED_HANDCRAFTED_FEATURES):
                    row[feature_name] = (
                        class_index * 0.75
                        + feature_index * 0.002
                        + source * 0.004
                        + float(rng.normal(0.0, 0.01))
                    )
                rows.append(row)
        save_csv(run, rows, "metadata/audio_features.csv")
        summary = train_feature_classifier(
            run,
            config,
            run.spectrograms_dir,
            group_split_map=split_map,
        )
        self.assertIsNotNone(summary)
        assert summary is not None
        self.assertIn(summary["selected_classifier"], {"hist_gradient_boosting", "extra_trees", "random_forest"})
        comparison = pd.read_csv(summary["candidate_comparison_csv"])
        self.assertEqual(set(comparison["candidate"]), {"hist_gradient_boosting", "extra_trees", "random_forest"})
        self.assertEqual(int(comparison["selected"].sum()), 1)
        for key in ("model_path", "last_model_path", "prediction_csv", "validation_prediction_csv"):
            self.assertTrue(Path(summary[key]).is_file(), key)
        bundle = joblib.load(summary["model_path"])
        self.assertEqual(bundle["training_config"]["selected_classifier"], summary["selected_classifier"])
        predictions = pd.read_csv(summary["prediction_csv"])
        self.assertEqual(
            {f"probability_{label}" for label in config.class_labels},
            {column for column in predictions if column.startswith("probability_")},
        )

    def test_ensemble_weights_are_selected_from_validation_predictions_only(self) -> None:
        run = create_run_context(self.config)
        labels = list(self.config.class_labels)
        summaries: list[tuple[str, dict[str, str]]] = []
        branch_strengths = {
            "stft": (0.90, 0),
            "mel": (0.56, 1),
            "audio_features": (0.70, 0),
        }
        for branch, (strength, error_shift) in branch_strengths.items():
            rows: list[dict[str, object]] = []
            for sample_index in range(140):
                actual_index = sample_index % len(labels)
                predicted_index = (actual_index + error_shift) % len(labels)
                probabilities = np.full(len(labels), (1.0 - strength) / (len(labels) - 1))
                probabilities[predicted_index] = strength
                row: dict[str, object] = {
                    "sample_id": f"sample_{sample_index:04d}",
                    "actual_label": labels[actual_index],
                    "source_group": f"source_{sample_index // len(labels):03d}",
                }
                row.update({f"probability_{label}": float(probabilities[index]) for index, label in enumerate(labels)})
                rows.append(row)
            path = save_csv(run, rows, f"reports/{branch}/validation_predictions.csv")
            summaries.append((branch, {"validation_prediction_csv": str(path)}))
        result = select_ensemble_weights(run, self.config, summaries)
        selected = np.asarray(result["selected_weights"], dtype=float)
        self.assertAlmostEqual(float(selected.sum()), 1.0, places=7)
        self.assertGreater(selected[0], selected[1])
        self.assertGreaterEqual(
            result["optimized_validation_metrics"]["macro_f1"],
            result["configured_validation_metrics"]["macro_f1"] - 0.002,
        )
        self.assertTrue((run.reports_dir / "ensemble" / "weight_selection.json").is_file())

    def test_packaged_evaluation_contract_overrides_changed_runtime_splits(self) -> None:
        trained = replace(
            self.config,
            training=replace(
                self.config.training,
                train_split=0.60,
                validation_split=0.20,
                test_split=0.20,
                group_split_candidates=41,
            ),
            dataset=replace(self.config.dataset, random_seed=73),
        )
        runtime = replace(
            self.config,
            training=replace(
                self.config.training,
                train_split=0.80,
                validation_split=0.10,
                test_split=0.10,
            ),
        )
        restored = _config_from_evaluation_contract(runtime, _evaluation_contract(trained))
        self.assertEqual(restored.dataset.random_seed, 73)
        self.assertEqual(restored.training.group_split_candidates, 41)
        self.assertAlmostEqual(restored.training.train_split, 0.60)
        self.assertAlmostEqual(restored.training.validation_split, 0.20)
        self.assertAlmostEqual(restored.training.test_split, 0.20)

    def test_model_publication_atomically_removes_stale_artifacts(self) -> None:
        run = create_run_context(self.config)
        branch = run.models_dir / "stft"
        branch.mkdir(parents=True)
        (branch / "best.pt").write_bytes(b"best")
        (branch / "last.pt").write_bytes(b"last")
        manifest = run.models_dir / "ensemble_manifest.json"
        manifest.write_text(
            json.dumps(
                {
                    "type": "aerocom_ensemble",
                    "members": [
                        {
                            "name": "STFT CNN",
                            "kind": "cnn",
                            "feature_type": "stft",
                            "path": str(branch / "best.pt"),
                            "weight": 1.0,
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        label_mapping = run.models_dir / "label_mapping.json"
        label_mapping.write_text('{"healthy":0}', encoding="utf-8")
        training_summary = run.reports_dir / "training_summary.json"
        training_summary.parent.mkdir(parents=True)
        training_summary.write_text('{"ok":true}', encoding="utf-8")
        metrics = run.reports_dir / "training_metrics.csv"
        metrics.write_text("epoch,accuracy\n1,1.0\n", encoding="utf-8")
        destination = self.config.project_root / "data" / "models" / "latest"
        stale = destination / "cascade" / "obsolete.joblib"
        stale.parent.mkdir(parents=True)
        stale.write_bytes(b"stale")

        published = _publish_portable_model_bundle(
            self.config,
            run,
            destination,
            manifest,
            label_mapping,
            training_summary,
            metrics,
        )

        self.assertFalse(stale.exists())
        self.assertTrue((published / "stft" / "best.pt").is_file())
        self.assertFalse((published / "stft" / "last.pt").exists())
        portable = json.loads((published / "ensemble_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(portable["members"][0]["path"], str(Path("stft") / "best.pt"))

    def test_combined_metrics_preserve_feature_classifier_fields(self) -> None:
        run = create_run_context(self.config)
        cnn_metrics = save_csv(
            run,
            [{"feature_type": "stft", "epoch": 1, "validation_macro_f1": 0.6}],
            "reports/stft/training_metrics.csv",
        )
        feature_metrics = save_csv(
            run,
            [
                {
                    "feature_type": "audio_features",
                    "candidate": "random_forest",
                    "epoch": 50,
                    "validation_macro_f1": 0.79,
                    "validation_balanced_accuracy": 0.80,
                    "validation_lowest_class_f1": 0.49,
                    "selection_score": 0.75,
                }
            ],
            "reports/audio_features/training_metrics.csv",
        )
        combined = _save_combined_training_metrics(
            run,
            [
                ("stft", {"metrics_csv": str(cnn_metrics)}),
                ("audio_features", {"metrics_csv": str(feature_metrics)}),
            ],
        )
        frame = pd.read_csv(combined)
        self.assertEqual(len(frame), 2)
        self.assertIn("candidate", frame.columns)
        self.assertIn("validation_balanced_accuracy", frame.columns)
        self.assertEqual(frame.loc[1, "candidate"], "random_forest")

    def test_json_loader_accepts_utf8_bom(self) -> None:
        path = self.root / "manifest.json"
        path.write_text('{"type":"aerocom_ensemble"}', encoding="utf-8-sig")
        self.assertEqual(_load_json_document(path)["type"], "aerocom_ensemble")

    def test_invalid_experiment_settings_fail_before_training(self) -> None:
        invalid = replace(
            self.config,
            training=replace(
                self.config.training,
                train_split=0.80,
                validation_split=0.15,
                test_split=0.15,
                target_accuracy=1.20,
                gradient_clip_norm=-1.0,
            ),
        )
        with self.assertRaisesRegex(ValueError, "sum to 1.0"):
            validate_config(invalid)

    def test_real_cnn_smoke_run_saves_best_and_last_with_live_metrics(self) -> None:
        config = replace(
            self.config,
            features=replace(self.config.features, image_size=(32, 32)),
            training=replace(
                self.config.training,
                default_model_name="custom_cnn",
                epochs=1,
                batch_size=21,
                early_stopping_patience=1,
                augmentation_probability=0.0,
                mixed_precision=False,
                minimum_samples_per_class=1,
                minimum_source_groups=3,
                group_split_candidates=8,
            ),
        )
        run = create_run_context(config)
        rng = np.random.default_rng(19)
        for class_index, class_name in enumerate(config.class_labels):
            folder = run.spectrograms_dir / class_name
            folder.mkdir(parents=True, exist_ok=True)
            for source_index in range(12):
                image = np.full((32, 32), class_index * 30, dtype=np.float32)
                image[:, (class_index * 4) % 32 : ((class_index * 4) % 32) + 2] = 255
                image += rng.normal(0, 3, image.shape)
                output = folder / f"{class_name}_{source_index:06d}_source_{source_index:03d}_000.png"
                Image.fromarray(np.clip(image, 0, 255).astype(np.uint8)).save(output)
        events: list[dict[str, object]] = []

        summary = train_cnn_model(
            run,
            config,
            run.spectrograms_dir,
            "stft",
            "custom_cnn",
            progress_callback=events.append,
        )

        self.assertTrue(Path(summary["best_checkpoint"]).is_file())
        self.assertTrue(Path(summary["last_checkpoint"]).is_file())
        self.assertNotEqual(summary["best_checkpoint"], summary["last_checkpoint"])
        self.assertTrue(summary["dataset_quality_audit"]["leakage_free"])
        self.assertTrue(any(event.get("event") == "phase_started" for event in events))
        batch_events = [event for event in events if event.get("event") == "batch_progress"]
        self.assertTrue(batch_events)
        self.assertEqual(batch_events[-1]["batch"], batch_events[-1]["batches"])
        self.assertIn("running_loss", batch_events[-1])
        self.assertIn("running_accuracy", batch_events[-1])
        self.assertIn("eta_seconds", batch_events[-1])
        self.assertTrue(any(event.get("event") == "epoch_complete" for event in events))
        self.assertEqual(len(pd.read_csv(summary["metrics_csv"])), 1)


if __name__ == "__main__":
    unittest.main()
