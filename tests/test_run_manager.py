from __future__ import annotations

import logging
import tempfile
import unittest
from pathlib import Path

from src.config import AppConfig
from src.run_manager import create_run_context, open_run_context, save_json, setup_logging


class RunManagerRegressionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.config = AppConfig.default(self.root)

    def tearDown(self) -> None:
        root_logger = logging.getLogger()
        for handler in list(root_logger.handlers):
            root_logger.removeHandler(handler)
            handler.close()
        self.temp_dir.cleanup()

    def test_new_run_contains_no_eager_artifact_directories(self) -> None:
        run = create_run_context(self.config)
        self.assertTrue(run.root.is_dir())
        self.assertEqual(list(run.root.iterdir()), [])

    def test_logging_creates_only_logs_directory(self) -> None:
        run = create_run_context(self.config)
        setup_logging(run, console=False)
        self.assertEqual({path.name for path in run.root.iterdir()}, {"logs"})
        self.assertTrue(run.log_file.is_file())

    def test_save_creates_only_requested_artifact_parent(self) -> None:
        run = create_run_context(self.config)
        saved = save_json(run, {"ok": True}, "reports/result.json")
        self.assertTrue(saved.is_file())
        self.assertEqual({path.name for path in run.root.iterdir()}, {"reports"})
        self.assertFalse(run.models_dir.exists())
        self.assertFalse(run.features_dir.exists())
        self.assertFalse(run.exports_dir.exists())

    def test_rejected_escape_does_not_create_outside_directory(self) -> None:
        run = create_run_context(self.config)
        outside = self.root / "outside" / "result.json"
        with self.assertRaises(ValueError):
            save_json(run, {"unsafe": True}, outside)
        self.assertFalse(outside.parent.exists())

    def test_existing_run_can_be_reopened_without_creating_another_run(self) -> None:
        original = create_run_context(self.config)
        reopened = open_run_context(original.root, self.config.runs_path)
        self.assertEqual(reopened, original)
        self.assertEqual([path.name for path in self.config.runs_path.iterdir()], [original.root.name])


if __name__ == "__main__":
    unittest.main()
