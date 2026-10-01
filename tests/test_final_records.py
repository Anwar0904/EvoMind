import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

from backend.evaluation.records import (
    build_final_evaluation_record,
    save_final_evaluation_record,
    validate_final_evaluation_record,
)
from backend.evolution.records import build_search_record, save_search_record
from backend.evolution.storage import LocalSearchStore


EXAMPLE_PATH = (
    Path(__file__).resolve().parents[1]
    / "contracts"
    / "examples"
    / "pipeline.v1.json"
)


class FinalRecordTests(unittest.TestCase):
    def setUp(self):
        pipeline = json.loads(EXAMPLE_PATH.read_text())
        entry = {
            "pipeline": deepcopy(pipeline),
            "metrics": {"accuracy": 0.8, "f1_macro": 0.8},
            "converged": True,
            "warnings": [],
        }
        result = {
            "best_pipeline": deepcopy(pipeline),
            "survivors": [deepcopy(entry)],
            "history": [{
                "generation": 1,
                "parents": [deepcopy(pipeline)],
                "llm_attempts": [],
                "new_evaluations": 1,
                "total_evaluations": 1,
                "population": {"ranked": [deepcopy(entry)], "failures": []},
                "survivors": [deepcopy(entry)],
            }],
            "total_evaluations": 1,
            "stop_reason": "max_generations",
            "duration_seconds": 0.5,
        }
        self.search = build_search_record(
            result,
            dataset_version_id="development-v1",
            evaluation_protocol_id="validation-v1",
            configuration={"random_seed": 42},
        )
        self.report = {
            "test_metrics": {"accuracy": 0.85, "f1_macro": 0.84},
            "development_rows": 80,
            "test_rows": 20,
            "converged": True,
            "warnings": [],
        }
        self.record = build_final_evaluation_record(
            self.report, self.search, test_protocol_id="reserved-test-v1"
        )

    def test_saved_report_reads_back_and_cannot_be_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            searches = LocalSearchStore(Path(directory) / "searches")
            finals = LocalSearchStore(Path(directory) / "finals")
            save_search_record(self.search, searches)

            path = save_final_evaluation_record(
                self.record, search_store=searches, final_store=finals
            )
            self.assertTrue(path.is_file())
            self.assertEqual(finals.load(self.record["search_id"]), self.record)

            with self.assertRaises(FileExistsError):
                save_final_evaluation_record(
                    self.record, search_store=searches, final_store=finals
                )

    def test_missing_source_search_prevents_save(self):
        with tempfile.TemporaryDirectory() as directory:
            searches = LocalSearchStore(Path(directory) / "searches")
            finals = LocalSearchStore(Path(directory) / "finals")

            with self.assertRaises(FileNotFoundError):
                save_final_evaluation_record(
                    self.record, search_store=searches, final_store=finals
                )
            self.assertEqual(list(finals.root.iterdir()), [])

    def test_mismatched_source_fields_are_rejected(self):
        for field, value in (
            ("source_search_sha256", "0" * 64),
            ("dataset_version_id", "different-dataset"),
            ("search_id", "00000000-0000-0000-0000-000000000000"),
        ):
            record = deepcopy(self.record)
            record[field] = value
            with self.subTest(field=field):
                with self.assertRaises(ValueError):
                    validate_final_evaluation_record(record, self.search)

    def test_different_selected_pipeline_is_rejected(self):
        record = deepcopy(self.record)
        record["selected_pipeline"]["model"]["hyperparameters"]["C"] = 10.0
        with self.assertRaisesRegex(ValueError, "pipeline"):
            validate_final_evaluation_record(record, self.search)

    def test_invalid_metrics_and_timestamps_are_rejected(self):
        records = []
        for score in (1.5, float("nan")):
            record = deepcopy(self.record)
            record["report"]["test_metrics"]["f1_macro"] = score
            records.append(record)
        for timestamp in ("not-a-date", "2026-10-01T12:00:00"):
            record = deepcopy(self.record)
            record["created_at"] = timestamp
            records.append(record)

        for record in records:
            with self.subTest(record=record):
                with self.assertRaises(ValueError):
                    validate_final_evaluation_record(record, self.search)

    def test_record_does_not_change_when_inputs_change(self):
        original = deepcopy(self.record)
        self.report["test_metrics"]["f1_macro"] = 0.1
        self.search["result"]["best_pipeline"]["model"]["hyperparameters"]["C"] = 99.0

        self.assertEqual(self.record, original)


if __name__ == "__main__":
    unittest.main()
