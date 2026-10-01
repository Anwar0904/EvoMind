import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

from backend.evolution.records import (
    build_search_record,
    save_search_record,
    validate_search_record,
)
from backend.evolution.storage import LocalSearchStore


EXAMPLE_PATH = (
    Path(__file__).resolve().parents[1]
    / "contracts"
    / "examples"
    / "pipeline.v1.json"
)


class SearchRecordTests(unittest.TestCase):
    def setUp(self):
        self.pipeline = json.loads(EXAMPLE_PATH.read_text())
        entry = {
            "pipeline": deepcopy(self.pipeline),
            "metrics": {"accuracy": 0.8, "f1_macro": 0.8},
            "converged": True,
            "warnings": [],
        }
        generation = {
            "generation": 1,
            "parents": [deepcopy(self.pipeline)],
            "llm_attempts": [],
            "new_evaluations": 1,
            "total_evaluations": 1,
            "population": {"ranked": [deepcopy(entry)], "failures": []},
            "survivors": [deepcopy(entry)],
        }
        self.result = {
            "best_pipeline": deepcopy(self.pipeline),
            "survivors": [deepcopy(entry)],
            "history": [generation],
            "total_evaluations": 1,
            "stop_reason": "max_generations",
            "duration_seconds": 0.5,
        }
        self.configuration = {"random_seed": 42, "max_generations": 1}
        self.record = self.build()

    def build(self):
        return build_search_record(
            self.result,
            dataset_version_id="development-dataset-v1",
            evaluation_protocol_id="holdout-v1",
            configuration=self.configuration,
        )

    def test_valid_record_saves_and_reads_back(self):
        with tempfile.TemporaryDirectory() as directory:
            store = LocalSearchStore(directory)
            path = save_search_record(self.record, store)

            self.assertTrue(path.is_file())
            loaded = store.load(self.record["search_id"])
            self.assertEqual(loaded, self.record)
            validate_search_record(loaded)

    def test_record_is_independent_of_original_inputs(self):
        self.result["best_pipeline"]["model"]["hyperparameters"]["C"] = 99.0
        self.configuration["random_seed"] = 7

        self.assertEqual(
            self.record["result"]["best_pipeline"]
            ["model"]["hyperparameters"]["C"], 1.0
        )
        self.assertEqual(self.record["configuration"]["random_seed"], 42)

    def test_invalid_schema_fields_are_rejected(self):
        invalid_records = []
        for field, value in (
            ("search_id", "not-a-uuid"),
            ("created_at", "not-a-timestamp"),
            ("dataset_version_id", ""),
        ):
            record = deepcopy(self.record)
            record[field] = value
            invalid_records.append(record)

        record = deepcopy(self.record)
        record["result"]["survivors"][0]["metrics"]["f1_macro"] = 1.5
        invalid_records.append(record)

        for record in invalid_records:
            with self.subTest(record=record):
                with self.assertRaises(ValueError):
                    validate_search_record(record)

    def test_inconsistent_totals_and_generation_order_are_rejected(self):
        for change in ("generation_total", "search_total", "generation_number"):
            record = deepcopy(self.record)
            if change == "generation_total":
                record["result"]["history"][0]["total_evaluations"] = 2
            elif change == "search_total":
                record["result"]["total_evaluations"] = 2
            else:
                record["result"]["history"][0]["generation"] = 2

            with self.subTest(change=change):
                with self.assertRaises(ValueError):
                    validate_search_record(record)

    def test_inconsistent_winner_or_survivors_are_rejected(self):
        for change in ("winner", "final_survivors", "convergence"):
            record = deepcopy(self.record)
            if change == "winner":
                record["result"]["best_pipeline"]["model"]["hyperparameters"]["C"] = 10.0
            elif change == "final_survivors":
                record["result"]["survivors"][0]["metrics"]["accuracy"] = 0.7
            else:
                record["result"]["history"][0]["survivors"][0]["converged"] = False

            with self.subTest(change=change):
                with self.assertRaises(ValueError):
                    validate_search_record(record)

    def test_non_finite_record_is_rejected_before_save(self):
        record = deepcopy(self.record)
        record["result"]["duration_seconds"] = float("nan")

        with tempfile.TemporaryDirectory() as directory:
            store = LocalSearchStore(directory)
            with self.assertRaises(ValueError):
                save_search_record(record, store)
            self.assertEqual(list(Path(directory).iterdir()), [])


if __name__ == "__main__":
    unittest.main()
