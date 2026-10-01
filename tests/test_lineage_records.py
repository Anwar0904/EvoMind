import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

from backend.evolution.generation import build_next_population_with_lineage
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


class LineageRecordTests(unittest.TestCase):
    def setUp(self):
        parent = json.loads(EXAMPLE_PATH.read_text())
        generated = build_next_population_with_lineage(
            [parent],
            offspring_per_parent=1,
            random_seed=42,
        )
        entry = {
            "pipeline": deepcopy(parent),
            "metrics": {"accuracy": 0.8, "f1_macro": 0.8},
            "converged": True,
            "warnings": [],
        }
        generation = {
            "generation": 1,
            "parents": [deepcopy(parent)],
            "llm_attempts": [],
            "lineage": generated["lineage"],
            "candidate_pipelines": generated["population"],
            "new_evaluations": 1,
            "total_evaluations": 1,
            "population": {
                "ranked": [deepcopy(entry)],
                "failures": [],
            },
            "survivors": [deepcopy(entry)],
        }
        result = {
            "best_pipeline": deepcopy(parent),
            "survivors": [deepcopy(entry)],
            "history": [generation],
            "total_evaluations": 1,
            "stop_reason": "max_evaluations",
            "duration_seconds": 0.5,
        }
        self.record = build_search_record(
            result,
            dataset_version_id="development-dataset-v1",
            evaluation_protocol_id="holdout-v1",
            configuration={
                "random_seed": 42,
                "max_generations": 1,
                "max_evaluations": 1,
            },
        )

    def generation(self, record):
        return record["result"]["history"][0]

    def test_lineage_and_untrained_candidate_survive_save(self):
        with tempfile.TemporaryDirectory() as directory:
            store = LocalSearchStore(directory)
            save_search_record(self.record, store)
            loaded = store.load(self.record["search_id"])

        self.assertEqual(loaded, self.record)
        generation = self.generation(loaded)
        self.assertEqual(len(generation["candidate_pipelines"]), 2)
        self.assertEqual(generation["new_evaluations"], 1)
        validate_search_record(loaded)

    def test_altered_event_identity_is_rejected(self):
        for field, value in (
            ("parent_ids", ["0" * 64]),
            ("child_id", "0" * 64),
            ("parent_indices", [1]),
            ("status", "skipped_duplicate"),
        ):
            record = deepcopy(self.record)
            self.generation(record)["lineage"][1][field] = value
            with self.subTest(field=field):
                with self.assertRaises(ValueError):
                    validate_search_record(record)

    def test_altered_setting_change_is_rejected(self):
        for field, value in (
            ("before", "incorrect"),
            ("after", "incorrect"),
            ("path", "$.model.name"),
            ("parent_id", "0" * 64),
        ):
            record = deepcopy(self.record)
            event = self.generation(record)["lineage"][1]
            event["changes"][0][field] = value
            with self.subTest(field=field):
                with self.assertRaises(ValueError):
                    validate_search_record(record)

    def test_missing_event_or_candidate_is_rejected(self):
        for field in ("lineage", "candidate_pipelines"):
            record = deepcopy(self.record)
            self.generation(record)[field].pop()
            with self.subTest(field=field):
                with self.assertRaises(ValueError):
                    validate_search_record(record)

    def test_lineage_requires_candidate_configurations(self):
        record = deepcopy(self.record)
        del self.generation(record)["candidate_pipelines"]
        with self.assertRaises(ValueError):
            validate_search_record(record)

    def test_older_record_without_lineage_remains_valid(self):
        record = deepcopy(self.record)
        generation = self.generation(record)
        del generation["lineage"]
        del generation["candidate_pipelines"]
        validate_search_record(record)


if __name__ == "__main__":
    unittest.main()
