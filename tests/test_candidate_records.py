from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch
import pandas as pd

from backend.evolution.candidate_search import run_candidate_selection_search
from backend.evolution.search_space import classification_search_space
from backend.evolution.candidate_records import (
    capture_candidate_run_context,
    build_candidate_search_record,
    validate_candidate_search_record,
    save_candidate_search_record,
    load_candidate_search_record,
)
from backend.memory.assessment_records import memory_record_hash


class CandidateRecordTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[1]
        reference = json.loads(
            (root / "contracts/examples/pipeline.v1.json").read_text()
        )
        reference["model"]["hyperparameters"].update(C=1.0, max_iter=5000)
        cls.space = classification_search_space(reference)

        def evaluate(pipelines, X, y, **options):
            return {
                "ranked": [
                    {
                        "pipeline": deepcopy(p),
                        "metrics": {"f1_macro": 0.5},
                        "converged": True,
                        "warnings": [],
                    }
                    for p in pipelines
                ],
                "failures": [],
                "attempted_evaluations": len(pipelines),
            }

        client = Mock()
        with patch(
            "backend.evolution.candidate_search.evaluate_population",
            side_effect=evaluate,
        ):
            cls.result = run_candidate_selection_search(
                cls.space,
                pd.DataFrame({"x": [0., 1., 2., 3.]}),
                pd.Series([0, 1, 0, 1]),
                client=client,
                numeric_columns=["x"],
                categorical_columns=[],
                max_evaluations=2,
                max_generations=1,
                search_timeout_seconds=1000,
            )
        client.generate.assert_not_called()

    def setUp(self):
        self.dataset = {
            "version_id": "synthetic-test-only",
            "content_sha256": "a" * 64,
            "partitions_sha256": "b" * 64,
        }
        with patch(
            "backend.evolution.candidate_records.current_search_environment",
            return_value={"fixture": True},
        ), patch(
            "backend.evolution.candidate_records.collect_code_provenance",
            return_value={"fixture": True},
        ):
            self.context = capture_candidate_run_context(
                dataset=self.dataset,
                protocol={"id": "offline-test", "reserved_test_used": False},
                provider={"name": "mock", "model": "mock", "settings": {}},
            )
        self.record = build_candidate_search_record(
            self.result, self.space, context=self.context
        )

    def test_roundtrip_and_exclusive_creation(self):
        with tempfile.TemporaryDirectory() as root:
            path = save_candidate_search_record(self.record, root)
            before = path.read_bytes()
            self.assertEqual(
                load_candidate_search_record(root, self.record["record_sha256"]),
                self.record,
            )
            with self.assertRaises(FileExistsError):
                save_candidate_search_record(self.record, root)
            self.assertEqual(path.read_bytes(), before)

    def test_context_and_result_are_independent(self):
        self.dataset["version_id"] = "changed"
        self.context["protocol"]["id"] = "changed"
        self.assertEqual(
            self.record["context"]["dataset"]["version_id"],
            "synthetic-test-only",
        )
        self.assertEqual(
            self.record["context"]["protocol"]["id"], "offline-test"
        )
        validate_candidate_search_record(self.record)

    def test_changed_record_is_rejected(self):
        self.record["context"]["provider"]["model"] = "changed"
        with self.assertRaises(ValueError):
            validate_candidate_search_record(self.record)

    def test_rehashed_invalid_search_is_rejected(self):
        self.record["result"]["total_evaluations"] += 1
        result = deepcopy(self.record["result"])
        result.pop("result_sha256")
        self.record["result"]["result_sha256"] = memory_record_hash(result)
        source = deepcopy(self.record)
        source.pop("record_sha256")
        self.record["record_sha256"] = memory_record_hash(source)
        with self.assertRaises(ValueError):
            validate_candidate_search_record(self.record)

    def test_bad_dataset_and_nonfinite_context_are_rejected(self):
        for change in (
            {"content_sha256": "bad"},
            {"partitions_sha256": "../escape"},
        ):
            context = deepcopy(self.context)
            context["dataset"].update(change)
            with self.assertRaises(ValueError):
                build_candidate_search_record(
                    self.result, self.space, context=context
                )
        self.context["provider"]["settings"]["temperature"] = float("nan")
        with self.assertRaises(ValueError):
            build_candidate_search_record(
                self.result, self.space, context=self.context
            )

    def test_path_traversal_and_wrong_filename_are_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaises(ValueError):
                load_candidate_search_record(root, "../outside")
            path = save_candidate_search_record(self.record, root)
            path.rename(Path(root) / ("c" * 64 + ".json"))
            with self.assertRaises(ValueError):
                load_candidate_search_record(root, "c" * 64)

    def test_duplicate_json_keys_are_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            path = save_candidate_search_record(self.record, root)
            path.write_text(
                '{"schema_version": "duplicate",' + path.read_text()[1:]
            )
            with self.assertRaises(ValueError):
                load_candidate_search_record(root, self.record["record_sha256"])


if __name__ == "__main__":
    unittest.main()
