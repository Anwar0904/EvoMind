import tempfile
import unittest
from copy import deepcopy
from unittest.mock import patch

import pandas as pd

from backend.agents.assessed_search import (
    AssessmentSearchBlocked,
    run_assessed_population_search,
)
from backend.agents.assessment_memory import assess_with_memory
from backend.memory.assessment_records import (
    load_assessment_record,
    memory_record_hash,
)
from backend.memory.storage import LocalMemoryStore


class MemoryBackedSearchTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.store = LocalMemoryStore(self.directory.name)
        self.X = pd.DataFrame({"value": list(range(10, 90, 10))})
        self.y = pd.Series([0, 1] * 4, name="target")
        self.parents = [{"test_parent": True}]
        self.options = {
            "offspring_per_parent": 1,
            "survivor_count": 1,
            "max_generations": 2,
            "timeout_seconds": 5,
            "validation_fraction": 0.5,
            "random_seed": 42,
            "assessment_store": self.store,
            "dataset_version_id": "development-v1",
            "evaluation_protocol_id": "half-v1",
        }

    def search(self, X=None, **overrides):
        return run_assessed_population_search(
            self.parents,
            self.X if X is None else X,
            self.y,
            **(self.options | overrides),
        )

    def remember(self, X):
        return assess_with_memory(
            X, self.y, self.store,
            dataset_version_id="development-v1",
            evaluation_protocol_id="half-v1",
            validation_fraction=0.5,
            random_seed=42,
        )

    def test_created_then_reused_search_links_same_saved_assessment(self):
        with patch(
            "backend.agents.assessed_search.run_population_search",
            return_value={"test_result": True},
        ) as search:
            first = self.search()
            second = self.search()

        self.assertEqual(search.call_count, 2)
        first_link = first["assessment_memory"]
        second_link = second["assessment_memory"]
        self.assertEqual(first_link["memory_source"], "created")
        self.assertEqual(second_link["memory_source"], "reused")
        self.assertEqual(first_link["record_id"], second_link["record_id"])
        self.assertEqual(first_link["sha256"], second_link["sha256"])
        source = load_assessment_record(first_link["record_id"], self.store)
        self.assertEqual(first_link["sha256"], memory_record_hash(source))
        self.assertEqual(first["assessment"], source["assessment"])
        self.assertEqual(len(list(self.store.root.glob("*.json"))), 1)
        self.assertEqual(search.call_args.kwargs["numeric_columns"], ["value"])

    def test_reused_blocked_and_review_assessments_start_no_search(self):
        blocked = self.X.copy()
        blocked["copied_label"] = self.y
        review = self.X.copy()
        review["code"] = [f"record-{i}" for i in range(len(review))]

        for X, status in ((blocked, "blocked"), (review, "review_required")):
            self.remember(X)
            files_before = set(self.store.root.glob("*.json"))
            with self.subTest(status=status):
                with patch(
                    "backend.agents.assessed_search.run_population_search"
                ) as search:
                    with self.assertRaises(AssessmentSearchBlocked) as caught:
                        self.search(X=X)
                search.assert_not_called()
                self.assertEqual(caught.exception.assessment["status"], status)
                self.assertEqual(
                    set(self.store.root.glob("*.json")), files_before
                )

    def test_changed_data_creates_new_provenance(self):
        changed = self.X.copy()
        changed.loc[0, "value"] = 15
        with patch(
            "backend.agents.assessed_search.run_population_search",
            return_value={},
        ):
            first = self.search()
            second = self.search(X=changed)
        self.assertEqual(second["assessment_memory"]["memory_source"], "created")
        self.assertNotEqual(
            first["assessment_memory"]["record_id"],
            second["assessment_memory"]["record_id"],
        )

    def test_missing_metadata_and_invalid_store_start_no_search(self):
        for changes in (
            {"dataset_version_id": None},
            {"evaluation_protocol_id": " "},
            {"assessment_store": object()},
            {"assessment_store": None},
            {"max_memory_records": True},
            {"max_memory_records": 0},
        ):
            with self.subTest(changes=changes):
                with patch(
                    "backend.agents.assessed_search.run_population_search"
                ) as search:
                    with self.assertRaises(ValueError):
                        self.search(**changes)
                search.assert_not_called()
        self.assertEqual(list(self.store.root.iterdir()), [])

    def test_corrupt_memory_starts_no_search(self):
        (self.store.root / "invalid.json").write_text(
            "{}", encoding="utf-8"
        )
        with patch(
            "backend.agents.assessed_search.run_population_search"
        ) as search:
            with self.assertRaises(ValueError):
                self.search()
        search.assert_not_called()

    def test_publication_failure_starts_no_search(self):
        with patch(
            "backend.agents.assessment_memory.save_assessment_record",
            side_effect=OSError("Publication failed"),
        ), patch(
            "backend.agents.assessed_search.run_population_search"
        ) as search:
            with self.assertRaisesRegex(OSError, "Publication failed"):
                self.search()
        search.assert_not_called()

    def test_search_controls_are_forwarded_with_memory_enabled(self):
        callback = lambda state: None
        client = object()
        checkpoint = {"fixture": {"generation": 1}}
        with patch(
            "backend.agents.assessed_search.run_population_search",
            return_value={},
        ) as search:
            self.search(
                llm_client=client,
                objective="Test objective",
                crossover_per_pair=2,
                max_evaluations=7,
                search_timeout_seconds=30,
                on_checkpoint=callback,
                resume_checkpoint=checkpoint,
            )
        options = search.call_args.kwargs
        self.assertIs(options["llm_client"], client)
        self.assertIs(options["on_checkpoint"], callback)
        self.assertEqual(options["objective"], "Test objective")
        self.assertEqual(options["crossover_per_pair"], 2)
        self.assertEqual(options["max_evaluations"], 7)
        self.assertEqual(options["search_timeout_seconds"], 30)
        self.assertEqual(options["resume_checkpoint"], checkpoint)
        self.assertIsNot(options["resume_checkpoint"], checkpoint)

    def test_search_mutations_do_not_change_inputs_or_saved_assessment(self):
        original_X = self.X.copy(deep=True)
        original_y = self.y.copy(deep=True)
        original_parents = deepcopy(self.parents)

        def mutate(parents, X, y, **options):
            parents[0]["test_parent"] = False
            X.iloc[0, 0] = 999
            y.iloc[0] = 1
            return {}

        with patch(
            "backend.agents.assessed_search.run_population_search",
            side_effect=mutate,
        ):
            response = self.search()

        pd.testing.assert_frame_equal(self.X, original_X)
        pd.testing.assert_series_equal(self.y, original_y)
        self.assertEqual(self.parents, original_parents)
        source = load_assessment_record(
            response["assessment_memory"]["record_id"], self.store
        )
        self.assertEqual(source["assessment"], response["assessment"])

    def test_search_failure_leaves_completed_assessment_available(self):
        with patch(
            "backend.agents.assessed_search.run_population_search",
            side_effect=RuntimeError("Search failed"),
        ):
            with self.assertRaisesRegex(RuntimeError, "Search failed"):
                self.search()
        self.assertEqual(len(list(self.store.root.glob("*.json"))), 1)
        with patch(
            "backend.agents.assessed_search.run_population_search",
            return_value={},
        ):
            response = self.search()
        self.assertEqual(response["assessment_memory"]["memory_source"], "reused")


if __name__ == "__main__":
    unittest.main()
