import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import Mock

from backend.ai.benchmark_client import GridBoundedBenchmarkClient
from backend.evaluation.csv_final import prepare_csv_final_inputs
from backend.evolution.crossover import generate_crossover
from backend.evolution.mutation import generate_offspring
from backend.evolution.csv_search import run_csv_classification_search
from backend.evolution.search_space import FIVE_FAMILY_GRID, classification_search_space
from backend.ml.validation import SCHEMA_PATH


class FiveFamilyCSVTests(unittest.TestCase):
    def setUp(self):
        self.reference = json.loads(
            (SCHEMA_PATH.parent / "examples/pipeline.v1.json").read_text()
        )

    def test_all_five_get_measured_before_offspring_and_report_can_be_frozen(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv = Path(tmp) / "mixed.csv"
            csv.write_text("value,group,target\n" + "".join(
                f"{i},{'a' if i % 3 else 'b'},{i % 2}\n" for i in range(80)
            ))
            for strategy in ("mutation_only", "random"):
                with self.subTest(strategy=strategy):
                    r = run_csv_classification_search(
                        csv, self.reference, target_column="target",
                        numeric_columns=["value"], strategy=strategy, max_evaluations=5,
                        grid_name=FIVE_FAMILY_GRID,
                    )
                    rows = (r["result"]["ranked"] if strategy == "random" else
                            r["result"]["history"][0]["population"]["ranked"])
                    self.assertEqual({s["pipeline"]["model"]["name"] for s in rows},
                                     {"svm", "knn", "gradient_boosting",
                                      "logistic_regression", "random_forest"})
                    self.assertEqual(r["actual_fit_evaluations"], 5)
                    self.assertEqual(r["actual_model_calls"], 0)
                    self.assertEqual(r["reserved_test_evaluation"], "not_performed")
                    self.assertEqual(prepare_csv_final_inputs(csv, r).specification,
                                     r["result"]["best_pipeline"])

    def test_each_new_family_can_mutate_and_cross_without_leaving_grid(self):
        space = classification_search_space(self.reference, grid_name=FIVE_FAMILY_GRID)
        for parent in space["reference_pipelines"][2:]:
            family = parent["model"]["name"]
            children = generate_offspring(parent, count=6, search_space=space)
            self.assertTrue(all(c in space["candidates"] for c in children))
            self.assertTrue(any(c["model"]["name"] == family for c in children))
            mate = next(c for c in space["candidates"] if c["model"]["name"] == family
                        and c["model"] != parent["model"]
                        and c["preprocessing"] != parent["preprocessing"])
            crosses = generate_crossover(parent, mate, count=2)
            self.assertTrue(crosses)
            self.assertTrue(all(c in space["candidates"] for c in crosses))

    def test_guided_client_accepts_each_new_family_and_rejects_outside_grid(self):
        space = classification_search_space(self.reference, grid_name=FIVE_FAMILY_GRID)
        client = Mock()
        client.last_response_metadata = None
        wrapper = GridBoundedBenchmarkClient(
            client, self.reference, search_space=space, max_calls=4,
            max_call_seconds=10,
        )
        schema = json.loads(SCHEMA_PATH.read_text())
        for candidate in space["reference_pipelines"][2:]:
            client.generate.return_value = json.dumps(candidate)
            self.assertEqual(json.loads(wrapper.generate("Choose", schema=schema)), candidate)
        bad = deepcopy(candidate)
        bad["model"]["hyperparameters"]["n_neighbors"] = 500
        client.generate.return_value = json.dumps(bad)
        with self.assertRaises(ValueError):
            wrapper.generate("Choose", schema=schema)
