import json
import tempfile
import unittest
from pathlib import Path

from backend.agents.comparison_execution import memory_record_hash
from backend.evaluation.csv_final import prepare_csv_final_inputs
from backend.evolution.csv_search import run_csv_classification_search
from backend.evolution.search_space import (
    CSV_GRID, FIVE_FAMILY_GRID, LEGACY_GRID, classification_search_space,
)
from backend.ml.validation import SCHEMA_PATH


class EightFamilyCSVTests(unittest.TestCase):
    def setUp(self):
        self.ref = json.loads((SCHEMA_PATH.parent / "examples/pipeline.v1.json").read_text())

    def test_earlier_grids_keep_original_hash(self):
        for grid, expected in [
            (LEGACY_GRID, "1f99d9e749c7f89d08890c46ed06c1a0fc24ab4770f106d2f4c12f2aa0206f25"),
            (FIVE_FAMILY_GRID, "2a21129af41259ee6cc682745a7ee2717a3e061aaff1740d1c277c1402e48a96"),
        ]:
            self.assertEqual(memory_record_hash(classification_search_space(
                self.ref, grid_name=grid)), expected)

    def test_both_searches_measure_all_eight_on_mixed_csv(self):
        names = {"logistic_regression", "random_forest", "gradient_boosting", "svm",
                 "knn", "decision_tree", "extra_trees", "bernoulli_nb"}
        with tempfile.TemporaryDirectory() as tmp:
            csv = Path(tmp) / "mixed.csv"
            csv.write_text("value,group,target\n" + "".join(
                f"{i-45},g{i%7},{i%3}\n" for i in range(90)
            ))
            for strategy in ("random", "mutation_only"):
                with self.subTest(strategy=strategy):
                    r = run_csv_classification_search(csv, self.ref, target_column="target",
                        numeric_columns=["value"], strategy=strategy)
                    self.assertEqual(r["search_space"]["name"], CSV_GRID)
                    rows = (r["result"]["ranked"] if strategy == "random" else
                            r["result"]["history"][0]["population"]["ranked"])
                    self.assertEqual({row["pipeline"]["model"]["name"] for row in rows}, names)
                    self.assertEqual(r["actual_fit_evaluations"], 8)
                    self.assertEqual(r["actual_model_calls"], 0)
                    self.assertEqual(r["reserved_test_evaluation"], "not_performed")
                    self.assertEqual(prepare_csv_final_inputs(csv, r).specification,
                                     r["result"]["best_pipeline"])

    def test_new_families_support_evolution_and_guided_proposals(self):
        from unittest.mock import Mock
        from backend.ai.benchmark_client import GridBoundedBenchmarkClient
        from backend.evolution.crossover import generate_crossover
        from backend.evolution.mutation import generate_offspring

        space = classification_search_space(self.ref, grid_name=CSV_GRID)
        client = Mock()
        client.last_response_metadata = None
        bounded = GridBoundedBenchmarkClient(client, self.ref, search_space=space,
                                             max_calls=3, max_call_seconds=10)
        schema = json.loads(SCHEMA_PATH.read_text())
        for p in space["reference_pipelines"][5:]:
            name = p["model"]["name"]
            children = generate_offspring(p, count=6, search_space=space)
            self.assertTrue(all(c in space["candidates"] for c in children))
            mate = next(c for c in space["candidates"] if c["model"]["name"] == name
                        and c["model"] != p["model"] and c["preprocessing"] != p["preprocessing"])
            children = generate_crossover(p, mate, count=2)
            self.assertTrue(children)
            self.assertTrue(all(c in space["candidates"] for c in children))
            client.generate.return_value = json.dumps(p)
            self.assertEqual(json.loads(bounded.generate("Choose", schema=schema)), p)
