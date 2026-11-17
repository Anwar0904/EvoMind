from copy import deepcopy
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from backend.evaluation.csv_final import prepare_csv_final_inputs
from backend.evolution.csv_search import run_csv_classification_search
from backend.evolution.search_space import describe_classification_search_space

ROOT = Path(__file__).resolve().parents[1]


class CSVFinalInputTests(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "classification.csv"
        rows = ["amount,region,target"]
        rows.extend(
            f"{index},region_{index % 2},class_{index % 2}"
            for index in range(40)
        )
        self.path.write_text("\n".join(rows) + "\n", encoding="utf-8")
        self.original = self.path.read_bytes()
        reference = json.loads(
            (ROOT / "contracts/examples/pipeline.v1.json").read_text(
                encoding="utf-8"
            )
        )
        reference["model"]["hyperparameters"]["max_iter"] = 5000

        def fake_random(reference, X, y, **kwargs):
            candidates = kwargs["search_space"]["reference_pipelines"]
            ranked = [
                {
                    "pipeline": deepcopy(candidate),
                    "status": "completed",
                    "converged": True,
                    "metrics": {
                        "accuracy": 0.75 - index * 0.1,
                        "f1_macro": 0.75 - index * 0.1,
                    },
                    "warnings": [],
                }
                for index, candidate in enumerate(candidates[:kwargs["max_evaluations"]])
            ]
            return {
                "total_evaluations": 2,
                "search_space": describe_classification_search_space(
                    kwargs["search_space"]
                ),
                "ranked": ranked,
                "evaluations": deepcopy(ranked),
                "best_pipeline": deepcopy(ranked[0]["pipeline"]),
                "best_metrics": deepcopy(ranked[0]["metrics"]),
            }

        with patch(
            "backend.evolution.csv_search.run_random_search",
            side_effect=fake_random,
        ):
            self.report = run_csv_classification_search(
                self.path, reference,
                target_column="target", numeric_columns=["amount"],
                strategy="random", max_evaluations=2,
            )

    def test_reconstructs_partitions_and_freezes_development_winner(self):
        before = deepcopy(self.report)
        with patch(
            "backend.ml.training.train_classification_pipeline"
        ) as fitting:
            frozen = prepare_csv_final_inputs(self.path, self.report)
        fitting.assert_not_called()
        self.assertEqual(frozen.specification, self.report["result"]["best_pipeline"])
        self.assertEqual(len(frozen.partition.y_development), 32)
        self.assertEqual(len(frozen.partition.y_test), 8)
        self.assertFalse(
            set(frozen.partition.X_development.index)
            & set(frozen.partition.X_test.index)
        )
        self.assertEqual(frozen.numeric_columns, ["amount"])
        self.assertEqual(frozen.categorical_columns, ["region"])
        encoded = json.dumps(
            self.report, sort_keys=True, separators=(",", ":"),
            ensure_ascii=False, allow_nan=False,
        )
        self.assertEqual(
            frozen.source_search_sha256,
            hashlib.sha256(encoded.encode("utf-8")).hexdigest(),
        )
        self.assertEqual(self.report, before)
        self.assertEqual(self.path.read_bytes(), self.original)

    def test_changed_source_is_rejected(self):
        self.path.write_bytes(
            self.original.replace(
                b"0,region_0,class_0",
                b"1000,region_0,class_0",
                1,
            )
        )
        with self.assertRaisesRegex(ValueError, "source|partitions"):
            prepare_csv_final_inputs(self.path, self.report)

    def test_changed_partition_fingerprint_is_rejected(self):
        for name in ("development_fingerprint", "reserved_test_fingerprint"):
            with self.subTest(name=name):
                report = deepcopy(self.report)
                report["data_provenance"]["partition"][name] = "altered"
                with self.assertRaisesRegex(ValueError, "source|partitions"):
                    prepare_csv_final_inputs(self.path, report)

    def test_inconsistent_winner_or_ranking_starts_no_preparation(self):
        winner = deepcopy(self.report)
        winner["result"]["best_pipeline"] = deepcopy(
            winner["result"]["ranked"][1]["pipeline"]
        )
        ranking = deepcopy(self.report)
        ranking["result"]["ranked"].reverse()
        convergence = deepcopy(self.report)
        convergence["result"]["ranked"][0]["converged"] = False
        metric = deepcopy(self.report)
        metric["result"]["ranked"][0]["metrics"]["f1_macro"] = True
        for report in (winner, ranking, convergence, metric):
            with self.subTest(report=report["result"]["ranked"][0]["converged"]):
                with patch(
                    "backend.evaluation.csv_final.prepare_classification_csv"
                ) as preparation:
                    with self.assertRaises(ValueError):
                        prepare_csv_final_inputs(self.path, report)
                preparation.assert_not_called()

    def test_changed_features_or_validation_controls_are_rejected(self):
        for name, value in (
            ("numeric_columns", []),
            ("categorical_columns", []),
            ("random_seed", 23),
            ("validation_fraction", 0.3),
        ):
            with self.subTest(name=name):
                report = deepcopy(self.report)
                report["controls"][name] = value
                with patch(
                    "backend.evaluation.csv_final.prepare_classification_csv"
                ) as preparation:
                    with self.assertRaises(ValueError):
                        prepare_csv_final_inputs(self.path, report)
                preparation.assert_not_called()

    def test_review_required_and_already_evaluated_reports_are_rejected(self):
        review = deepcopy(self.report)
        review["development_assessment"]["status"] = "review_required"
        evaluated = deepcopy(self.report)
        evaluated["reserved_test_evaluation"] = "completed"
        for report in (review, evaluated):
            with patch(
                "backend.evaluation.csv_final.prepare_classification_csv"
            ) as preparation:
                with self.assertRaises(ValueError):
                    prepare_csv_final_inputs(self.path, report)
            preparation.assert_not_called()

    def test_malformed_reports_and_fit_accounting_are_rejected(self):
        bad_count = deepcopy(self.report)
        bad_count["actual_fit_evaluations"] = 3
        missing = deepcopy(self.report)
        del missing["result"]
        nonfinite = deepcopy(self.report)
        nonfinite["unexpected"] = float("nan")
        for report in (None, {}, missing, nonfinite, bad_count):
            with self.subTest(kind=type(report).__name__):
                with self.assertRaises(ValueError):
                    prepare_csv_final_inputs(self.path, report)

    def test_frozen_outputs_are_independent(self):
        first = prepare_csv_final_inputs(self.path, self.report)
        first.specification["model"]["hyperparameters"].clear()
        first.numeric_columns.clear()
        first.expected_fingerprints.clear()
        first.partition.X_development.iloc[0, 0] = -999
        second = prepare_csv_final_inputs(self.path, self.report)
        self.assertEqual(second.specification, self.report["result"]["best_pipeline"])
        self.assertEqual(second.numeric_columns, ["amount"])
        self.assertEqual(set(second.expected_fingerprints), {"development", "test"})
        self.assertNotEqual(second.partition.X_development.iloc[0, 0], -999)
        self.assertEqual(self.path.read_bytes(), self.original)


    def test_fabricated_ranking_is_rejected(self):
        report = deepcopy(self.report)
        report["result"]["ranked"][0]["metrics"]["f1_macro"] = 0.99
        report["result"]["best_metrics"]["f1_macro"] = 0.99
        with self.assertRaisesRegex(ValueError, "completed evaluations"):
            prepare_csv_final_inputs(self.path, report)

    def test_altered_grid_identity_is_rejected(self):
        report = deepcopy(self.report)
        report["search_space"]["space_sha256"] = "0" * 64
        report["result"]["search_space"] = deepcopy(report["search_space"])
        with self.assertRaises(ValueError):
            prepare_csv_final_inputs(self.path, report)

    def test_duplicate_or_missing_random_evaluations_are_rejected(self):
        duplicate = deepcopy(self.report)
        duplicate["result"]["evaluations"][1] = deepcopy(
            duplicate["result"]["evaluations"][0]
        )
        missing = deepcopy(self.report)
        missing["result"]["evaluations"].pop()
        for report in (duplicate, missing):
            with self.assertRaises(ValueError):
                prepare_csv_final_inputs(self.path, report)

    def test_population_result_reuses_existing_record_validation(self):
        reference = deepcopy(self.report["result"]["best_pipeline"])
        report = run_csv_classification_search(
            self.path, reference,
            target_column="target", numeric_columns=["amount"],
            strategy="mutation_only", max_evaluations=2,
        )
        frozen = prepare_csv_final_inputs(self.path, report)
        self.assertEqual(frozen.specification, report["result"]["best_pipeline"])
        altered = deepcopy(report)
        altered["result"]["history"][0]["survivors"][0]["metrics"]["f1_macro"] = -1
        with self.assertRaises(ValueError):
            prepare_csv_final_inputs(self.path, altered)


if __name__ == "__main__":
    unittest.main()
