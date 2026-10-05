from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from uuid import uuid4

import pandas as pd

from backend.evaluation.csv_final import prepare_csv_final_inputs
from backend.evolution.checkpoints import (
    build_search_checkpoint, validate_search_checkpoint,
)
from backend.evolution.csv_search import run_csv_classification_search
from backend.evolution.records import build_search_record, validate_search_record
from backend.evolution.search import run_population_search
from backend.ml.fingerprints import fingerprint_classification_data

ROOT = Path(__file__).resolve().parents[1]


class FeedbackGuidanceCheckpointTests(unittest.TestCase):
    def setUp(self):
        self.reference = json.loads(
            (ROOT / "contracts/examples/pipeline.v1.json").read_text(
                encoding="utf-8"
            )
        )
        self.reference["model"]["hyperparameters"]["max_iter"] = 5000
        self.X = pd.DataFrame({"amount": [float(i) for i in range(40)]})
        self.y = pd.Series([i % 2 for i in range(40)], name="target")
        self.controls = {
            "offspring_per_parent": 1,
            "survivor_count": 1,
            "max_generations": 3,
            "numeric_columns": ["amount"],
            "categorical_columns": [],
            "validation_fraction": 0.2,
            "random_seed": 17,
            "timeout_seconds": 30,
            "max_evaluations": 2,
            "search_timeout_seconds": 60,
        }
        owner = self
        self.provider_calls = 0

        class Provider:
            remaining_calls = 1

            def generate(self, *args, **kwargs):
                owner.provider_calls += 1
                raise AssertionError("The two-fit budget must start no provider call.")

        self.provider = Provider()
        states = []
        self.result = run_population_search(
            [deepcopy(self.reference)], self.X, self.y,
            llm_client=self.provider,
            llm_scheduling="after_measured_feedback",
            on_checkpoint=states.append,
            **deepcopy(self.controls),
        )
        self.configuration = {
            **deepcopy(self.controls),
            "data_fingerprints": {
                "development": fingerprint_classification_data(self.X, self.y),
            },
        }
        self.record = build_search_record(
            self.result,
            dataset_version_id="synthetic-guidance-fixture",
            evaluation_protocol_id="development-holdout",
            configuration=self.configuration,
        )
        self.checkpoint = build_search_checkpoint(
            states[-1], search_id=str(uuid4()),
            dataset_version_id="synthetic-guidance-fixture",
            evaluation_protocol_id="development-holdout",
            configuration=self.configuration,
        )

    def test_real_result_and_checkpoint_preserve_policy(self):
        validate_search_record(self.record)
        validate_search_checkpoint(self.checkpoint)
        self.assertEqual(
            self.record["configuration"]["llm_scheduling"],
            "after_measured_feedback",
        )
        self.assertEqual(
            self.checkpoint["state"]["llm_scheduling"],
            "after_measured_feedback",
        )
        self.assertEqual(
            self.checkpoint["configuration"]["llm_scheduling"],
            "after_measured_feedback",
        )
        self.assertEqual(self.result["total_evaluations"], 2)
        self.assertEqual(self.provider_calls, 0)
        json.dumps(self.record, allow_nan=False)
        json.dumps(self.checkpoint, allow_nan=False)

    def test_changed_schedule_is_rejected_through_record_validator(self):
        changed = deepcopy(self.record)
        changed["result"]["history"][0]["guidance_schedule"]["inputs"]["measured_count"] = 1
        with self.assertRaises(ValueError):
            validate_search_record(changed)

    def test_removed_checkpoint_policy_is_rejected(self):
        changed = deepcopy(self.checkpoint)
        del changed["state"]["llm_scheduling"]
        with self.assertRaises(ValueError):
            validate_search_checkpoint(changed)

    def test_guided_checkpoint_cannot_resume_as_mutation_only(self):
        with patch(
            "backend.evolution.search.evaluate_population"
        ) as evaluation:
            with patch(
                "backend.evolution.search.generate_llm_offspring"
            ) as proposals:
                with self.assertRaisesRegex(
                    ValueError, "llm_scheduling|not supported|LLM"
                ):
                    run_population_search(
                        [deepcopy(self.reference)], self.X, self.y,
                        resume_checkpoint=self.checkpoint,
                        **deepcopy(self.controls),
                    )
        evaluation.assert_not_called()
        proposals.assert_not_called()

    def test_csv_final_verification_accepts_scheduled_search(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "classification.csv"
            rows = ["amount,region,target"]
            rows.extend(
                f"{index},region_{index % 2},class_{index % 2}"
                for index in range(40)
            )
            path.write_text("\n".join(rows) + "\n", encoding="utf-8")
            original = path.read_bytes()
            report = run_csv_classification_search(
                path, deepcopy(self.reference),
                target_column="target", numeric_columns=["amount"],
                strategy="llm_guided", llm_client=self.provider,
                llm_scheduling="after_measured_feedback",
                max_evaluations=2,
            )
            frozen = prepare_csv_final_inputs(path, report)
            self.assertEqual(
                frozen.specification, report["result"]["best_pipeline"]
            )
            self.assertEqual(
                report["controls"]["llm_scheduling"], "after_measured_feedback"
            )
            self.assertEqual(report["actual_model_calls"], 0)
            self.assertEqual(path.read_bytes(), original)
            self.assertEqual(self.provider_calls, 0)


if __name__ == "__main__":
    unittest.main()
