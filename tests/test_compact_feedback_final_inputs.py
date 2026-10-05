from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from backend.agents.comparison_execution import memory_record_hash
from backend.evaluation.csv_final import prepare_csv_final_inputs
from backend.evolution.csv_search import run_csv_classification_search


ROOT = Path(__file__).resolve().parents[1]


class CompactFeedbackFinalInputTests(unittest.TestCase):
    def test_real_csv_search_preserves_compact_format_for_final_verification(self):
        reference = json.loads(
            (ROOT / "contracts/examples/pipeline.v1.json").read_text(
                encoding="utf-8"
            )
        )
        reference["model"]["hyperparameters"]["max_iter"] = 5000
        calls = []

        class Provider:
            def generate(self, *args, **kwargs):
                calls.append(True)
                raise AssertionError("The two-fit budget must start no provider call.")

        with TemporaryDirectory() as directory:
            path = Path(directory) / "input.csv"
            rows = ["amount,region,target"] + [
                f"{index},region_{index % 3},class_{index % 2}"
                for index in range(40)
            ]
            path.write_bytes((chr(10).join(rows) + chr(10)).encode("utf-8"))
            original_source = path.read_bytes()
            report = run_csv_classification_search(
                path, reference, target_column="target",
                numeric_columns=["amount"], strategy="llm_guided",
                llm_client=Provider(),
                llm_scheduling="after_measured_feedback",
                llm_feedback_format="compact",
                max_evaluations=2,
                timeout_seconds=30,
                search_timeout_seconds=90,
            )
            original_report = deepcopy(report)
            frozen = prepare_csv_final_inputs(path, report)

            self.assertEqual(report["actual_fit_evaluations"], 2)
            self.assertEqual(report["actual_model_calls"], 0)
            self.assertEqual(calls, [])
            self.assertEqual(report["controls"]["llm_feedback_format"], "compact")
            self.assertEqual(report["result"]["llm_feedback_format"], "compact")
            self.assertEqual(
                memory_record_hash(frozen.specification),
                memory_record_hash(report["result"]["best_pipeline"]),
            )
            self.assertEqual(report["reserved_test_evaluation"], "not_performed")
            self.assertEqual(path.read_bytes(), original_source)
            self.assertEqual(report, original_report)
            json.dumps(report, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
