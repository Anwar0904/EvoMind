import json
import unittest
from pathlib import Path

from backend.ml.validation import validate_pipeline


EXAMPLE_PATH = (
    Path(__file__).resolve().parents[1]
    / "contracts"
    / "examples"
    / "pipeline.v1.json"
)


class PipelineValidationTests(unittest.TestCase):
    def setUp(self):
        self.pipeline = json.loads(
            EXAMPLE_PATH.read_text(encoding="utf-8")
        )

    def test_valid_example(self):
        self.assertEqual(validate_pipeline(self.pipeline), [])

    def test_supported_alternatives(self):
        self.pipeline["preprocessing"]["numeric"]["scaler"] = "none"
        self.pipeline["model"]["hyperparameters"]["class_weight"] = "balanced"
        self.assertEqual(validate_pipeline(self.pipeline), [])

    def test_missing_preprocessing(self):
        del self.pipeline["preprocessing"]
        errors = validate_pipeline(self.pipeline)
        self.assertTrue(any(e["rule"] == "required" for e in errors))

    def test_unsupported_model(self):
        self.pipeline["model"]["name"] = "unsupported_model"
        errors = validate_pipeline(self.pipeline)
        self.assertTrue(any(
            e["path"] == "$.model.name" and e["rule"] == "const"
            for e in errors
        ))

    def test_invalid_c_values(self):
        for value in (0, -1, "1.0", True):
            with self.subTest(value=value):
                self.pipeline["model"]["hyperparameters"]["C"] = value
                self.assertTrue(validate_pipeline(self.pipeline))

    def test_nonfinite_c_values(self):
        for value in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value):
                self.pipeline["model"]["hyperparameters"]["C"] = value
                errors = validate_pipeline(self.pipeline)
                self.assertTrue(any(
                    e["rule"] == "finite_number"
                    and e["path"] == "$.model.hyperparameters.C"
                    for e in errors
                ))

    def test_invalid_max_iter(self):
        for value in (0, -1, 1.5, "500", True):
            with self.subTest(value=value):
                self.pipeline["model"]["hyperparameters"]["max_iter"] = value
                self.assertTrue(validate_pipeline(self.pipeline))

    def test_unexpected_nested_field(self):
        self.pipeline["model"]["hyperparameters"]["python_code"] = "extra"
        errors = validate_pipeline(self.pipeline)
        self.assertTrue(any(
            e["rule"] == "additionalProperties" for e in errors
        ))

    def test_invalid_scaler(self):
        self.pipeline["preprocessing"]["numeric"]["scaler"] = "unknown"
        errors = validate_pipeline(self.pipeline)
        self.assertTrue(any(
            e["path"] == "$.preprocessing.numeric.scaler"
            and e["rule"] == "enum"
            for e in errors
        ))

    def test_malformed_input(self):
        for payload in (None, [], "pipeline", {}):
            with self.subTest(payload=payload):
                self.assertTrue(validate_pipeline(payload))


if __name__ == "__main__":
    unittest.main()