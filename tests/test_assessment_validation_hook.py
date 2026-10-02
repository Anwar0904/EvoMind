import unittest
from unittest.mock import patch

import pandas as pd

from backend.agents.data_scientist import assess_classification_dataset


class AssessmentValidationHookTests(unittest.TestCase):
    def setUp(self):
        self.X = pd.DataFrame({"value": range(10, 90, 10)})
        self.y = pd.Series([0, 1] * 4, name="target")

    def test_returned_report_is_passed_to_validator(self):
        with patch(
            "backend.agents.data_scientist.validate_dataset_assessment"
        ) as validate:
            report = assess_classification_dataset(
                self.X, self.y, validation_fraction=0.5
            )

        validate.assert_called_once()
        self.assertIs(validate.call_args.args[0], report)

    def test_validation_failure_prevents_return(self):
        with patch(
            "backend.agents.data_scientist.validate_dataset_assessment",
            side_effect=ValueError("Report rejected"),
        ):
            with self.assertRaisesRegex(ValueError, "Report rejected"):
                assess_classification_dataset(
                    self.X, self.y, validation_fraction=0.5
                )


if __name__ == "__main__":
    unittest.main()
