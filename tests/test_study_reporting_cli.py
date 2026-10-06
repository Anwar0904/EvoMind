from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts import report_llm_guidance_study as command


class StudyReportingCLITests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.ledger = self.root / "ledger"
        self.output = self.root / "reports" / "report.json"
        self.arguments = [
            "--ledger-root", str(self.ledger),
            "--output", str(self.output),
        ]
        self.report = {
            "batches": [{
                "dataset": "iris", "status": "failed",
                "saved_cases": 1, "missing_cases": 1,
            }],
            "reserved_fits": 12,
            "actual_fits": None,
            "recorded_case_fits": 3,
        }

    def test_saved_report_preserves_unknown_usage_and_readback(self):
        with patch.object(
            command, "build_study_report", return_value=self.report
        ) as builder, redirect_stdout(io.StringIO()):
            result = command.main(self.arguments)
        builder.assert_called_once_with(self.ledger.resolve())
        self.assertEqual(result, self.report)
        saved = json.loads(self.output.read_text(encoding="utf-8"))
        self.assertEqual(saved, self.report)
        self.assertIsNone(saved["actual_fits"])

    def test_existing_output_is_not_overwritten_or_read_again(self):
        self.output.parent.mkdir()
        self.output.write_text("keep", encoding="utf-8")
        with patch.object(command, "build_study_report") as builder:
            with self.assertRaises(FileExistsError):
                command.main(self.arguments)
        builder.assert_not_called()
        self.assertEqual(self.output.read_text(encoding="utf-8"), "keep")

    def test_output_inside_source_ledger_is_rejected_before_reading(self):
        arguments = [
            "--ledger-root", str(self.ledger),
            "--output", str(self.ledger / "report.json"),
        ]
        with patch.object(command, "build_study_report") as builder:
            with self.assertRaisesRegex(ValueError, "outside"):
                command.main(arguments)
        builder.assert_not_called()
        self.assertFalse(self.ledger.exists())

    def test_invalid_ledger_creates_no_output(self):
        with redirect_stdout(io.StringIO()):
            with self.assertRaises(FileNotFoundError):
                command.main(self.arguments)
        self.assertFalse(self.output.exists())
        self.assertFalse(self.output.parent.exists())


if __name__ == "__main__":
    unittest.main()
