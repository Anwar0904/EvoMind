import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from sklearn.datasets import load_iris
from backend.evaluation import bounded_research_v2_1 as b
from backend.evaluation.study_ledger import StudyLedger


PROVIDER_FILES = (
    "backend/ai/factory.py",
    "backend/ai/ollama.py",
    "backend/ai/openai_client.py",
    "backend/ai/anthropic_client.py",
    "backend/ai/hosted_common.py",
    "backend/ai/response_metadata.py",
)


class ProviderFingerprintTests(unittest.TestCase):
    def test_provider_source_changes_alter_fingerprint(self):
        original = Path.read_bytes
        before = b.implementation_hash()
        for name in PROVIDER_FILES:
            target = b.ROOT / name
            def changed(path):
                raw = original(path)
                return raw + b"\n# changed provider\n" if path == target else raw
            with self.subTest(name=name), patch.object(Path, "read_bytes", changed):
                self.assertNotEqual(before, b.implementation_hash())

    def test_provider_change_blocks_execution_before_reservation(self):
        data = load_iris(as_frame=True)
        X, y = data.data, data.target
        plan = b.build_plan(
            X, y, variant="evolution",
            numeric_columns=list(X), categorical_columns=[],
            seed=17, folds=3, max_fits=18, max_calls=1,
        )
        original = Path.read_bytes
        target = b.ROOT / "backend/ai/ollama.py"
        def changed(path):
            raw = original(path)
            return raw + b"\n# changed provider\n" if path == target else raw
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "ledger"
            b.create_ledger(root, [plan])
            with patch.object(Path, "read_bytes", changed), patch.object(b, "_execute") as execute:
                with self.assertRaisesRegex(ValueError, "changed"):
                    b.execute_reserved(root, plan, X, y)
                execute.assert_not_called()
            StudyLedger(root).check_available(plan["plan_sha256"])

    def test_missing_provider_source_fails_closed(self):
        original = Path.read_bytes
        target = b.ROOT / "backend/ai/ollama.py"
        def missing(path):
            if path == target:
                raise FileNotFoundError(str(path))
            return original(path)
        with patch.object(Path, "read_bytes", missing):
            with self.assertRaises(FileNotFoundError):
                b.implementation_hash()


if __name__ == "__main__":
    unittest.main()
