import hashlib
import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from backend.experiments.provenance import collect_code_provenance


class CodeProvenanceTests(unittest.TestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name) / "project"
        self.root.mkdir()
        self.requirements = b"example-package==1.2.3\n"
        (self.root / "requirements-ai.txt").write_bytes(self.requirements)

    def git(self, *args):
        return subprocess.run(
            ["git", "-C", str(self.root), *args],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()

    def test_clean_repository_records_commit_and_hash(self):
        self.git("init")
        self.git("config", "user.name", "EvoMind Test")
        self.git("config", "user.email", "test@example.invalid")
        self.git("add", "requirements-ai.txt")
        self.git("commit", "-m", "fixture")

        result = collect_code_provenance(self.root)

        self.assertEqual(result["code_commit"], self.git("rev-parse", "HEAD"))
        self.assertIs(result["working_tree_dirty"], False)
        self.assertEqual(result["git_metadata_status"], "available")
        self.assertEqual(
            result["dependency_file_sha256"],
            hashlib.sha256(self.requirements).hexdigest(),
        )

    def test_untracked_file_marks_repository_dirty(self):
        self.git("init")
        self.git("config", "user.name", "EvoMind Test")
        self.git("config", "user.email", "test@example.invalid")
        self.git("add", "requirements-ai.txt")
        self.git("commit", "-m", "fixture")
        (self.root / "new_module.py").write_text("VALUE = 1\n")

        result = collect_code_provenance(self.root)

        self.assertIs(result["working_tree_dirty"], True)
        self.assertEqual(result["git_metadata_status"], "available")

    def test_missing_git_repository_reports_unavailable(self):
        result = collect_code_provenance(self.root)

        self.assertIsNone(result["code_commit"])
        self.assertIsNone(result["working_tree_dirty"])
        self.assertEqual(result["git_metadata_status"], "unavailable")

    def test_nested_directory_does_not_claim_parent_commit(self):
        subprocess.run(
            ["git", "init", str(self.root.parent)],
            check=True,
            capture_output=True,
        )

        result = collect_code_provenance(self.root)

        self.assertIsNone(result["code_commit"])
        self.assertEqual(result["git_metadata_status"], "root_mismatch")


if __name__ == "__main__":
    unittest.main()
