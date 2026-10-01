import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

from backend.evolution.storage import LocalSearchStore


class SearchStorageTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.store = LocalSearchStore(self.directory.name)
        self.record = {
            "search_id": str(uuid4()),
            "schema_version": "1.0",
            "history": [],
        }

    def test_saved_record_reads_back_from_new_store(self):
        path = self.store.save(self.record)
        reopened = LocalSearchStore(self.directory.name)

        self.assertTrue(path.is_file())
        self.assertEqual(
            reopened.load(self.record["search_id"]), self.record
        )

    def test_existing_record_cannot_be_overwritten(self):
        self.store.save(self.record)
        changed = {**self.record, "history": [{"generation": 1}]}

        with self.assertRaises(FileExistsError):
            self.store.save(changed)

        self.assertEqual(
            self.store.load(self.record["search_id"]), self.record
        )

    def test_invalid_identity_is_rejected(self):
        for identity in (None, 123, "../outside", "not-a-uuid"):
            with self.subTest(identity=identity):
                with self.assertRaises(ValueError):
                    self.store.save({**self.record, "search_id": identity})

        self.assertEqual(list(Path(self.directory.name).iterdir()), [])

    def test_non_finite_values_are_rejected_before_writing(self):
        for value in (float("nan"), float("inf"), -float("inf")):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    self.store.save({**self.record, "score": value})

        self.assertEqual(list(Path(self.directory.name).iterdir()), [])

    def test_failed_publication_cleans_temporary_file(self):
        with patch(
            "backend.evolution.storage.os.link",
            side_effect=OSError("Publication failed"),
        ):
            with self.assertRaises(OSError):
                self.store.save(self.record)

        self.assertEqual(list(Path(self.directory.name).iterdir()), [])

    def test_mismatched_stored_identity_is_rejected(self):
        path = self.store.save(self.record)
        changed = {**self.record, "search_id": str(uuid4())}
        path.write_text(json.dumps(changed), encoding="utf-8")

        with self.assertRaisesRegex(ValueError, "identity"):
            self.store.load(self.record["search_id"])


if __name__ == "__main__":
    unittest.main()
