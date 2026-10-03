import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

from backend.memory.storage import LocalMemoryStore


class MemoryStorageTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.store = LocalMemoryStore(self.root)
        self.record = {
            "record_id": str(uuid4()),
            "payload": {"message": "Measured evidence", "values": [1, 2, 3]},
        }

    def test_complete_record_reads_back_from_new_instance(self):
        path = self.store.save(self.record)

        self.assertEqual(
            LocalMemoryStore(self.root).load(self.record["record_id"]),
            self.record,
        )
        self.assertEqual(json.loads(path.read_text()), self.record)
        self.assertEqual(list(self.root.glob(".pending-*")), [])

    def test_existing_record_cannot_be_replaced(self):
        path = self.store.save(self.record)
        original = path.read_bytes()
        changed = {**self.record, "payload": {"changed": True}}

        with self.assertRaises(FileExistsError):
            self.store.save(changed)

        self.assertEqual(path.read_bytes(), original)
        self.assertEqual(list(self.root.glob(".pending-*")), [])

    def test_invalid_identity_writes_nothing(self):
        for identity in (None, True, "", "../outside", "not-a-uuid"):
            with self.subTest(identity=identity):
                with self.assertRaises(ValueError):
                    self.store.save({"record_id": identity})

        self.assertEqual(list(self.root.iterdir()), [])

    def test_nonfinite_or_unsupported_payload_writes_nothing(self):
        for value in (float("nan"), float("inf"), {1, 2}):
            with self.subTest(value=value):
                with self.assertRaises((TypeError, ValueError)):
                    self.store.save({
                        "record_id": str(uuid4()),
                        "payload": value,
                    })

        self.assertEqual(list(self.root.iterdir()), [])

    def test_stored_identity_must_match_filename(self):
        path = self.store.save(self.record)
        changed = {**self.record, "record_id": str(uuid4())}
        path.write_text(json.dumps(changed))

        with self.assertRaises(ValueError):
            self.store.load(self.record["record_id"])

    def test_nonfinite_stored_json_is_rejected(self):
        path = self.store.save(self.record)
        changed = {**self.record, "payload": float("nan")}
        path.write_text(json.dumps(changed))

        with self.assertRaises(ValueError):
            self.store.load(self.record["record_id"])

    def test_publication_failure_cleans_temporary_file(self):
        with patch(
            "backend.memory.storage.os.link",
            side_effect=OSError("Publication failed"),
        ):
            with self.assertRaisesRegex(OSError, "Publication failed"):
                self.store.save(self.record)

        self.assertEqual(list(self.root.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
