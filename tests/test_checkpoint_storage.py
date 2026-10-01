import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import test_search_checkpoints as checkpoint_fixtures

from backend.evolution.checkpoints import checkpoint_identity
from backend.evolution.checkpoint_storage import LocalCheckpointStore


class CheckpointStorageTests(unittest.TestCase):
    def setUp(self):
        self.fixture = checkpoint_fixtures.SearchCheckpointTests(
            "test_every_completed_generation_builds_valid_checkpoint"
        )
        self.fixture.setUp()
        self.records = [
            self.fixture.build(state)
            for state in self.fixture.snapshots
        ]
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.store = LocalCheckpointStore(self.root)

    def test_new_store_reads_checkpoints_and_finds_latest_generation(self):
        for record in reversed(self.records):
            self.store.save(record)

        fresh = LocalCheckpointStore(self.root)
        for generation, record in enumerate(self.records, start=1):
            self.assertEqual(
                fresh.load(self.fixture.search_id, generation),
                record,
            )
        self.assertEqual(
            fresh.latest(self.fixture.search_id), self.records[-1]
        )

    def test_existing_generation_cannot_be_overwritten(self):
        record = self.records[0]
        path = self.store.save(record)
        original = path.read_bytes()
        with self.assertRaises(FileExistsError):
            self.store.save(record)
        self.assertEqual(path.read_bytes(), original)
        self.assertEqual(list(path.parent.glob(".pending-*")), [])

    def test_invalid_record_creates_no_checkpoint_file(self):
        record = deepcopy(self.records[0])
        record["state"]["total_evaluations"] += 1
        with self.assertRaises(ValueError):
            self.store.save(record)
        self.assertEqual(list(self.root.rglob("*.json")), [])

    def test_record_identity_must_match_its_directory(self):
        record = self.records[0]
        path = self.store.save(record)
        changed = deepcopy(record)
        changed["search_id"] = str(uuid4())
        changed["checkpoint_id"] = checkpoint_identity(
            changed["search_id"], 1
        )
        path.write_text(json.dumps(changed), encoding="utf-8")

        with self.assertRaises(ValueError):
            self.store.load(self.fixture.search_id, 1)

    def test_corrupt_latest_checkpoint_is_not_silently_skipped(self):
        for record in self.records:
            path = self.store.save(record)
        path.write_text("{}", encoding="utf-8")
        with self.assertRaises(ValueError):
            self.store.latest(self.fixture.search_id)

        self.assertEqual(
            self.store.load(self.fixture.search_id, 1),
            self.records[0],
        )

    def test_missing_checkpoint_and_invalid_path_inputs_are_rejected(self):
        with self.assertRaises(FileNotFoundError):
            self.store.latest(self.fixture.search_id)
        with self.assertRaises(FileNotFoundError):
            self.store.load(self.fixture.search_id, 1)
        for identity, generation in (
            ("../outside", 1),
            (self.fixture.search_id, True),
            (self.fixture.search_id, 0),
        ):
            with self.subTest(identity=identity, generation=generation):
                with self.assertRaises(ValueError):
                    self.store.load(identity, generation)

    def test_later_interruption_preserves_saved_completed_generation(self):
        calls = 0

        def evaluate(pipelines, *args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise RuntimeError("Later evaluation interrupted")
            return self.fixture.evaluate(pipelines, *args, **kwargs)

        def save(state):
            self.store.save(self.fixture.build(state))

        with patch(
            "backend.evolution.search.evaluate_population",
            side_effect=evaluate,
        ):
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                self.fixture.run_search(save)

        fresh = LocalCheckpointStore(self.root)
        recovered = fresh.latest(self.fixture.search_id)
        self.assertEqual(recovered["state"]["completed_generations"], 1)
        self.assertEqual(len(recovered["state"]["history"]), 1)

    def test_failed_publication_cleans_temporary_file(self):
        with patch(
            "backend.evolution.checkpoint_storage.os.link",
            side_effect=OSError("Publication failed"),
        ):
            with self.assertRaisesRegex(OSError, "Publication failed"):
                self.store.save(self.records[0])

        self.assertEqual(list(self.root.rglob("*.json")), [])
        self.assertEqual(list(self.root.rglob(".pending-*")), [])


if __name__ == "__main__":
    unittest.main()
