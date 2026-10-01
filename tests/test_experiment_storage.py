import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from backend.experiments.storage import LocalExperimentStore


class ExperimentStorageTests(unittest.TestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)

        self.root = Path(self.temporary.name) / "experiments"
        self.store = LocalExperimentStore(self.root)

        # Synthetic fixture, not an actual experiment result.
        self.record = {
            "experiment_id": str(uuid4()),
            "record_type": "storage_test",
            "configuration": {"random_seed": 42},
            "metrics": {},
        }

    def test_record_survives_new_store_instance(self):
        self.store.save(self.record)

        reopened = LocalExperimentStore(self.root)
        restored = reopened.load(self.record["experiment_id"])

        self.assertEqual(restored, self.record)

    def test_duplicate_does_not_change_original(self):
        self.store.save(self.record)

        changed = {
            **self.record,
            "configuration": {"random_seed": 99},
        }

        with self.assertRaises(FileExistsError):
            self.store.save(changed)

        self.assertEqual(
            self.store.load(self.record["experiment_id"]),
            self.record,
        )
        self.assertEqual(len(list(self.root.iterdir())), 1)

    def test_invalid_ids_are_rejected(self):
        for invalid_id in (
            "../outside",
            "",
            "not-a-uuid",
            None,
            123,
        ):
            with self.subTest(experiment_id=invalid_id):
                record = {
                    **self.record,
                    "experiment_id": invalid_id,
                }
                with self.assertRaises(ValueError):
                    self.store.save(record)

        self.assertEqual(list(self.root.iterdir()), [])

    def test_missing_id_is_rejected(self):
        with self.assertRaises(ValueError):
            self.store.save({"metrics": {}})

        self.assertEqual(list(self.root.iterdir()), [])

    def test_nonfinite_values_leave_no_files(self):
        for value in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value):
                record = {
                    **self.record,
                    "metrics": {"invalid_value": value},
                }

                with self.assertRaises(ValueError):
                    self.store.save(record)

                self.assertEqual(list(self.root.iterdir()), [])

    def test_unsupported_objects_leave_no_files(self):
        record = {
            **self.record,
            "unsupported": {1, 2, 3},
        }

        with self.assertRaises(TypeError):
            self.store.save(record)

        self.assertEqual(list(self.root.iterdir()), [])

    def test_missing_record_raises_file_not_found(self):
        with self.assertRaises(FileNotFoundError):
            self.store.load(str(uuid4()))

    def test_success_leaves_only_completed_record(self):
        saved_path = self.store.save(self.record)

        self.assertEqual(
            saved_path.name,
            f"{self.record['experiment_id']}.json",
        )
        self.assertEqual(list(self.root.iterdir()), [saved_path])

    def test_non_dictionary_record_is_rejected(self):
        with self.assertRaises(ValueError):
            self.store.save(["invalid"])

        self.assertEqual(list(self.root.iterdir()), [])


if __name__ == "__main__":
    unittest.main()