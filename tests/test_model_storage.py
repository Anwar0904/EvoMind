import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.exceptions import NotFittedError
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from backend.ml.training import train_classification_pipeline
from backend.models.environment import current_model_environment
from backend.models.storage import LocalModelStore


ROOT = Path(__file__).resolve().parents[1]


class ModelStorageTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.store = LocalModelStore(self.temporary.name)
        self.model_id = str(uuid4())

        values, labels = make_classification(
            n_samples=60,
            n_features=4,
            n_informative=3,
            n_redundant=0,
            random_state=7,
        )
        self.X = pd.DataFrame(values, columns=["a", "b", "c", "d"])
        self.X["category"] = ["first", "second"] * 30
        self.X.loc[0, "a"] = np.nan
        self.X.loc[1, "category"] = None
        self.y = pd.Series(labels, name="target")
        specification = json.loads(
            (ROOT / "contracts/examples/pipeline.v1.json").read_text()
        )
        self.pipeline = train_classification_pipeline(
            specification,
            self.X,
            self.y,
            numeric_columns=["a", "b", "c", "d"],
            categorical_columns=["category"],
        )

    def rewrite_artifact(self, change):
        path = self.store.save(self.pipeline, model_id=self.model_id)
        with ZipFile(path) as archive:
            manifest = json.loads(archive.read("manifest.json"))
            payload = archive.read("pipeline.joblib")
        manifest, payload = change(manifest, payload)
        with ZipFile(path, "w") as archive:
            archive.writestr("manifest.json", json.dumps(manifest))
            archive.writestr("pipeline.joblib", payload)

    def test_reloaded_pipeline_preserves_predictions(self):
        self.store.save(self.pipeline, model_id=self.model_id)
        loaded = LocalModelStore(self.temporary.name).load_trusted(self.model_id)
        np.testing.assert_array_equal(
            self.pipeline.predict(self.X),
            loaded.predict(self.X),
        )
        np.testing.assert_allclose(
            self.pipeline.predict_proba(self.X),
            loaded.predict_proba(self.X),
            rtol=0,
            atol=0,
        )

    def test_manifest_records_environment_and_identity(self):
        self.store.save(self.pipeline, model_id=self.model_id)
        manifest = self.store.inspect(self.model_id)
        self.assertEqual(manifest["model_id"], self.model_id)
        self.assertEqual(manifest["environment"], current_model_environment())
        self.assertEqual(len(manifest["pipeline_sha256"]), 64)

    def test_existing_artifact_cannot_be_overwritten(self):
        path = self.store.save(self.pipeline, model_id=self.model_id)
        original = path.read_bytes()
        with self.assertRaises(FileExistsError):
            self.store.save(self.pipeline, model_id=self.model_id)
        self.assertEqual(path.read_bytes(), original)
        self.assertEqual(list(path.parent.glob(".pending-*")), [])

    def test_unfitted_pipeline_is_rejected(self):
        unfitted = Pipeline([("scale", StandardScaler())])
        with self.assertRaises(NotFittedError):
            self.store.save(unfitted, model_id=self.model_id)
        self.assertEqual(list(Path(self.temporary.name).iterdir()), [])

    def test_corruption_is_rejected_before_deserialization(self):
        self.rewrite_artifact(
            lambda manifest, payload: (manifest, payload + b"changed")
        )
        with patch("backend.models.storage.joblib.load") as load:
            with self.assertRaisesRegex(ValueError, "checksum"):
                self.store.load_trusted(self.model_id)
        load.assert_not_called()

    def test_environment_mismatch_is_rejected_before_deserialization(self):
        def change(manifest, payload):
            manifest["environment"]["python"] = "0.0.0"
            return manifest, payload

        self.rewrite_artifact(change)
        with patch("backend.models.storage.joblib.load") as load:
            with self.assertRaisesRegex(ValueError, "environment"):
                self.store.load_trusted(self.model_id)
        load.assert_not_called()

    def test_invalid_identity_is_rejected(self):
        for invalid in ("../model", "", None):
            with self.subTest(model_id=invalid):
                with self.assertRaises(ValueError):
                    self.store.save(self.pipeline, model_id=invalid)



    def test_matching_link_manifest_hash_allows_loading(self):
        import hashlib

        self.store.save(self.pipeline, model_id=self.model_id)
        manifest = self.store.inspect(self.model_id)
        canonical = json.dumps(
            manifest,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
        expected = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        loaded = self.store.load_trusted(
            self.model_id, expected_manifest_sha256=expected
        )
        np.testing.assert_array_equal(
            self.pipeline.predict(self.X),
            loaded.predict(self.X),
        )

    def test_mismatched_link_hash_blocks_deserialization(self):
        self.store.save(self.pipeline, model_id=self.model_id)
        with patch("backend.models.storage.joblib.load") as load:
            with self.assertRaisesRegex(ValueError, "verified link"):
                self.store.load_trusted(
                    self.model_id,
                    expected_manifest_sha256="0" * 64,
                )
        load.assert_not_called()


if __name__ == "__main__":
    unittest.main()
