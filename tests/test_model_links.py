import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4
from zipfile import ZipFile

import pandas as pd
from sklearn.datasets import make_classification

from backend.evaluation.final import evaluate_final_classification_with_model
from backend.evaluation.records import (
    build_final_evaluation_record,
    save_final_evaluation_record,
)
from backend.evaluation.test_partition import reserve_classification_test_set
from backend.evolution.records import build_search_record, save_search_record
from backend.evolution.storage import LocalSearchStore
from backend.models.records import (
    build_model_link,
    save_model_link,
    validate_model_link,
)
from backend.models.storage import LocalModelStore


ROOT = Path(__file__).resolve().parents[1]


class ModelLinkTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        self.models = LocalModelStore(root / "models")
        self.searches = LocalSearchStore(root / "searches")
        self.finals = LocalSearchStore(root / "finals")
        self.links = LocalSearchStore(root / "links")
        self.model_id = str(uuid4())

        specification = json.loads(
            (ROOT / "contracts/examples/pipeline.v1.json").read_text()
        )
        entry = {
            "pipeline": specification,
            "metrics": {"accuracy": 0.8, "f1_macro": 0.8},
            "converged": True,
            "warnings": [],
        }
        result = {
            "best_pipeline": specification,
            "survivors": [entry],
            "history": [{
                "generation": 1,
                "parents": [specification],
                "llm_attempts": [],
                "new_evaluations": 1,
                "total_evaluations": 1,
                "population": {"ranked": [entry], "failures": []},
                "survivors": [entry],
            }],
            "total_evaluations": 1,
            "stop_reason": "max_generations",
            "duration_seconds": 0.5,
        }
        self.search = build_search_record(
            result,
            dataset_version_id="test-dataset-v1",
            evaluation_protocol_id="test-holdout-v1",
            configuration={},
        )
        self.search_id = self.search["search_id"]
        save_search_record(self.search, self.searches)

        values, labels = make_classification(
            n_samples=80,
            n_features=4,
            n_informative=3,
            n_redundant=0,
            random_state=7,
        )
        X = pd.DataFrame(values, columns=["a", "b", "c", "d"])
        partition = reserve_classification_test_set(
            X, pd.Series(labels), test_fraction=0.25, random_seed=42
        )
        report, model = evaluate_final_classification_with_model(
            specification,
            partition,
            numeric_columns=["a", "b", "c", "d"],
            categorical_columns=[],
        )
        self.final = build_final_evaluation_record(
            report, self.search, test_protocol_id="reserved-test-v1"
        )
        save_final_evaluation_record(
            self.final,
            search_store=self.searches,
            final_store=self.finals,
        )
        self.model_path = self.models.save(model, model_id=self.model_id)
        self.link = build_model_link(
            self.model_id, self.search_id, **self.sources()
        )

    def sources(self):
        return {
            "model_store": self.models,
            "search_store": self.searches,
            "final_store": self.finals,
        }

    def test_link_reads_back_and_cannot_be_overwritten(self):
        path = save_model_link(
            self.link, link_store=self.links, **self.sources()
        )
        self.assertTrue(path.is_file())
        loaded = LocalSearchStore(self.links.root).load(self.search_id)
        self.assertEqual(loaded, self.link)
        validate_model_link(loaded, **self.sources())
        with self.assertRaises(FileExistsError):
            save_model_link(
                self.link, link_store=self.links, **self.sources()
            )

    def test_verification_does_not_deserialize_model(self):
        with patch("backend.models.storage.joblib.load") as load:
            validate_model_link(self.link, **self.sources())
        load.assert_not_called()

    def test_changed_link_hashes_are_rejected(self):
        fields = (
            "pipeline_sha256",
            "model_manifest_sha256",
            "source_search_sha256",
            "source_final_sha256",
        )
        for field in fields:
            changed = deepcopy(self.link)
            changed[field] = "0" * 64
            with self.subTest(field=field):
                with self.assertRaisesRegex(ValueError, field):
                    validate_model_link(changed, **self.sources())

    def test_changed_final_report_is_rejected(self):
        changed = deepcopy(self.final)
        changed["report"]["test_metrics"]["accuracy"] = 0.123
        path = self.finals.root / f"{self.search_id}.json"
        path.write_text(json.dumps(changed))
        with self.assertRaisesRegex(ValueError, "source_final_sha256"):
            validate_model_link(self.link, **self.sources())

    def test_changed_manifest_is_rejected(self):
        with ZipFile(self.model_path) as archive:
            manifest = json.loads(archive.read("manifest.json"))
            payload = archive.read("pipeline.joblib")
        manifest["environment"]["python"] = "0.0.0"
        with ZipFile(self.model_path, "w") as archive:
            archive.writestr("manifest.json", json.dumps(manifest))
            archive.writestr("pipeline.joblib", payload)
        with self.assertRaisesRegex(ValueError, "model_manifest_sha256"):
            validate_model_link(self.link, **self.sources())

    def test_missing_model_cannot_publish_link(self):
        self.model_path.unlink()
        with self.assertRaises(FileNotFoundError):
            save_model_link(
                self.link, link_store=self.links, **self.sources()
            )
        self.assertEqual(list(self.links.root.iterdir()), [])

    def test_invalid_structure_is_rejected(self):
        for field, value in (
            ("schema_version", "2.0"),
            ("model_id", "invalid"),
            ("created_at", "2026-10-01"),
            ("pipeline_sha256", float("nan")),
        ):
            changed = deepcopy(self.link)
            changed[field] = value
            with self.subTest(field=field):
                with self.assertRaises(ValueError):
                    validate_model_link(changed, **self.sources())


if __name__ == "__main__":
    unittest.main()
