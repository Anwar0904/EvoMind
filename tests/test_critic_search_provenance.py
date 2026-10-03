from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from uuid import uuid4

import test_comparison_supervisor as supervisor_tests

from backend.agents.critic_guided_search import run_critic_guided_population_search
from backend.evolution.critic_provenance import (
    build_critic_guided_search_record,
    load_critic_guided_search_record,
    save_critic_guided_search_record,
    validate_critic_search_provenance,
)
from backend.evolution.storage import LocalSearchStore
from backend.memory.storage import LocalMemoryStore


class CriticSearchProvenanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixture = supervisor_tests.ComparisonSupervisorTests(
            "test_complete_cycle_persists_and_reviews_verified_record"
        )
        fixture.setUp()
        cls.addClassCleanup(fixture.doCleanups)
        with patch(
            supervisor_tests.WORKER,
            return_value=deepcopy(fixture.diagnostics),
        ):
            cycle = fixture.run_cycle()
        cls.comparison = deepcopy(cycle["comparison_record"])
        cls.response = run_critic_guided_population_search(
            cls.comparison,
            cycle["critic_review"],
            fixture.X,
            fixture.y,
            assessment_store=fixture.assessment_store,
            offspring_per_parent=1,
            survivor_count=1,
            max_generations=1,
            max_evaluations=3,
            timeout_seconds=10,
            search_timeout_seconds=30,
        )
        cls.assessment_record = deepcopy(
            cycle["assessment_memory"]["assessment_record"]
        )
        cls.configuration = {
            **deepcopy(cls.comparison["plan"]["settings"]),
            "offspring_per_parent": 1,
            "survivor_count": 1,
            "max_generations": 1,
            "max_evaluations": 3,
            "timeout_seconds": 10,
            "search_timeout_seconds": 30,
            "llm_enabled": False,
        }

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        self.assessments = LocalMemoryStore(root / "assessments")
        self.comparisons = LocalMemoryStore(root / "comparisons")
        self.searches = LocalSearchStore(root / "searches")
        self.assessments.save(deepcopy(self.assessment_record))
        self.comparisons.save(deepcopy(self.comparison))
        self.record = self.build()

    def build(self, **changes):
        options = {
            "configuration": deepcopy(self.configuration),
            "assessment_store": self.assessments,
            "comparison_store": self.comparisons,
        }
        options.update(changes)
        return build_critic_guided_search_record(
            deepcopy(self.response), **options
        )

    def validate(self, record=None):
        return validate_critic_search_provenance(
            self.record if record is None else record,
            assessment_store=self.assessments,
            comparison_store=self.comparisons,
        )

    def save(self):
        return save_critic_guided_search_record(
            self.record,
            self.searches,
            assessment_store=self.assessments,
            comparison_store=self.comparisons,
        )

    def load(self):
        return load_critic_guided_search_record(
            self.record["search_id"],
            self.searches,
            assessment_store=self.assessments,
            comparison_store=self.comparisons,
        )

    def test_record_saves_and_loads_with_both_verified_sources(self):
        path = self.save()
        self.assertTrue(path.is_file())
        self.assertEqual(self.load(), self.record)
        self.assertEqual(self.validate(), self.comparison)

    def test_changed_source_reference_hash_prevents_publication(self):
        self.record["configuration"]["critic_guidance"]["source_comparison"]["sha256"] = "0" * 64
        with self.assertRaises(ValueError):
            self.save()
        self.assertEqual(list(self.searches.root.glob("*.json")), [])

    def test_missing_comparison_prevents_publication(self):
        path = self.comparisons.root / f'{self.comparison["record_id"]}.json'
        path.unlink()
        with self.assertRaises(FileNotFoundError):
            self.save()

    def test_changed_persisted_comparison_fails_readback(self):
        self.save()
        path = self.comparisons.root / f'{self.comparison["record_id"]}.json'
        changed = deepcopy(self.comparison)
        changed["dataset_version_id"] = "changed-version"
        path.write_text(json.dumps(changed), encoding="utf-8")
        with self.assertRaises(ValueError):
            self.load()

    def test_changed_review_or_selected_parents_are_rejected(self):
        for field in ("critic_review", "initial_parents"):
            changed = deepcopy(self.record)
            guidance = changed["configuration"]["critic_guidance"]
            if field == "critic_review":
                guidance[field]["promotion_allowed"] = True
            else:
                guidance[field][0]["model"]["hyperparameters"]["C"] = 999
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.validate(changed)

    def test_wrong_comparison_with_valid_hash_is_rejected(self):
        changed_comparison = deepcopy(self.comparison)
        changed_comparison["record_id"] = str(uuid4())
        changed_comparison["dataset_version_id"] = "another-dataset"
        self.comparisons.save(changed_comparison)
        changed = deepcopy(self.record)
        reference = changed["configuration"]["critic_guidance"]["source_comparison"]
        reference["record_id"] = changed_comparison["record_id"]
        from backend.evolution.critic_provenance import memory_record_hash
        reference["sha256"] = memory_record_hash(changed_comparison)
        with self.assertRaises(ValueError):
            self.validate(changed)

    def test_changed_settings_and_exceeded_budgets_are_rejected(self):
        for name, value in (
            ("random_seed", 18),
            ("numeric_columns", []),
            ("max_evaluations", 1),
            ("max_generations", 0),
            ("search_timeout_seconds", float("nan")),
            ("llm_enabled", True),
        ):
            changed = deepcopy(self.record)
            changed["configuration"][name] = value
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.validate(changed)

    def test_changed_development_fingerprint_is_rejected(self):
        changed = deepcopy(self.record)
        changed["configuration"]["data_fingerprints"]["development"]["sha256"] = "0" * 64
        with self.assertRaises(ValueError):
            self.validate(changed)

    def test_missing_or_extra_guidance_fields_are_rejected(self):
        for alteration in ("missing", "extra"):
            changed = deepcopy(self.record)
            guidance = changed["configuration"]["critic_guidance"]
            if alteration == "missing":
                guidance.pop("critic_review")
            else:
                guidance["unexpected"] = True
            with self.subTest(alteration=alteration), self.assertRaises(ValueError):
                self.validate(changed)

    def test_builder_does_not_overwrite_caller_guidance(self):
        configuration = deepcopy(self.configuration)
        configuration["critic_guidance"] = {}
        with self.assertRaisesRegex(ValueError, "already contains"):
            self.build(configuration=configuration)

    def test_builder_and_loaded_records_are_independent(self):
        original_response = deepcopy(self.response)
        configuration = deepcopy(self.configuration)
        record = self.build(configuration=configuration)
        record["configuration"]["critic_guidance"]["initial_parents"].clear()
        self.assertEqual(self.response, original_response)
        self.assertNotIn("critic_guidance", configuration)
        self.save()
        loaded = self.load()
        loaded["configuration"]["critic_guidance"]["initial_parents"].clear()
        self.assertEqual(self.load(), self.record)

    def test_duplicate_search_identity_does_not_replace_saved_record(self):
        path = self.save()
        original = path.read_bytes()
        with self.assertRaises(FileExistsError):
            self.save()
        self.assertEqual(path.read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
