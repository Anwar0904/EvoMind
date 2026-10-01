import unittest
from copy import deepcopy
from unittest.mock import patch

from backend.evolution.environment import validate_resume_environment


class ResumeEnvironmentTests(unittest.TestCase):
    def setUp(self):
        self.environment = {
            "python": "3.13.5",
            "packages": {
                "scikit-learn": "1.9.1",
                "numpy": "2.5.3",
                "jsonschema": "4.26.0",
            },
            "python_implementation": "CPython",
            "system": "Darwin",
            "machine": "x86_64",
        }

    def check(self, recorded):
        with patch(
            "backend.evolution.environment.current_search_environment",
            return_value=deepcopy(self.environment),
        ):
            validate_resume_environment(recorded)

    def test_matching_environment_is_accepted_without_mutation(self):
        recorded = deepcopy(self.environment)
        self.check(recorded)
        self.assertEqual(recorded, self.environment)

    def test_changed_python_is_rejected(self):
        recorded = deepcopy(self.environment)
        recorded["python"] = "3.14.0"
        with self.assertRaises(ValueError):
            self.check(recorded)

    def test_changed_package_is_rejected(self):
        for package in self.environment["packages"]:
            recorded = deepcopy(self.environment)
            recorded["packages"][package] = "different"
            with self.subTest(package=package):
                with self.assertRaises(ValueError):
                    self.check(recorded)

    def test_changed_platform_is_rejected(self):
        for field in ("python_implementation", "system", "machine"):
            recorded = deepcopy(self.environment)
            recorded[field] = "different"
            with self.subTest(field=field):
                with self.assertRaises(ValueError):
                    self.check(recorded)

    def test_missing_or_incomplete_environment_is_rejected(self):
        incomplete = deepcopy(self.environment)
        del incomplete["packages"]["numpy"]
        for recorded in (None, {}, [], incomplete):
            with self.subTest(recorded=recorded):
                with self.assertRaises(ValueError):
                    self.check(recorded)



class ResumeEnvironmentIntegrationTests(unittest.TestCase):
    def setUp(self):
        import test_resume_inputs as fixtures
        fixture = fixtures.ResumeInputTests(
            "test_matching_inputs_return_independent_saved_state"
        )
        fixture.setUp()
        self.fixture = fixture

    def assert_blocked_before_work(self, checkpoint):
        from backend.evolution.search import run_population_search

        with patch(
            "backend.evolution.search.build_next_population"
        ) as build, patch(
            "backend.evolution.search.evaluate_population"
        ) as evaluate, patch(
            "backend.evolution.resume.fingerprint_classification_data"
        ) as fingerprint:
            with self.assertRaisesRegex(ValueError, "environment"):
                run_population_search(
                    [self.fixture.parent],
                    self.fixture.X,
                    self.fixture.y,
                    resume_checkpoint=checkpoint,
                    **self.fixture.configuration,
                )

        build.assert_not_called()
        evaluate.assert_not_called()
        fingerprint.assert_not_called()

    def test_snapshot_records_current_environment(self):
        from backend.evolution.environment import current_search_environment
        self.assertEqual(
            self.fixture.checkpoint["state"]["environment"],
            current_search_environment(),
        )

    def test_changed_environment_starts_no_work(self):
        for field in ("python", "system", "machine"):
            checkpoint = deepcopy(self.fixture.checkpoint)
            checkpoint["state"]["environment"][field] = "different"
            with self.subTest(field=field):
                self.assert_blocked_before_work(checkpoint)

        checkpoint = deepcopy(self.fixture.checkpoint)
        checkpoint["state"]["environment"]["packages"]["numpy"] = "different"
        self.assert_blocked_before_work(checkpoint)

    def test_legacy_checkpoint_is_readable_but_cannot_resume(self):
        from backend.evolution.checkpoints import validate_search_checkpoint
        checkpoint = deepcopy(self.fixture.checkpoint)
        del checkpoint["state"]["environment"]

        validate_search_checkpoint(checkpoint)
        self.assert_blocked_before_work(checkpoint)


if __name__ == "__main__":
    unittest.main()
