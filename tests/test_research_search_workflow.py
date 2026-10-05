from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import test_comparison_supervisor as supervisor_tests

from backend.agents.critic_guided_search import run_critic_guided_population_search
from backend.agents.experiment_planner import AssessmentPlanningBlocked
from backend.agents.research_search_workflow import run_research_search_workflow
from backend.evolution.critic_provenance import load_critic_guided_search_record
from backend.evolution.storage import LocalSearchStore
from backend.memory.storage import LocalMemoryStore


MODULE = "backend.agents.research_search_workflow"


class ResearchSearchWorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixture = supervisor_tests.ComparisonSupervisorTests(
            "test_complete_cycle_persists_and_reviews_verified_record"
        )
        fixture.setUp()
        cls.addClassCleanup(fixture.doCleanups)
        cls.X = fixture.X.copy(deep=True)
        cls.y = fixture.y.copy(deep=True)
        cls.reference = deepcopy(fixture.reference)
        with patch(
            supervisor_tests.WORKER,
            return_value=deepcopy(fixture.diagnostics),
        ):
            cls.cycle = fixture.run_cycle()
        cls.guided = run_critic_guided_population_search(
            cls.cycle["comparison_record"],
            cls.cycle["critic_review"],
            cls.X,
            cls.y,
            assessment_store=fixture.assessment_store,
            offspring_per_parent=1,
            survivor_count=1,
            max_generations=1,
            max_evaluations=3,
            timeout_seconds=10,
            search_timeout_seconds=30,
        )
        with patch(supervisor_tests.WORKER, side_effect=TimeoutError("Timed out")):
            cls.failed_cycle = fixture.run_cycle()

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        self.assessments = LocalMemoryStore(root / "assessments")
        self.comparisons = LocalMemoryStore(root / "comparisons")
        self.searches = LocalSearchStore(root / "searches")
        self.assessments.save(
            deepcopy(self.cycle["assessment_memory"]["assessment_record"])
        )
        for cycle in (self.cycle, self.failed_cycle):
            self.comparisons.save(deepcopy(cycle["comparison_record"]))
        self.client = Mock()
        self.phase = self.enterContext(patch(
            f"{MODULE}.run_comparison_supervisor",
            return_value=deepcopy(self.cycle),
        ))
        self.search = self.enterContext(patch(
            f"{MODULE}.run_critic_guided_population_search",
            return_value=deepcopy(self.guided),
        ))

    def run_flow(self, **changes):
        options = {
            "assessment_store": self.assessments,
            "comparison_store": self.comparisons,
            "search_store": self.searches,
            "dataset_version_id": "development-v1",
            "evaluation_protocol_id": "holdout-v1",
            "total_max_evaluations": 5,
            "comparison_max_evaluations": 2,
            "search_max_evaluations": 3,
            "max_hypotheses": 1,
            "offspring_per_parent": 1,
            "survivor_count": 1,
            "max_generations": 1,
            "timeout_seconds": 10,
            "search_timeout_seconds": 30,
            "validation_fraction": 0.5,
            "random_seed": 17,
        }
        options.update(changes)
        return run_research_search_workflow(
            self.X, self.y, self.reference, self.client, **options
        )

    def test_complete_workflow_saves_and_reverifies_search(self):
        output = self.run_flow()
        record = output["search_record"]
        loaded = load_critic_guided_search_record(
            record["search_id"],
            self.searches,
            assessment_store=self.assessments,
            comparison_store=self.comparisons,
        )
        self.assertEqual(loaded, record)
        self.assertTrue(Path(output["saved_search_path"]).is_file())
        self.assertFalse(output["promotion_allowed"])
        self.assertEqual(output["status"], "review_required")

    def test_phase_controls_and_shared_stores_are_forwarded(self):
        self.run_flow(research_timeout_seconds=12)
        self.assertEqual(self.phase.call_args.kwargs["max_evaluations"], 2)
        self.assertEqual(self.phase.call_args.kwargs["max_hypotheses"], 1)
        self.assertEqual(self.phase.call_args.kwargs["research_timeout_seconds"], 12)
        self.assertEqual(self.search.call_args.kwargs["max_evaluations"], 3)
        self.assertEqual(self.search.call_args.kwargs["max_generations"], 1)
        self.assertIs(
            self.phase.call_args.kwargs["assessment_store"], self.assessments
        )
        self.assertIs(
            self.search.call_args.kwargs["assessment_store"], self.assessments
        )

    def test_inconclusive_comparisons_stop_before_search(self):
        self.phase.return_value = deepcopy(self.failed_cycle)
        output = self.run_flow()
        self.search.assert_not_called()
        self.assertEqual(output["stop_reason"], "no_conclusive_comparison")
        self.assertEqual(output["total_evaluations"], 2)
        self.assertIsNone(output["search_record"])
        self.assertIsNone(output["saved_search_path"])
        self.assertEqual(list(self.searches.root.glob("*.json")), [])

    def test_excess_phase_budgets_stop_before_comparison(self):
        with self.assertRaisesRegex(ValueError, "Phase budgets"):
            self.run_flow(total_max_evaluations=4)
        self.phase.assert_not_called()
        self.search.assert_not_called()

    def test_invalid_search_controls_stop_before_comparison(self):
        for changes in (
            {"total_max_evaluations": True},
            {"search_max_evaluations": 0},
            {"comparison_max_evaluations": 1},
            {"offspring_per_parent": 0},
            {"survivor_count": False},
            {"max_generations": -1},
            {"search_timeout_seconds": float("nan")},
            {"search_store": object()},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.run_flow(**changes)
        self.phase.assert_not_called()
        self.search.assert_not_called()

    def test_blocked_assessment_propagates_without_search(self):
        self.phase.side_effect = AssessmentPlanningBlocked({"status": "blocked"})
        with self.assertRaises(AssessmentPlanningBlocked):
            self.run_flow()
        self.search.assert_not_called()
        self.assertEqual(list(self.searches.root.glob("*.json")), [])

    def test_research_failure_propagates_without_search(self):
        self.phase.side_effect = RuntimeError("Client unavailable")
        with self.assertRaisesRegex(RuntimeError, "Client unavailable"):
            self.run_flow()
        self.search.assert_not_called()

    def test_search_failure_does_not_publish_search(self):
        self.search.side_effect = RuntimeError("Search failed")
        with self.assertRaisesRegex(RuntimeError, "Search failed"):
            self.run_flow()
        self.assertEqual(list(self.searches.root.glob("*.json")), [])
        self.assertTrue(
            (self.comparisons.root / f'{self.cycle["comparison_record"]["record_id"]}.json').exists()
        )

    def test_publication_failure_returns_no_success(self):
        with patch(
            f"{MODULE}.save_critic_guided_search_record",
            side_effect=OSError("Publication failed"),
        ):
            with self.assertRaisesRegex(OSError, "Publication failed"):
                self.run_flow()
        self.assertEqual(list(self.searches.root.glob("*.json")), [])

    def test_changed_readback_is_rejected(self):
        def changed_readback(*args, **kwargs):
            record = load_critic_guided_search_record(*args, **kwargs)
            record["created_at"] = "2000-01-01T00:00:00Z"
            return record

        with patch(
            f"{MODULE}.load_critic_guided_search_record",
            side_effect=changed_readback,
        ):
            with self.assertRaisesRegex(ValueError, "changed during readback"):
                self.run_flow()
        self.assertEqual(len(list(self.searches.root.glob("*.json"))), 1)

    def test_total_counts_comparison_and_search_evaluations(self):
        output = self.run_flow()
        expected = (
            self.cycle["comparison_record"]["result"]["attempted_evaluations"]
            + self.guided["assessed_search"]["search_result"]["total_evaluations"]
        )
        self.assertEqual(output["total_evaluations"], expected)
        self.assertLessEqual(output["total_evaluations"], 5)
        self.assertEqual(
            output["stop_reason"], output["search_record"]["result"]["stop_reason"]
        )

    def test_returned_sections_and_saved_search_are_independent(self):
        output = self.run_flow()
        original_search = deepcopy(output["search_record"])
        output["guided_search"]["critic_review"]["reviews"].clear()
        self.assertTrue(
            output["search_record"]["configuration"]["critic_guidance"]["critic_review"]["reviews"]
        )
        output["search_record"]["result"]["history"].clear()
        loaded = load_critic_guided_search_record(
            original_search["search_id"],
            self.searches,
            assessment_store=self.assessments,
            comparison_store=self.comparisons,
        )
        self.assertEqual(loaded, original_search)


if __name__ == "__main__":
    unittest.main()
