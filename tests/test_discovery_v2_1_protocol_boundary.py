"""Prevent accidental changes to the frozen V2 research protocol."""
import hashlib
import unittest
from pathlib import Path

from backend.evolution import discovery_v2, discovery_v2_1
from backend.evaluation import research_variants_v2
from backend.evaluation import bounded_research_v2


ROOT = Path(__file__).resolve().parents[1]

FROZEN_V2_SHA256 = (
    "85d3a25628ef318de00e47a87a1f6ef51c007525f9f472d3314f0b42507e7f4a"
)


class DiscoveryProtocolBoundaryTests(unittest.TestCase):

    def test_frozen_v2_file_is_unmodified(self):
        path = ROOT / "backend/evolution/discovery_v2.py"
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        self.assertEqual(actual, FROZEN_V2_SHA256)

    def test_existing_research_wrappers_use_v2(self):
        self.assertIs(
            research_variants_v2.run,
            discovery_v2.run,
        )
        self.assertIs(
            bounded_research_v2.run,
            discovery_v2.run,
        )

    def test_new_engine_is_separate(self):
        self.assertIsNot(discovery_v2_1.run, discovery_v2.run)

        path = ROOT / "backend/evolution/discovery_v2_1.py"
        actual = hashlib.sha256(path.read_bytes()).hexdigest()

        self.assertNotEqual(actual, FROZEN_V2_SHA256)

    def test_legacy_runner_is_not_retargeted(self):
        paths = [
            ROOT / "scripts/prepare_seven_arm_pilot_v2.py",
            ROOT / "scripts/run_seven_arm_pilot_v2.py",
        ]

        for path in paths:
            with self.subTest(path=path.name):
                self.assertNotIn(
                    "discovery_v2_1",
                    path.read_text(encoding="utf-8"),
                )


if __name__ == "__main__":
    unittest.main()
