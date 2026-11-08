import json
import unittest
from unittest.mock import patch

from sklearn.datasets import load_iris
from backend.evolution import discovery_v2 as d
from backend.evaluation.research_variants_v2 import (
    ResearchLLMGateway, VARIANTS, run_variant,
)


class Client:
    def __init__(self):
        self.prompts = []

    def generate(self, prompt, **kwargs):
        self.prompts.append(json.loads(prompt))
        return '{}'  # invalid selection; no retry, fall back to mutation


class ResearchVariantTests(unittest.TestCase):
    def test_six_variants_and_fixed_feedback(self):
        self.assertEqual(len(VARIANTS), 6)
        for name, (mode, feedback) in VARIANTS.items():
            client = Client() if mode in ('pool', 'proposal') else None
            with patch('backend.evaluation.research_variants_v2.run',
                       return_value={'actual_calls': 0, 'result_sha256': 'fixture'}) as runner, \
                 patch('backend.evaluation.result_validation_v2.validate_result', return_value=True) as validator:
                result = run_variant(None, None, variant=name, client=client)
                self.assertEqual(runner.call_args.kwargs['mode'], mode)
                self.assertEqual(runner.call_args.kwargs['measured_feedback'], feedback)
                self.assertEqual(result['research_variant'], name)
                validator.assert_called_once_with(result, None, None, variant=name, controls={})

    def test_other_roles_blocked_before_provider_call(self):
        client = Client()
        gateway = ResearchLLMGateway(client, 1)
        for role in ('data_scientist', 'researcher', 'planner', 'critic', 'supervisor'):
            with self.assertRaises(ValueError):
                gateway.generate_for(role, '{}')
        self.assertEqual(client.prompts, [])
        self.assertEqual(gateway.audit, [])

    def test_provider_failure_consumes_call(self):
        class Broken:
            def generate(self, *args, **kwargs):
                raise RuntimeError('fixture')
        gateway = ResearchLLMGateway(Broken(), 1)
        with self.assertRaises(RuntimeError):
            gateway.generate('{}')
        with self.assertRaises(ValueError):
            gateway.generate('{}')
        self.assertEqual(len(gateway.audit), 1)
        self.assertEqual(gateway.audit[0]['status'], 'provider_error')

    def test_overrides_and_non_llm_clients_are_rejected(self):
        with self.assertRaises(ValueError):
            run_variant(None, None, variant='evolution', client=Client())
        with self.assertRaises(ValueError):
            run_variant(None, None, variant='pool_with_feedback', mode='proposal')

    def test_feedback_is_withheld_from_actual_prompt(self):
        data = load_iris(as_frame=True)
        controls = dict(numeric_columns=list(data.data), categorical_columns=[],
                        seed=17, folds=3, max_fits=18, max_calls=1)
        for mode in ('pool', 'proposal'):
            captured = []
            for suffix in ('without_feedback', 'with_feedback'):
                client = Client()
                result = run_variant(data.data, data.target,
                                     variant=mode + '_' + suffix, client=client, **controls)
                captured.append(client.prompts[0])
                self.assertEqual(result['actual_calls'], 1)
                self.assertEqual(result['llm_call_audit'][0]['role'], 'pipeline_guidance')
            self.assertEqual(captured[0]['feedback'], [])
            self.assertEqual(len(captured[1]['feedback']), 5)
            captured[0].pop('feedback')
            captured[1].pop('feedback')
            self.assertEqual(captured[0], captured[1])


if __name__ == '__main__':
    unittest.main()
