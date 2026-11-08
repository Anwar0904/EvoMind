import copy
import itertools
import json
import random
import unittest
from jsonschema import Draft202012Validator
from backend.evolution import discovery_v2_1 as d
from backend.evaluation import readiness_probe_v2_1 as p
from backend.evolution.guidance_request_v2_1 import request_candidate


class ProposalSchemaTests(unittest.TestCase):
    def test_exact_coverage_and_disjoint_branches(self):
        grid = d.search_space()
        rng = random.Random(41)
        for count in (0, 5, 20, 100, len(grid) - 1):
            known = {d.digest(s) for s in rng.sample(grid, count)}
            schema = d.proposal_response_schema(grid, known)
            Draft202012Validator.check_schema(schema)
            expanded = []
            for branch in schema['oneOf']:
                keys = list(branch['properties'])
                for values in itertools.product(*[
                    branch['properties'][key]['enum'] for key in keys
                ]):
                    expanded.append(d.digest(dict(zip(keys, values))))
            self.assertEqual(len(expanded), len(set(expanded)))
            self.assertEqual(set(expanded), {d.digest(s) for s in grid} - known)

    def test_saved_failure_excluded_and_fixture_fits_limit(self):
        fixture = p._fixture('proposal')
        validator = Draft202012Validator(fixture['schema'])
        rejected = '5fef45c6d88156ec15fd2a3ae6fc118dc2b19aa549bdfb3e9bc7058229e64abe'
        self.assertIn(rejected, fixture['known'])
        for spec in fixture['payload']['excluded_configurations']:
            self.assertFalse(validator.is_valid(spec))
        for spec in fixture['options'].values():
            self.assertTrue(validator.is_valid(spec))
        size = len(d.encode({'prompt': d.encode(fixture['payload']),
                             'schema': fixture['schema']}).encode())
        self.assertLessEqual(size, 24000)

    def test_deterministic_independent_and_invalid_inputs(self):
        grid = d.search_space()
        before = copy.deepcopy(grid)
        known = {d.digest(s) for s in grid[:7]}
        schema = d.proposal_response_schema(grid, known)
        self.assertEqual(schema, d.proposal_response_schema(list(reversed(grid)), known))
        schema['oneOf'][0]['properties']['parameters']['enum'][0].clear()
        self.assertEqual(grid, before)
        for bad_grid, bad_known in ((grid, {'unknown'}), (grid + [grid[0]], set()),
                                   (grid, {d.digest(s) for s in grid}), ([], set())):
            with self.assertRaises(ValueError):
                d.proposal_response_schema(bad_grid, bad_known)

    def test_invalid_shapes_and_parameters_rejected(self):
        fixture = p._fixture('proposal')
        validator = Draft202012Validator(fixture['schema'])
        spec = copy.deepcopy(next(iter(fixture['options'].values())))
        for bad in (dict(spec, surprise=True), dict(spec, model='unknown'),
                    dict(spec, parameters={'invalid': 1}),
                    {k: v for k, v in spec.items() if k != 'features'}):
            self.assertFalse(validator.is_valid(bad))

    def test_provider_ignoring_schema_still_rejected_without_retry(self):
        fixture = p._fixture('proposal')
        class Client:
            calls = 0
            def generate(self, prompt, **kwargs):
                self.calls += 1
                return json.dumps(fixture['payload']['excluded_configurations'][0])
        client = Client()
        proposed, decision = request_candidate(
            client, fixture['payload'], fixture['schema'], fixture['options'],
            set(fixture['known']), fixture['grid'], mode='proposal',
            timeout_seconds=1, max_request_bytes=24000)
        self.assertIsNone(proposed)
        self.assertEqual(client.calls, 1)
        self.assertEqual(decision['reason'], 'repeated_configuration')


if __name__ == '__main__':
    unittest.main()
