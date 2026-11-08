import copy
import json
import random
import unittest
from unittest.mock import patch

from sklearn.datasets import load_iris
from backend.evolution import discovery_v2 as d
from backend.evolution.population_v2 import select_population, choose_offspring
from backend.evaluation.research_variants_v2 import VARIANTS, run_variant


def record(spec, score=.5):
    return dict(candidate_id=d.digest(spec), pipeline=copy.deepcopy(spec), mean_f1=score,
                errors=[], converged=True, generation=0)


class PopulationTests(unittest.TestCase):
    def setUp(self):
        self.grid = d.search_space()
        data = load_iris(as_frame=True)
        self.X, self.y = data.data, data.target
        self.controls = dict(numeric_columns=list(self.X), categorical_columns=[],
                             seed=17, folds=3, max_fits=36, max_calls=1,
                             fit_timeout_seconds=1)

    def test_population_protects_families_and_remains_bounded(self):
        records = [record(s, .9) for s in self.grid[:20]]
        records += [record(next(s for s in self.grid if s['model'] == family), .1)
                    for family in ('random_forest', 'gradient_boosting', 'svm', 'knn')]
        selected = select_population(records, self.grid, size=10)
        self.assertEqual(len(selected), 10)
        self.assertEqual(len({r['pipeline']['model'] for r in selected}), 5)

    def test_ineligible_records_are_excluded_and_snapshots_independent(self):
        good, bad = record(self.grid[0]), record(self.grid[1], None)
        bad.update(errors=['FoldTimeout'], converged=False)
        records = [good, bad]
        before = copy.deepcopy(records)
        result = select_population(records, self.grid)
        self.assertEqual(len(result), 1)
        result[0]['pipeline']['scaler'] = 'changed'
        self.assertEqual(records, before)

    def test_forged_fitness_or_identity_is_rejected(self):
        for change in ({'candidate_id': 'fake'}, {'mean_f1': float('nan')},
                       {'converged': False}, {'errors': ['failure']}):
            with self.assertRaises(ValueError):
                select_population([record(self.grid[0]) | change], self.grid)

    def test_crossover_and_mutation_are_valid_novel_and_traceable(self):
        parents = [record(self.grid[0]), record(self.grid[143]), record(self.grid[287])]
        known = {r['candidate_id'] for r in parents}
        lookup = {r['candidate_id']: r['pipeline'] for r in parents}
        kinds = set()
        for seed in range(40):
            child = choose_offspring(parents, self.grid, known, random.Random(seed), tournament_size=1)
            spec = child['pipeline']
            self.assertIn(spec, self.grid)
            self.assertNotIn(d.digest(spec), known)
            kinds.add(child['operator'])
            donors = [lookup[p] for p in child['parent_ids']]
            if child['operator'] == 'mutation':
                base = donors[0]
                self.assertEqual(spec['model'], base['model'])
                changes = sum(spec[k] != base[k] for k in ('imputer', 'scaler', 'features'))
                changes += sum(spec['parameters'][k] != v for k, v in base['parameters'].items())
                self.assertEqual(changes, 1)
            elif child['operator'] == 'crossover':
                self.assertEqual(len(donors), 2)
                for key in ('imputer', 'scaler', 'features'):
                    self.assertIn(spec[key], [p[key] for p in donors])
                if donors[0]['model'] == donors[1]['model']:
                    for key, value in spec['parameters'].items():
                        self.assertIn(value, [p['parameters'][key] for p in donors])
                else:
                    self.assertTrue(any(spec['model'] == p['model'] and
                                        spec['parameters'] == p['parameters'] for p in donors))
        self.assertTrue({'crossover', 'mutation'} <= kinds)

    def test_exhaustion_and_parent_preconditions(self):
        self.assertIsNone(choose_offspring([], self.grid, {d.digest(s) for s in self.grid}, random.Random(1)))
        with self.assertRaises(ValueError):
            choose_offspring([record(self.grid[0])], self.grid, set(), random.Random(1))

    def test_fixed_seed_reproduces_offspring_without_mutating_inputs(self):
        parents = [record(self.grid[0]), record(self.grid[143])]
        known = {r['candidate_id'] for r in parents}
        before = copy.deepcopy(parents)
        a = choose_offspring(parents, self.grid, known, random.Random(23))
        b = choose_offspring(parents, self.grid, known, random.Random(23))
        self.assertEqual(a, b)
        a['pipeline']['scaler'] = 'changed'
        self.assertEqual(parents, before)

    def test_engine_lineage_population_and_budget(self):
        with patch('backend.evaluation.fold_worker_v2.evaluate_fold', return_value={
                'status': 'completed', 'score': .5, 'converged': True}):
            a = d.run(self.X, self.y, **self.controls)
            b = d.run(self.X, self.y, **self.controls)
        self.assertEqual(a, b)
        self.assertEqual(a['actual_fits'], 36)
        self.assertEqual(len(a['population_ids']), 10)
        seen = {}
        for r in a['records']:
            self.assertNotIn(r['candidate_id'], seen)
            for parent in r['parent_ids']:
                self.assertIn(parent, seen)
            generation = 1 + max(seen[p] for p in r['parent_ids']) if r['parent_ids'] else 0
            self.assertEqual(r['generation'], generation)
            seen[r['candidate_id']] = generation

    def test_six_arms_share_rules_warm_starts_and_fold_budgets(self):
        class Client:
            def generate(self, prompt, **kwargs):
                payload = json.loads(prompt)
                if 'candidates' in payload:
                    return json.dumps({'candidate_id': next(iter(payload['candidates']))})
                return json.dumps(next(s for s in d.search_space() if d.digest(s) not in payload['excluded_ids']))
        results = []
        with patch('backend.evaluation.fold_worker_v2.evaluate_fold', return_value={
                'status': 'completed', 'score': .5, 'converged': True}):
            for variant, (mode, _) in VARIANTS.items():
                results.append(run_variant(self.X, self.y, variant=variant,
                    client=Client() if mode in ('pool', 'proposal') else None,
                    **(self.controls | {'max_fits': 18})))
        for result in results:
            self.assertEqual(result['records'][:5], results[0]['records'][:5])
            self.assertEqual(result['fold_sha256'], results[0]['fold_sha256'])
            self.assertEqual(result['evolution_policy'], results[0]['evolution_policy'])
            self.assertEqual(result['actual_fits'], 18)
            if result['mode'] in ('pool', 'proposal', 'random'):
                self.assertEqual(result['records'][5]['parent_ids'], [])
                self.assertEqual(result['records'][5]['generation'], 0)

    def test_bad_population_controls_start_no_fold(self):
        with patch('backend.evaluation.fold_worker_v2.evaluate_fold', side_effect=AssertionError):
            for controls in ({'population_size': 4}, {'population_size': True},
                             {'tournament_size': 0}, {'tournament_size': 11}):
                with self.assertRaises(ValueError):
                    d.run(self.X, self.y, **(self.controls | controls))


if __name__ == '__main__':
    unittest.main()
