import copy
import itertools
import random
import unittest

from backend.evolution import population_v2_1 as p


class ParameterOrderTests(unittest.TestCase):
    def setUp(self):
        self.grid = [
            dict(
                model="random_forest", imputer="mean",
                scaler="none", features="all",
                parameters=dict(
                    max_depth=d, min_samples_leaf=l, max_features=f
                ),
            )
            for d, l, f in itertools.product(
                (5, 15), (1, 3), ("sqrt", .8)
            )
        ]
        self.parents = [
            dict(
                pipeline=copy.deepcopy(s),
                candidate_id=p._id(s),
                mean_f1=.8, errors=[], converged=True,
            )
            for s in (self.grid[0], self.grid[-1])
        ]
        self.reordered = copy.deepcopy(self.parents)
        for record in self.reordered:
            params = record["pipeline"]["parameters"]
            record["pipeline"]["parameters"] = dict(
                reversed(list(params.items()))
            )

    def test_crossover_is_independent_of_parameter_order(self):
        before = copy.deepcopy(self.parents)
        for seed in range(100):
            with self.subTest(seed=seed):
                self.assertEqual(
                    p._cross(*self.parents, random.Random(seed)),
                    p._cross(*self.reordered, random.Random(seed)),
                )
        self.assertEqual(self.parents, before)

    def test_offspring_and_rng_state_are_independent_of_order(self):
        known = {r["candidate_id"] for r in self.parents}
        for seed in range(100):
            left = random.Random(seed)
            right = random.Random(seed)
            a = p.choose_offspring(
                self.parents, self.grid, known, left
            )
            b = p.choose_offspring(
                self.reordered, self.grid, known, right
            )
            self.assertEqual(a, b)
            self.assertEqual(left.getstate(), right.getstate())
            self.assertNotIn(p._id(a["pipeline"]), known)


if __name__ == "__main__":
    unittest.main()
