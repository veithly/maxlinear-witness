"""Deterministic and independent oracle tests for the public API."""
from itertools import product
from random import Random
import unittest

from maxlinear_witness import ColumnPruning, MaxLinearModel


def oracle(mass, families, penalties, weights):
    """Plain enumeration, independent from the implementation."""
    products = [mass[c] * weights[c] for c in range(len(mass))]
    worst = []
    charged = 0
    for f in range(len(families)):
        values = [sum(row[c] * weights[c] for c in range(len(weights)))
                  for row in families[f]]
        biggest = max(values + [0])
        worst.append(biggest)
        charged += penalties[f] * biggest
    active = tuple(
        c for c in range(len(mass))
        if mass[c] != 0 or any(
            penalties[f] != 0 and row[c] != 0
            for f in range(len(families)) for row in families[f]))
    return sum(products), tuple(worst), charged, sum(products) - charged, active


class MaxLinearWitnessTests(unittest.TestCase):
    def compare(self, mass, families, penalties, weights, model=None, prune=None):
        if model is None:
            model = MaxLinearModel(mass, families, penalties)
        if prune is None:
            prune = model.prune_columns()
        want_mass, maxima, loss, score, active = oracle(mass, families, penalties, weights)
        e = model.evaluate(weights)
        self.assertEqual((e.mass_term, e.family_maxima, e.weighted_penalty, e.score),
                         (want_mass, maxima, loss, score))
        self.assertEqual(e.sign, (-1 if score < 0 else 1 if score > 0 else 0))
        self.assertEqual(e.strictly_positive, score > 0)
        self.assertEqual(model.active_columns, active)
        self.assertEqual(prune.columns, active)
        w = prune.compress(weights)
        self.assertEqual(w, tuple(weights[i] for i in active))
        self.assertEqual(prune.model.score(w), score)
        self.assertEqual(prune.compress(prune.expand(w, fill=17)), w)
        self.assertEqual(model.score(prune.expand(w, fill=17)), score)
        for i in prune.omitted_columns:
            self.assertEqual(prune.expand(w)[i], 0)

    def test_exact_signs(self):
        model = MaxLinearModel((1, 1), [[(2, 0)]], [1])
        cases = [((1, 2), 1), ((2, 2), 0), ((3, 2), -1)]
        for w, want in cases:
            self.assertEqual(model.score(w), want)
            self.assertEqual(model.is_strictly_positive(w), want > 0)
        self.assertEqual(model.evaluate((3, 2)).weighted_penalty, 6)

    def test_active_semantics_and_unpenalized_maximum(self):
        model = MaxLinearModel([3, 0, 0, 0],
                               [[[0, 2, 0, 0]], [[1, 0, 5, 7]]],
                               [4, 0])
        prune = model.prune_columns()
        self.assertEqual(prune.columns, (0, 1))
        self.assertEqual(prune.omitted_columns, (2, 3))
        original = model.evaluate([3, 1, 2, 8])
        reduced = prune.model.evaluate(prune.compress([3, 1, 2, 8]))
        self.assertEqual(original.score, reduced.score)
        self.assertNotEqual(original.family_maxima[1], reduced.family_maxima[1])
        self.assertEqual(prune.expand((3, 1)), (3, 1, 0, 0))
        self.assertEqual(prune.expand((3, 1), fill=5), (3, 1, 5, 5))

    def test_empty_instances(self):
        self.compare((), ((), ((),)), (17, 49), ())
        self.compare((0, 0), (), (), (7, 8))
        model = MaxLinearModel([0], [[(3,)]], [0])
        self.assertFalse(model.is_strictly_positive([100]))
        self.assertEqual(model.prune_columns().model.dimension, 0)

    def test_huge_integer_and_homogeneity(self):
        n = 10 ** 83
        model = MaxLinearModel([n + 1, 1], [[(n, 1)]], [1])
        self.assertEqual(model.score([7, n * n]), 7)
        self.assertEqual(model.score([7 * n, n ** 3]), 7 * n)
        self.assertEqual(model.evaluate([0, 0]).sign, 0)
        negative = MaxLinearModel([n], [[(n + 1,)]], [1])
        self.assertEqual(negative.score([n]), -n)

    def test_model_validation_and_generators(self):
        bad = [
            ((True,), (), ()), ((-1,), (), ()), ((1.0,), (), ()),
            ((1,), [[(1, 2)]], [0]), ((1,), [[(-1,)]], [0]),
            ((1,), [[[1]]], [-1]), ((1,), [[[1]]], []),
            ((1,), [3], [1]), ((1,), [[3]], [1]), ((1,), "abc", []),
            (b"1", [], []), ((1,), [], [1]), ((1,), [], b""),
        ]
        for m, f, p in bad:
            with self.subTest(m=m, f=f, p=p), self.assertRaises(ValueError):
                MaxLinearModel(m, f, p)
        model = MaxLinearModel(iter([2, 0]),
                               iter([iter([iter([1, 0])])]), iter([1]))
        self.assertEqual(model.score(iter([4, 100])), 4)
        prune = model.prune_columns()
        for w in ([1], [1, True], [1, -1], [1, 3.0], "xy"):
            with self.subTest(w=w), self.assertRaises(ValueError):
                model.evaluate(w)
        with self.assertRaises(ValueError):
            prune.compress([1])
        with self.assertRaises(ValueError):
            prune.expand([1, 2])
        with self.assertRaises(ValueError):
            prune.expand([1], fill=-1)
        with self.assertRaises(ValueError):
            ColumnPruning(prune.model, 2, (2,))

    def test_exhaustive_cubes_through_two_columns(self):
        for n in range(3):
            vectors = list(product((0, 1), repeat=n))
            banks = [tuple(v for i, v in enumerate(vectors) if mask >> i & 1)
                     for mask in range(1 << len(vectors))]
            for m, x, y, p, q in product(vectors, banks, banks, (0, 1), (0, 1)):
                banks2 = (x, y)
                penalties = (p, q)
                model = MaxLinearModel(m, banks2, penalties)
                pruned = model.prune_columns()
                for w in vectors:
                    self.compare(m, banks2, penalties, w, model, pruned)

    def test_seeded_random_wider_cases(self):
        rnd = Random(624271)
        for _ in range(600):
            n = rnd.randrange(0, 8)
            f = rnd.randrange(0, 7)
            make_row = lambda: tuple(rnd.choice((0, 0, 1, 3, 10 ** 6))
                                     for c in range(n))
            mass = make_row()
            banks = tuple(tuple(make_row() for k in range(rnd.randrange(6)))
                          for j in range(f))
            penalty = tuple(rnd.randrange(4) for j in range(f))
            weights = make_row()
            self.compare(mass, banks, penalty, weights)


if __name__ == "__main__":
    unittest.main()
