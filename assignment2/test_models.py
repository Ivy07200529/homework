"""Numerical checks independent of MNIST; run: python -m unittest -v."""

import itertools
import unittest

import numpy as np

from naive_bayes import NaiveBayesClassifier
from bayes_net import (
    BayesNetClassifier, FEATURE_PARENTS, extract_features, shape_measurements,
)


class ModelTests(unittest.TestCase):
    def setUp(self):
        self.X = np.zeros((4, 784), dtype=np.uint8)
        self.X[1, 0] = 64
        self.X[2, 0] = 128
        self.X[3, 0] = 255
        self.y = np.array([0, 0, 1, 1])

    def test_naive_bayes_against_hand_counts(self):
        model = NaiveBayesClassifier().fit(self.X, self.y)
        # For class 0, pixel 0 has observed states 0,1. Add-one -> (2,2,1,1)/6.
        np.testing.assert_allclose(
            np.exp(model.pixel_log_probabilities_[0, 0]), [2/6, 2/6, 1/6, 1/6]
        )
        scores = model.predict_log_joint(self.X[:1])[0]
        expected = np.log(3/14) + np.log(2/6) + 783*np.log(3/6)
        self.assertAlmostEqual(scores[0], expected)
        # An unseen class receives a smoothed prior and uniform pixel distributions.
        self.assertAlmostEqual(scores[9], np.log(1/14) + 784*np.log(1/4))

    def test_discretization_boundaries(self):
        X = np.zeros((1, 784))
        X[0, :8] = [0, 63, 64, 127, 128, 191, 192, 255]
        np.testing.assert_array_equal(NaiveBayesClassifier._discretize(X)[0, :8], [0,0,1,1,2,2,3,3])

    def test_geometric_features_on_known_shapes(self):
        images = np.zeros((3, 28, 28), dtype=np.uint8)
        images[1, 2:26, 2:26] = 255  # Filled square.
        images[2, 2:26, 13:15] = 255  # Thin vertical stroke.
        values = shape_measurements(images.reshape(3, 784))
        np.testing.assert_array_equal(values[0, :6], np.zeros(6))
        np.testing.assert_array_equal(values[1, :6], np.ones(6))
        np.testing.assert_allclose(values[1, 6:9], [1, 0, 0])
        self.assertAlmostEqual(values[2, 6], 2/24)
        features = extract_features(images.reshape(3, 784))
        np.testing.assert_array_equal(features[1, :7], np.full(7, 4))
        self.assertEqual(features[2, 6], 0)
        np.testing.assert_array_equal(features[0, 7:], np.zeros(5))

    def test_features_independent_of_batch_and_translation(self):
        images = np.zeros((2, 28, 28), dtype=np.uint8)
        images[0, 2:16, 3:5] = 255
        images[0, 14:16, 3:12] = 255
        images[1, 7:21, 9:11] = 255
        images[1, 19:21, 9:18] = 255
        X = images.reshape(2, 784)
        together = extract_features(X)
        np.testing.assert_array_equal(together[0], together[1])
        np.testing.assert_array_equal(together[:1], extract_features(X[:1]))
        original = X.copy()
        BayesNetClassifier().fit(X, [0, 1])
        np.testing.assert_array_equal(X, original)
        np.testing.assert_array_equal(together, extract_features(X))

    def test_network_constraints(self):
        self.assertEqual(len(FEATURE_PARENTS), 12)
        self.assertGreaterEqual(sum(p is not None for p in FEATURE_PARENTS), 2)
        for i, parent in enumerate(FEATURE_PARENTS):
            if parent is not None:
                self.assertLess(parent, i)  # Topological order proves acyclicity.
                self.assertGreaterEqual(parent, 0)

    def test_cpt_parent_specific_denominators_and_exact_scores(self):
        F = np.zeros((4, 12), dtype=int)
        F[:, 0] = [0, 0, 1, 1]
        F[:, 2] = [1, 1, 2, 3]
        model = BayesNetClassifier()._fit_features(F, np.zeros(4, dtype=int))
        np.testing.assert_allclose(np.exp(model.log_cpts_[2][0, 0]), [1/7,3/7,1/7,1/7,1/7])
        np.testing.assert_allclose(np.exp(model.log_cpts_[2][0, 1]), [1/7,1/7,2/7,2/7,1/7])
        np.testing.assert_allclose(np.exp(model.log_cpts_[2][0, 4]), np.full(5, 1/5))
        for table in model.log_cpts_:
            np.testing.assert_allclose(np.exp(table).sum(axis=-1), 1)
            self.assertTrue(np.isfinite(table).all())
        # Independently multiply actual tables to verify the vectorized log lookup.
        vectorized = model.log_factors_from_features(F[:1]).sum(axis=2)[0]
        for digit in range(10):
            probability = np.exp(model.class_log_prior_[digit])
            for i, parent in enumerate(FEATURE_PARENTS):
                index = (digit, F[0, i]) if parent is None else (digit, F[0, parent], F[0, i])
                probability *= np.exp(model.log_cpts_[i][index])
            self.assertAlmostEqual(vectorized[digit], np.log(probability))

    def test_markov_chain_normalization_and_conditional_independence(self):
        rng = np.random.default_rng(5)
        F = rng.integers(0, 5, (300, 12))
        model = BayesNetClassifier()._fit_features(F, rng.integers(0, 10, 300))
        for digit in range(10):
            joint = np.zeros((5, 5, 5))
            for left, center, right in itertools.product(range(5), repeat=3):
                joint[left, center, right] = np.exp(
                    model.log_cpts_[0][digit, left]
                    + model.log_cpts_[2][digit, left, center]
                    + model.log_cpts_[4][digit, center, right]
                )
            self.assertAlmostEqual(joint.sum(), 1.0)
            # P(right | left,center,Y) = P(right | center,Y), for all states.
            conditional = joint / joint.sum(axis=2, keepdims=True)
            for left in range(5):
                np.testing.assert_allclose(conditional[left], np.exp(model.log_cpts_[4][digit]))

    def test_protocol_probabilities_and_explanations(self):
        for cls in (NaiveBayesClassifier, BayesNetClassifier):
            model = cls()
            self.assertIs(model.fit(self.X, self.y), model)
            self.assertEqual(model.predict(self.X).shape, (4,))
            np.testing.assert_allclose(model.predict_proba(self.X).sum(axis=1), 1)
            self.assertEqual(model.predict(self.X[:0]).shape, (0,))
            self.assertEqual(model.predict_proba(self.X[:0]).shape, (0, 10))
        model = BayesNetClassifier().fit(self.X, self.y)
        explanation = model.explain(self.X)
        np.testing.assert_allclose(explanation["log_factors"].sum(axis=2), model.predict_log_joint(self.X))

    def test_dependency_learns_information_absent_from_marginals(self):
        # XOR: the separate feature marginals are identical in both classes.
        # Only a conditional dependency can separate these observations.
        from main import IndependentFeatureNaiveBayesClassifier
        F = np.zeros((400, 12), dtype=int)
        F[:, [0, 2]] = np.tile([[0, 0], [0, 1], [1, 0], [1, 1]], (100, 1))
        y = (F[:, 0] != F[:, 2]).astype(int)
        bn = BayesNetClassifier()._fit_features(F, y)
        independent = IndependentFeatureNaiveBayesClassifier()._fit_features(F, y)
        bn_predictions = bn.log_factors_from_features(F).sum(axis=2).argmax(axis=1)
        nb_predictions = independent.log_factors_from_features(F).sum(axis=2).argmax(axis=1)
        np.testing.assert_array_equal(bn_predictions, y)
        self.assertAlmostEqual(np.mean(nb_predictions == y), 0.5)

    def test_metrics_against_hand_computed_confusion(self):
        from main import classification_metrics, stratified_split
        # True 0: 1 correct, 1 wrong; true 1: 2 correct. Other classes absent.
        metrics = classification_metrics(np.array([0, 0, 1, 1]), np.array([0, 1, 1, 1]))
        self.assertEqual(metrics["accuracy"], 3/4)
        self.assertAlmostEqual(metrics["macro_precision"], (1 + 2/3)/10)
        self.assertAlmostEqual(metrics["macro_recall"], (.5 + 1)/10)
        self.assertAlmostEqual(metrics["macro_f1"], (2/3 + .8)/10)
        y = np.repeat(np.arange(10), 20)
        train, validation = stratified_split(y)
        self.assertEqual(len(np.intersect1d(train, validation)), 0)
        np.testing.assert_array_equal(np.sort(np.r_[train, validation]), np.arange(200))
        np.testing.assert_array_equal(np.bincount(y[validation]), np.full(10, 2))

    def test_invalid_data_and_unfitted_models(self):
        for cls in (NaiveBayesClassifier, BayesNetClassifier):
            for alpha in (0, -1, np.nan, np.inf):
                with self.assertRaises(ValueError):
                    cls(alpha)
            with self.assertRaises(RuntimeError):
                cls().predict(self.X)
            for X in (np.zeros((2, 28, 28)), np.full((2, 784), -1), np.full((2, 784), np.nan)):
                with self.assertRaises(ValueError):
                    cls().fit(X, [0, 1])
            for labels in ([0, 1, 2], [0, 1, 2, 10], [0, 0, 1, 1.5]):
                with self.assertRaises(ValueError):
                    cls().fit(self.X, labels)
            with self.assertRaises(ValueError):
                cls().fit(self.X[:0], self.y[:0])


if __name__ == "__main__":
    unittest.main()
