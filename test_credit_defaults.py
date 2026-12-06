import unittest

import numpy as np
from scipy.stats import binom

from credit_defaults import (default_probability, simulate_defaults, theoretical_variance,
    theoretical_pmf, theoretical_tail, expected_loss, get_var, expected_shortfall,
    probability_interval, quantile_interval, joint_default_probability, total_defaults)


class CreditDefaultsTests(unittest.TestCase):
    def test_independent_probability(self):
        np.testing.assert_allclose(default_probability(np.array([-4, 0, 4]), 0), .02)

    def test_bad_economy_increases_default_probability(self):
        self.assertGreater(default_probability(-2, .2), default_probability(2, .2))

    def test_independent_distribution(self):
        np.testing.assert_allclose(theoretical_pmf(0), binom.pmf(np.arange(1001), 1000, .02))
        self.assertAlmostEqual(theoretical_variance(0), 19.6)

    def test_conditional_model_moments(self):
        for rho in (.05, .1, .2, .3, .5):
            pmf = theoretical_pmf(rho)
            k = np.arange(1001)
            self.assertAlmostEqual(pmf.sum(), 1, places=10)
            self.assertAlmostEqual(k @ pmf, 20, places=9)
            self.assertAlmostEqual((k - 20)**2 @ pmf, theoretical_variance(rho), places=7)
            self.assertGreater(joint_default_probability(rho), .02**2)

    def test_tail_integrals(self):
        for rho in (0, .05, .2, .5):
            pmf = theoretical_pmf(rho)
            for k in (50, 100):
                np.testing.assert_allclose(pmf[k:].sum(), theoretical_tail(k, rho), rtol=1e-7, atol=1e-13)

    def test_expected_loss(self):
        self.assertEqual(expected_loss(), 1_200_000)

    def test_discrete_shortfall(self):
        # 90% mass at zero, 8% at one and 2% at two.
        pmf = np.array([.90, .08, .02])
        self.assertEqual(get_var(pmf, .95), 1)
        self.assertAlmostEqual(expected_shortfall(pmf, .95), 1.4)
        self.assertAlmostEqual(expected_shortfall(pmf, .99), 2)

    def test_exact_interval_edges(self):
        low, high = probability_interval(0, 1000)
        self.assertEqual(low, 0)
        self.assertAlmostEqual(high, 1 - .025**(1/1000))
        self.assertEqual(probability_interval(1000, 1000)[1], 1)

    def test_simulation_seed_and_support(self):
        a = simulate_defaults(10000, .2, np.random.default_rng(3))
        b = simulate_defaults(10000, .2, np.random.default_rng(3))
        np.testing.assert_array_equal(a, b)
        self.assertTrue(np.all((a >= 0) & (a <= 1000)))
        self.assertAlmostEqual(total_defaults(a).sum(), 1)
        self.assertLess(abs(a.mean() - 20), 5 * np.sqrt(theoretical_variance(.2)/len(a)))

    def test_quantile_interval(self):
        pmf = np.array([0, 0, 1., 0])
        self.assertEqual(quantile_interval(pmf, .95, 1000), (2, 2))


if __name__ == '__main__':
    unittest.main()
