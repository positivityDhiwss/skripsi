"""Pengaman regresi untuk temuan audit statistik 10 Desember 2026."""
import itertools
import unittest

import numpy as np
import pandas as pd
from scipy import stats

import stats_analysis as sa


def example_runs():
    rows = []
    differences = [1, -7, -6, 7, -2]
    for seed, delta in enumerate(differences):
        for variant, value in zip(sa.VARIANTS, (10, 11 + seed, 20, 20 + delta)):
            rows.append({"dataset": "fixture", "seed": seed, "variant": variant,
                         "score": float(value)})
    return pd.DataFrame(rows)


def enumerated_signed_rank(d):
    """Oracle uji: pencacahan tanda langsung, terpisah dari algoritma DP."""
    d = np.asarray(d, dtype=float)
    d = d[d != 0]
    if len(d) == 0:
        return 1.0
    ranks = stats.rankdata(abs(d), method="average")
    observed = abs(np.sum(np.sign(d) * ranks))
    extreme = 0
    for signs in itertools.product((-1, 1), repeat=len(d)):
        extreme += abs(np.dot(signs, ranks)) >= observed
    return extreme / 2 ** len(d)


class ExactSignedRankTests(unittest.TestCase):
    def test_pilot_ties_match_conditional_enumeration(self):
        d = np.array([1, -7, -6, 7, -2])
        self.assertEqual(sa.wilcoxon_p(d), 22 / 32)
        self.assertEqual(sa.wilcoxon_p(d), enumerated_signed_rank(d))

    def test_varied_ties_and_zeros_against_independent_oracle(self):
        rng = np.random.default_rng(2306)
        for size in (1, 2, 5, 9):
            for _ in range(8):
                d = rng.integers(-4, 5, size=size)
                with self.subTest(d=d.tolist()):
                    self.assertEqual(sa.wilcoxon_p(d), enumerated_signed_rank(d))
                    self.assertEqual(sa.wilcoxon_p(d), sa.wilcoxon_p(-d))

    def test_without_ties_agrees_with_scipy_exact(self):
        d = np.array([1, -2, 3, -4, 5, 6, 7, -8])
        expected = stats.wilcoxon(d, method="exact").pvalue
        self.assertEqual(sa.wilcoxon_p(d), expected)

    def test_30_pairs_and_large_integer_counts(self):
        for size in (30, 65):
            # Satu arah: hanya dua konfigurasi ekstrem di antara 2**n tanda.
            d = np.ones(size)
            self.assertEqual(sa.wilcoxon_p(d), 2 / 2 ** size)

    def test_all_zero_is_no_observed_difference_not_zero_effect(self):
        d = np.zeros(5)
        self.assertEqual(sa.wilcoxon_p(d), 1.0)
        self.assertEqual(sa.sign_test_p(d), 1.0)
        self.assertTrue(np.isnan(sa.rank_biserial(d)))

    def test_invalid_diff_is_rejected(self):
        for d in ([], [np.nan], [1, np.inf], [[1, 2]]):
            for fn in (sa.wilcoxon_p, sa.sign_test_p, sa.rank_biserial,
                       sa.bootstrap_ci, sa.signflip_perm_p):
                with self.subTest(d=d, fn=fn.__name__), self.assertRaises(ValueError):
                    fn(d)


class PairedAnalysisTests(unittest.TestCase):
    def test_primary_selection_and_holm_use_selected_test(self):
        output = sa.ablation_contrasts(
            example_runs(), "score", True, primary_test="sign",
            primary_test_reason="Simetri tidak layak diasumsikan menurut protokol.",
            expected_seeds=list(range(5)))
        self.assertEqual(output.loc[0, "primary_test"], "sign_exact")
        self.assertEqual(output.loc[1, "p_primary"], output.loc[1, "p_sign"])
        self.assertNotEqual(output.loc[1, "p_sign"], output.loc[1, "p_wilcoxon"])
        np.testing.assert_allclose(output["p_holm"], sa.holm(output["p_primary"].tolist()))
        self.assertEqual(output.loc[2, "primary_test"], "signflip_exact")
        self.assertEqual(output.loc[2, "signflip_replicates"], 32)

    def test_fallback_requires_reason(self):
        with self.assertRaisesRegex(ValueError, "Alasan"):
            sa.ablation_contrasts(example_runs(), "score", True, primary_test="sign")

    def test_pilot_bootstrap_is_unchanged_and_seed_reset_per_contrast(self):
        output = sa.ablation_contrasts(example_runs(), "score", True)
        d1 = np.array([1., -7, -6, 7, -2])
        rng = np.random.default_rng(2026)
        indices = rng.integers(0, 5, size=(10_000, 5))
        bounds = np.quantile(d1[indices].mean(axis=1), [.025, .975])
        np.testing.assert_allclose(output.loc[1, ["ci95_low", "ci95_high"]].to_numpy(float), bounds)
        self.assertTrue((output["bootstrap_seed"] == 2026).all())
        self.assertTrue((output["bootstrap_replicates"] == 10000).all())
        self.assertEqual(output.loc[1, "p_primary"], .6875)

    def test_allzero_metadata(self):
        runs = example_runs()
        runs["score"] = 0.0
        out = sa.ablation_contrasts(runs, "score", True, n_boot=100)
        self.assertTrue(out["rank_biserial"].isna().all())
        self.assertTrue((out["rank_biserial_status"] == "undefined_all_zero").all())
        self.assertTrue((out["n_nonzero"] == 0).all())
        self.assertTrue((out["p_primary"] == 1).all())

    def test_duplicate_or_missing_pairs_are_rejected(self):
        runs = example_runs()
        bad_inputs = [pd.concat([runs, runs.iloc[[0]]], ignore_index=True),
                      runs.iloc[1:], runs.loc[runs.variant != "V3"]]
        for bad in bad_inputs:
            with self.subTest(rows=len(bad)), self.assertRaises(ValueError):
                sa.ablation_contrasts(bad, "score", True, n_boot=10)

    def test_missing_whole_seed_requires_expected_list(self):
        runs = example_runs().query("seed != 4")
        with self.assertRaisesRegex(ValueError, "Seed aktual"):
            sa.ablation_contrasts(runs, "score", True, expected_seeds=list(range(5)), n_boot=10)

    def test_multiple_datasets_and_nonfinite_are_rejected(self):
        for column, value in (("dataset", "another"), ("score", np.nan),
                              ("score", np.inf), ("seed", 1.25), ("variant", "V9")):
            runs = example_runs()
            if column == "seed":
                runs["seed"] = runs["seed"].astype(float)
            runs.loc[0, column] = value
            with self.subTest(column=column, value=value), self.assertRaises(ValueError):
                sa.ablation_contrasts(runs, "score", True, n_boot=10)

    def test_holm_rejects_invalid_and_preserves_known_results(self):
        np.testing.assert_allclose(sa.holm([.01, .04, .03]), [.03, .06, .06])
        for bad in ([.01, np.nan, .2], [np.inf], [-.01], [1.1], []):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                sa.holm(bad)

    def test_signflip_mc_reproducibility_and_plus_one(self):
        d = np.arange(1., 31)
        p = sa.signflip_perm_p(d, n_perm=1000, seed=54321)
        self.assertEqual(p, 1 / 1001)
        self.assertEqual(p, sa.signflip_perm_p(d, n_perm=1000, seed=54321))


if __name__ == "__main__":
    unittest.main()
