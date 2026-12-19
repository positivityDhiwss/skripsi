"""Validasi profil dan alur hasil: data sintetis, tanpa eksperimen NIDS."""
import contextlib
import importlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE.parent))
runner = importlib.import_module(PACKAGE.name + ".run_pilot")
data = importlib.import_module(PACKAGE.name + ".data")


class ProfileTests(unittest.TestCase):
    def reject(self, argv):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            runner.parse_args(argv)

    def test_profile_is_explicit_and_main_cannot_use_implicit_pilot_data(self):
        self.reject([])
        self.reject(["--seeds", "30"])
        self.reject(["--profile", "main"])
        self.reject(["--profile", "main", "--cicids", "dev.csv", "--cicids-test", "test.csv"])

    def test_main_has_locked_settings_and_distinct_inputs(self):
        self.reject(["--profile", "main", "--dataset", "unsw", "--seed-base", "999"])
        a = runner.parse_args(["--profile", "main", "--cicids", "dev.csv", "--cicids-test",
                               "test.csv", "--cicids-manifest", "manifest.json"])
        self.assertEqual((a.seeds, a.budget, a.final_train_size, a.hoa_mode, a.lf_scale),
                         (30, 1500, 20000, "matlab", 0.05))
        self.reject(["--profile", "main", "--dataset", "unsw", "--seeds", "5"])
        self.reject(["--profile", "main", "--dataset", "unsw", "--no-cache"])
        self.reject(["--profile", "main", "--dataset", "unsw", "--analysis-seed", "4"])

    def test_quick_and_pilot_have_distinct_profiles(self):
        quick = runner.parse_args(["--quick"])
        pilot = runner.parse_args(["--profile", "pilot"])
        self.assertEqual((quick.profile, quick.seeds, quick.budget), ("quick", 2, 300))
        self.assertEqual((pilot.seeds, pilot.budget, pilot.hoa_mode, pilot.lf_scale,
                          pilot.no_dedup_unsw), (5, 600, "text", 1.0, True))
        self.reject(["--profile", "main", "--quick"])

    def test_sign_test_requires_reason_and_custom_validates_inputs(self):
        self.reject(["--profile", "custom", "--primary-test", "sign"])
        a = runner.parse_args(["--profile", "custom", "--primary-test", "sign",
                               "--primary-test-reason", "Aturan konservatif ditetapkan sebelum analisis."])
        self.assertEqual(a.primary_test, "sign")
        self.reject(["--profile", "custom", "--budget", "2", "--pop", "4"])
        self.reject(["--profile", "custom", "--lf-scale", "nan"])


def synthetic_bundle():
    rng = np.random.default_rng(7402)
    frame = pd.DataFrame(rng.normal(size=(160, 4)), columns=["a", "b", "c", "d"])
    frame["y"] = np.tile([0, 1], 80)
    return data.DatasetBundle("fixture", frame.iloc[:120].copy(), frame.iloc[120:].copy(),
                              ["a", "b", "c", "d"], [], {})


def small_args():
    return runner.parse_args(["--profile", "custom", "--seeds", "2", "--budget", "12",
                              "--pop", "4", "--search-size", "60", "--final-train-size", "60",
                              "--threads", "1", "--n-boot", "100", "--n-perm", "1000"])


class ExecutionTests(unittest.TestCase):
    def test_main_rejects_silent_reduction_of_training_sizes(self):
        args = runner.parse_args(["--profile", "main", "--dataset", "unsw"])
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaisesRegex(ValueError, "terlalu kecil"):
                runner.run_dataset("fixture", synthetic_bundle(), args, td)

    def test_small_complete_run_records_method_and_progress(self):
        with tempfile.TemporaryDirectory() as td, threadpool_limits(limits=1), \
                contextlib.redirect_stdout(io.StringIO()), patch.object(runner, "make_plots"):
            runs, contrasts = runner.run_dataset("fixture", synthetic_bundle(), small_args(), td)
            cfg = json.loads((Path(td) / "run_config.json").read_text())
            self.assertEqual(cfg["status"], "complete")
            self.assertEqual(cfg["completed_runs"], cfg["expected_runs"])
            self.assertEqual(len(runs), 8)
            self.assertEqual(set(runs["requests"]), {12})
            self.assertEqual(set(contrasts["n"]), {2})
            self.assertEqual(set(contrasts["holm_family_size"]), {3})
            self.assertIn("wilcoxon_conditional_exact", set(contrasts["primary_test"]))
            self.assertEqual(cfg["final_evaluation"], "fresh_fit_predict_per_run")
            self.assertEqual(cfg["analysis"]["bootstrap_seed"], 2026)
            self.assertIn("run_pilot.py", cfg["code"]["source_sha256"])
            self.assertEqual(len(pd.read_csv(Path(td) / "runs.partial.csv")), 8)
            self.assertEqual(len(list((Path(td) / "checkpoints").glob("*_convergence.csv"))), 8)
            self.assertEqual(len(list((Path(td) / "checkpoints").glob("*_diagnostics.csv"))), 8)

    def test_three_unsw_evaluations_share_each_search(self):
        fixture = synthetic_bundle()
        with tempfile.TemporaryDirectory() as td, threadpool_limits(limits=1), \
                contextlib.redirect_stdout(io.StringIO()), patch.object(runner, "make_plots"), \
                patch.object(runner, "run_variant", wraps=runner.run_variant) as search:
            folder = Path(td)
            tr = fixture.dev.rename(columns={"y": "label"})
            te = pd.concat([tr.iloc[:2], fixture.test.rename(columns={"y": "label"}),
                            fixture.test.iloc[:3].rename(columns={"y": "label"})])
            paths = [str(folder / n) for n in ("train.csv", "test.csv")]
            for frame, path in zip((tr, te), paths):
                frame.to_csv(path, index=False)
            out = folder / "results"
            bundle = data.load_unsw(*paths)
            args = small_args()
            args.interaction_test = "descriptive"
            args.interaction_test_reason = "asimetri"
            runs, _ = runner.run_dataset("unsw", bundle, args, str(out))
            self.assertEqual(len(pd.read_csv(out / "scenario_consistency.csv")), 2)
            self.assertFalse((out / "seed_sensitivity.csv").exists())
            for suffix in ("", "_test_dedup", "_test_no_overlap"):
                c = pd.read_csv(out / f"contrasts{suffix}.csv")
                omitted = c[c.test_status == "not_tested"]
                self.assertEqual(len(omitted), 4)
                self.assertTrue(omitted.p_holm.isna().all())
            self.assertEqual(search.call_count, 8)
            cfg = json.loads((out / "run_config.json").read_text())
            self.assertEqual(cfg["status"], "complete")
            self.assertEqual(cfg["dataset_info"]["feature_overlap_dev_test"]["n_overlap_rows_test"], 2)
            for key, count in [("test_dedup", 42), ("test_no_overlap", 43)]:
                self.assertEqual(cfg["actual_sizes"][key], count)
                for prefix in ("baseline", "runs", "summary_variants", "contrasts"):
                    self.assertTrue((out / f"{prefix}_{key}.csv").exists())
                df = pd.read_csv(out / f"runs_{key}.csv", dtype={"mask": str})
                self.assertTrue((df[["tn", "tp", "fn", "fp"]].sum(axis=1) == count).all())
                for col in ("seed", "variant", "mask", "requests"):
                    np.testing.assert_array_equal(df[col], runs[col])
                np.testing.assert_allclose(df["fitness"], runs["fitness"])
                self.assertEqual(len(pd.read_csv(out / f"runs_{key}.partial.csv")), 8)
                self.assertEqual(set(pd.read_csv(out / f"contrasts_{key}.csv")["role"]),
                                 {"pendukung (eksploratif)"})

    def test_interruption_keeps_first_completed_run_and_not_complete_status(self):
        original = runner.run_variant
        calls = 0
        def interrupted(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise RuntimeError("simulated interruption")
            return original(*args, **kwargs)
        with tempfile.TemporaryDirectory() as td, threadpool_limits(limits=1), \
                contextlib.redirect_stdout(io.StringIO()), patch.object(runner, "run_variant", interrupted):
            with self.assertRaisesRegex(RuntimeError, "simulated interruption"):
                runner.run_dataset("fixture", synthetic_bundle(), small_args(), td)
            cfg = json.loads((Path(td) / "run_config.json").read_text())
            self.assertEqual(cfg["status"], "running")
            self.assertEqual(cfg["completed_runs"], 1)
            self.assertEqual(len(pd.read_csv(Path(td) / "runs.partial.csv")), 1)
            self.assertFalse((Path(td) / "contrasts.csv").exists())

    def test_existing_results_are_not_overwritten(self):
        with tempfile.TemporaryDirectory() as td:
            sentinel = Path(td) / "existing.txt"
            sentinel.write_text("existing result")
            with self.assertRaises(FileExistsError):
                runner.run_dataset("fixture", synthetic_bundle(), small_args(), td)
            self.assertEqual(sentinel.read_text(), "existing result")


if __name__ == "__main__":
    unittest.main()
