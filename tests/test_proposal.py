"""Pengujian deterministik untuk analisis utama dan skenario UNSW."""
from pathlib import Path
from unittest.mock import patch
import contextlib
import importlib
import io
import json
import sys
import tempfile
import unittest

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))
runner = importlib.import_module(ROOT.name + ".run_pilot")
sa = importlib.import_module(ROOT.name + ".stats_analysis")
analysis = importlib.import_module(ROOT.name + ".scenario_analysis")


def fixture():
    return pd.DataFrame([
        dict(dataset="UNSW-NB15", seed=s, variant=f"V{v}", mask="010",
             fitness=[.5, .25 if s >= 1005 else .75, .5, .625][v],
             macro_f1=[.5, .625, .5, .25][v])
        for s in range(1000, 1030) for v in range(4)
    ])


class ProposalTests(unittest.TestCase):
    def setUp(self):
        self.frames = {k: fixture() for k in analysis.SCENARIOS}

    def test_directions(self):
        cases = [([1, 2, 3], "consistent_positive"), ([-1, -1, -1], "consistent_negative"),
                 ([0, 1, -1], "reversal"), ([0, 0, 0], "all_zero"),
                 ([0, 0, 1e-11], "partial_positive"), ([-1, 0, -1], "partial_negative")]
        for values, label in cases:
            self.assertEqual(analysis.classify_direction(values), label)

    def test_main_outputs(self):
        args = runner.parse_args(["--profile", "main", "--dataset", "unsw"])
        f = self.frames["test_dedup"]
        f.loc[f.variant == "V1", "macro_f1"] = .375
        self.frames["test_dedup"] = f.iloc[::-1]
        with tempfile.TemporaryDirectory() as td:
            runner.save_proposal_analysis("unsw", self.frames, args, td)
            folder = Path(td)
            audit = json.loads((folder / "scenario_validation.json").read_text())
            self.assertEqual(audit["rows_per_scenario"], 120)
            e = pd.read_csv(folder / "scenario_consistency.csv")
            self.assertEqual(list(e.test_pp), [12.5, -25])
            self.assertEqual(list(e.direction), ["reversal", "consistent_negative"])
            self.assertEqual((e.min_pp[0], e.max_pp[0]), (-12.5, 12.5))
            ranks = pd.read_csv(folder / "scenario_rankings.csv")
            self.assertEqual(len(ranks), 12)
            self.assertEqual(list(ranks["rank"][:4]), [2, 1, 2, 4])
            s = pd.read_csv(folder / "seed_sensitivity.csv")
            self.assertEqual(list(s.mean_25), [.25, -.125, -.375])
            self.assertAlmostEqual(s.mean_30[0], 1 / 6)
            self.assertAlmostEqual(s.change_25_minus_30[2], -1 / 12)

    def test_cic_only_gets_seed_report(self):
        args = runner.parse_args(["--profile", "main", "--dataset", "unsw"])
        with tempfile.TemporaryDirectory() as td:
            runner.save_proposal_analysis("cicids", {"test": fixture().assign(dataset="CIC-IDS2017")}, args, td)
            self.assertEqual([p.name for p in Path(td).iterdir()], ["seed_sensitivity.csv"])

    def test_reject_bad_matches(self):
        f = fixture()
        for bad in [f.iloc[4:], f.iloc[1:], pd.concat([f, f.iloc[:1]]),
                    f.assign(dataset="other"), f.assign(mask="011"), f.assign(mask="000"),
                    f.assign(fitness=.33), f.assign(macro_f1=1.1), f.assign(macro_f1=float("nan"))]:
            with self.assertRaises(ValueError):
                analysis.scenario_analysis(dict(self.frames, test_dedup=bad))
        with self.assertRaises(ValueError):
            analysis.scenario_analysis({"test": f})
        with self.assertRaises(ValueError):
            analysis.seed_sensitivity(f.iloc[4:])

    def test_h3_requires_reason(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            runner.parse_args(["--profile", "custom", "--interaction-test", "descriptive"])
        with self.assertRaises(ValueError):
            sa.ablation_contrasts(fixture(), "fitness", False, interaction_test="descriptive")

    def test_descriptive_h3_skips_permutation_and_preserves_holm(self):
        with patch.object(sa, "signflip_perm_p", side_effect=AssertionError):
            df = sa.ablation_contrasts(fixture(), "fitness", False, n_boot=100,
                                       interaction_test="descriptive", interaction_test_reason="asimetris")
        self.assertEqual(df.test_status[2], "not_tested")
        self.assertEqual(df.primary_test_reason[2], "asimetris")
        self.assertTrue(pd.isna(df.p_primary[2]) and pd.isna(df.p_holm[2]))
        self.assertEqual(list(df.p_holm[:2]), sa.holm([*df.p_primary[:2], 1])[:2])
        self.assertAlmostEqual(df["mean"][2], -.125 - 1 / 6)
