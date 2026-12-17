"""Regression checks for the audited data protocol (synthetic CSVs only)."""
import importlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE_ROOT.parent))
data = importlib.import_module(f"{PACKAGE_ROOT.name}.data")
builder = importlib.import_module(f"{PACKAGE_ROOT.name}.build_cicids_disjoint")
evaluation = importlib.import_module(f"{PACKAGE_ROOT.name}.evaluation")


class DataProtocolTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def fixture(self):
        raw_dir = self.root / "raw"
        raw_dir.mkdir(exist_ok=True)
        i = np.arange(400)
        frame = pd.DataFrame({
            "Destination Port": i,
            "Flow Bytes/s": np.where(i % 13 == 0, np.nan, i * 2.0),
            "Fwd Header Length.1": 1,
            "Label": np.where(i % 4 == 0, "Bot", "BENIGN"),
        })
        for part in range(8):
            frame.iloc[part * 50:(part + 1) * 50].to_csv(raw_dir / f"day_{part}.csv", index=False)
        pilot = self.root / "pilot.csv"
        frame.iloc[:10].to_csv(pilot, index=False)
        dev, test = self.root / "dev.csv", self.root / "test.csv"
        return raw_dir, pilot, dev, test

    def build_fixture(self):
        raw, pilot, dev, test = self.fixture()
        manifest = builder.build_partitions(str(raw), str(pilot), str(dev), str(test), 210, 90, 202601)
        path = self.root / "test_manifest.json"
        return raw, pilot, dev, test, path, manifest

    def test_missing_numeric_values_are_retained_and_hashes_normalized(self):
        frame = pd.DataFrame({"x": [1., 2., 3.], "rate": [np.inf, -np.inf, np.nan],
                              "Label": ["BENIGN", "Bot", "BENIGN"]})
        clean = builder._clean_frame(frame)
        self.assertEqual(len(clean), 3)
        self.assertTrue(clean["rate"].isna().all())
        left = pd.DataFrame({"x": [0, 1], "rate": [np.inf, np.nan]})
        right = pd.DataFrame({"x": [-0.0, 1.0], "rate": [np.nan, np.nan]})
        np.testing.assert_array_equal(data.feature_hashes(left, ["x", "rate"]),
                                      data.feature_hashes(right, ["x", "rate"]))
        p = self.root / "missing.csv"
        frame.to_csv(p, index=False)
        loaded, _, _ = data._clean_cicids_df(str(p))
        self.assertEqual(len(loaded), len(clean))
        self.assertTrue(loaded["rate"].isna().all())

    def test_group_sampling_preserves_conflicting_labels(self):
        # Each feature group contains a normal row and an attack row.
        frame = pd.DataFrame({"x": np.repeat(np.arange(100), 2),
                              "Label": np.tile(["BENIGN", "ATTACK"], 100)})
        hashes = data.feature_hashes(frame, ["x"])
        index = builder._sample_groups_stratified(frame, hashes, 100, 202601)
        chosen = frame.loc[index]
        self.assertEqual(len(chosen), 100)
        self.assertTrue(chosen.groupby("x").size().eq(2).all())
        np.testing.assert_array_equal(index, builder._sample_groups_stratified(frame, hashes, 100, 202601))
        dev, test, fold_id = builder._sgkf_main_split(chosen.reset_index(drop=True), ["x"], 202601)
        self.assertFalse(set(dev.x) & set(test.x))
        self.assertEqual(len(test), int((fold_id < 3).sum()))
        self.assertEqual(set(fold_id), set(range(10)))

    def test_builder_manifest_and_loader_agree(self):
        raw, pilot, dev, test, manifest_path, manifest = self.build_fixture()
        self.assertEqual(manifest["n_non_pilot_pool"], 390)
        self.assertEqual(manifest["selection"]["actual"]["rows"], 300)
        self.assertEqual(manifest["n_unused_non_pilot_rows"], 90)
        self.assertEqual(manifest["split"]["test_folds"], [0, 1, 2])
        self.assertEqual(len(manifest["raw_files"]), 8)
        self.assertTrue(all(len(x["sha256"]) == 64 for x in manifest["raw_files"]))
        self.assertTrue(all(v == 0 for v in manifest["verified_zero_hash_overlap"].values()))
        b = data.load_cicids(str(dev), test_csv=str(test), manifest_path=str(manifest_path))
        self.assertEqual(len(b.dev) + len(b.test), 300)
        self.assertEqual(b.info["partition_manifest"]["protocol"], "cicids2017_sgkf10_nonpilot_v1")
        self.assertEqual(set(manifest["versions"]), {"numpy", "pandas", "scipy", "scikit-learn"})
        assignment = pd.read_csv(self.root / manifest["split_assignment"]["path"])
        self.assertEqual(len(assignment), len(b.dev) + len(b.test))
        self.assertTrue((assignment.loc[assignment.partition == "test", "fold"] < 3).all())
        self.assertGreater(int(b.dev.isna().any(axis=1).sum() + b.test.isna().any(axis=1).sum()), 0)
        pilot_frame, feats, _ = data._clean_cicids_df(str(pilot))
        pilot_hash = set(data.feature_hashes(pilot_frame, feats))
        self.assertFalse(pilot_hash & set(data.feature_hashes(b.dev, feats)))
        self.assertFalse(pilot_hash & set(data.feature_hashes(b.test, feats)))

    def test_manifest_rejects_wrong_checksum_method_and_counts(self):
        _, _, dev, test, path, manifest = self.build_fixture()
        original = dev.read_bytes()
        dev.write_bytes(original + b"\n")
        with self.assertRaisesRegex(ValueError, "Checksum"):
            data.validate_cicids_manifest(str(path), str(dev), str(test))
        dev.write_bytes(original)
        manifest["split"]["method"] = "train_test_split"
        path.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "SGKF"):
            data.validate_cicids_manifest(str(path), str(dev), str(test))
        manifest["split"]["method"] = "StratifiedGroupKFold"
        manifest["main_dev"]["rows"] += 1
        path.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "Jumlah baris"):
            data.load_cicids(str(dev), test_csv=str(test), manifest_path=str(path))

    def test_builder_requires_eight_raw_files_and_sufficient_classes(self):
        raw, pilot, dev, test = self.fixture()
        (raw / "day_7.csv").unlink()
        with self.assertRaisesRegex(ValueError, "8 CSV"):
            builder.build_partitions(str(raw), str(pilot), str(dev), str(test), 210, 90)
        tiny = pd.DataFrame({"x": range(18), "Label": ["BENIGN"] * 9 + ["ATTACK"] * 9})
        with self.assertRaisesRegex(ValueError, "10 baris"):
            builder._sgkf_main_split(tiny, ["x"], 202601)

    def test_builder_does_not_overwrite_outputs_without_explicit_option(self):
        raw, pilot, dev, test, _, _ = self.build_fixture()
        before = dev.read_bytes()
        with self.assertRaisesRegex(FileExistsError, "sudah ada"):
            builder.build_partitions(str(raw), str(pilot), str(dev), str(test), 210, 90)
        self.assertEqual(before, dev.read_bytes())

    def test_float_csv_round_trip_keeps_feature_group_identity(self):
        x = np.array([0.12345678901234566, 1.0000000000000002, 1.2345678901234567e-19])
        frame = pd.DataFrame({"x": x, "Label": ["BENIGN", "Bot", "BENIGN"]})
        path = self.root / "round_trip.csv"
        frame.to_csv(path, index=False)
        loaded, _, _ = data._clean_cicids_df(str(path))
        np.testing.assert_array_equal(data.feature_hashes(frame, ["x"]),
                                      data.feature_hashes(loaded, ["x"]))

    def test_unsw_reports_overlap_without_removing_test_rows(self):
        tr = pd.DataFrame({"x": [1, 1, 2, 3], "proto": ["tcp"] * 4,
                           "attack_cat": ["unused"] * 4, "label": [0, 0, 1, 0]})
        te = pd.DataFrame({"x": [1, 1, 4], "proto": ["tcp"] * 3,
                           "attack_cat": ["unused"] * 3, "label": [1, 1, 0]})
        tr_path, te_path = self.root / "train.csv", self.root / "test.csv"
        tr.to_csv(tr_path, index=False)
        te.to_csv(te_path, index=False)
        b = data.load_unsw(str(tr_path), str(te_path))
        self.assertEqual((len(b.dev), len(b.test), len(b.test_dedup)), (3, 3, 2))
        overlap = b.info["feature_overlap_dev_test"]
        self.assertEqual(overlap["n_overlap_groups"], 1)
        self.assertEqual(overlap["n_overlap_rows_dev"], 1)
        self.assertEqual(overlap["n_overlap_rows_test"], 2)
        self.assertEqual(overlap["n_conflicting_label_overlap_groups"], 1)
        self.assertEqual(b.info["feature_overlap_dev_test_dedup"]["n_overlap_rows_test"], 1)

        self.assertEqual(b.test_no_overlap["x"].tolist(), [4])
        self.assertEqual(b.info["feature_overlap_dev_test_no_overlap"]["n_overlap_groups"], 0)

    def test_unsw_excludes_all_dev_vectors_without_deduplicating_survivors(self):
        tr = pd.DataFrame({"id": [1, 2, 3], "x": [0, 0, 2], "proto": ["tcp"] * 3,
                           "attack_cat": ["A", "B", "C"], "label": [1, 1, 0]})
        te = pd.DataFrame({"id": [4, 5, 6, 7, 8], "x": [-0.0, 2.0, 0.0, 7.0, 7.0],
                           "proto": ["tcp", "tcp", "udp", "tcp", "tcp"],
                           "attack_cat": ["D"] * 5, "label": [0, 1, 0, 1, 1]})
        paths = [str(self.root / n) for n in ("dev.csv", "test.csv")]
        for df, path in zip((tr, te), paths):
            df.to_csv(path, index=False)
        for dedup in (False, True):
            b = data.load_unsw(*paths, dedup_dev=dedup)
            self.assertEqual(b.info["raw_duplicates_dev"], 0)
            self.assertEqual(b.info["n_duplicates_dev"], 1)
            self.assertEqual((len(b.test), len(b.test_dedup)), (5, 4))
            self.assertEqual(b.info["test_no_overlap"]["excluded_rows"], 2)
            pd.testing.assert_frame_equal(b.test_no_overlap, b.test.iloc[2:].reset_index(drop=True))

    def test_final_evaluation_refits_and_retains_fresh_timings(self):
        frame = pd.DataFrame({"x": [0, 1, 2, 3], "y": [0, 0, 1, 1]})
        prep = data.GroupedPreprocessor(["x"], []).fit(frame)
        fd = data.FinalData(prep.transform(frame), frame.y.to_numpy(),
                            prep.transform(frame), frame.y.to_numpy(), prep)
        evaluator = evaluation.FinalEvaluator(fd, k=1)
        with patch.object(evaluation, "make_knn") as factory, \
             patch.object(evaluation.time, "perf_counter", side_effect=[0., 1., 3., 10., 14., 19.]):
            clf = factory.return_value
            clf.predict.return_value = frame.y.to_numpy()
            first = evaluator.evaluate(np.array([1]))
            second = evaluator.evaluate(np.array([1]))
            self.assertEqual(clf.fit.call_count, 2)
            self.assertEqual(clf.predict.call_count, 2)
        self.assertEqual((first["final_fit_s"], first["final_predict_s"]), (1., 2.))
        self.assertEqual((second["final_fit_s"], second["final_predict_s"]), (4., 5.))
        self.assertEqual(first["macro_f1"], second["macro_f1"])
        with self.assertRaisesRegex(ValueError, "sedikitnya satu"):
            evaluator.evaluate(np.array([0]))


if __name__ == "__main__":
    unittest.main()
