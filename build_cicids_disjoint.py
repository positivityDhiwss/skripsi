"""Bangun subsampel utama CIC-IDS2017 yang terpisah dari data pilot.

Kelompok fitur utuh dipilih dari pool non-pilot, kemudian dibagi memakai
StratifiedGroupKFold 10 lipatan. Lipatan 0–2 selalu menjadi test dan 3–9 dev.
Nilai fitur hilang dipertahankan untuk imputasi yang dipelajari dari train.
"""
from __future__ import annotations

import argparse
import hashlib
from importlib.metadata import version
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from .data import feature_hashes, sha256_file

ID_DROP_COLS = (
    "Flow ID", "Source IP", "Source Port", "Destination IP",
    "Timestamp", "External IP", "Fwd Header Length.1",
)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw-dir", required=True,
                    help="Folder berisi tepat 8 CSV harian MachineLearningCVE")
    ap.add_argument("--pilot-csv", default="CICIDS2017_clean_5pct.csv")
    ap.add_argument("--out-dev", default="CICIDS2017_main_dev.csv")
    ap.add_argument("--out-test", default="CICIDS2017_main_test.csv")
    ap.add_argument("--dev-size", type=int, default=88227,
                    help="Target dev; dev+test menentukan ukuran subsampel sebelum SGKF")
    ap.add_argument("--test-size", type=int, default=37812,
                    help="Target test; proporsi target harus mendekati 30 persen")
    ap.add_argument("--seed", type=int, default=202601,
                    help="Seed subsampling kelompok dan SGKF, ditetapkan sebelum eksperimen")
    ap.add_argument("--overwrite", action="store_true",
                    help="Izinkan penggantian keluaran partisi lama secara eksplisit")
    return ap.parse_args(argv)


def _clean_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Samakan prediktor dan label biner sebelum deduplikasi dan hashing."""
    df = df.copy()
    df.columns = [c.strip() for c in df.columns]
    if df.columns.duplicated().any():
        raise ValueError("Nama kolom CSV tidak unik setelah spasi dihapus.")
    df = df.drop(columns=[c for c in ID_DROP_COLS if c in df.columns])
    if "Label" not in df.columns:
        raise ValueError("Kolom 'Label' tidak ditemukan pada CSV CIC.")
    if df["Label"].isna().any() or df["Label"].astype(str).str.strip().eq("").any():
        raise ValueError("Label kosong tidak dapat diperlakukan sebagai serangan.")
    feats = [c for c in df.columns if c != "Label"]
    if not feats:
        raise ValueError("CSV CIC tidak memiliki kolom fitur.")
    df[feats] = df[feats].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    # Semua kategori serangan dipetakan ke label biner sebelum deduplikasi,
    # sama seperti loader. Fitur identik dengan dua label tetap satu kelompok.
    df["Label"] = np.where(df["Label"].astype(str).str.strip().eq("BENIGN"), "BENIGN", "ATTACK")
    return df.drop_duplicates().reset_index(drop=True)


def _sample_groups_stratified(df: pd.DataFrame, groups: np.ndarray,
                              target_n: int, seed: int) -> pd.Index:
    """Pilih kelompok utuh; kuota proporsional jumlah kelompok tiap stratum.

    Stratum adalah kelompok normal, serangan, atau konflik label. Pembulatan
    kuota memakai sisa terbesar; target baris didekati karena kelompok utuh.
    """
    if target_n <= 0:
        raise ValueError("Target subsampel harus positif.")
    if target_n >= len(df):
        return df.index
    y = (df["Label"] != "BENIGN").astype(np.int8).to_numpy()
    gdf = pd.DataFrame({"g": groups, "y": y}).groupby("g", sort=True)["y"].agg(["min", "max"])
    gdf["stratum"] = np.where(gdf["min"] != gdf["max"], "mixed",
                               np.where(gdf["min"] == 0, "normal", "attack"))
    target_groups = min(len(gdf), max(2, int(round(target_n * len(gdf) / len(df)))))
    counts = gdf["stratum"].value_counts().sort_index()
    ideal = target_groups * counts / len(gdf)
    quotas = np.floor(ideal).astype(int)
    remaining = target_groups - int(quotas.sum())
    for stratum in (ideal - quotas).sort_values(ascending=False, kind="stable").index[:remaining]:
        quotas.loc[stratum] += 1
    rng = np.random.default_rng(seed)
    chosen = []
    for stratum, n in quotas.items():
        candidates = gdf.index[gdf["stratum"] == stratum].to_numpy()
        if n:
            chosen.extend(rng.choice(candidates, size=int(n), replace=False).tolist())
    return df.index[np.isin(groups, np.asarray(chosen, dtype=np.uint64))]


def _sgkf_main_split(df: pd.DataFrame, features, seed: int):
    y = (df["Label"] != "BENIGN").astype(np.int8).to_numpy()
    groups = feature_hashes(df, features)
    counts = pd.Series(y).value_counts()
    if len(counts) != 2 or int(counts.min()) < 10 or len(np.unique(groups)) < 10:
        raise ValueError("SGKF 10 lipatan memerlukan kedua kelas, sedikitnya 10 baris per kelas dan 10 kelompok.")
    fold_id = np.full(len(df), -1, dtype=np.int8)
    sgkf = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=seed)
    for fold, (_, index) in enumerate(sgkf.split(np.arange(len(df)), y, groups)):
        fold_id[index] = fold
    test_mask = fold_id < 3
    if (fold_id < 0).any():
        raise RuntimeError("SGKF tidak menetapkan lipatan untuk seluruh baris.")
    dev, test = df.loc[~test_mask].copy(), df.loc[test_mask].copy()
    if dev["Label"].nunique() != 2 or test["Label"].nunique() != 2:
        raise ValueError("Partisi SGKF tidak memuat kedua kelas; tinjau ukuran dan kelompok data.")
    return dev.reset_index(drop=True), test.reset_index(drop=True), fold_id


def _group_digest(hashes) -> str:
    return hashlib.sha256(np.unique(hashes).astype("<u8").tobytes()).hexdigest()


def _frame_summary(df, features):
    y = (df["Label"] != "BENIGN").astype(int)
    groups = feature_hashes(df, features)
    conflict = pd.DataFrame({"g": groups, "y": y}).groupby("g")["y"].nunique()
    return {
        "rows": len(df), "groups": int(len(np.unique(groups))),
        "class_counts": {str(int(k)): int(v) for k, v in y.value_counts().sort_index().items()},
        "attack_ratio": float(y.mean()),
        "conflicting_label_groups": int((conflict > 1).sum()),
        "rows_with_missing_features": int(df[features].isna().any(axis=1).sum()),
        "feature_group_set_sha256": _group_digest(groups),
    }


def build_partitions(raw_dir: str, pilot_csv: str, out_dev: str, out_test: str,
                     dev_size: int = 88227, test_size: int = 37812,
                     seed: int = 202601, overwrite: bool = False) -> dict:
    if dev_size <= 0 or test_size <= 0:
        raise ValueError("Target dev dan test harus positif.")
    total_target = dev_size + test_size
    if abs(test_size / total_target - 0.30) > 0.005:
        raise ValueError("Protokol utama menetapkan target dev:test sekitar 70:30.")
    csv_files = sorted(p for p in Path(raw_dir).iterdir() if p.is_file() and p.suffix.lower() == ".csv")
    if len(csv_files) != 8:
        raise ValueError(f"Diperlukan tepat 8 CSV mentah MachineLearningCVE; ditemukan {len(csv_files)}.")
    manifest_path = Path(str(Path(out_test).with_suffix("")) + "_manifest.json")
    assignment_path = Path(str(Path(out_test).with_suffix("")) + "_split_indices.csv")
    output_paths = [Path(out_dev).resolve(), Path(out_test).resolve(),
                    manifest_path.resolve(), assignment_path.resolve()]
    input_paths = {p.resolve() for p in csv_files} | {Path(pilot_csv).resolve()}
    if len(set(output_paths)) != 4 or any(p in input_paths for p in output_paths):
        raise ValueError("Keluaran dev/test harus berbeda dan tidak boleh menimpa masukan.")
    if not overwrite and any(p.exists() for p in output_paths):
        raise FileExistsError("Keluaran partisi sudah ada; pilih nama lain atau gunakan --overwrite secara eksplisit.")

    parts, raw_metadata, features = [], [], None
    for fp in csv_files:
        raw = pd.read_csv(fp, low_memory=False, float_precision="round_trip")
        part = _clean_frame(raw)
        f = [c for c in part.columns if c != "Label"]
        if features is None:
            features = f
        if f != features:
            raise ValueError(f"Kolom fitur {fp.name} berbeda dari berkas mentah lainnya.")
        raw_metadata.append({"name": fp.name, "sha256": sha256_file(str(fp)), "rows": len(raw)})
        parts.append(part)
    full = pd.concat(parts, ignore_index=True).drop_duplicates().reset_index(drop=True)
    pilot = _clean_frame(pd.read_csv(pilot_csv, low_memory=False, float_precision="round_trip"))
    if [c for c in pilot.columns if c != "Label"] != features:
        raise ValueError("Kolom fitur pilot berbeda dari delapan CSV mentah.")
    pilot_hashes = feature_hashes(pilot, features)
    full_hashes = feature_hashes(full, features)
    pool = full.loc[~np.isin(full_hashes, pilot_hashes)].reset_index(drop=True)
    if total_target > len(pool):
        raise ValueError(f"Target {total_target} baris melebihi pool non-pilot {len(pool)}.")
    pool_hashes = feature_hashes(pool, features)
    selected_index = _sample_groups_stratified(pool, pool_hashes, total_target, seed)
    selected = pool.loc[selected_index].reset_index(drop=True)
    dev, test, fold_id = _sgkf_main_split(selected, features, seed)
    h_dev, h_test = feature_hashes(dev, features), feature_hashes(test, features)
    overlaps = {
        "pilot_vs_main_dev": int(len(np.intersect1d(pilot_hashes, h_dev))),
        "pilot_vs_main_test": int(len(np.intersect1d(pilot_hashes, h_test))),
        "main_dev_vs_main_test": int(len(np.intersect1d(h_dev, h_test))),
    }
    if any(overlaps.values()):
        raise RuntimeError(f"Partisi memiliki irisan fitur: {overlaps}")
    for path, frame in ((out_dev, dev), (out_test, test)):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(path, index=False)
    pd.DataFrame({
        "pool_index": np.asarray(selected_index, dtype=np.int64),
        "feature_group_hash": feature_hashes(selected, features),
        "fold": fold_id, "partition": np.where(fold_id < 3, "test", "dev"),
    }).to_csv(assignment_path, index=False)
    manifest = {
        "schema_version": 2, "protocol": "cicids2017_sgkf10_nonpilot_v1",
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed": seed, "raw_files": raw_metadata,
        "versions": {name: version(name) for name in ("numpy", "pandas", "scipy", "scikit-learn")},
        "pilot_csv": str(pilot_csv), "pilot_sha256": sha256_file(pilot_csv),
        "n_raw_total": sum(r["rows"] for r in raw_metadata),
        "n_clean_total": len(full), "n_non_pilot_pool": len(pool),
        "n_rows_removed_due_to_pilot_overlap": len(full) - len(pool),
        "n_unused_non_pilot_rows": len(pool) - len(selected),
        "features": features,
        "deduplication_definition": "features_and_binary_label_after_numeric_normalization",
        "missing_values_policy": "inf_to_nan_preserved_for_train_median",
        "rows_dropped_for_missing_features": 0,
        "selection": {
            "method": "stratified_whole_feature_groups",
            "strata": ["normal", "attack", "mixed"],
            "allocation": "proportional_group_count_largest_remainder",
            "target_total_rows": total_target, "target_dev_rows": dev_size,
            "target_test_rows": test_size, "seed": seed,
            "actual": _frame_summary(selected, features),
            "selected_pool_indices_sha256": hashlib.sha256(np.asarray(selected_index, dtype="<i8").tobytes()).hexdigest(),
        },
        "split": {
            "method": "StratifiedGroupKFold", "n_splits": 10,
            "shuffle": True, "seed": seed,
            "test_folds": [0, 1, 2], "dev_folds": list(range(3, 10)),
            "fold_sizes": {str(i): int((fold_id == i).sum()) for i in range(10)},
            "actual_test_ratio": len(test) / len(selected),
            "fold_assignment_sha256": hashlib.sha256(fold_id.tobytes()).hexdigest(),
        },
        "split_assignment": {"path": assignment_path.name,
                             "sha256": sha256_file(str(assignment_path)), "rows": len(selected)},
        "main_dev": {"path": str(out_dev), "sha256": sha256_file(out_dev), **_frame_summary(dev, features)},
        "main_test": {"path": str(out_test), "sha256": sha256_file(out_test), **_frame_summary(test, features)},
        "verified_zero_hash_overlap": overlaps,
        "destination_port_retained": "Destination Port" in features,
    }
    with open(manifest_path, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2, ensure_ascii=False)
    return manifest


def main(argv=None):
    args = parse_args(argv)
    manifest = build_partitions(args.raw_dir, args.pilot_csv, args.out_dev, args.out_test,
                                args.dev_size, args.test_size, args.seed, args.overwrite)
    print("Partisi utama SGKF selesai; tiga irisan hash fitur bernilai nol.")
    for key in ("main_dev", "main_test"):
        entry = manifest[key]
        print(f"  {key}: {entry['path']} ({entry['rows']:,} baris; {entry['attack_ratio']:.2%} serangan)")
    print(f"  manifest: {Path(args.out_test).with_suffix('')}_manifest.json")


if __name__ == "__main__":
    main()
