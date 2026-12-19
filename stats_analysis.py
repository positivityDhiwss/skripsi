"""Analisis ablasi berpasangan untuk satu dataset.

Y = -fitness; Delta0 = Y(V1)-Y(V0), Delta1 = Y(V3)-Y(V2), I = Delta1-Delta0.
Koreksi Holm mencakup tiga kontras dalam satu metrik dan satu dataset.
Wilcoxon memakai distribusi tanda kondisional atas midrank nonnol, sehingga
peringkat seri ikut ditangani dalam distribusi eksak yang dihitung.
"""
from __future__ import annotations

import itertools
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from scipy import stats


VARIANTS = ("V0", "V1", "V2", "V3")
DEFAULT_WILCOXON_REASON = (
    "Uji signed-rank ditetapkan sebelum inspeksi nilai-p; "
    "interpretasi lokasi mensyaratkan distribusi selisih simetris."
)


def _finite_diff(d: np.ndarray) -> np.ndarray:
    """Tolak kegagalan masukan, jangan mengubahnya menjadi p = 1."""
    d = np.asarray(d, dtype=float)
    if d.ndim != 1 or d.size == 0 or not np.isfinite(d).all():
        raise ValueError("Selisih harus berupa vektor satu dimensi, tidak kosong, dan finite.")
    return d


def holm(pvals: List[float]) -> List[float]:
    p = np.asarray(pvals, dtype=float)
    if p.ndim != 1 or p.size == 0 or not np.isfinite(p).all():
        raise ValueError("Nilai-p Holm harus berupa vektor tidak kosong dan finite.")
    if ((p < 0) | (p > 1)).any():
        raise ValueError("Nilai-p Holm harus berada dalam [0, 1].")
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj.tolist()


def rank_biserial(d: np.ndarray) -> float:
    d = _finite_diff(d)
    d = d[d != 0]
    if d.size == 0:
        return float("nan")  # Penyebut nol: ukuran efek tidak terdefinisi.
    r = stats.rankdata(np.abs(d), method="average")
    wp, wm = r[d > 0].sum(), r[d < 0].sum()
    return float((wp - wm) / (wp + wm))


def bootstrap_ci(d: np.ndarray, n_boot: int = 10_000, seed: int = 12345,
                 stat=np.mean, level: float = 0.95):
    d = _finite_diff(d)
    if not isinstance(n_boot, (int, np.integer)) or n_boot < 1:
        raise ValueError("n_boot harus berupa bilangan bulat positif.")
    if not 0 < level < 1:
        raise ValueError("Level interval harus berada dalam (0, 1).")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, d.size, size=(n_boot, d.size))
    boots = stat(d[idx], axis=1)
    a = (1 - level) / 2
    return float(np.quantile(boots, a)), float(np.quantile(boots, 1 - a))


def wilcoxon_p(d: np.ndarray) -> float:
    """Nilai-p dua sisi dari seluruh tanda atas midrank nonnol yang teramati.

    Selisih tepat nol dikeluarkan. Midrank dikalikan dua agar jumlah peringkat
    berupa bilangan bulat. Pemrograman dinamis menghitung banyaknya setiap
    jumlah W+ tanpa mencacah 2**n vektor tanda. Ekor dua sisi mencakup jumlah
    yang setidaknya sejauh observasi dari pusat distribusi. Hitungan memakai
    integer Python, sehingga tidak meluap pada n = 30 (atau n > 63).

    Eksak merujuk pada distribusi kondisional ini; asumsi simetri/invariansi
    tanda tetap diperlukan untuk interpretasi inferensialnya.
    """
    d = _finite_diff(d)
    nz = d[d != 0]
    if nz.size == 0:
        return 1.0
    ranks2 = np.rint(2 * stats.rankdata(np.abs(nz), method="average")).astype(int)
    total = int(ranks2.sum())
    observed = int(ranks2[nz > 0].sum())
    counts = [0] * (total + 1)
    counts[0] = 1
    reachable = 0
    for rank in ranks2:
        weight = int(rank)
        for score in range(reachable, -1, -1):
            counts[score + weight] += counts[score]
        reachable += weight
    distance = abs(2 * observed - total)
    extreme = sum(count for score, count in enumerate(counts)
                  if abs(2 * score - total) >= distance)
    return float(extreme / (1 << int(nz.size)))


def sign_test_p(d: np.ndarray) -> float:
    d = _finite_diff(d)
    nz = d[d != 0]
    if nz.size == 0:
        return 1.0
    return float(stats.binomtest(int((nz > 0).sum()), nz.size, 0.5).pvalue)


def signflip_perm_p(d: np.ndarray, n_perm: int = 100_000, seed: int = 54321) -> float:
    """Uji pembalikan tanda dua sisi untuk rerata I (asumsi tetap diperlukan)."""
    d = _finite_diff(d)
    if not isinstance(n_perm, (int, np.integer)) or n_perm < 1:
        raise ValueError("n_perm harus berupa bilangan bulat positif.")
    obs = abs(d.mean())
    n = d.size
    if n <= 16:
        signs = np.array(list(itertools.product([1, -1], repeat=n)))
        null = np.abs((signs * d).mean(axis=1))
        return float(np.mean(null >= obs - 1e-15))
    rng = np.random.default_rng(seed)
    signs = rng.choice([1, -1], size=(n_perm, n))
    null = np.abs((signs * d).mean(axis=1))
    return float((np.sum(null >= obs - 1e-15) + 1) / (n_perm + 1))


def describe_diff(d: np.ndarray, n_boot: int, seed: int) -> Dict[str, float]:
    d = _finite_diff(d)
    lo, hi = bootstrap_ci(d, n_boot, seed)
    nz = d[d != 0]
    _, counts = np.unique(np.abs(nz), return_counts=True)
    return {"n": int(d.size), "n_nonzero": int(nz.size), "n_zero": int((d == 0).sum()),
            "tied_abs_groups": int((counts > 1).sum()),
            "mean": float(d.mean()), "median": float(np.median(d)),
            "sd": float(d.std(ddof=1)) if d.size > 1 else 0.0,
            "ci95_low": lo, "ci95_high": hi,
            "wins": int((d > 0).sum()), "ties": int((d == 0).sum()), "losses": int((d < 0).sum())}


def validate_runs(runs: pd.DataFrame, metrics: Sequence[str], *,
                  expected_seeds: Optional[Sequence[int]] = None) -> pd.DataFrame:
    """Validasi blok lengkap; kembalikan salinan dengan seed integer.

    Tanpa expected_seeds, semua seed yang ditemukan harus mempunyai V0--V3.
    Daftar eksplisit diperlukan untuk mendeteksi satu blok seed yang hilang
    seluruhnya; runner memasok daftar yang ditetapkan untuk setiap profil.
    """
    required = {"dataset", "seed", "variant", *metrics}
    missing = sorted(required - set(runs.columns))
    if missing:
        raise ValueError(f"Kolom hasil tidak lengkap: {missing}.")
    if runs.empty:
        raise ValueError("Hasil percobaan kosong.")
    if runs["dataset"].isna().any() or runs["dataset"].nunique() != 1:
        raise ValueError("Analisis harus memuat tepat satu dataset tanpa label kosong.")
    if runs["variant"].isna().any() or set(runs["variant"]) != set(VARIANTS):
        raise ValueError("Hasil harus memuat tepat empat varian V0, V1, V2, V3.")
    checked = runs.copy()
    seed_values = pd.to_numeric(checked["seed"], errors="coerce").to_numpy(dtype=float)
    if (not np.isfinite(seed_values).all() or (seed_values < 0).any()
            or not np.equal(seed_values, np.floor(seed_values)).all()
            or (seed_values >= np.iinfo(np.int64).max).any()):
        raise ValueError("Seed harus berupa bilangan bulat nonnegatif yang valid.")
    checked["seed"] = seed_values.astype(np.int64)
    if checked.duplicated(["seed", "variant"]).any():
        raise ValueError("Pasangan seed-varian duplikat; analisis tidak boleh merata-ratakannya.")
    actual = sorted(checked["seed"].unique().tolist())
    if expected_seeds is None:
        expected = actual
    else:
        expected = list(expected_seeds)
        if (not expected or any(not isinstance(s, (int, np.integer)) or isinstance(s, bool)
                                or s < 0 for s in expected)
                or len(expected) != len(set(expected))):
            raise ValueError("Daftar expected_seeds harus berisi integer nonnegatif yang unik.")
        if set(actual) != set(expected):
            raise ValueError("Seed aktual tidak sama dengan daftar seed yang ditetapkan.")
    expected_keys = {(int(s), v) for s in expected for v in VARIANTS}
    actual_keys = set(zip(checked["seed"], checked["variant"]))
    if actual_keys != expected_keys:
        raise ValueError("Blok seed tidak lengkap: setiap seed harus memuat V0, V1, V2, V3.")
    for metric in metrics:
        values = pd.to_numeric(checked[metric], errors="coerce").to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"Metrik {metric!r} memuat nilai tidak numerik atau tidak finite.")
        checked[metric] = values
    return checked


def ablation_contrasts(runs: pd.DataFrame, metric: str, higher_is_better: bool,
                       n_boot: int = 10_000, seed: int = 2026, *,
                       expected_seeds: Optional[Sequence[int]] = None,
                       primary_test: str = "wilcoxon", primary_test_reason: Optional[str] = None,
                       n_perm: int = 100_000, permutation_seed: int = 54321,
                       interaction_test: str = "sign_flip",
                       interaction_test_reason: Optional[str] = None) -> pd.DataFrame:
    """Kontras per metrik/dataset dengan metode yang dipilih sebelum nilai-p.

    primary_test memilih Wilcoxon atau uji tanda untuk Delta0 dan Delta1.
    Interaksi memakai sign_flip atau descriptive. Pemilihan cadangan tidak dilakukan otomatis
    dari nilai-p atau uji pendahuluan; alasan eksplisit wajib untuk uji tanda.
    Bootstrap menginisialisasi ulang RNG seed yang sama pada setiap kontras.
    """
    if interaction_test not in ("sign_flip", "descriptive"):
        raise ValueError("interaction_test harus sign_flip atau descriptive.")
    interaction_reason = (interaction_test_reason or "").strip()
    if interaction_test == "descriptive" and not interaction_reason:
        raise ValueError("Alasan H3 deskriptif wajib dicatat.")
    if primary_test not in ("wilcoxon", "sign"):
        raise ValueError("primary_test harus 'wilcoxon' atau 'sign'.")
    reason = (primary_test_reason or "").strip()
    if primary_test == "sign" and not reason:
        raise ValueError("Alasan pemilihan uji tanda harus dicatat sebelum analisis nilai-p.")
    if not reason:
        reason = DEFAULT_WILCOXON_REASON
    checked = validate_runs(runs, [metric], expected_seeds=expected_seeds)
    wide = checked.pivot(index="seed", columns="variant", values=metric).sort_index()
    Y = (1.0 if higher_is_better else -1.0) * wide
    d0 = (Y["V1"] - Y["V0"]).to_numpy()
    d1 = (Y["V3"] - Y["V2"]).to_numpy()
    inter = d1 - d0
    rows = []
    for name, d, interaction in (("Delta0 = V1 - V0 (LF | LS off)", d0, False),
                                  ("Delta1 = V3 - V2 (LF | LS on)", d1, False),
                                  ("I = Delta1 - Delta0 (interaksi)", inter, True)):
        row = {"dataset": checked["dataset"].iloc[0], "metric": metric, "contrast": name}
        row.update(describe_diff(d, n_boot, seed))
        row.update({"bootstrap_seed": int(seed), "bootstrap_replicates": int(n_boot),
                    "bootstrap_method": "percentile_paired_seed_blocks",
                    "rank_biserial": rank_biserial(d),
                    "rank_biserial_status": ("undefined_all_zero" if row["n_nonzero"] == 0
                                             else "defined")})
        if not interaction:
            row["p_wilcoxon"] = wilcoxon_p(d)
            row["p_sign"] = sign_test_p(d)
            row["p_primary"] = row["p_wilcoxon"] if primary_test == "wilcoxon" else row["p_sign"]
            row["primary_test"] = ("wilcoxon_conditional_exact" if primary_test == "wilcoxon"
                                   else "sign_exact")
            row["primary_test_reason"] = reason
            row["p_wilcoxon_method"] = "conditional_midrank_dynamic_programming"
            row["signflip_seed"] = np.nan
            row["signflip_replicates"] = np.nan
        elif interaction_test == "descriptive":
            row.update(p_wilcoxon=np.nan, p_sign=np.nan, p_primary=np.nan,
                       primary_test="descriptive", primary_test_reason=interaction_reason,
                       p_wilcoxon_method="not_applicable", signflip_seed=np.nan,
                       signflip_replicates=0)
        else:
            row["p_wilcoxon"] = np.nan
            row["p_sign"] = np.nan
            row["p_primary"] = signflip_perm_p(d, n_perm=n_perm, seed=permutation_seed)
            exact = d.size <= 16
            row["primary_test"] = "signflip_exact" if exact else "signflip_monte_carlo"
            row["primary_test_reason"] = (
                "Uji interaksi ditetapkan sebelumnya; klaim inferensial mensyaratkan "
                "invariansi distribusi terhadap pembalikan tanda dan blok independen."
            )
            row["p_wilcoxon_method"] = "not_applicable"
            row["signflip_seed"] = np.nan if exact else int(permutation_seed)
            row["signflip_replicates"] = (1 << int(d.size)) if exact else int(n_perm)
        if interaction and interaction_reason:
            row["primary_test_reason"] = interaction_reason
        row["test_status"] = ("not_tested" if interaction and interaction_test == "descriptive"
                              else "tested")
        rows.append(row)
    out = pd.DataFrame(rows)
    # H3 tetap menempati satu posisi dalam keluarga Holm. Jangan laporkan 1 sebagai p empiris.
    skipped = out["test_status"] == "not_tested"
    out["p_holm"] = holm(out["p_primary"].mask(skipped, 1.0).tolist())
    out.loc[skipped, "p_holm"] = np.nan
    out["holm_family_size"] = 3
    return out


def summarize_variants(runs: pd.DataFrame, metrics: List[str], *,
                       expected_seeds: Optional[Sequence[int]] = None) -> pd.DataFrame:
    checked = validate_runs(runs, metrics, expected_seeds=expected_seeds)
    g = checked.groupby("variant")[metrics]
    parts = []
    for stat in ("mean", "std", "median", "min", "max"):
        s = getattr(g, stat)()
        s.columns = [f"{c}_{stat}" for c in s.columns]
        parts.append(s)
    return pd.concat(parts, axis=1)
