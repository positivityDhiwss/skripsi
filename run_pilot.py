"""Menjalankan eksperimen ablasi LF x LS.

  python -m ablation_bhoa.run_pilot --profile quick --dataset both
  python -m ablation_bhoa.run_pilot --profile main --dataset both ^
      --cicids CICIDS2017_main_dev.csv --cicids-test CICIDS2017_main_test.csv ^
      --cicids-manifest CICIDS2017_main_test_manifest.json ^
      --out results/main_ablation

Hasil per dataset disimpan di <out>/<dataset>/.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
from pathlib import Path
import subprocess
import sys
import time
from datetime import datetime

import numpy as np
import pandas as pd

from . import __version__
from .bhoa import VARIANT_NAMES, BHOAParams, run_variant
from .data import (FinalData, drop_constant_features, load_cicids, load_unsw, make_final_data,
                   make_search_data)
from .evaluation import FinalEvaluator, make_fitness
from .scenario_analysis import scenario_analysis, seed_sensitivity
from .stats_analysis import ablation_contrasts, summarize_variants

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


PROFILES = {
    "main": dict(seeds=30, budget=1500, final_train_size=20000,
                 hoa_mode="matlab", lf_scale=0.05, n_boot=10000, no_dedup_unsw=False),
    "pilot": dict(seeds=5, budget=600, final_train_size=5000,
                  hoa_mode="text", lf_scale=1.0, n_boot=10000, no_dedup_unsw=True),
    "quick": dict(seeds=2, budget=300, final_train_size=5000,
                  hoa_mode="matlab", lf_scale=0.05, n_boot=2000, no_dedup_unsw=False),
}
COMMON_DEFAULTS = dict(pop=20, search_size=2000, val_ratio=0.30, alpha=0.99,
                       k=5, threads=4, decay="exponential", ls_trials=1,
                       x_bound=4.0, v_init=0.5, g0=1.5)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Studi ablasi Lévy Flight pada BHOA (NIDS)")
    ap.add_argument("--profile", choices=["main", "pilot", "quick", "custom"],
                    help="main: protokol utama; pilot: parameter historis; quick: uji cepat")
    ap.add_argument("--dataset", choices=["unsw", "cicids", "both"], default="both")
    ap.add_argument("--seeds", type=int, help="jumlah blok seed (pilot=5, utama=30)")
    ap.add_argument("--seed-base", type=int, default=1000)
    ap.add_argument("--budget", type=int, help="permintaan fitness per run (utama=1500)")
    ap.add_argument("--pop", type=int, default=20)
    ap.add_argument("--search-size", type=int, default=2000, help="ukuran subsampel pencarian (terkunci=2000)")
    ap.add_argument("--val-ratio", type=float, default=0.30)
    ap.add_argument("--final-train-size", type=int,
                    help="ukuran data latih akhir (terkunci=20000; 0 = seluruh data pengembangan)")
    ap.add_argument("--alpha", type=float, default=0.99)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--threads", type=int, default=4, help="batas thread BLAS/OpenMP (sama utk semua varian)")
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--hoa-mode", choices=["matlab", "text"],
                    help="'matlab': alias adaptasi operasional utama; 'text': formulasi pilot")
    ap.add_argument("--decay", choices=["exponential", "linear"], default="exponential")
    ap.add_argument("--lf-scale", type=float, help="skala langkah LF (utama=0.05)")
    ap.add_argument("--ls-trials", type=int, default=1)
    ap.add_argument("--x-bound", type=float, default=4.0, help="batas posisi kontinu [-x, x]")
    ap.add_argument("--v-init", type=float, default=0.5, help="batas kecepatan awal U(-v, v) utk mode matlab")
    ap.add_argument("--g0", type=float, default=1.5, help="koefisien grazing awal")
    ap.add_argument("--no-dedup-unsw", action="store_true", default=None,
                    help="nonaktifkan deduplikasi data pengembangan UNSW-NB15 (hanya utk reproduksi pilot)")
    ap.add_argument("--n-boot", type=int)
    ap.add_argument("--analysis-seed", type=int, default=2026)
    ap.add_argument("--permutation-seed", type=int, default=54321)
    ap.add_argument("--n-perm", type=int, default=100000)
    ap.add_argument("--interaction-test", choices=["sign_flip", "descriptive"], default="sign_flip")
    ap.add_argument("--interaction-test-reason", help="alasan praeksperimen untuk pilihan H3")
    ap.add_argument("--primary-test", choices=["wilcoxon", "sign"], default="wilcoxon")
    ap.add_argument("--primary-test-reason", default=None,
                    help="alasan metode efek sederhana; wajib untuk uji tanda dan ditetapkan sebelum membaca nilai-p")
    ap.add_argument("--quick", action="store_true",
                    help="smoke test: 2 seed, anggaran 300, subsampel 2.000, latih akhir 5.000")
    ap.add_argument("--unsw-train", default=os.path.join(ROOT, "UNSW_NB15_training-set.csv"))
    ap.add_argument("--unsw-test", default=os.path.join(ROOT, "UNSW_NB15_testing-set.csv"))
    ap.add_argument("--cicids", default=None,
                    help="berkas CIC-IDS2017 tunggal (pilot) atau dev_csv (bila --cicids-test diisi)")
    ap.add_argument("--cicids-test", default=None,
                    help="opsional: berkas uji CIC-IDS2017 saling lepas (disjoint) utk eksperimen utama")
    ap.add_argument("--cicids-manifest", default=None,
                    help="manifest builder yang cocok dengan dev/test; wajib pada profil main CIC")
    ap.add_argument("--out", default=None, help="direktori baru untuk hasil; keluaran lama tidak ditimpa")
    a = ap.parse_args(argv)
    if a.quick:
        if a.profile not in (None, "quick"):
            ap.error("--quick tidak dapat digabungkan dengan profil lain")
        a.profile = "quick"
    if a.profile is None:
        ap.error("pilih --profile main, pilot, quick, atau custom secara eksplisit")
    defaults = PROFILES.get(a.profile, PROFILES["main"])
    for key, value in defaults.items():
        if getattr(a, key) is None:
            setattr(a, key, value)
    locked = {**COMMON_DEFAULTS, **defaults}
    if a.profile != "custom":
        wrong = [key for key, value in locked.items() if getattr(a, key) != value]
        if a.no_cache:
            wrong.append("no_cache")
        if wrong:
            ap.error(f"parameter tidak sesuai profil {a.profile}: {', '.join(wrong)}; gunakan --profile custom untuk percobaan lain")
    if a.profile == "main":
        if a.seed_base != 1000:
            ap.error("profil main menggunakan seed 1000–1029")
        if (a.analysis_seed, a.permutation_seed, a.n_perm) != (2026, 54321, 100000):
            ap.error("profil main memakai seed bootstrap 2026, seed permutasi 54321, dan 100000 pengacakan")
        if a.dataset in ("cicids", "both") and not all((a.cicids, a.cicids_test, a.cicids_manifest)):
            ap.error("profil main CIC memerlukan --cicids, --cicids-test, dan --cicids-manifest dari builder")
    if a.profile == "pilot" and (a.cicids_test or a.cicids_manifest):
        ap.error("profil pilot memakai CSV pilot tunggal, bukan partisi utama")
    if a.interaction_test == "descriptive" and not (a.interaction_test_reason or "").strip():
        ap.error("--interaction-test descriptive memerlukan --interaction-test-reason")
    if a.primary_test == "sign" and not (a.primary_test_reason or "").strip():
        ap.error("--primary-test sign memerlukan --primary-test-reason")
    if not (a.primary_test_reason or "").strip():
        a.primary_test_reason = "Wilcoxon sesuai rencana; kelayakan asumsi simetri ditinjau sebelum eksperimen."
    for key in ("seeds", "budget", "pop", "search_size", "k", "threads", "n_boot", "n_perm"):
        if getattr(a, key) <= 0:
            ap.error(f"{key} harus positif")
    if a.budget < a.pop or a.pop < 4:
        ap.error("budget harus sekurangnya pop dan pop sekurangnya 4")
    if not 0 < a.val_ratio < 1 or not 0 <= a.alpha <= 1:
        ap.error("val-ratio harus di (0,1) dan alpha di [0,1]")
    if a.seed_base < 0 or a.analysis_seed < 0 or a.permutation_seed < 0:
        ap.error("seed tidak boleh negatif")
    if a.final_train_size < 0 or a.ls_trials < 0:
        ap.error("final-train-size dan ls-trials tidak boleh negatif")
    if not all(np.isfinite(getattr(a, key)) for key in ("lf_scale", "x_bound", "v_init", "g0")):
        ap.error("parameter kontinu harus finite")
    if a.x_bound <= 0 or min(a.lf_scale, a.v_init, a.g0) < 0:
        ap.error("x-bound harus positif; lf-scale, v-init, dan g0 tidak boleh negatif")
    a.cicids = a.cicids or os.path.join(ROOT, "CICIDS2017_clean_5pct.csv")
    a.out = a.out or os.path.join(ROOT, "results", a.profile)
    return a


def environment_info(threads: int) -> dict:
    import scipy, sklearn
    return {
        "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
        "python": sys.version.split()[0], "platform": platform.platform(),
        "processor": platform.processor(), "cpu_count": os.cpu_count(), "threads": threads,
        "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__,
        "sklearn": sklearn.__version__, "ablation_bhoa": __version__,
        "dependencies": {pkg: importlib.metadata.version(pkg) for pkg in
                         ("numpy", "pandas", "scipy", "scikit-learn", "matplotlib", "threadpoolctl", "joblib")},
    }


def code_identity() -> dict:
    """Identitas sumber tetap tersedia jika kode dijalankan tanpa direktori Git."""
    root = Path(__file__).resolve().parent
    identity = {"git_commit": None, "git_dirty": None, "source_sha256": {}}
    for path in sorted(root.iterdir()):
        if path.is_file() and (path.suffix in (".py", ".md") or path.name == "requirements.txt"):
            identity["source_sha256"][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    try:
        identity["git_commit"] = subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
        identity["git_dirty"] = bool(subprocess.check_output(
            ["git", "-C", str(root), "status", "--porcelain"], text=True, stderr=subprocess.DEVNULL).strip())
    except (OSError, subprocess.CalledProcessError):
        pass
    return identity


def write_json_atomic(path, content):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(content, indent=2, default=str, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def write_csv_atomic(frame, path):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def balanced_order(seed_index: int) -> list:
    """Rotasi urutan varian antar seed (Latin square)."""
    base = ["V0", "V1", "V2", "V3"]
    s = seed_index % 4
    return base[s:] + base[:s]


def _save_stats(runs: pd.DataFrame, args, out_dir: str, suffix: str = ""):
    metrics = ["fitness", "macro_f1", "n_selected", "reduction", "recall_attack", "fpr",
               "balanced_accuracy", "accuracy", "precision_attack", "f1_attack",
               "search_wall_s", "search_cpu_s", "final_fit_s", "final_predict_s"]
    contrasts = []
    for metric, hib in (("fitness", False), ("macro_f1", True), ("n_selected", False),
                        ("search_wall_s", False)):
        c = ablation_contrasts(
            runs, metric, higher_is_better=hib, n_boot=args.n_boot, seed=args.analysis_seed,
            expected_seeds=list(range(args.seed_base, args.seed_base + args.seeds)),
            primary_test=args.primary_test, primary_test_reason=args.primary_test_reason,
            interaction_test=args.interaction_test, interaction_test_reason=args.interaction_test_reason,
            n_perm=args.n_perm, permutation_seed=args.permutation_seed)
        c["role"] = "primer (konfirmatori)" if metric == "fitness" and not suffix else "pendukung (eksploratif)"
        c["evaluation_set"] = suffix.lstrip("_") or "test"
        contrasts.append(c)
    contrasts_df = pd.concat(contrasts, ignore_index=True)
    if not np.isfinite(runs[metrics].to_numpy(dtype=float)).all():
        raise ValueError("metrik ringkasan harus finite")
    summarize_variants(runs, metrics).to_csv(os.path.join(out_dir, f"summary_variants{suffix}.csv"))
    contrasts_df.to_csv(os.path.join(out_dir, f"contrasts{suffix}.csv"), index=False)
    return contrasts_df


def save_proposal_analysis(name, scenarios, args, out_dir):
    """Simpan analisis tambahan setelah semua skenario selesai."""
    seeds = list(range(args.seed_base, args.seed_base + args.seeds))
    runs = scenarios["test"]
    if name == "unsw" or len(scenarios) > 1:
        effects, ranks, audit = scenario_analysis(scenarios, seeds)
        write_csv_atomic(effects, Path(out_dir) / "scenario_consistency.csv")
        write_csv_atomic(ranks, Path(out_dir) / "scenario_rankings.csv")
        write_json_atomic(Path(out_dir) / "scenario_validation.json", audit)
    if args.profile == "main":
        write_csv_atomic(seed_sensitivity(runs), Path(out_dir) / "seed_sensitivity.csv")


def run_dataset(name: str, bundle, args, out_dir: str):
    if os.path.isdir(out_dir) and any(Path(out_dir).iterdir()):
        raise FileExistsError(f"Direktori hasil sudah berisi berkas: {out_dir}; pilih --out baru")
    os.makedirs(out_dir, exist_ok=True)
    bundle = drop_constant_features(bundle)
    d = len(bundle.features)
    if d == 0:
        raise ValueError("Tidak ada fitur kandidat setelah pembersihan.")
    if args.profile == "main" and len(bundle.dev) < max(args.search_size, args.final_train_size):
        raise ValueError("Data pengembangan terlalu kecil untuk pencarian 2.000 dan latih akhir 20.000 pada profil main")
    print(f"\n{'=' * 72}\n DATASET {bundle.name}: dev={len(bundle.dev):,} | test={len(bundle.test):,} "
          f"| fitur kandidat d={d}\n{'=' * 72}")

    sd = make_search_data(bundle, args.search_size, args.val_ratio, seed=args.seed_base)
    fd = make_final_data(bundle, args.final_train_size or None, seed=args.seed_base)
    if min(len(sd.y_tr), len(fd.y_tr)) < args.k:
        raise ValueError("Data latih harus memuat sekurangnya k tetangga")
    for label, values in (("search-train", sd.y_tr), ("search-val", sd.y_val),
                          ("final-train", fd.y_tr), ("test", fd.y_te)):
        if set(np.unique(values)) != {0, 1}:
            raise ValueError(f"{label} harus memuat kelas normal dan serangan")
    print(f" search-train={sd.X_tr.shape} search-val={sd.X_val.shape} | "
          f"final-train={fd.X_tr.shape} test={fd.X_te.shape}")
    print(f" proporsi serangan: search-train={sd.y_tr.mean():.3f} test={fd.y_te.mean():.3f}")

    fitness_fn = make_fitness(sd, alpha=args.alpha, k=args.k)
    final_eval = FinalEvaluator(fd, k=args.k)

    # Satu sampel latih dan satu transformasi terlatih untuk semua set uji.
    sensitivity = {}
    for key, frame in (("test_dedup", bundle.test_dedup),
                       ("test_no_overlap", bundle.test_no_overlap)):
        if frame is None:
            continue
        if set(frame["y"].unique()) != {0, 1}:
            raise ValueError(f"{key} harus memuat kelas normal dan serangan")
        subset = FinalData(fd.X_tr, fd.y_tr, fd.prep.transform(frame),
                           frame["y"].to_numpy(), fd.prep)
        sensitivity[key] = FinalEvaluator(subset, k=args.k)
        print(f" sensitivitas {key}={subset.X_te.shape} (serangan={subset.y_te.mean():.3f})")

    params = BHOAParams(
        pop_size=args.pop,
        hoa_mode=args.hoa_mode,
        decay=args.decay,
        lf_scale=args.lf_scale,
        ls_trials=args.ls_trials,
        x_bound=args.x_bound,
        v_init=args.v_init,
        g0=args.g0,
        i_delta=0.0 if args.hoa_mode == "matlab" else 0.3,
    )

    seeds = list(range(args.seed_base, args.seed_base + args.seeds))
    cfg = {"status": "running", "completed_runs": 0, "expected_runs": 4 * len(seeds),
           "args": vars(args), "params": params.to_dict(), "dataset_info": bundle.info,
           "candidate_features": bundle.features, "seeds": seeds,
           "n_columns_search": sd.prep.n_columns, "n_columns_final": fd.prep.n_columns,
           "actual_sizes": {"search_train": len(sd.y_tr), "search_validation": len(sd.y_val),
                            "final_train": len(fd.y_tr), "test": len(fd.y_te),
                            **{key: len(e.fd.y_te) for key, e in sensitivity.items()}},
           "final_evaluation": "fresh_fit_predict_per_run", "code": code_identity(),
           "analysis": {"bootstrap_replicates": args.n_boot, "bootstrap_seed": args.analysis_seed,
                        "bootstrap_rng_reset_per_contrast": True,
                        "simple_effect_test": args.primary_test, "selection_reason": args.primary_test_reason,
                        "interaction_test": args.interaction_test,
                        "interaction_test_reason": args.interaction_test_reason,
                        "permutations": args.n_perm if args.interaction_test == "sign_flip" else 0,
                        "permutation_seed": args.permutation_seed, "holm_family_per_dataset": 3},
           "env": environment_info(args.threads)}
    config_path = os.path.join(out_dir, "run_config.json")
    write_json_atomic(config_path, cfg)
    checkpoint_dir = Path(out_dir) / "checkpoints"
    checkpoint_dir.mkdir()

    # baseline semua fitur
    full = np.ones(d, dtype=np.uint8)
    base = final_eval.evaluate(full)
    base.update({"variant": "ALL", "n_selected": d, "search_fitness": fitness_fn(full)})
    pd.DataFrame([base]).to_csv(os.path.join(out_dir, "baseline.csv"), index=False)
    print(f" Baseline ALL: macroF1={base['macro_f1']:.4f} BA={base['balanced_accuracy']:.4f} "
          f"FPR={base['fpr']:.4f} | fitness(search-val)={base['search_fitness']:.5f}")

    for key, evaluator in sensitivity.items():
        result = evaluator.evaluate(full)
        result.update({"variant": "ALL", "n_selected": d, "search_fitness": base["search_fitness"]})
        pd.DataFrame([result]).to_csv(os.path.join(out_dir, f"baseline_{key}.csv"), index=False)
        print(f" Baseline ALL ({key}): macroF1={result['macro_f1']:.4f} "
              f"BA={result['balanced_accuracy']:.4f} FPR={result['fpr']:.4f}")

    rows, conv, diags, freq = [], [], [], []
    sensitivity_rows = {key: [] for key in sensitivity}
    init_x_check, init_v_check = {}, {}
    for si, seed in enumerate(seeds):
        for v in balanced_order(si):
            res = run_variant(v, d, fitness_fn, args.budget, params, seed,
                              use_cache=not args.no_cache)
            init_x_check.setdefault(seed, res["initial_population"])
            init_v_check.setdefault(seed, res["initial_velocity"])
            assert np.array_equal(init_x_check[seed], res["initial_population"]), "populasi awal berbeda!"
            assert np.array_equal(init_v_check[seed], res["initial_velocity"]), "kecepatan awal berbeda!"
            if res["requests"] != args.budget or res["evals"] + res["cache_hits"] != args.budget:
                raise RuntimeError(f"Anggaran tidak konsisten pada {seed}/{v}")
            if len(res["trace"]) != args.budget or not np.isfinite(res["best_fitness"]):
                raise RuntimeError(f"Jejak atau fitness tidak sah pada {seed}/{v}")

            ev = final_eval.evaluate(res["best_mask"])
            common_row = {
                "dataset": bundle.name, "variant": v, "seed": seed,
                "fitness": res["best_fitness"], "n_selected": res["n_selected"],
                "reduction": 1 - res["n_selected"] / d,
                "requests": res["requests"], "evals": res["evals"], "cache_hits": res["cache_hits"],
                "search_wall_s": res["search_wall_s"], "search_cpu_s": res["search_cpu_s"],
                **{f"log_{k}": val for k, val in res["log"].items()},
            }
            mask_str = "".join(map(str, res["best_mask"].tolist()))
            rows.append({**common_row, **ev, "mask": mask_str})

            for key, evaluator in sensitivity.items():
                scores = evaluator.evaluate(res["best_mask"])
                sensitivity_rows[key].append({**common_row, **scores, "mask": mask_str})

            tr = res["trace"]
            conv.append(pd.DataFrame({"variant": v, "seed": seed,
                                      "request": np.arange(1, len(tr) + 1), "best_fitness": tr}))
            dg = pd.DataFrame(res["diag"]); dg["variant"], dg["seed"] = v, seed
            diags.append(dg)
            freq.append(res["best_mask"])
            write_csv_atomic(pd.DataFrame(rows), os.path.join(out_dir, "runs.partial.csv"))
            for key, records in sensitivity_rows.items():
                write_csv_atomic(pd.DataFrame(records), Path(out_dir) / f"runs_{key}.partial.csv")
            write_csv_atomic(conv[-1], checkpoint_dir / f"seed_{seed}_{v}_convergence.csv")
            write_csv_atomic(dg, checkpoint_dir / f"seed_{seed}_{v}_diagnostics.csv")
            cfg["completed_runs"] = len(rows)
            write_json_atomic(config_path, cfg)
            last_fb = res["diag"][-1]["frac_at_bound"] if res["diag"] else float("nan")
            print(f"  seed={seed} {v:<2} ({VARIANT_NAMES[v]:<15}) fit={res['best_fitness']:.5f} "
                  f"|b|={res['n_selected']:>2}/{d} macroF1={ev['macro_f1']:.4f} "
                  f"FPR={ev['fpr']:.4f} req={res['requests']} eval={res['evals']} "
                  f"hit={res['cache_hits']} bound={last_fb:.2f} "
                  f"LF={res['log']['lf_applied']} LS={res['log']['ls_trials']}({res['log']['ls_improved']}) "
                  f"t={res['search_wall_s']:.1f}s")

    runs = pd.DataFrame(rows)
    runs.to_csv(os.path.join(out_dir, "runs.csv"), index=False)
    conv_df = pd.concat(conv, ignore_index=True)
    conv_df.to_csv(os.path.join(out_dir, "convergence.csv"), index=False)
    pd.concat(diags, ignore_index=True).to_csv(os.path.join(out_dir, "diagnostics.csv"), index=False)

    fr = pd.DataFrame(np.vstack(freq), columns=bundle.features)
    fr["variant"] = runs["variant"].values
    fr.groupby("variant").mean().T.to_csv(os.path.join(out_dir, "feature_frequency.csv"))

    contrasts = _save_stats(runs, args, out_dir, suffix="")

    scenarios = {"test": runs}
    for key, records in sensitivity_rows.items():
        subset_runs = pd.DataFrame(records)
        scenarios[key] = subset_runs
        subset_runs.to_csv(os.path.join(out_dir, f"runs_{key}.csv"), index=False)
        _save_stats(subset_runs, args, out_dir, suffix=f"_{key}")

    save_proposal_analysis(name, scenarios, args, out_dir)

    make_plots(runs, conv_df, base, bundle.name, out_dir)

    cfg["status"] = "complete"
    cfg["completed_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
    write_json_atomic(config_path, cfg)

    print_summary(runs, contrasts, base, bundle.name)
    return runs, contrasts


def make_plots(runs, conv, base, title, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"V0": "#7f7f7f", "V1": "#1f77b4", "V2": "#ff7f0e", "V3": "#2ca02c"}

    fig, ax = plt.subplots(figsize=(8, 5))
    for v, g in conv.groupby("variant"):
        piv = g.pivot_table(index="request", columns="seed", values="best_fitness")
        med = piv.median(axis=1)
        ax.plot(med.index, med.values, color=colors[v], label=f"{v} {VARIANT_NAMES[v]}")
        ax.fill_between(med.index, piv.quantile(.25, axis=1), piv.quantile(.75, axis=1),
                        color=colors[v], alpha=.15)
    ax.set_xlabel("Permintaan fitness terpakai"); ax.set_ylabel("Best-so-far fitness (median, IQR)")
    ax.set_title(f"Kurva konvergensi terhadap anggaran - {title}")
    ax.grid(alpha=.3); ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, "plot_convergence.png"), dpi=200)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    order = ["V0", "V1", "V2", "V3"]
    for ax, (m, lab) in zip(axes, [("fitness", "Fitness (search-val)"),
                                   ("macro_f1", "Macro-F1 (data uji)"),
                                   ("n_selected", "Jumlah fitur terpilih")]):
        data = [runs.loc[runs.variant == v, m].values for v in order]
        try:
            ax.boxplot(data, tick_labels=order)
        except TypeError:
            ax.boxplot(data, labels=order)
        if m == "macro_f1":
            ax.axhline(base["macro_f1"], ls="--", color="red", lw=1, label="ALL")
            ax.legend()
        ax.set_title(lab); ax.grid(alpha=.3)
    fig.suptitle(f"Distribusi hasil per konfigurasi - {title}")
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, "plot_boxplots.png"), dpi=200)
    plt.close(fig)

    m = runs.groupby("variant")["fitness"].mean()
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot([0, 1], [m["V0"], m["V1"]], "o-", label="LS off (V0 -> V1)")
    ax.plot([0, 1], [m["V2"], m["V3"]], "s-", label="LS on (V2 -> V3)")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["LF off", "LF on"])
    ax.set_ylabel("Rata-rata fitness (lebih kecil lebih baik)")
    ax.set_title(f"Plot interaksi LF x LS - {title}"); ax.grid(alpha=.3); ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, "plot_interaction.png"), dpi=200)
    plt.close(fig)


def print_summary(runs, contrasts, base, title):
    print(f"\n--- Ringkasan {title} (rata-rata +- sd per konfigurasi) ---")
    agg = runs.groupby("variant").agg(
        fitness=("fitness", "mean"), fitness_sd=("fitness", "std"),
        macro_f1=("macro_f1", "mean"), n_sel=("n_selected", "mean"),
        fpr=("fpr", "mean"), time_s=("search_wall_s", "mean"))
    print(agg.round(5).to_string())
    print(f"ALL features: macro_f1={base['macro_f1']:.4f}, fpr={base['fpr']:.4f}")
    print(f"\n--- Kontras ablasi (fitness = primer; lainnya eksploratif) ---")
    cols = ["metric", "contrast", "mean", "ci95_low", "ci95_high", "wins", "ties", "losses",
            "p_primary", "p_holm", "rank_biserial"]
    print(contrasts[cols].to_string(index=False, float_format=lambda x: f"{x:.5g}"))


def main():
    args = parse_args()
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=args.threads):
        t0 = time.time()
        bundles = []
        if args.dataset in ("unsw", "both"):
            unsw_bundle = load_unsw(args.unsw_train, args.unsw_test,
                                    dedup_dev=not args.no_dedup_unsw)
            bundles.append(("unsw", unsw_bundle, "UNSW-NB15"))
        if args.dataset in ("cicids", "both"):
            cicids_bundle = load_cicids(args.cicids, split_seed=2026,
                                        test_csv=args.cicids_test, manifest_path=args.cicids_manifest)
            if args.profile == "main":
                manifest = cicids_bundle.info["partition_manifest"]
                selection = manifest["selection"]
                if (selection["target_total_rows"] != 126039 or selection["seed"] != 202601
                        or selection["target_dev_rows"] != 88227
                        or selection["target_test_rows"] != 37812
                        or manifest["seed"] != 202601 or manifest["split"]["seed"] != 202601):
                    raise ValueError("Profil main memerlukan target CIC 126.039 dan seed subsampling/SGKF 202601")
            bundles.append(("cicids", cicids_bundle, "CIC-IDS2017"))
        # Seluruh berkas dimuat dan identitas partisi diperiksa sebelum pencarian.
        for _, _, folder in bundles:
            target = Path(args.out) / folder
            if target.is_dir() and any(target.iterdir()):
                raise FileExistsError(f"Direktori hasil tidak kosong: {target}; pilih --out baru")
        for name, bundle, folder in bundles:
            run_dataset(name, bundle, args, os.path.join(args.out, folder))
        print(f"\nSelesai dalam {(time.time() - t0) / 60:.1f} menit. Hasil: {args.out}")


if __name__ == "__main__":
    main()
