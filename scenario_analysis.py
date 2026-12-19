"""Analisis deskriptif Proposal A. Tidak menjalankan pencarian atau uji tambahan."""
import math

import numpy as np
import pandas as pd

from .stats_analysis import VARIANTS, validate_runs

MAIN_SEEDS = tuple(range(1000, 1030))
SCENARIOS = ("test", "test_dedup", "test_no_overlap")


def classify_direction(effects):
    if len(effects) != 3 or not np.isfinite(effects).all():
        raise ValueError("Diperlukan tiga efek finite.")
    signs = set(np.sign(effects))
    if signs == {1}:
        return "consistent_positive"
    if signs == {-1}:
        return "consistent_negative"
    if signs == {0}:
        return "all_zero"
    if {-1, 1} <= signs:
        return "reversal"
    return "partial_positive" if 1 in signs else "partial_negative"


def scenario_analysis(frames, expected_seeds=MAIN_SEEDS):
    """Persamaan (3.5). Pasangkan dengan kunci eksplisit, tanpa pembulatan."""
    if set(frames) != set(SCENARIOS):
        raise ValueError("Tiga skenario UNSW wajib tersedia.")
    seeds = tuple(expected_seeds)
    reference = None
    effects = [{}, {}]
    rankings = []
    for scenario in SCENARIOS:
        frame = validate_runs(frames[scenario], ["macro_f1", "fitness"],
                              expected_seeds=seeds)
        if not frame.macro_f1.between(0, 1).all():
            raise ValueError("Macro-F1 harus dalam skala 0--1.")
        if "mask" not in frame or not frame["mask"].map(
            lambda m: isinstance(m, str) and "1" in m and set(m) <= {"0", "1"}
        ).all() or frame["mask"].str.len().nunique() != 1:
            raise ValueError("Mask biner tidak sah. Baca kolom mask sebagai str.")
        keys = frame.set_index(["seed", "variant"]).sort_index()
        identity = keys[["dataset", "mask", "fitness"]]
        if reference is None:
            reference = identity
        elif not identity.equals(reference):
            raise ValueError(f"Dataset, mask atau fitness berbeda pada {scenario}.")
        scores = keys.macro_f1.unstack("variant")
        means = {v: math.fsum(scores[v]) / len(seeds) for v in VARIANTS}
        for v in VARIANTS:
            rankings.append(dict(scenario=scenario, variant=v, mean_macro_f1=means[v],
                                 rank=1 + sum(x > means[v] for x in means.values())))
        for a, (on, off) in enumerate((("V1", "V0"), ("V3", "V2"))):
            effects[a][scenario] = 100 * math.fsum(scores[on] - scores[off]) / len(seeds)

    rows = []
    for a, effect in enumerate(effects):
        values = list(effect.values())
        rows.append(dict(ls_active=bool(a), n=len(seeds), contrast=f"Delta{a}",
                         **{k + "_pp": v for k, v in effect.items()},
                         min_pp=min(values), max_pp=max(values),
                         direction=classify_direction(values)))
    audit = dict(dataset=str(reference.dataset.iloc[0]), scenarios=list(SCENARIOS),
                 seeds=[int(s) for s in sorted(seeds)], rows_per_scenario=len(reference),
                 matched_masks=True, matched_fitness=True, complete_blocks=True)
    return pd.DataFrame(rows), pd.DataFrame(rankings), audit


def seed_sensitivity(runs):
    """Rerata kontras Y=-F pada 30 blok dan 25 blok yang bersarang di dalamnya."""
    frame = validate_runs(runs, ["fitness"], expected_seeds=MAIN_SEEDS)
    y = -frame.pivot(index="seed", columns="variant", values="fitness").sort_index()
    d0, d1 = y.V1 - y.V0, y.V3 - y.V2
    rows = []
    for label, delta in (("Delta0", d0), ("Delta1", d1), ("I", d1 - d0)):
        full = math.fsum(delta) / 30
        subset = math.fsum(delta.loc[1005:1029]) / 25
        rows.append(dict(dataset=frame.dataset.iloc[0], contrast=label,
                         mean_30=full, mean_25=subset, change_25_minus_30=subset-full,
                         sign_30=int(np.sign(full)), sign_25=int(np.sign(subset)),
                         sign_changed=np.sign(full) != np.sign(subset)))
    return pd.DataFrame(rows)
