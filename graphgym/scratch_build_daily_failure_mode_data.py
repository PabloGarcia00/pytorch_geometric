"""scratch_build_daily_failure_mode_data.py

The ACTUAL fix for lme4_mixed_effects_analysis.ipynb's Section 13-14: the
original version collapsed clearsky_index/cloud_cover to one static number
per household, which is perfectly collinear with household identity and
carries zero within-household information -- the model could only ever
attribute it to between-household variation, and (1|household) correctly
absorbed everything else, explaining the "user id absorbs all the
variance" symptom.

This script instead pulls real per-timestep residuals for all 7
architectures (reference condition: dual-read, hard-masked, weather off,
pw=0.0, all 3 seeds -- the same condition the rest of the notebook uses)
via calculate_metrics.disaggregate_test_set() (already fixed for the
graph-major reshape bug earlier this session -- reused as-is here, not
reimplemented), and aggregates to **household x local-day** rather than
collapsing the whole window to one number. Weather covariates are
computed per household-day (so they vary across ~328 days per household,
not once per household), giving the mixed model genuine within-household
temporal variation to test against -- the design that can actually ask
"does a cloudier day increase error for this household, holding household
identity fixed," which the static-covariate version structurally could not.

A `(1 | day)` random effect is added on top of the usual household/arch/
seed crossed effects in the R notebook, since weather on a given day is
shared across every household (regional, not household-specific) -- this
explicitly separates "that day was hard for everyone" from "this household
is hard regardless of day."

Usage:
    python scratch_build_daily_failure_mode_data.py
"""
import sys
from pathlib import Path
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parent / "notebooks"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import polars as pl

from calculate_metrics import discover_manifest, disaggregate_test_set, active_targets

AMSTERDAM = ZoneInfo("Europe/Amsterdam")
GOLD = "/mnt/custom-file-systems/efs/fs-0e26e28a2c1df7f40/eda-gold-layer/fleet_gold_layer_15min.parquet"
TICKS_PER_DAY = 96  # 15-min native resolution
MIN_TICKS_PER_DAY = 24  # require >=25% coverage for a household-day to count at all

PREFIX = {
    "cvae": "baseline_cvae", "gnn": "earne_learned_corr", "lstm": "baseline_lstm",
    "mlp": "baseline_mlp", "linear": "baseline_linear", "svr": "baseline_svr", "knn": "baseline_knn",
}


def extract_one(manifest, arch, seed):
    p = PREFIX[arch]
    rn = f"{p}_dual_physmask-pw=0.0"
    row = manifest[(manifest.run_name == rn) & (manifest.seed == seed)]
    if len(row) == 0:
        print(f"  [skip] {arch} seed={seed}: no manifest row for {rn}")
        return None
    row = row.iloc[0]
    result = disaggregate_test_set(row)
    if result is None:
        print(f"  [skip] {arch} seed={seed}: disaggregate_test_set returned None (no ckpt?)")
        return None
    true_denorm, pred_denorm, user_ids, timestamps = result
    targets = active_targets()
    pv_idx = targets.index("pv")
    n_q = pred_denorm.shape[1] // len(targets)
    pred_pv = pred_denorm[:, pv_idx * n_q + n_q // 2, :].numpy()
    true_pv = true_denorm[:, 1, :].numpy()
    mask = true_denorm[:, 2, :].numpy().astype(bool)
    return {
        "user_ids": [str(u) for u in user_ids],
        "ts": pd.to_datetime(list(timestamps), utc=True),
        "true": true_pv, "pred": pred_pv, "mask": mask,
    }


def to_daily_rows(arch, seed, data):
    ts = data["ts"]
    local_date = ts.tz_convert(AMSTERDAM).date
    local_date = np.array([d.isoformat() for d in local_date])

    err2 = (data["pred"] - data["true"]) ** 2
    rows = []
    for i, uid in enumerate(data["user_ids"]):
        m = data["mask"][i]
        if m.sum() == 0:
            continue
        df = pd.DataFrame({"date": local_date, "mask": m, "err2": err2[i]})
        df = df[df["mask"]]
        g = df.groupby("date")
        n_ticks = g.size()
        valid_days = n_ticks[n_ticks >= MIN_TICKS_PER_DAY].index
        rmse_day = np.sqrt(g["err2"].mean()).loc[valid_days]
        n_ticks = n_ticks.loc[valid_days]
        for date, rmse_val, n in zip(rmse_day.index, rmse_day.values, n_ticks.values):
            rows.append({
                "household": uid, "date": date, "arch": arch, "seed": seed,
                "rmse_day": rmse_val, "n_ticks": int(n),
                "coverage_day": n / TICKS_PER_DAY,
            })
    return rows


def main():
    print("[1/4] loading manifest and running inference for all (arch, seed)...", flush=True)
    manifest = discover_manifest()
    all_rows = []
    for arch in PREFIX:
        seeds = [0] if arch == "knn" else [0, 1, 2]
        for seed in seeds:
            print(f"  {arch} seed={seed}...", flush=True)
            data = extract_one(manifest, arch, seed)
            if data is None:
                continue
            all_rows.extend(to_daily_rows(arch, seed, data))
            if arch == "knn":
                # deterministic cache-fit -- replicate the single real fit
                # across seed labels 1,2 too, matching this project's
                # established "KNN has no real seed variation" convention
                # (see time_axis_1min_sweep.py's own comment) rather than
                # re-running an identical, wasteful cache-fit twice more.
                for fake_seed in (1, 2):
                    for r in to_daily_rows(arch, seed, data):
                        rr = dict(r)
                        rr["seed"] = fake_seed
                        all_rows.append(rr)

    daily = pd.DataFrame(all_rows)
    print(f"[2/4] {len(daily)} household-day rows across {daily.arch.nunique()} architectures, "
          f"{daily.household.nunique()} households, {daily.date.nunique()} days", flush=True)

    print("[3/4] joining per-household-day weather + static capacity...", flush=True)
    households = sorted(daily.household.unique())
    weather = (
        pl.scan_parquet(GOLD)
        .filter(pl.col("user_id").cast(pl.Utf8).is_in(households))
        .with_columns(pl.col("timestamp").dt.convert_time_zone("Europe/Amsterdam").dt.date().alias("date"))
        .group_by(["user_id", "date"])
        .agg(
            pl.col("clearsky_index_mean").mean().alias("csi_day"),
            pl.col("cloud_cover_low_om_mean").mean().alias("cloud_day"),
        )
        .collect().to_pandas()
    )
    weather["user_id"] = weather["user_id"].astype(str)
    weather["date"] = weather["date"].astype(str)
    daily = daily.merge(weather, left_on=["household", "date"], right_on=["user_id", "date"], how="left")
    daily = daily.drop(columns=["user_id"])

    # static household-level capacity (legitimately static -- a physical
    # property of the installation, not a time-varying covariate; computed
    # from the FULL val+test window, same definition as the earlier
    # household_covariates.csv)
    pv_all = (
        pl.scan_parquet(GOLD)
        .filter(pl.col("user_id").cast(pl.Utf8).is_in(households))
        .filter(pl.col("inverter_w") > 50)
        .group_by("user_id")
        .agg(pl.col("inverter_w").quantile(0.99).alias("capacity_w"))
        .collect().to_pandas()
    )
    pv_all["user_id"] = pv_all["user_id"].astype(str)
    daily = daily.merge(pv_all, left_on="household", right_on="user_id", how="left").drop(columns=["user_id"])

    out = Path("notebooks/household_day_failure_mode_data.csv")
    daily.to_csv(out, index=False)
    print(f"[4/4] [OK] wrote {out} ({len(daily)} rows)")
    print(daily.describe())


if __name__ == "__main__":
    main()
