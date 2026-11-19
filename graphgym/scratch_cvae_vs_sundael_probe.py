"""Reconnaissance probe: where does CVAE (our best model) beat/lose to
Sundael (sundael_ref, the industry-grade physics baseline), and under what
conditions? Exploratory -- feeds a future paper-grade analysis, not a final
result itself.

Pulls real per-timestep CVAE predictions (reusing calculate_metrics.py's
disaggregate_test_set on the baseline_cvae_dual_physmask-pw=0.0/seed=0 run)
and aligns them against Sundael's saved pred_generation_ref.parquet (the
fleet-wide-leave-one-out-fixed variant) + gold-layer ground truth, on the
common (user, timestamp) pairs. Both are scored against the same PV target
(inverter_w).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "notebooks"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import polars as pl
import torch

from calculate_metrics import discover_manifest, disaggregate_test_set, active_targets

GOLD = "/mnt/custom-file-systems/efs/fs-0e26e28a2c1df7f40/eda-gold-layer/fleet_gold_layer_15min.parquet"
SUNDAEL_REF = "results/sundael_transfer/pred_generation_ref.parquet"

print("[probe] loading CVAE predictions (baseline_cvae_dual_physmask-pw=0.0, seed 0)...", flush=True)
manifest = discover_manifest()
row = manifest[
    (manifest.run_name == "baseline_cvae_dual_physmask-pw=0.0") & (manifest.seed == 0)
].iloc[0]
true_denorm, pred_denorm, user_ids, timestamps = disaggregate_test_set(row)

targets = active_targets()
pv_idx = targets.index("pv")
n_q = pred_denorm.shape[1] // len(targets)
q50 = n_q // 2  # middle quantile index within each target's block
cvae_pv_pred = pred_denorm[:, pv_idx * n_q + q50, :].numpy()  # [N, T]
true_pv = true_denorm[:, 1, :].numpy()  # [N, T]
mask = true_denorm[:, 2, :].numpy().astype(bool)  # [N, T]

cvae_user_ids = [str(u) for u in user_ids]
cvae_ts = pd.to_datetime([t for t in timestamps], utc=True)
print(f"[probe] CVAE: {len(cvae_user_ids)} users x {len(cvae_ts)} timesteps", flush=True)

cvae_pred_df = pd.DataFrame(cvae_pv_pred, index=cvae_user_ids, columns=cvae_ts)
true_df = pd.DataFrame(true_pv, index=cvae_user_ids, columns=cvae_ts)
mask_df = pd.DataFrame(mask, index=cvae_user_ids, columns=cvae_ts)

print("[probe] loading Sundael ref predictions + weather covariates...", flush=True)
sun_pred = pd.read_parquet(SUNDAEL_REF)
sun_pred.index = sun_pred.index.astype(str)
sun_pred.columns = pd.to_datetime(sun_pred.columns, utc=True)

common_users = sorted(set(cvae_user_ids) & set(sun_pred.index))
common_ts = cvae_ts.intersection(sun_pred.columns)
print(f"[probe] common: {len(common_users)} users x {len(common_ts)} timesteps", flush=True)

t_true = true_df.loc[common_users, common_ts].to_numpy()
t_mask = mask_df.loc[common_users, common_ts].to_numpy()
p_cvae = cvae_pred_df.loc[common_users, common_ts].to_numpy()
p_sun = sun_pred.loc[common_users, common_ts].to_numpy()

weather = (
    pl.scan_parquet(GOLD)
    .filter(pl.col("user_id").cast(pl.Utf8).is_in(common_users))
    .select(["user_id", "timestamp", "clearsky_index_mean", "is_clear_sky_day", "cloud_cover_low_om_mean"])
    .collect()
    .to_pandas()
)
weather["user_id"] = weather["user_id"].astype(str)
weather["timestamp"] = pd.to_datetime(weather["timestamp"], utc=True)
csi = weather.pivot(index="timestamp", columns="user_id", values="clearsky_index_mean").reindex(
    index=common_ts, columns=common_users
).to_numpy()
cloud = weather.pivot(index="timestamp", columns="user_id", values="cloud_cover_low_om_mean").reindex(
    index=common_ts, columns=common_users
).to_numpy()

np.savez(
    "notebooks/cvae_vs_sundael_probe.npz",
    users=np.array(common_users),
    ts=common_ts.values.astype("datetime64[ns]"),
    true=t_true, mask=t_mask, pred_cvae=p_cvae, pred_sun=p_sun,
    csi=csi, cloud=cloud,
)
print("[probe] saved notebooks/cvae_vs_sundael_probe.npz", flush=True)
