"""Reconnaissance probe v2: CVAE vs Sundael-ref, built with NO pandas
re-indexing step between the two models' arrays (that's what silently broke
the v1 probe) -- positional alignment only, verified by exact list-equality
asserts against calculate_metrics.disaggregate_test_set's own raw outputs
and sundael_metrics.py's own officially-proven-correct functions.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "notebooks"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import polars as pl
import torch

from calculate_metrics import discover_manifest, disaggregate_test_set, active_targets
from sundael_metrics import load_gold, build_true, build_pred, PRED_DIR

GOLD = "/mnt/custom-file-systems/efs/fs-0e26e28a2c1df7f40/eda-gold-layer/fleet_gold_layer_15min.parquet"

print("[probe2] CVAE raw inference...", flush=True)
manifest = discover_manifest()
row = manifest[
    (manifest.run_name == "baseline_cvae_dual_physmask-pw=0.0") & (manifest.seed == 0)
].iloc[0]
true_denorm, pred_denorm, cvae_ids, cvae_timestamps = disaggregate_test_set(row)
targets = active_targets()
pv_idx = targets.index("pv")
n_q = pred_denorm.shape[1] // len(targets)
q50 = n_q // 2
p_cvae_raw = pred_denorm[:, pv_idx * n_q + q50, :].numpy()  # [N,T], positional order = cvae_ids x cvae_timestamps
true_pv_raw = true_denorm[:, 1, :].numpy()
strict_mask_raw = true_denorm[:, 2, :].numpy().astype(bool)
cvae_ids = [str(u) for u in cvae_ids]
cvae_ts_raw = pd.to_datetime(list(cvae_timestamps), utc=True)

print("[probe2] official Sundael truth/pred...", flush=True)
G = load_gold()
members = json.loads((PRED_DIR / "sundael_membership.json").read_text())
true_off, users_off = build_true(G, members["seen_ids"])
pred_df = pd.read_parquet(PRED_DIR / "pred_generation_ref.parquet")
pred_off = build_pred(pred_df, users_off, G["target_ts"])

# --- hard verification: positional (not just set) equality, no reindex trust ---
assert cvae_ids == users_off, "user ORDER mismatch between CVAE raw output and sundael_metrics"
assert len(cvae_ts_raw) == len(G["target_ts"])
assert (cvae_ts_raw == G["target_ts"]).all(), "timestamp ORDER mismatch"
print(f"[probe2] verified: {len(cvae_ids)} users x {len(cvae_ts_raw)} timesteps, identical order, no reindex needed")

true_pv = true_off[:, 1, :]
loose_mask = true_off[:, 2, :].astype(bool)
pred_sun = pred_off[:, 0, :]

# sanity cross-check: true_pv (official) should equal true_pv_raw (cvae's own) everywhere both masks agree
diff = np.abs(true_pv - true_pv_raw)
print(f"[probe2] truth cross-check: max abs diff where both masked = "
      f"{diff[strict_mask_raw & loose_mask].max():.3f} W (should be ~0)")

weather = (
    pl.scan_parquet(GOLD)
    .filter(pl.col("user_id").cast(pl.Utf8).is_in(users_off))
    .select(["user_id", "timestamp", "clearsky_index_mean", "is_clear_sky_day", "cloud_cover_low_om_mean"])
    .collect().to_pandas()
)
weather["user_id"] = weather["user_id"].astype(str)
weather["timestamp"] = pd.to_datetime(weather["timestamp"], utc=True)
csi = weather.pivot(index="timestamp", columns="user_id", values="clearsky_index_mean").reindex(
    index=cvae_ts_raw, columns=users_off).to_numpy()
cloud = weather.pivot(index="timestamp", columns="user_id", values="cloud_cover_low_om_mean").reindex(
    index=cvae_ts_raw, columns=users_off).to_numpy()

np.savez(
    "notebooks/cvae_vs_sundael_probe_v2.npz",
    users=np.array(users_off), ts=cvae_ts_raw.values.astype("datetime64[ns]"),
    true=true_pv, strict_mask=strict_mask_raw, loose_mask=loose_mask,
    pred_cvae=p_cvae_raw, pred_sun=pred_sun, csi=csi, cloud=cloud,
)
print("[probe2] saved VERIFIED notebooks/cvae_vs_sundael_probe_v2.npz")

both = strict_mask_raw & loose_mask
rmse = lambda t, p, m: np.sqrt(np.mean((t[m] - p[m]) ** 2))
print(f"[probe2] sanity -- shared-mask RMSE: cvae={rmse(true_pv, p_cvae_raw, both):.1f}  sundael={rmse(true_pv, pred_sun, both):.1f}")
