"""Reconnaissance probe v3: CVAE vs Sundael-ref, using a FIXED, verified
per-node reshape (see paper_extension_notes.md / the session note on
disaggregate_test_set's reshape bug -- PyG's Batch.from_data_list
concatenates graph-major, so the per-batch reshape must be
(t_per_batch, num_nodes, F).permute(1,2,0), not (num_nodes, t_per_batch, F)
-- the latter silently scrambles which household each per-household row
represents whenever cfg.train.batch_size != num_nodes, though it leaves the
POOLED metrics untouched (same elements, consistent pred/true pairing,
just a relabeling). Verified against raw gold-layer inverter_w directly.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "notebooks"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import polars as pl
import torch
from torch_geometric.loader import DataLoader as PyGDataLoader
from torch_geometric.graphgym.config import cfg, load_cfg
from torch_geometric.graphgym.model_builder import create_model
from torch_geometric.graphgym.loader import create_dataset

from calculate_metrics import discover_manifest, active_targets, _load_state_dict
from sundael_metrics import load_gold, build_true, build_pred, PRED_DIR

GOLD = "/mnt/custom-file-systems/efs/fs-0e26e28a2c1df7f40/eda-gold-layer/fleet_gold_layer_15min.parquet"


def disaggregate_fixed(row):
    cfg.set_new_allowed(True)
    load_cfg(cfg, argparse.Namespace(cfg_file=str(row["config_path"]), opts=[]))
    cfg.out_dir = str(Path(row["config_path"]).parent)
    cfg.num_workers = 0
    cfg.accelerator = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(cfg.accelerator)
    targets = active_targets()
    n_q = cfg.model.n_quantiles

    dataset = create_dataset()
    train_idx, val_idx, test_idx = dataset.get_split_indices()
    eval_idx = val_idx + test_idx
    eval_loader = PyGDataLoader(
        dataset[torch.tensor(eval_idx, dtype=torch.long)],
        batch_size=cfg.train.batch_size, shuffle=False, num_workers=0, pin_memory=True,
    )
    model = create_model()
    _load_state_dict(row["ckpt_path"], model)
    model = model.to(device).eval()

    true_chunks, pred_chunks = [], []
    with torch.no_grad():
        for batch in eval_loader:
            batch = batch.to(device)
            pred, true = model(batch)
            tb = pred.shape[0] // dataset.num_nodes
            N = dataset.num_nodes
            pred_chunks.append(pred.reshape(tb, N, n_q * len(targets)).permute(1, 2, 0).cpu())
            true_chunks.append(true.reshape(tb, N, 4).permute(1, 2, 0).cpu())
    pred = torch.cat(pred_chunks, dim=2)
    true = torch.cat(true_chunks, dim=2)

    t = dataset.transform_obj
    pred_denorm = torch.cat(
        [t.inverse_transform(name, pred[:, i * n_q:(i + 1) * n_q]) for i, name in enumerate(targets)], dim=1
    )
    true_denorm = torch.cat(
        [t.inverse_transform("load", true[:, [0]]), t.inverse_transform("pv", true[:, [1]]),
         true[:, [2]], t.inverse_transform("net_demand", true[:, [3]])], dim=1,
    )
    timestamps = [dataset.timestamps[i + dataset.seq_len] for i in eval_idx]
    return true_denorm, pred_denorm, [str(u) for u in dataset.active_ids], timestamps, targets, n_q


print("[probe3] CVAE raw inference (FIXED reshape)...", flush=True)
manifest = discover_manifest()
row = manifest[(manifest.run_name == "baseline_cvae_dual_physmask-pw=0.0") & (manifest.seed == 0)].iloc[0]
true_denorm, pred_denorm, cvae_ids, cvae_timestamps, targets, n_q = disaggregate_fixed(row)
pv_idx = targets.index("pv")
p_cvae_raw = pred_denorm[:, pv_idx * n_q + n_q // 2, :].numpy()
true_pv_raw = true_denorm[:, 1, :].numpy()
strict_mask_raw = true_denorm[:, 2, :].numpy().astype(bool)
cvae_ts_raw = pd.to_datetime(list(cvae_timestamps), utc=True)

print("[probe3] official Sundael truth/pred...", flush=True)
G = load_gold()
members = json.loads((PRED_DIR / "sundael_membership.json").read_text())
true_off, users_off = build_true(G, members["seen_ids"])
pred_df = pd.read_parquet(PRED_DIR / "pred_generation_ref.parquet")
pred_off = build_pred(pred_df, users_off, G["target_ts"])

assert cvae_ids == users_off
assert (cvae_ts_raw == G["target_ts"]).all()

true_pv = true_off[:, 1, :]
loose_mask = true_off[:, 2, :].astype(bool)
pred_sun = pred_off[:, 0, :]

diff = np.abs(true_pv - true_pv_raw)
both0 = strict_mask_raw & loose_mask
print(f"[probe3] truth cross-check (should be ~0 now): max abs diff = {diff[both0].max():.4f} W")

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
is_clear = weather.pivot(index="timestamp", columns="user_id", values="is_clear_sky_day").reindex(
    index=cvae_ts_raw, columns=users_off).to_numpy()

np.savez(
    "notebooks/cvae_vs_sundael_probe_v3.npz",
    users=np.array(users_off), ts=cvae_ts_raw.values.astype("datetime64[ns]"),
    true=true_pv, strict_mask=strict_mask_raw, loose_mask=loose_mask,
    pred_cvae=p_cvae_raw, pred_sun=pred_sun, csi=csi, cloud=cloud, is_clear=is_clear,
)
print("[probe3] saved VERIFIED notebooks/cvae_vs_sundael_probe_v3.npz", flush=True)
rmse = lambda t, p, m: np.sqrt(np.mean((t[m] - p[m]) ** 2))
print(f"[probe3] shared-mask RMSE: cvae={rmse(true_pv, p_cvae_raw, both0):.1f}  sundael={rmse(true_pv, pred_sun, both0):.1f}")
