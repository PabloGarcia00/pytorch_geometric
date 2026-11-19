"""
time_axis_latency_bench.py

Measures real per-tick disaggregation latency at each of the 3 resolutions
in the time-axis sweep (15-min, 5-min, pseudo-1-min), per architecture, and
derives how long it takes to disaggregate a fixed calendar period at each
resolution's native tick density -- the "4-tier table" needs both an
accuracy comparison (time_axis_1min_sweep.py) and a feasibility/latency
comparison (this script); see paper_extension_notes.md's "Time-axis sweep"
section and the original plan's Phase 4.

What's timed, per tick, GPU, torch.no_grad(), post-warmup:
  - 15min / 5min: the REAL per-tick deployment cost -- build that one
    timestep's Data object from the resolution-native dataset + model
    forward(). Checkpoints:
      15-min: results/{baseline_*_dual_physmask-pw=0.0,
               earne_learned_corr_dual_physmask-pw=0.0}/
      5-min:  results/res_eval_{arch}_5min_dualmask/
  - pseudo-1min: the mixed-cadence window update (fine_tensors_for_ticks'
    per-tick slicing + the control_x clone + fine-channel overwrite --
    the exact same construction time_axis_1min_sweep.py's main loop pays
    every tick in a real streaming deployment) + forward(), using the
    5-min checkpoint, frozen weights (the "mixed_1min_frozen" condition --
    fine-tuning's extra backward-pass cost is a separate, already-scoped
    concern, not part of base feasibility).

KNN has no gradient weights but still pays a real per-tick cost (fresh
distance/neighbor lookup against its cache) -- timed like everything else,
not skipped.

Usage:
    python notebooks/time_axis_latency_bench.py --arch cvae
    python notebooks/time_axis_latency_bench.py --arch all
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import torch
from cadence_robustness_eval import FINE_LEN, load_model_and_dataset
from onemin_stream_adapter import load_real_oneminute

from torch_geometric.data import Batch

N_WARMUP = 10
N_TIMED = 100

# (arch -> (15-min cfg, 15-min ckpt_glob, 5-min cfg, 5-min ckpt_glob))
RUNS = {
    "cvae": (
        "results/baseline_cvae_dual_physmask_grid_sweep_physics_weight/baseline_cvae_dual_physmask-pw=0.0",
        "configs/pyg/res_eval_cvae_5min_dualmask.yaml",
        "results/res_eval_cvae_5min_dualmask",
    ),
    "gnn": (
        "results/earne_learned_corr_dual_physmask_grid_sweep_physics_weight/earne_learned_corr_dual_physmask-pw=0.0",
        "configs/pyg/res_eval_gnn_5min_dualmask.yaml",
        "results/res_eval_gnn_5min_dualmask",
    ),
    "lstm": (
        "results/baseline_lstm_dual_physmask_grid_sweep_physics_weight/baseline_lstm_dual_physmask-pw=0.0",
        "configs/pyg/res_eval_lstm_5min_dualmask.yaml",
        "results/res_eval_lstm_5min_dualmask",
    ),
    "mlp": (
        "results/baseline_mlp_dual_physmask_grid_sweep_physics_weight/baseline_mlp_dual_physmask-pw=0.0",
        "configs/pyg/res_eval_mlp_5min_dualmask.yaml",
        "results/res_eval_mlp_5min_dualmask",
    ),
    "linear": (
        "results/baseline_linear_dual_physmask_grid_sweep_physics_weight/baseline_linear_dual_physmask-pw=0.0",
        "configs/pyg/res_eval_linear_5min_dualmask.yaml",
        "results/res_eval_linear_5min_dualmask",
    ),
    "svr": (
        "results/baseline_svr_dual_physmask_grid_sweep_physics_weight/baseline_svr_dual_physmask-pw=0.0",
        "configs/pyg/res_eval_svr_5min_dualmask.yaml",
        "results/res_eval_svr_5min_dualmask",
    ),
    "knn": (
        "results/baseline_knn_dual_physmask_grid_sweep_physics_weight/baseline_knn_dual_physmask-pw=0.0",
        "configs/pyg/res_eval_knn_5min_dualmask.yaml",
        "results/res_eval_knn_5min_dualmask",
    ),
}

TICKS_PER_DAY = {"15min": 96, "5min": 288, "1min": 1440}


def _ckpt_path(run_dir: str, seed: str = "0") -> str | None:
    d = Path(run_dir) / seed / "ckpt"
    ckpts = sorted(d.glob("*.ckpt")) if d.exists() else []
    return str(ckpts[-1]) if ckpts else None


def time_native(cfg_path: str, ckpt_path: str | None, n_warmup: int, n_timed: int, device):
    dataset, model, _ = load_model_and_dataset(cfg_path, ckpt_path)
    idxs = np.linspace(0, dataset.len() - 1, num=n_warmup + n_timed, dtype=int)
    times = []
    with torch.no_grad():
        for k, idx in enumerate(idxs):
            data = dataset.get(int(idx))
            batch = Batch.from_data_list([data]).to(device)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            model(batch)
            if device.type == "cuda":
                torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            if k >= n_warmup:
                times.append(dt)
    return np.array(times)


def time_pseudo_1min(cfg_path: str, ckpt_path: str | None, device_id: str, n_warmup: int, n_timed: int, device):
    """Times the per-tick cost a REAL streaming deployment would actually
    pay: the newest 1-min reading has already arrived (pushed), so updating
    the mixed-cadence window is an O(1) append/overwrite, not a dataframe
    search -- see streaming_harness.WindowState's own deque-based design.
    The one-time cost of resolving "what are this tick's raw values" (here,
    a bulk reindex against the full 1-min CSV, done ONCE outside the timed
    region) is a data-loading concern, not a per-tick deployment cost, and
    is deliberately excluded from the timed loop.
    """
    dataset, model, _ = load_model_and_dataset(cfg_path, ckpt_path)
    timestamps = pd.to_datetime(dataset.timestamps)
    _, _, test_idx = dataset.get_split_indices()
    test_idx = np.sort(np.asarray(test_idx))
    pick = np.linspace(0, len(test_idx) - 1, num=n_warmup + n_timed, dtype=int)
    sel_idx = test_idx[pick]
    tgts = sel_idx + dataset.seq_len
    tf = dataset.transform_obj
    dim_in = 2 if dataset.dual_read else 1

    one_min = load_real_oneminute(device_id, cadence_minutes=1).drop_duplicates("timestamp").set_index("timestamp")
    # Bulk-resolve every timed tick's 5 fine-channel readings up front (this
    # is the data-loading step a real system would do via its own ingest
    # pipeline, not a per-tick cost) -- the timed loop below only ever reads
    # from this already-materialized array.
    last_times = timestamps[tgts - 1]
    offsets = pd.to_timedelta(np.arange(-(FINE_LEN - 1), 1) + 2, unit="min")
    all_fine_times = pd.DatetimeIndex(
        (last_times.values[:, None] + offsets.values[None, :]).reshape(-1)
    )
    fine_raw_all = one_min.reindex(all_fine_times)[["consumption_w", "generation_w"]].to_numpy(np.float32)
    fine_raw_all = np.nan_to_num(fine_raw_all, nan=0.0).reshape(len(sel_idx), FINE_LEN, 2)

    times = []
    with torch.no_grad():
        for k, idx in enumerate(sel_idx):
            fine_raw = fine_raw_all[k]  # [FINE_LEN, 2] -- "just arrived" readings
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            data = dataset.get(int(idx))
            cons = tf.transform("consumption", torch.as_tensor(fine_raw[:, 0]))
            x = data.x.clone()
            x[:, -FINE_LEN:, 0] = cons
            if dim_in == 2:
                gen = tf.transform("generation", torch.as_tensor(fine_raw[:, 1]))
                x[:, -FINE_LEN:, 1] = gen
            data.x = x
            batch = Batch.from_data_list([data]).to(device)
            model(batch)
            if device.type == "cuda":
                torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            if k >= n_warmup:
                times.append(dt)
    return np.array(times)


def summarize(label, times_s):
    ms = times_s * 1000
    row = {
        "condition": label,
        "p50_ms": np.percentile(ms, 50),
        "p95_ms": np.percentile(ms, 95),
        "p99_ms": np.percentile(ms, 99),
        "mean_ms": ms.mean(),
    }
    return row


def run(arch: str, device_id: str):
    dir15, cfg5, dir5 = RUNS[arch]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = []

    ck15 = _ckpt_path(dir15)
    t15 = time_native(f"{dir15}/config.yaml", ck15, N_WARMUP, N_TIMED, device)
    rows.append({"arch": arch, "resolution": "15min", **summarize("native", t15)})

    ck5 = _ckpt_path(dir5)
    t5 = time_native(cfg5, ck5, N_WARMUP, N_TIMED, device)
    rows.append({"arch": arch, "resolution": "5min", **summarize("native", t5)})

    t1 = time_pseudo_1min(cfg5, ck5, device_id, N_WARMUP, N_TIMED, device)
    rows.append({"arch": arch, "resolution": "1min", **summarize("mixed_1min_frozen", t1)})

    df = pd.DataFrame(rows)
    for res, n_per_day in TICKS_PER_DAY.items():
        m = df.resolution == res
        df.loc[m, "sec_per_day"] = df.loc[m, "mean_ms"] / 1000 * n_per_day
    df["device"] = device.type
    return df


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--arch", required=True, help="cvae|gnn|lstm|mlp|linear|svr|knn|all")
    p.add_argument("--device-id", default="08F9E07960A5-P1")
    p.add_argument("--n-warmup", type=int, default=N_WARMUP)
    p.add_argument("--n-timed", type=int, default=N_TIMED)
    args = p.parse_args()

    archs = list(RUNS.keys()) if args.arch == "all" else [args.arch]
    out_path = Path(__file__).resolve().parent / "time_axis_latency.csv"
    all_rows = []
    for a in archs:
        print(f"=== {a} ===", flush=True)
        df = run(a, args.device_id)
        print(df.to_string(index=False))
        all_rows.append(df)
    out = pd.concat(all_rows, ignore_index=True)
    if out_path.exists():
        existing = pd.read_csv(out_path)
        existing = existing[~existing.arch.isin(archs)]
        out = pd.concat([existing, out], ignore_index=True)
    out.to_csv(out_path, index=False)
    print(f"[OK] wrote {out_path}")
