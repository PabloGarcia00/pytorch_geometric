"""
time_axis_1min_sweep.py

Pseudo-1-minute leaf of the time-axis sweep (see paper_extension_notes.md,
"Time-axis sweep"). Starts from a 5-min-trained checkpoint (never modified --
weights are copied in memory) and evaluates it on the SAME contiguous stretch
of test-split ticks under four conditions:

  control_5min_frozen      clean 288x5-min window, frozen weights   (= B, reference)
  mixed_1min_frozen        last 5 slots replaced by the real 1-min readings
                           (283x5-min + 5x1-min), frozen weights    (= C1)
  control_5min_finetuned   clean window, online fine-tuning         (ablation: adaptation alone)
  mixed_1min_finetuned     mixed window, online fine-tuning         (= C2)

Fine-tuning is prequential: at each tick the model predicts first (scored),
then the truth for that tick "arrives" and the model takes an optimizer step
on the last --replay ticks (every --update-every ticks). Predictions never
see the truth they are scored against.

Real 1-min data comes from onemin_stream_adapter.load_real_oneminute() for
every training-population household whose raw device was matched by
map_devices_to_user_ids.py (notebooks/device_to_user_id.csv). Nodes without a
complete 1-min window at a tick are excluded (mask=0) from ALL four
conditions at that tick, so every condition is scored on identical rows.

Window alignment follows EARNeGraphDataset.get(): window = rows [idx, tgt),
target = row tgt. The 1-min slots default (--fine-offset 2) to the 5 raw readings whose median
IS the clean last 5-min slot (verified: the gold layer's 5-min value at T is
the median of the 1-min readings T-2..T+2), so information content is held
fixed and only cadence changes. --fine-offset 0 uses the trailing 5 minutes
ending at T instead.

Usage:
    python notebooks/time_axis_1min_sweep.py --arch cvae \
        --cfg configs/pyg/res_eval_cvae_5min_dualmask.yaml \
        --ckpt "results/res_eval_cvae_5min_dualmask/0/ckpt/epoch=25-step=179374.ckpt"
"""
import argparse
import copy
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import torch
from cadence_robustness_eval import FINE_LEN, load_model_and_dataset
from custom_graphgym.loader.graph_dataset import _encode_temporal
from custom_graphgym.metric.regression import DisaggregationMetrics
from custom_graphgym.target_utils import active_targets
from onemin_stream_adapter import load_real_oneminute

from torch_geometric.data import Batch
from torch_geometric.graphgym.config import cfg
from torch_geometric.graphgym.loss import compute_loss

MAP_CSV = Path(__file__).resolve().parent / "device_to_user_id.csv"
OUT_DIR = Path(__file__).resolve().parent / "time_axis_runs"
CONDITIONS = [
    "control_5min_frozen",
    "mixed_1min_frozen",
    "control_5min_finetuned",
    "mixed_1min_finetuned",
]


def fine_tensors_for_ticks(active_ids, last_slot_times: pd.DatetimeIndex, offset: int):
    """[n_ticks, N, FINE_LEN, 2] raw (consumption_w, generation_w) at 1-min,
    NaN where the household has no real reading (or is unmapped)."""
    dev = pd.read_csv(MAP_CSV)
    dev = dev[dev.match_frac >= 0.8].set_index("user_id")["device_id"]
    offsets = pd.to_timedelta(np.arange(-(FINE_LEN - 1), 1) + offset, unit="min")
    n, N = len(last_slot_times), len(active_ids)
    out = np.full((n, N, FINE_LEN, 2), np.nan, dtype=np.float32)
    all_times = (last_slot_times.values[:, None] + offsets.values[None, :]).reshape(-1)
    all_times = pd.DatetimeIndex(all_times, tz=last_slot_times.tz)
    n_mapped = 0
    for j, uid in enumerate(active_ids):
        key = int(float(uid))
        if key not in dev.index:
            continue
        df = load_real_oneminute(dev.loc[key], cadence_minutes=1)
        df = df.drop_duplicates("timestamp").set_index("timestamp")
        vals = df[["consumption_w", "generation_w"]].reindex(all_times).to_numpy(np.float32)
        out[:, j] = vals.reshape(n, FINE_LEN, 2)
        n_mapped += 1
    print(f"1-min data loaded for {n_mapped}/{N} nodes", flush=True)
    return out


def make_sample(dataset, idx, fine_raw, valid, mixed: bool, timestamps, offset: int):
    data = dataset.get(idx)
    tgt = idx + dataset.seq_len
    data.mask = data.mask & torch.as_tensor(valid)
    if mixed:
        tf = dataset.transform_obj
        fr = torch.as_tensor(fine_raw)  # [N, 5, 2]
        fr = torch.nan_to_num(fr, nan=0.0)
        cons = tf.transform("consumption", fr[..., 0])
        gen = tf.transform("generation", fr[..., 1])
        v = torch.as_tensor(valid)
        x = data.x.clone()
        x[v, -FINE_LEN:, 0] = cons[v]
        x[v, -FINE_LEN:, 1] = gen[v]
        data.x = x
        last = timestamps[tgt - 1]
        fine_times = pd.date_range(end=last + pd.Timedelta(minutes=offset), periods=FINE_LEN, freq="1min")
        temporal = data.temporal.clone()
        temporal[-FINE_LEN:] = _encode_temporal(pd.DatetimeIndex(fine_times))
        data.temporal = temporal
    return data


# Household-level rows need enough ticks to trust a per-household metric --
# mapped real-1-min coverage is sparse and uneven across nodes (see
# fine_tensors_for_ticks), so a household with only a handful of valid ticks
# would give a noisy, unstable RMSE rather than a real signal.
MIN_TICKS_PER_HOUSEHOLD = 50


def score(true_chunks, pred_chunks, uid_chunks, transform_obj, targets, n_q):
    """Returns {household: (metrics_dict, n_rows)}. "ALL" is the pooled-fleet
    row (same as before this patch, kept for the console preview and for any
    existing consumer that only wants the fleet-level number); every other key
    is a real household id with >= MIN_TICKS_PER_HOUSEHOLD valid ticks under
    this condition, scored independently -- this is what lets
    lme4_mixed_effects_analysis.ipynb's Section 12 use the same
    rmse ~ condition + (1|household) + (1|seed) template as every other
    intervention instead of a household-blind, seed-only proxy."""
    uids = np.concatenate(uid_chunks)
    true = torch.cat(true_chunks, dim=0).unsqueeze(-1)  # [rows, 4, 1]
    pred = torch.cat(pred_chunks, dim=0).unsqueeze(-1)

    def _score_subset(mask, n):
        t, p = true[mask], pred[mask]
        pred_denorm = torch.cat(
            [transform_obj.inverse_transform(name, p[:, i * n_q:(i + 1) * n_q])
             for i, name in enumerate(targets)], dim=1,
        )
        true_denorm = torch.cat(
            [transform_obj.inverse_transform("load", t[:, [0]]),
             transform_obj.inverse_transform("pv", t[:, [1]]),
             t[:, [2]],
             transform_obj.inverse_transform("net_demand", t[:, [3]])], dim=1,
        )
        metrics = DisaggregationMetrics.all(
            true_denorm.numpy(), pred_denorm.numpy(), targets=targets, n_quantiles=n_q,
            q50_idx=cfg.model.quantiles.index(0.5),
        )
        return metrics, n

    out = {"ALL": _score_subset(slice(None), len(uids))}
    for uid in np.unique(uids):
        m = uids == uid
        n = int(m.sum())
        if n < MIN_TICKS_PER_HOUSEHOLD:
            continue
        out[str(uid)] = _score_subset(torch.as_tensor(m), n)
    return out


def run(args):
    dataset, model, device = load_model_and_dataset(args.cfg, args.ckpt)
    transform_obj = dataset.transform_obj
    targets, n_q = active_targets(), cfg.model.n_quantiles
    timestamps = pd.to_datetime(dataset.timestamps)
    seed = Path(args.ckpt).parents[1].name

    # Full test range (47,304 ticks, ~5.5 months) turned out NOT feasible
    # wall-clock-wise for all 7 archs x 3 seeds -- reverted. Stratify by
    # calendar month instead: January (winter, low PV) and June (summer,
    # high PV) give a genuine seasonal contrast without the full-range
    # cost. January only exists in the chronological `test` split (Jan
    # 2026); June only exists in `val` (Jun 2025) -- `test` alone never
    # covers a summer month (see held_out_metrics.py's own val+test
    # rationale for the same reason) -- so this combines val_idx+test_idx,
    # exactly as that script does, to get both months at all.
    train_idx, val_idx, test_idx = dataset.get_split_indices()
    pool_idx = np.sort(np.concatenate([np.asarray(val_idx), np.asarray(test_idx)]))
    pool_tgts = pool_idx + dataset.seq_len
    pool_times = pd.DatetimeIndex(timestamps[pool_tgts - 1])
    periods = {m: pool_idx[pool_times.month == m] for m in args.months}
    for name, p_idx in zip(["january", "june"][: len(args.months)], periods.values()):
        if len(p_idx) == 0:
            print(f"WARNING: no ticks found for requested month in pool range "
                  f"{pool_times.min()}..{pool_times.max()}", flush=True)

    trainable = [p for p in model.parameters() if p.requires_grad]
    can_finetune = len(trainable) > 0 and cfg.model.type != "baseline_knn"
    init_state = copy.deepcopy(model.state_dict())
    conds = CONDITIONS if can_finetune else CONDITIONS[:2]
    if not can_finetune:
        print("no trainable parameters (cache-based model): fine-tuned conditions skipped", flush=True)

    month_name = {1: "january", 6: "june"}
    all_rows = []
    for month, test_idx_period in periods.items():
        period_label = month_name.get(month, str(month))
        if len(test_idx_period) == 0:
            continue
        test_idx_period = np.sort(test_idx_period)
        tgts = test_idx_period + dataset.seq_len
        last_slot_times = pd.DatetimeIndex(timestamps[tgts - 1])
        fine_all = fine_tensors_for_ticks(dataset.active_ids, last_slot_times, args.fine_offset)  # [T, N, 5, 2]
        fine_ok = ~np.isnan(fine_all).any(axis=(2, 3))  # [T, N]
        truth_ok = dataset.mask_data[tgts].numpy()  # [T, N]
        sel = np.arange(len(test_idx_period))
        print(f"[{period_label}] ticks {timestamps[tgts[0]]} .. {timestamps[tgts[-1]]}; "
              f"{len(sel)} ticks, usable node-ticks={(fine_ok & truth_ok).sum()}", flush=True)

        # alignment sanity: median of the 5 fine consumption values vs the clean 5-min last slot
        any_ok = np.where(fine_ok[sel].any(axis=0))[0]
        if len(any_ok):
            j = any_ok[0]
            ok_t = sel[fine_ok[sel, j]][:200]
            if len(ok_t):
                raw5 = transform_obj.inverse_transform(
                    "consumption", dataset.consumption_scaled[tgts[ok_t] - 1, j]).numpy()
                med1 = np.median(fine_all[ok_t, j, :, 0], axis=1)
                print(f"[{period_label}] alignment check node {dataset.active_ids[j]}: "
                      f"corr(5-min last slot, median of 1-min)={np.corrcoef(raw5, med1)[0, 1]:.4f}, "
                      f"median abs diff={np.median(np.abs(raw5 - med1)):.1f} W", flush=True)

        # Each period is a separate, non-contiguous episode (different
        # calendar year even, for Jan vs Jun) -- fine-tuned models reset to
        # the frozen checkpoint's init_state at the start of every period,
        # so June's online adaptation never carries over state accumulated
        # during January (and vice versa).
        acc = {c: ([], [], []) for c in conds}
        ft_models = {}
        for c in conds:
            if c.endswith("finetuned"):
                m = copy.deepcopy(model)
                m.load_state_dict(init_state)
                opt = torch.optim.Adam([p for p in m.parameters() if p.requires_grad], lr=args.lr)
                ft_models[c] = (m, opt, [])

        t0 = time.time()
        for k, s in enumerate(sel):
            idx, valid = int(test_idx_period[s]), fine_ok[s] & truth_ok[s]
            if not valid.any():
                continue
            samples = {
                False: make_sample(dataset, idx, fine_all[s], valid, False, timestamps, args.fine_offset),
                True: make_sample(dataset, idx, fine_all[s], valid, True, timestamps, args.fine_offset),
            }
            for c in conds:
                mixed = c.startswith("mixed")
                data = samples[mixed]
                m = ft_models[c][0] if c in ft_models else model
                m.eval()
                with torch.no_grad():
                    batch = Batch.from_data_list([data.clone()]).to(device)
                    pred, true = m(batch)
                v = torch.as_tensor(valid)
                acc[c][0].append(true.cpu()[v])
                acc[c][1].append(pred.cpu()[v])
                acc[c][2].append(np.asarray(dataset.active_ids)[valid])
                if c in ft_models:  # truth "arrives" only now -> update for future ticks
                    _, opt, buf = ft_models[c]
                    buf.append(data)
                    del buf[:-args.replay]
                    if (k + 1) % args.update_every == 0:
                        m.train()
                        opt.zero_grad()
                        total = 0.0
                        for d in buf:
                            b = Batch.from_data_list([d.clone()]).to(device)
                            p, t = m(b)
                            loss, _ = compute_loss(p, t)
                            (loss / len(buf)).backward()
                            total += float(loss)
                        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                        opt.step()
            if (k + 1) % 50 == 0:
                print(f"[{period_label}] tick {k + 1}/{len(sel)}  {time.time() - t0:.0f}s", flush=True)
        elapsed_s = time.time() - t0

        for c in conds:
            by_household = score(*acc[c], transform_obj, targets, n_q)
            n_hh = len(by_household) - 1  # exclude "ALL"
            print(f"[{period_label}/{c}] {n_hh} households with "
                  f">= {MIN_TICKS_PER_HOUSEHOLD} ticks scored individually", flush=True)
            for household, (metrics, n_rows) in by_household.items():
                for target, tm in metrics.items():
                    for metric, value in tm.items():
                        all_rows.append(dict(
                            arch=args.arch, seed=seed, period=period_label, condition=c,
                            household=household,
                            n_ticks=len(sel), n_node_ticks=n_rows, elapsed_s=round(elapsed_s, 1),
                            sec_per_tick=round(elapsed_s / max(len(sel), 1), 4),
                            lr=args.lr, replay=args.replay, update_every=args.update_every,
                            target=target, metric=metric, value=value,
                        ))

    OUT_DIR.mkdir(exist_ok=True)
    out = pd.DataFrame(all_rows)
    out.to_csv(OUT_DIR / f"{args.arch}_seed{seed}.csv", index=False)
    preview = out[(out.target == "pv") & (out.household == "ALL")]
    piv = preview.pivot_table(index=["period", "condition"], columns="metric", values="value")
    cols = [c for c in ["rmse", "nrmse", "mae", "r2", "coverage"] if c in piv.columns]
    print(piv[cols].round(4))
    print(out.drop_duplicates(["period"])[["period", "n_ticks", "elapsed_s", "sec_per_tick"]])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--arch", required=True)
    p.add_argument("--cfg", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--fine-offset", type=int, default=2,
                   help="1-min slots end at (last window slot + offset) min; 2 = the exact readings "
                        "the clean 5-min slot is the median of (pure cadence effect); 0 = trailing 5 min")
    p.add_argument("--months", type=int, nargs="+", default=[1, 6],
                   help="Calendar months to stratify on (default: January=1, June=6 -- "
                        "winter/low-PV vs summer/high-PV contrast). Pulled from val+test "
                        "combined since the chronological test split alone never covers a "
                        "summer month. Full val+test range (47,304 ticks, ~5.5 months) was "
                        "tried and found not wall-clock feasible for all 7 archs x 3 seeds.")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--replay", type=int, default=4)
    p.add_argument("--update-every", type=int, default=1)
    run(p.parse_args())
