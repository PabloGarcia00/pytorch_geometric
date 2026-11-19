"""add_sundael_panel_3day_stitched.py

Appends a 4th panel (Sundael) to the EXISTING
visualization/data/models_3panel_3day_stitched.json, turning the 3-panel
CVAE/MLP/KNN figure into a 4-panel one -- reusing the exact same 3
(household, date) segments already selected by
export_3panel_3day_stitched.py (does NOT re-run that selection, which
would require rescoring and could legitimately pick different households
now that the per-household reshape bug is fixed).

Sundael has no quantile band (point estimate only) -- pv_qlo == pv_qhi ==
pv_q50, matching sundael_metrics.py's existing degenerate-interval
convention for this model. No seed/test_loss concept (no training), left
null. The Typst template (models_3panel_3day_stitched.typ) only reads
true_pv/pv_q50/pv_qlo/pv_qhi/model per panel and iterates data.panels, so
no template change is needed -- appending the panel is enough to render a
4th row.

Usage:
    python visualization/add_sundael_panel_3day_stitched.py
"""
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import polars as pl

AMSTERDAM = ZoneInfo("Europe/Amsterdam")
GOLD = "/mnt/custom-file-systems/efs/fs-0e26e28a2c1df7f40/eda-gold-layer/fleet_gold_layer_15min.parquet"
PRED_PATH = Path(__file__).resolve().parent.parent / "results" / "sundael_transfer" / "pred_generation_ref.parquet"
JSON_PATH = Path(__file__).resolve().parent / "data" / "models_3panel_3day_stitched.json"


def day_window(ts_index: pd.DatetimeIndex, date_str: str, steps_per_day: int) -> pd.DatetimeIndex:
    """steps_per_day 15-min timestamps starting at local Amsterdam midnight
    on date_str, in UTC. Built as an explicit 15-min date_range rather than
    a positional slice of ts_index -- a positional slice silently assumes
    ts_index's own native spacing equals 15 min, which broke here: Sundael's
    prediction parquet (pred_generation_ref.parquet, from
    scratch_sundael_transfer.py) is on fleet_gold_layer.parquet's native
    5-min grid, not 15-min, so `ts_index[idx:idx+96]` only spanned 8 real
    hours, not a day -- every 15-min timestamp is still a label IN that
    5-min grid (15 is a multiple of 5), so building the window this way and
    looking it up by label (as the caller already does via .loc) is correct
    regardless of ts_index's own cadence."""
    local_midnight = pd.Timestamp(date_str, tz=AMSTERDAM).tz_convert("UTC")
    return pd.date_range(local_midnight, periods=steps_per_day, freq="15min")


def main():
    payload = json.loads(JSON_PATH.read_text())
    segments = [(seg["household"], seg["date"]) for seg in payload["segments"]]
    steps_per_day = payload["steps_per_day"]
    print(f"[add-sundael] segments: {segments}, steps_per_day={steps_per_day}")

    pred = pd.read_parquet(PRED_PATH)
    pred.index = pred.index.astype(str)
    pred.columns = pd.to_datetime(pred.columns, utc=True)

    true_pv, q50 = [], []
    for uid, date_str in segments:
        if uid not in pred.index:
            raise SystemExit(f"household {uid} not in Sundael seen population ({PRED_PATH})")
        window = day_window(pred.columns, date_str, steps_per_day)
        if len(window) != steps_per_day:
            raise SystemExit(f"household {uid} / {date_str}: got {len(window)} steps, expected {steps_per_day}")

        real = (
            pl.scan_parquet(GOLD)
            .filter(pl.col("user_id").cast(pl.Utf8) == uid)
            .filter(pl.col("timestamp").is_in(window))
            .select(["timestamp", "inverter_w"])
            .collect().to_pandas()
        )
        real["timestamp"] = pd.to_datetime(real["timestamp"], utc=True)
        real = real.set_index("timestamp")["inverter_w"].reindex(window)

        true_pv += real.to_numpy(dtype=float).tolist()
        q50 += pred.loc[uid, window].to_numpy(dtype=float).tolist()
        print(f"  household {uid} / {date_str}: {len(window)} steps, "
              f"true max={real.max():.0f}W, sundael max={pred.loc[uid, window].max():.0f}W")

    # sanity check: ground truth is model-independent -- must match the
    # existing CVAE/MLP/KNN panels' true_pv exactly (same gold data).
    ref_panel = next(p for p in payload["panels"] if p["model"] != "Sundael")
    diff = np.abs(np.array(true_pv) - np.array(ref_panel["true_pv"]))
    print(f"[add-sundael] truth cross-check vs {ref_panel['model']} panel: max abs diff = {diff.max():.4f} W")
    # NaN comparisons are always False in Python/numpy, so "> 1.0" alone
    # would silently pass straight through a broken (all-NaN) diff instead
    # of aborting -- this is exactly what let the 5-min/15-min window bug
    # above go uncaught. Treat NaN as a failure too.
    if not (diff.max() <= 1.0):
        raise SystemExit("truth mismatch vs existing panel -- segment/window lookup is wrong, aborting")

    payload["panels"] = [p for p in payload["panels"] if p["model"] != "Sundael"] + [{
        "model": "Sundael",
        "true_pv": true_pv, "pv_q50": q50, "pv_qlo": q50, "pv_qhi": q50,
        "seed": None, "test_loss": None,
    }]
    payload["segment_rule"] += (
        " Sundael panel added separately (add_sundael_panel_3day_stitched.py): "
        "same 3 segments, no quantile band (point estimate -- qlo==qhi==q50), "
        "no seed/test_loss (no training)."
    )
    JSON_PATH.write_text(json.dumps(payload))
    print(f"[OK] wrote {JSON_PATH} ({len(payload['panels'])} panels)")


if __name__ == "__main__":
    main()
