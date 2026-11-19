"""Score Sundael's zip-local vs national leave-one-out reference on the same
target households, and write both into the metrics tables under a distinct
sweep name so they're never confused with the regular fleet-wide
sundael_transfer numbers.

This is a follow-up to a question about whether Sundael's RUN B leave-one-out
reference (see scratch_sundael_transfer.py lines 261-274) should be pooled
within a household's own 2-digit zip group instead of across the whole
fleet. It's a genuinely separate experiment from the standard sundael run:
same raw data and clear-sky basis, but a non-standard reference-pooling
scope Sundael wasn't originally calibrated around, evaluated on 3 small
zip-group subsets (not the full fleet) -- hence the distinct sweep name
"sundael_zip_loo_experiment" below, never "sundael_transfer".

Reuses load_gold/build_true/build_pred/score from sundael_metrics.py (the
production Sundael scorer) and _metrics_to_records/_merge_and_write/
_strat_fields/prune_metrics/METRIC_LABELS from calculate_metrics.py (the
production graphgym scorer) -- same metric definitions and CSV-merge
machinery as every other row in these tables, just different sweep/run_name
tags and a restricted household subset.

Run (graphgym venv), after scratch_sundael_zip_loo_compare.py has produced
results/sundael_zip_loo_compare/pred_generation_ziplocal.parquet:
    .venv/bin/python notebooks/sundael_zip_loo_metrics.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from calculate_metrics import (  # noqa: E402
    METRIC_LABELS,
    _merge_and_write,
    _metrics_to_records,
    _strat_fields,
    prune_metrics,
)
from sundael_metrics import (  # noqa: E402 -- reuse the production sundael scorer
    SUNDAEL_STRAT,
    build_pred,
    build_true,
    load_gold,
    log,
    score,
)

ZIP_LOO_PRED_DIR = Path(
    __import__("os").environ.get(
        "SUNDAEL_ZIP_LOO_OUT", str(Path(__file__).resolve().parent.parent / "results" / "sundael_zip_loo_compare")
    )
)

SWEEP = "sundael_zip_loo_experiment"  # deliberately distinct from "sundael_transfer"
SEED = 0

# zip groups with >= 4 "seen" (full-span) members -- equal or better occupancy
# than zip 68 -- see the plan / chat for how these were picked.
ZIP_GROUPS = {
    "49": ["103", "39", "43", "58", "64"],
    "68": ["116", "53", "63", "87"],
    "26": ["136", "46", "48", "99"],
}

# Both scopes are read from scratch_sundael_zip_loo_compare.py's output, NOT
# scratch_sundael_transfer.py's results/sundael_transfer/pred_generation_ref.parquet
# -- that older run predates a fleet change (one more full-span user today)
# and its saved timestamp columns mostly don't line up with today's rebuilt
# val+test window. Scoring both scopes from predictions computed in the SAME
# run against the SAME gold-layer snapshot keeps them genuinely comparable.
SCOPES = {
    "national": ZIP_LOO_PRED_DIR / "pred_generation_national.parquet",
    "ziplocal": ZIP_LOO_PRED_DIR / "pred_generation_ziplocal.parquet",
}


def _row(run_name: str) -> pd.Series:
    return pd.Series({"sweep": SWEEP, "run_name": run_name, "seed": SEED, **SUNDAEL_STRAT})


def _household_records(row: pd.Series, household: dict) -> list[dict]:
    strat = _strat_fields(row)
    recs = []
    for uid, metrics in household.items():
        for target, tm in metrics.items():
            for metric, value in tm.items():
                recs.append({
                    "sweep": row["sweep"], "run_name": row["run_name"], "seed": row["seed"],
                    **strat, "user_id": uid, "target": target, "metric": metric, "value": value,
                })
    return recs


def _regen_wide(long_path: str, wide_path: str) -> None:
    merged = pd.read_csv(long_path, low_memory=False)
    wide = merged.pivot_table(
        index="metric", columns=["target", "sweep", "run_name"], values="value", aggfunc="mean",
    )
    wide = prune_metrics(wide).rename(index=METRIC_LABELS)
    wide.to_csv(wide_path)


def main():
    G = load_gold()

    long_records, hh_records = [], []
    order = 0
    summary = []

    for scope, pred_path in SCOPES.items():
        if not pred_path.exists():
            log(f"[{scope}] {pred_path} missing, skipping")
            continue
        pred_df = pd.read_parquet(pred_path)
        available = set(pred_df.index.astype(str))

        for zip_code, user_ids in ZIP_GROUPS.items():
            users = [u for u in user_ids if u in available]
            if len(users) < len(user_ids):
                missing = set(user_ids) - available
                log(f"[{scope}/zip{zip_code}] {len(missing)} user(s) not in predictions "
                    f"(no local peers under this scope?): {missing}")
            if not users:
                log(f"[{scope}/zip{zip_code}] no scorable users, skipping")
                continue

            true, users = build_true(G, users)
            pred = build_pred(pred_df, users, G["target_ts"])
            pooled, household = score(true, pred, users)

            run_name = f"sundael_{scope}_zip{zip_code}"
            row = _row(run_name)
            long_records.extend(_metrics_to_records(row, pooled, order))
            hh_records.extend(_household_records(row, household))
            order += 1

            summary.append((zip_code, scope, len(users), pooled["pv"]["rmse"],
                             pooled["pv"]["mae"], pooled["pv"]["r2"]))
            log(f"[{scope}/zip{zip_code}] n={len(users)} PV rmse={pooled['pv']['rmse']:.1f}W "
                f"mae={pooled['pv']['mae']:.1f}W r2={pooled['pv']['r2']:.3f}")

    if not long_records:
        log("nothing scored, exiting without writing")
        return

    df_long = (
        pd.DataFrame(long_records)
        .sort_values(["target", "metric"])
    )
    _merge_and_write(df_long, "notebooks/metrics_long.csv", scoped=True)
    _regen_wide("notebooks/metrics_long.csv", "notebooks/metrics_wide.csv")
    log(f"[OK] wrote notebooks/metrics_long.csv (+{len(df_long)} rows, sweep={SWEEP})")

    df_hh = pd.DataFrame(hh_records).sort_values(
        ["sweep", "run_name", "seed", "user_id", "target", "metric"]
    )
    _merge_and_write(df_hh, "notebooks/metrics_per_household.csv", scoped=True)
    log(f"[OK] wrote notebooks/metrics_per_household.csv (+{len(df_hh)} rows, sweep={SWEEP})")

    print("\n===== zip-group summary (PV, test window) =====")
    print(f"{'zip':>5} {'scope':>10} {'n':>4} {'RMSE':>8} {'MAE':>8} {'R2':>7}")
    for zip_code, scope, n, rmse, mae, r2 in summary:
        print(f"{zip_code:>5} {scope:>10} {n:>4} {rmse:8.1f} {mae:8.1f} {r2:7.3f}")


if __name__ == "__main__":
    main()
