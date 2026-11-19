"""real_time_stats.py

Household-bootstrap median + 95% CI for the "going real-time" ordinal axis
(see the Typst figure this feeds, models_realtime_axis.typ): point 0 is the
offline 15-min operating point, points 1-3 are the 5-min/1-min/1-min
fine-tuned conditions from the pseudo-1-min time-axis sweep. Models fixed
to cvae/knn/lstm -- the refreshed per-household real-time sweep data only
exists for these 3 architectures.

Point 0 sources (same "offline 15-min, full span, weather off" operating
point used throughout the rest of the paper -- mask/penalty choice is
model-specific, matching whichever config each model's own figures already
use elsewhere):
  CVAE: baseline_cvae_dual_physmask-pw=0.0  (mask ON, physics-loss penalty
        OFF -- NOT baseline_cvae_dual_nomask-wx=False, which has no mask
        at all; this is the "mask but not penalty" variant used as CVAE's
        main configuration throughout this project)
  KNN:  baseline_knn_dual-wx=False
  LSTM: baseline_lstm_dual_nomask-wx=False
from notebooks/metrics_per_household.csv, pooled (mean) across that run's
available seeds per household.

Points 1-3 from notebooks/time_axis_runs/{arch}_seed*.csv (per-household
rows only -- some seed files predate the per-household upgrade and carry
no `household` column; those are skipped, not treated as zero data),
restricted to **June only** and pooled (mean) across whatever seeds each
model actually has for June, per household. KNN has no fine-tuning
mechanism (point 3 omitted by construction, not reported as a spurious
value).

June-only is not optional here, even though CVAE's own seed files only
ever contain June rows (re-scored that way deliberately): KNN's and
LSTM's existing seed files still carry BOTH January and June. Averaging
those two together per household would silently blend January's much
smaller absolute RMSE (lower winter PV magnitude) into June's much larger
one -- e.g. LSTM's control_5min_frozen median is 98W in January vs 303W
in June; pooling both gives ~201W, which made LSTM look far better than
CVAE in a comparison where CVAE was never diluted with a January number
at all. Restricting every model to June explicitly is what makes the
cross-model comparison apples-to-apples.

Bootstrap: resample HOUSEHOLDS with replacement (not timesteps, not seeds)
10,000 times per (model, point); point estimate is the real (non-
bootstrapped) median across households, CI is the 2.5th/97.5th percentile
of the bootstrap distribution of medians.

Usage:
    python visualization/real_time_stats.py
"""
import glob
from pathlib import Path

import numpy as np
import pandas as pd

RNG_SEED = 0
N_BOOT = 10_000
_REPO = Path(__file__).resolve().parent.parent

POINT0_RUNS = {
    "cvae": "baseline_cvae_dual_physmask-pw=0.0",
    "knn": "baseline_knn_dual-wx=False",
    "lstm": "baseline_lstm_dual_nomask-wx=False",
}
CONDITION_POINTS = {
    1: "control_5min_frozen",
    2: "mixed_1min_frozen",
    3: "mixed_1min_finetuned",
}


def household_bootstrap_ci(values: np.ndarray, rng: np.random.Generator) -> tuple[float, float, float]:
    median = float(np.median(values))
    n = len(values)
    boot = rng.choice(values, size=(N_BOOT, n), replace=True)
    boot_medians = np.median(boot, axis=1)
    ci_low, ci_high = np.percentile(boot_medians, [2.5, 97.5])
    return median, float(ci_low), float(ci_high)


def point0_values(arch: str, mph: pd.DataFrame) -> np.ndarray:
    run_name = POINT0_RUNS[arch]
    sub = mph[(mph.run_name == run_name) & (mph.target == "pv") & (mph.metric == "rmse")]
    if sub.empty:
        raise SystemExit(f"{arch}: no point-0 rows for run_name={run_name!r}")
    return sub.groupby("user_id")["value"].mean().to_numpy()


def realtime_point_values(arch: str, point: int) -> np.ndarray | None:
    condition = CONDITION_POINTS[point]
    frames = []
    for f in sorted(glob.glob(str(_REPO / "notebooks" / "time_axis_runs" / f"{arch}_seed*.csv"))):
        d = pd.read_csv(f)
        if "household" not in d.columns:
            print(f"  skip {f}: no household column (pre-per-household-upgrade file)")
            continue
        sub = d[(d.target == "pv") & (d.metric == "rmse") & (d.household != "ALL")
                & (d.condition == condition) & (d.period == "june")]
        if not sub.empty:
            frames.append(sub[["household", "value"]])
    if not frames:
        return None
    pooled = pd.concat(frames, ignore_index=True)
    return pooled.groupby("household")["value"].mean().to_numpy()


def main():
    mph = pd.read_csv(_REPO / "notebooks" / "metrics_per_household.csv", low_memory=False)
    rng = np.random.default_rng(RNG_SEED)
    rows = []
    for arch in ["cvae", "knn", "lstm"]:
        v0 = point0_values(arch, mph)
        median, lo, hi = household_bootstrap_ci(v0, rng)
        rows.append({"key": arch, "point": 0, "median": median, "ci_low": lo, "ci_high": hi, "n_households": len(v0)})
        print(f"[{arch}] point 0 (15-min offline, run={POINT0_RUNS[arch]}): "
              f"n={len(v0)} median={median:.1f} CI=[{lo:.1f}, {hi:.1f}]")

        for point in (1, 2, 3):
            if arch == "knn" and point == 3:
                print(f"[{arch}] point 3: skipped (no fine-tuning mechanism)")
                continue
            v = realtime_point_values(arch, point)
            if v is None:
                print(f"[{arch}] point {point}: no data, skipping")
                continue
            median, lo, hi = household_bootstrap_ci(v, rng)
            rows.append({"key": arch, "point": point, "median": median, "ci_low": lo, "ci_high": hi, "n_households": len(v)})
            print(f"[{arch}] point {point} ({CONDITION_POINTS[point]}): "
                  f"n={len(v)} median={median:.1f} CI=[{lo:.1f}, {hi:.1f}]")

    out = pd.DataFrame(rows)
    out_path = Path(__file__).resolve().parent / "real_time_rmse_stats.csv"
    out.to_csv(out_path, index=False)
    print(f"[OK] wrote {out_path}")


if __name__ == "__main__":
    main()
