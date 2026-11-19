"""ranked_distribution_tests.py

Non-parametric (rank-based) significance tests for every baseline-vs-
intervention axis the ridge plot was showing, computed directly from the
already-exported metrics_per_household.csv / held_out_metrics_per_household.csv
-- no new inference, no lme4/R. Intended as the "hard numbers" table to sit
alongside (or replace) the ridge plot: one row per (axis, architecture),
with a rank-based test (Wilcoxon signed-rank for paired designs, Mann-
Whitney U for the one genuinely unpaired case -- cold-start), an effect
size, and Holm-Bonferroni correction within each axis's family of tests.

Why rank-based, not the paired t-test or the lme4 model:
  - RMSE is right-skewed (capacity-driven heavy tail, confirmed repeatedly
    this session) -- a t-test's normality assumption on the paired
    differences is shaky; Wilcoxon only assumes symmetry around the
    median and is robust to the outlier households.
  - This is deliberately the SIMPLER, more presentable alternative to the
    crossed-random-effects LMM in lme4_mixed_effects_analysis.ipynb -- no
    mixed-model machinery to explain to a reader, just a rank test per
    architecture. The LMM notebook remains the rigorous cross-check (and
    already flagged one disagreement -- GNN's single-vs-dual effect --
    where the simple test overstates significance; see its Section 9).

Fully portable: needs only pandas + scipy (both standard) and the two CSVs
below -- both already included in results_csvs.zip. No R, no lme4, no
project checkout required. Runs identically on your own machine against
the downloaded zip's flat layout as it does here.

Usage:
    python ranked_distribution_tests.py
    python ranked_distribution_tests.py --metrics-per-household path/to/metrics_per_household.csv \\
                                         --held-out-per-household path/to/held_out_metrics_per_household.csv \\
                                         --out path/to/ranked_distribution_pvalues.csv
"""
import argparse
import pandas as pd
import numpy as np
from scipy import stats

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--metrics-per-household", default="metrics_per_household.csv",
                     help="Path to metrics_per_household.csv (default: current directory, "
                          "matching the zip's flat layout; falls back to notebooks/ if not found).")
parser.add_argument("--held-out-per-household", default="held_out_metrics_per_household.csv",
                     help="Path to held_out_metrics_per_household.csv (same default behavior).")
parser.add_argument("--out", default="ranked_distribution_pvalues.csv",
                     help="Output CSV path (default: current directory).")
args = parser.parse_args()


def _resolve(path, fallback_dir="notebooks"):
    """Try the given path as-is, then fall back to notebooks/<basename> --
    lets this run unmodified either against the exported zip's flat layout
    or against a live checkout of this repo."""
    import os
    if os.path.exists(path):
        return path
    fallback = os.path.join(fallback_dir, os.path.basename(path))
    if os.path.exists(fallback):
        return fallback
    raise FileNotFoundError(f"Could not find {path!r} (also checked {fallback!r})")


df_hh = pd.read_csv(_resolve(args.metrics_per_household), low_memory=False)
df_hh = df_hh[(df_hh.target == "pv") & (df_hh.metric == "rmse")]
df_ho = pd.read_csv(_resolve(args.held_out_per_household), low_memory=False)
df_ho = df_ho[(df_ho.target == "pv") & (df_ho.metric == "rmse")]

PREFIX = {
    "cvae": "baseline_cvae", "gnn": "earne_learned_corr", "lstm": "baseline_lstm",
    "mlp": "baseline_mlp", "linear": "baseline_linear", "svr": "baseline_svr", "knn": "baseline_knn",
}
NOMASK_MID = {
    "cvae": "_dual_nomask", "lstm": "_dual_nomask", "mlp": "_dual_nomask",
    "gnn": "_dual", "linear": "_dual", "svr": "_dual", "knn": "_dual",
}
ALL_ARCHS = list(PREFIX)


def household_series(df, run_name):
    """household -> RMSE, averaged over seed."""
    return df[df.run_name == run_name].groupby("user_id").value.mean()


def paired_test(baseline_s, intervention_s, label, arch):
    common = baseline_s.index.intersection(intervention_s.index)
    b, i = baseline_s.loc[common], intervention_s.loc[common]
    n = len(common)
    if n < 3:
        return None
    delta = i - b
    t, p_t = stats.ttest_rel(i, b)
    w, p_w = stats.wilcoxon(i, b)
    r_rb = 1 - (2 * w) / (n * (n + 1))  # matched-pairs rank-biserial effect size
    return dict(
        axis=label, arch=arch, test="wilcoxon_signed_rank", n=n, paired=True,
        mean_delta=delta.mean(), median_delta=delta.median(),
        pct_change=100 * delta.mean() / b.mean(), n_improved=int((delta < 0).sum()),
        p_t=p_t, p_rank=p_w, effect_r=r_rb,
    )


def unpaired_test(group_a, group_b, label, arch):
    """Mann-Whitney U -- for the one genuinely unpaired axis (cold-start:
    held-out households never appear in the seen population, so there's
    no household to pair against)."""
    a, b = group_a.dropna(), group_b.dropna()
    if len(a) < 3 or len(b) < 3:
        return None
    u, p_u = stats.mannwhitneyu(b, a, alternative="two-sided")
    t, p_t = stats.ttest_ind(b, a, equal_var=False)
    # rank-biserial effect size for Mann-Whitney
    effect_r = 1 - (2 * u) / (len(a) * len(b))
    return dict(
        axis=label, arch=arch, test="mann_whitney_u", n=f"{len(a)}v{len(b)}", paired=False,
        mean_delta=b.mean() - a.mean(), median_delta=b.median() - a.median(),
        pct_change=100 * (b.mean() - a.mean()) / a.mean(), n_improved=None,
        p_t=p_t, p_rank=p_u, effect_r=effect_r,
    )


rows = []

# ---------------------------------------------------------------------------
# Axis 1: metering regime -- single-read vs. dual-read (weather off)
# ---------------------------------------------------------------------------
for a in ALL_ARCHS:
    p = PREFIX[a]
    single_rn = f"{p}_single_csi-wx=False"
    dual_rn = f"{p}{NOMASK_MID[a]}-wx=False" if a in ("cvae", "lstm", "mlp") else f"{p}_dual-wx=False"
    s = household_series(df_hh, single_rn)
    d = household_series(df_hh, dual_rn)
    r = paired_test(s, d, "metering_regime: dual vs single", a)
    if r:
        rows.append(r)

# ---------------------------------------------------------------------------
# Axis 2: physical consistency -- hard mask on vs off (holding physics_weight=0)
# ---------------------------------------------------------------------------
for a in ALL_ARCHS:
    p = PREFIX[a]
    nomask_pw0 = f"{p}{NOMASK_MID[a]}-wx=False"
    mask_pw0 = f"{p}_dual_physmask-pw=0.0"
    s = household_series(df_hh, nomask_pw0)
    d = household_series(df_hh, mask_pw0)
    r = paired_test(s, d, "physical_consistency: mask vs no-mask (pw=0)", a)
    if r:
        rows.append(r)

# ---------------------------------------------------------------------------
# Axis 3: physical consistency -- soft physics-loss-weight 0 vs 0.3 (holding no hard mask)
# ---------------------------------------------------------------------------
for a in ALL_ARCHS:
    p = PREFIX[a]
    nomask_pw0 = f"{p}{NOMASK_MID[a]}-wx=False"
    nomask_pw03 = f"{p}{NOMASK_MID[a]}_pw03" if a in ("cvae", "lstm", "mlp") else f"{p}_dual_pw03"
    s = household_series(df_hh, nomask_pw0)
    d = household_series(df_hh, nomask_pw03)
    r = paired_test(s, d, "physical_consistency: physics_weight 0.3 vs 0 (no hard mask)", a)
    if r:
        rows.append(r)

# ---------------------------------------------------------------------------
# Axis 4: weather features on vs off (dual-read, no mask) -- only 3 architectures have this run
# ---------------------------------------------------------------------------
for a in ("cvae", "lstm", "mlp"):
    p = PREFIX[a]
    off_rn = f"{p}_dual_nomask-wx=False"
    on_rn = f"{p}_dual_nomask-wx=True"
    s = household_series(df_hh, off_rn)
    d = household_series(df_hh, on_rn)
    r = paired_test(s, d, "weather_features: on vs off", a)
    if r:
        rows.append(r)

# ---------------------------------------------------------------------------
# Axis 5: coverage -- optimal vs suboptimal (paired on the 62 households common
# to both; suboptimal's extra 50 households have no optimal counterpart to
# pair against). KNN excluded -- no suboptimal run exists for it.
# ---------------------------------------------------------------------------
for a in [x for x in ALL_ARCHS if x != "knn"]:
    opt_rn = f"coverage_eval_{a}_optimal"
    sub_rn = f"coverage_eval_{a}_suboptimal"
    s = household_series(df_hh, opt_rn)
    d = household_series(df_hh, sub_rn)
    r = paired_test(s, d, "coverage: suboptimal vs optimal", a)
    if r:
        rows.append(r)

# ---------------------------------------------------------------------------
# Axis 6: cold-start -- seen vs. held-out population (UNPAIRED -- different
# households). Only the 4 node-agnostic architectures have a held-out run.
# ---------------------------------------------------------------------------
for a in ("cvae", "gnn", "lstm", "mlp"):
    p = PREFIX[a]
    ref_rn = f"{p}_dual_physmask-pw=0.0"
    seen = household_series(df_hh, ref_rn)
    held_out = household_series(df_ho, ref_rn)
    r = unpaired_test(seen, held_out, "cold_start: held-out vs seen", a)
    if r:
        rows.append(r)

results = pd.DataFrame(rows)

# Holm-Bonferroni correction WITHIN each axis's own family of architecture tests
results["p_rank_holm"] = np.nan
for axis, sub in results.groupby("axis"):
    # Holm by hand (no statsmodels dependency) -- same logic used earlier this
    # session for the single-vs-dual table and in the lme4 notebook.
    order = sub.p_rank.sort_values().index
    m = len(sub)
    running_max = 0.0
    holm = {}
    for rank, idx in enumerate(order):
        adj = sub.loc[idx, "p_rank"] * (m - rank)
        running_max = max(running_max, adj)
        holm[idx] = min(running_max, 1.0)
    for idx, val in holm.items():
        results.loc[idx, "p_rank_holm"] = val

results = results.sort_values(["axis", "arch"]).reset_index(drop=True)
out_cols = ["axis", "arch", "test", "n", "paired", "mean_delta", "median_delta",
            "pct_change", "n_improved", "effect_r", "p_t", "p_rank", "p_rank_holm"]
results = results[out_cols]
results.to_csv(args.out, index=False)

pd.set_option("display.width", 200)
pd.set_option("display.max_rows", 200)
pd.set_option("display.float_format", lambda x: f"{x:.4g}" if isinstance(x, float) else str(x))
print(results.to_string(index=False))
print(f"\n[OK] wrote {args.out} ({len(results)} rows)")
