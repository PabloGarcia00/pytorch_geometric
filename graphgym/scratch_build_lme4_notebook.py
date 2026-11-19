"""Builds notebooks/lme4_mixed_effects_analysis.ipynb -- generates the .ipynb
JSON directly rather than hand-escaping multi-line R strings."""
import json
from pathlib import Path

def md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src.splitlines(keepends=True)}

def code(src):
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": src.splitlines(keepends=True)}

cells = []

cells.append(md("""\
# Linear Mixed-Effects Analysis: Intervention Significance and Failure Modes

Sections 1-9 formally test the "dual-read beats single-read" finding using
a **crossed-random-effects linear mixed model** (household and seed are
*crossed*, not nested -- every seed appears with every household), fit with
R's `lme4`/`lmerTest`.

**Why this notebook exists, not just the paired Wilcoxon test from before**:
that test averaged over seed first, which discards seed-to-seed variance
instead of modeling it. This notebook does both:

1. Reproduces the simple paired test (Wilcoxon + t-test, seed-averaged,
   n=62 households) as a sanity-check baseline.
2. Fits the full mixed model `rmse ~ condition + (1|household) + (1|seed)`,
   which properly accounts for the correlation induced by repeated
   measurements within the same household and within the same seed,
   instead of pretending every (household, seed) row is independent.
3. Reports variance components (`VarCorr`) -- directly quantifying how much
   of the total variance is household heterogeneity vs. seed noise vs.
   residual, which is the formal answer to "is seed noise small relative to
   the intervention effect and to real population variation" (the question
   that motivated omitting seed from the ridge plot).
4. Extends to a **random-slopes** model (`(condition | household)`) and a
   likelihood-ratio test, to check whether the intervention's *effect size
   itself* varies meaningfully by household (motivated by: GNN's effect and
   CVAE-vs-Sundael's advantage both turned out to depend on capacity).

Sections 10-13 extend the same machinery to three more interventions and
then flip the question around:

- **Section 10**: physical consistency (hard mask x soft physics-loss-weight,
  a 2x2 design) -- same per-household LMM approach, now with two crossed
  fixed-effect factors instead of one.
- **Section 11**: cold-start (seen vs. held-out households) -- same LMM
  shape, but now an *unpaired* population contrast (held-out households
  never appear in the seen population, so there's no pairing to exploit).
- **Section 12**: the pseudo-1-min real-time/resolution sweep -- this data
  has **no household axis at all** (it's pooled per architecture/seed/
  period), so the per-household LMM approach doesn't apply here. Section 12
  explains why and uses a different, appropriately-scoped test instead
  (paired across architectures).
- **Section 13**: turns the question around -- instead of "does condition X
  matter," asks "what household-level covariates (capacity, data coverage,
  weather predictability) predict high error in the first place," i.e. the
  failure-mode question, via a covariate regression with the same random-
  effects structure.

**Sections 16-18**, added in a later rigor pass: **Section 16** treats
architecture itself as a fixed effect (direct 7-way comparison, Holm-
corrected pairwise contrasts); **Section 17** extends the Sundael paired
comparison from CVAE-only to all 7 architectures; **Section 18** collects
every `run_diagnostics()` call's verdict (singularity, convergence,
residual/QQ, level counts, collinearity -- Section 8b) into one scannable
table. Section 10 also now fits `export_violation_rate`/
`nexport_violation_mag` (not just RMSE) since that's the metric the
physics mask was actually meant to move, and restricts the
`physics_weight` factor to the 4 trainable architectures (degenerate for
KNN/Linear/SVR, confirmed empirically). Section 12 now uses a real
per-household LMM (not a cross-architecture proxy) now that
`time_axis_1min_sweep.py` scores per household.

Run with the **R (lme4 analysis)** kernel (`.conda-lme4`, registered as
`ir-lme4`) -- select it from the Kernel menu if it didn't start automatically.
"""))

cells.append(md("## 1. Setup"))

cells.append(code("""\
library(readr)
library(dplyr)
library(tidyr)
library(lme4)
library(lmerTest)   # overrides lme4::lmer() to add Satterthwaite-approximated p-values
library(ggplot2)
library(broom)
library(emmeans)      # pairwise contrasts (Section 16, architecture comparison)
library(car)          # vif() -- collinearity check in run_diagnostics()
library(performance)  # isSingular()/icc() helpers
library(DHARMa)       # simulation-based residual/QQ diagnostics
library(MuMIn)        # r.squaredGLMM() -- marginal/conditional R^2
library(pbkrtest)     # allFit()-adjacent tooling; PBmodcomp() if a boundary LRT needs the rigorous fix

# clubSandwich isn't on conda-forge for this R build -- install from CRAN
# directly (that network path works even though the project's usual
# pip/uv mirror is blocked). Needed for the cluster-robust SEs used
# throughout this notebook (see run_diagnostics/robust_coef_table below).
if (!requireNamespace("clubSandwich", quietly = TRUE)) {
  install.packages("clubSandwich", repos = "https://cloud.r-project.org")
}
library(clubSandwich)

options(dplyr.summarise.inform = FALSE)

# Cluster-robust (CR2, Satterthwaite) inference layer, used for every
# fixed-effect p-value/estimate reported anywhere in this notebook from
# here on, instead of model-based SEs that assume correctly-specified,
# homoscedastic, Gaussian residuals -- checked directly and confirmed
# violated for several architectures even after the Section 4 log-
# transform (see Section 8b for the full diagnostic toolkit this feeds
# into). Defined here, immediately after setup, since it's used by every
# model-fitting section from Section 6 onward.
#
# clubSandwich::vcovCR() does not support this notebook's crossed
# (non-nested) (1|household)+(1|seed) structure ("Non-nested random
# effects detected" -- confirmed by calling it directly). Workaround,
# verified before use: refit with only the clustering random effect
# (household -- the actual population-sampling unit) for this step alone.
# In a balanced crossed design the fixed-effect point estimate from this
# simpler model is identical to the full crossed model (confirmed to 1e-8
# on Section 4's CVAE model) -- only the reported SE/p-value changes,
# which is exactly the correction intended here.
robust_coef_table <- function(fe_formula, data, cluster_col = "household") {
  simple_formula <- as.formula(paste(deparse(fe_formula), "+ (1 |", cluster_col, ")"))
  m_simple <- lmer(simple_formula, data = data, REML = TRUE)
  as.data.frame(coef_test(m_simple, vcov = "CR2", cluster = data[[cluster_col]], test = "Satterthwaite"))
}

# Heteroscedasticity check: does residual variance genuinely differ
# across the fixed-effect groups being compared (the Levene-test flags
# from Section 8b's DHARMa diagnostics)? Observed across every
# intervention section (Sections 9/10/11/12), not just the mask-specific
# case in Section 10 -- each intervention plausibly changes error
# variance, not just error mean (dual-read has more information, masking
# removes the noisiest timesteps by construction, held-out households
# are a harder population, etc.), so this is checked generally rather
# than assumed to be one-off.
#
# Uses nlme::lme(), not lme4: nlme supports per-group residual variance
# directly (`weights = varIdent(form = ~1|strata_col)`), which lme4 has
# no equivalent for. Our primary models are single-random-effect
# ((1|household) only, per Sections 4/5), so nlme's `random = ~1|household`
# maps onto them exactly -- not a workaround, a genuine alternative
# specification. Deliberately not `library(nlme)`'d (nlme and lme4 both
# define `ranef()`/`fixef()`, and attaching nlme would shadow lme4's
# versions used elsewhere in this notebook) -- called via `nlme::`
# throughout instead; S3 dispatch for `anova()`/`summary()` still works
# correctly on the namespace-qualified objects without attaching.
hetero_check <- function(fixed_formula, data, strata_col, term, cluster_col = "household") {
  random_f <- as.formula(paste("~1 |", cluster_col))
  strata_f <- as.formula(paste("~1 |", strata_col))
  m_equal  <- nlme::lme(fixed_formula, random = random_f, data = data, method = "REML")
  m_hetero <- nlme::lme(fixed_formula, random = random_f,
                        weights = nlme::varIdent(form = strata_f), data = data, method = "REML")
  lrt_p <- anova(m_equal, m_hetero)[["p-value"]][2]
  tt <- summary(m_hetero)$tTable
  tibble(
    strata = strata_col, lrt_p_hetero_vs_equal = lrt_p, hetero_preferred = lrt_p < 0.05,
    hetero_estimate = if (term %in% rownames(tt)) tt[term, "Value"] else NA_real_,
    hetero_p_for_term = if (term %in% rownames(tt)) tt[term, "p-value"] else NA_real_
  )
}
"""))

cells.append(md("""\
## 2. Load data and define the single-vs-dual pairs

Reads directly from `../notebooks/metrics_per_household.csv` (already
corrected for the `disaggregate_test_set()` reshape fix -- see the
project's session notes if you need the history). Restricted to the PV
target, RMSE metric, weather off, optimal coverage -- the same "metering
regime" condition used throughout this analysis.
"""))

cells.append(code("""\
df_hh <- read_csv("../notebooks/metrics_per_household.csv", show_col_types = FALSE)
df_hh <- df_hh %>% filter(target == "pv", metric == "rmse")

# (architecture -> c(single_run_name, dual_run_name)), weather off, optimal coverage
pairs <- list(
  cvae   = c(single = "baseline_cvae_single_csi-wx=False",      dual = "baseline_cvae_dual_nomask-wx=False"),
  gnn    = c(single = "earne_learned_corr_single_csi-wx=False", dual = "earne_learned_corr_dual-wx=False"),
  lstm   = c(single = "baseline_lstm_single_csi-wx=False",      dual = "baseline_lstm_dual_nomask-wx=False"),
  mlp    = c(single = "baseline_mlp_single_csi-wx=False",       dual = "baseline_mlp_dual_nomask-wx=False"),
  linear = c(single = "baseline_linear_single_csi-wx=False",    dual = "baseline_linear_dual-wx=False"),
  svr    = c(single = "baseline_svr_single_csi-wx=False",       dual = "baseline_svr_dual-wx=False"),
  knn    = c(single = "baseline_knn_single_csi-wx=False",       dual = "baseline_knn_dual-wx=False")
)

build_long <- function(arch) {
  p <- pairs[[arch]]
  sub <- df_hh %>%
    filter(run_name %in% c(p["single"], p["dual"])) %>%
    mutate(condition = if_else(run_name == p["single"], "single", "dual")) %>%
    select(household = user_id, seed, condition, rmse = value)

  # keep only households present in BOTH conditions (balanced pairing --
  # a household missing from one condition would otherwise silently bias
  # the random-intercept estimate for that household)
  common <- sub %>%
    group_by(household) %>%
    summarize(n_cond = n_distinct(condition)) %>%
    filter(n_cond == 2) %>%
    pull(household)
  sub <- sub %>% filter(household %in% common)

  sub$household <- factor(sub$household)
  sub$seed      <- factor(sub$seed)
  sub$condition <- factor(sub$condition, levels = c("single", "dual"))  # single = reference level
  sub
}

archs <- names(pairs)
data_by_arch <- setNames(lapply(archs, build_long), archs)
sapply(data_by_arch, nrow)  # should be n_households * 3 seeds * 2 conditions per architecture
"""))

cells.append(md("""\
## 3. Sanity-check baseline: paired Wilcoxon + t-test (seed-averaged)

Reproduces the result from the earlier analysis, computed fresh here so the
notebook is self-contained -- this should match what was already reported
(e.g. CVAE p_wilcoxon ~ 0.00046, KNN ~ 5.4e-11, GNN the weakest at ~0.033).
If this block disagrees with that, something about the data has changed
since and the mixed-model results below should be treated with the same
suspicion.
"""))

cells.append(code("""\
paired_test <- function(arch) {
  d <- data_by_arch[[arch]]
  wide <- d %>%
    group_by(household, condition) %>%
    summarize(rmse = mean(rmse)) %>%   # average over seed first
    pivot_wider(names_from = condition, values_from = rmse)

  t_res <- t.test(wide$dual, wide$single, paired = TRUE)
  w_res <- wilcox.test(wide$dual, wide$single, paired = TRUE)

  tibble(
    arch = arch, n = nrow(wide),
    mean_delta = mean(wide$dual - wide$single),
    median_delta = median(wide$dual - wide$single),
    p_t = t_res$p.value, p_wilcoxon = w_res$p.value
  )
}

baseline_results <- bind_rows(lapply(archs, paired_test))
# Holm-Bonferroni correction across the 7-architecture family
baseline_results$p_wilcoxon_holm <- p.adjust(baseline_results$p_wilcoxon, method = "holm")
baseline_results
"""))

cells.append(md("""\
## 4. The mixed model

`log(rmse) ~ condition + (1|household)`

**Response is `log(rmse)`, not raw `rmse`** -- checked directly, not
assumed: raw per-household RMSE is severely right-skewed for every
architecture (skew 5.1-6.7, Shapiro-Wilk p < 1e-22 on the raw values
feeding every section's reference condition), the same skew Section 13
already diagnosed and fixed with `log(rmse_day + 1)` at the daily level.
No household-level RMSE in this notebook is ever exactly 0, so the plain
`log()` (no `+1` epsilon) is safe everywhere it's used below. This is a
systematic fix applied to every rmse-response model in this notebook
(Sections 4, 7, 10, 10b, 11, 12, 16), not just this one -- the earlier
versions of those sections modeled raw `rmse` and had Gaussian-residual
diagnostics that didn't hold up under closer inspection.

**No `(1|seed)` here, deliberately** -- Section 5 (right below) exists
specifically to show why: `seed` contributes under 0.3% of total variance
for every architecture, and for 4 of 7 (CVAE/Linear/SVR/KNN) that
component's REML estimate collapses all the way to the 0 boundary,
which is what was producing the singular-fit/`needs_review` flags in
Section 8b's diagnostics. Modeling a boundary-degenerate variance
component bought nothing and cost model stability, so it's dropped from
every primary model in this notebook (Sections 4, 10, 10b, 11, 16);
Section 5 keeps one crossed-model fit purely to document the magnitude
being dropped, not as a basis for any other section's inference.

- **Fixed effect `conditiondual`**: the average *log*-RMSE change going
  from single- to dual-read, estimated once and shared across all
  households -- this is the intervention effect, with a p-value that
  correctly accounts for the repeated-measures correlation (unlike a
  naive test across all `household x seed` rows). Reported below both as
  the raw log-scale estimate and as `pct_change = 100*(exp(estimate)-1)`,
  the more interpretable "percent change in RMSE" form.
- **Random intercept `household`**: absorbs each household's persistent
  baseline noisiness (e.g. capacity-driven), present in both conditions.

`lmerTest::lmer` (not plain `lme4::lmer`) is used so `summary()` reports a
Satterthwaite-approximated denominator df and a p-value for the fixed
effect -- `lme4` alone deliberately omits p-values because the correct df
for a mixed model isn't exact; Satterthwaite is the standard approximation.
"""))

cells.append(code("""\
fit_lmm <- function(arch) {
  d <- data_by_arch[[arch]]
  lmer(log(rmse) ~ condition + (1 | household), data = d, REML = TRUE)
}

models <- setNames(lapply(archs, fit_lmm), archs)
summary(models[["cvae"]])
"""))

cells.append(md("""\
## 5. Variance components -- is seed noise actually small?

`VarCorr()` gives the estimated variance attributable to household, to
seed, and to residual noise. Expressed as a fraction of total variance,
this is the formal version of "seed noise is small relative to real
population heterogeneity" -- the justification for averaging seed out of
the ridge plot rather than treating it as a meaningful axis.

**This is the one place in the notebook that still fits the full crossed
`(1|household)+(1|seed)` model** (`models_crossed`, below) -- everywhere
else uses the simpler `(1|household)`-only `models` from Section 4.
Checked directly: `seed` contributes under 0.3% of total variance for
*every* architecture (table below), and for 4 of 7 (CVAE/Linear/SVR/KNN)
REML pushes that estimate all the way to the literal 0 boundary, which is
exactly what was triggering `isSingular()`/`needs_review` in Section
8b's diagnostics for those specific models. Dropping it as a *fitted*
term (as Section 4 now does) removes a boundary problem over a variance
component that was never meaningfully nonzero to begin with -- this
table is kept as the one place that documents *why* that's safe, not as
the basis for any other section's inference.
"""))

cells.append(code("""\
fit_lmm_crossed <- function(arch) {
  d <- data_by_arch[[arch]]
  lmer(log(rmse) ~ condition + (1 | household) + (1 | seed), data = d, REML = TRUE)
}
models_crossed <- setNames(lapply(archs, fit_lmm_crossed), archs)

variance_breakdown <- function(arch) {
  vc <- as.data.frame(VarCorr(models_crossed[[arch]]))
  total <- sum(vc$vcov)
  tibble(
    arch = arch,
    pct_household = 100 * vc$vcov[vc$grp == "household"] / total,
    pct_seed       = 100 * vc$vcov[vc$grp == "seed"] / total,
    pct_residual   = 100 * vc$vcov[vc$grp == "Residual"] / total
  )
}

variance_table <- bind_rows(lapply(archs, variance_breakdown))
variance_table
"""))

cells.append(code("""\
ggplot(variance_table %>%
         pivot_longer(starts_with("pct_"), names_to = "component", values_to = "pct"),
       aes(x = arch, y = pct, fill = component)) +
  geom_col() +
  labs(title = "Variance decomposition: household vs. seed vs. residual",
       y = "% of total variance", x = NULL, fill = NULL) +
  theme_minimal()
"""))

cells.append(md("""\
## 6. Fixed-effect results, all 7 architectures

Collects the `condition` fixed effect (estimate, SE, Satterthwaite df, t,
p) from each model, Holm-corrected across the 7-architecture family, and
places it next to the baseline Wilcoxon result from Section 3 for a direct
comparison. They should agree in direction and rough significance for
every architecture; meaningful disagreement would be a flag to look closer
(e.g. a household so influential that averaging vs. modeling its seed
variance changes the conclusion).
"""))

cells.append(code("""\
lmm_fixed_effect <- function(arch) {
  ct <- robust_coef_table(formula(models[[arch]], fixed.only = TRUE), data_by_arch[[arch]])
  row <- ct[ct$Coef == "conditiondual", ]
  tibble(
    arch = arch,
    estimate_log = row$beta,
    pct_change = 100 * (exp(row$beta) - 1),  # back-transformed, interpretable form
    se_robust = row$SE,
    df_robust = row$df_Satt,
    p_lmm = row$p_Satt  # cluster-robust (CR2) p-value, not the model-based one
  )
}

lmm_results <- bind_rows(lapply(archs, lmm_fixed_effect))
lmm_results$p_lmm_holm <- p.adjust(lmm_results$p_lmm, method = "holm")

comparison <- baseline_results %>%
  select(arch, mean_delta, p_wilcoxon_holm) %>%
  left_join(lmm_results %>% select(arch, pct_change, p_lmm_holm), by = "arch")
comparison
"""))

cells.append(md("""\
### 6b. Does `single` vs. `dual` have different error variance, not just different error mean?

Checked directly rather than assumed, since this intervention plausibly
changes variance too (dual-read has strictly more information, so its
errors could legitimately be *more consistent*, not just smaller on
average).
"""))

cells.append(code("""\
hetero_results_6 <- bind_rows(lapply(archs, function(arch) {
  hc <- hetero_check(log(rmse) ~ condition, data_by_arch[[arch]],
                      strata_col = "condition", term = "conditiondual")
  hc$arch <- arch
  hc
})) %>% select(arch, everything())
hetero_results_6
"""))

cells.append(md("""\
**Reading this table**: `hetero_preferred = TRUE` means a likelihood-
ratio test confirms single/dual genuinely have different residual
variance (not just assumed) -- `hetero_p_for_term` is then the more
honest p-value for the `condition` effect, fit under that correct
variance structure, to compare against Section 6's `p_lmm_holm`. Where
they agree, that's convergent evidence from two different corrections
(cluster-robust vs. explicit variance-structure); a disagreement is
worth treating with real suspicion, the same way Section 6 already
flags LMM-vs-Wilcoxon disagreements.
"""))

cells.append(md("""\
**Watch for disagreements here, not just agreements.** If an architecture's
simple paired-test p-value and its mixed-model p-value land on different
sides of significance, that's the mixed model doing its job -- it's
telling you the simple test's seed-averaging threw away uncertainty the
full model can see. Don't average the two results or treat them as
interchangeable confirmations of each other; if they disagree, the mixed
model is the more defensible number to report, precisely because it's the
one that doesn't pretend repeated seed/household measurements are
independent.
"""))

cells.append(md("""\
## 7. Random-slopes extension: does the intervention effect itself vary by household?

`log(rmse) ~ condition + (condition | household) + (1 | seed)` lets each
household have its own dual-vs-single effect, not just its own baseline
level. A likelihood-ratio test against the simpler random-intercept-only
model asks whether that added flexibility is actually warranted by the
data, or whether a single shared effect size is good enough.

Model comparisons across different **random-effects structures** need
`REML = FALSE` (maximum likelihood) for the LRT to be valid -- refit both
models that way here rather than reusing the REML fits from Section 4.
"""))

cells.append(code("""\
fit_lmm_slope <- function(arch) {
  d <- data_by_arch[[arch]]
  lmer(log(rmse) ~ condition + (condition | household) + (1 | seed), data = d, REML = FALSE)
}
fit_lmm_ml <- function(arch) {
  d <- data_by_arch[[arch]]
  lmer(log(rmse) ~ condition + (1 | household) + (1 | seed), data = d, REML = FALSE)
}

lrt_results <- lapply(archs, function(arch) {
  m0 <- fit_lmm_ml(arch)
  m1 <- fit_lmm_slope(arch)
  a <- anova(m0, m1)
  tibble(arch = arch, chisq = a$Chisq[2], df = a$Df[2], p_lrt = a$`Pr(>Chisq)`[2])
})
lrt_table <- bind_rows(lrt_results)
lrt_table$p_lrt_holm <- p.adjust(lrt_table$p_lrt, method = "holm")
lrt_table
"""))

cells.append(md("""\
A significant (small) `p_lrt` for a given architecture means that
architecture's dual-read benefit genuinely varies by household -- not a
uniform effect -- which would be worth characterizing further (e.g. does
it correlate with capacity, as we found for GNN and for CVAE-vs-Sundael).

**Caveat on how literally to trust these p-values**: testing whether a
*random-effect variance* equals zero (the null hypothesis here) sits on a
boundary of the parameter space (a variance can't be negative), where the
standard chi-square LRT is known to be **anti-conservative** -- it reports
smaller p-values than are really justified (Pinheiro & Bates; the correct
null distribution is technically a 50:50 mixture of chi-sq(0) and
chi-sq(df), not a plain chi-sq(df)). In practice, if you see a `p_lrt`
near 0 (e.g. 1e-30 or smaller) for several architectures here, take that
as "strong evidence the effect genuinely varies by household," not as a
literal probability -- the *direction* of the conclusion is almost
certainly right (consistent with the capacity-dependence already found
for GNN and for CVAE-vs-Sundael), but the exact magnitude of significance
is inflated. If you need a defensible exact p-value for this specific
test in the paper, the rigorous fix is a **parametric bootstrap LRT**
(simulate from the null model many times, refit both models each time,
and see where the real LRT statistic falls in that simulated
distribution) -- `pbkrtest::PBmodcomp()` does this directly. Not run here
by default since it's slow (hundreds of refits); add it only for the
specific architecture(s) you end up reporting this test for.
"""))

cells.append(md("## 8. Diagnostics (pick one architecture to inspect closely -- defaults to CVAE)"))

cells.append(code("""\
diagnose_arch <- "cvae"
m <- models[[diagnose_arch]]

qqnorm(resid(m), main = paste("Residual Q-Q:", diagnose_arch)); qqline(resid(m))
"""))

cells.append(code("""\
plot(fitted(m), resid(m),
     xlab = "Fitted", ylab = "Residual",
     main = paste("Residuals vs. fitted:", diagnose_arch))
abline(h = 0, lty = 2)
"""))

cells.append(code("""\
# Caterpillar plot of household random intercepts -- households whose
# interval excludes 0 are reliably different from the fleet average.
re <- ranef(m, condVar = TRUE)$household
se <- sqrt(attr(re, "postVar")[1, 1, ])
re_df <- tibble(household = rownames(re), intercept = re[, 1], se = se) %>%
  arrange(intercept) %>%
  mutate(household = factor(household, levels = household))

ggplot(re_df, aes(x = household, y = intercept)) +
  geom_pointrange(aes(ymin = intercept - 1.96 * se, ymax = intercept + 1.96 * se), size = 0.2) +
  geom_hline(yintercept = 0, linetype = "dashed", color = "red") +
  coord_flip() +
  labs(title = paste("Household random intercepts:", diagnose_arch),
       x = NULL, y = "Deviation from fleet-average RMSE") +
  theme_minimal(base_size = 8)
"""))

cells.append(md("""\
## 8b. Diagnostic toolkit (applied to every model in this notebook, not just CVAE)

One reusable function, called from every section below instead of a
one-off diagnostics cell per model. For each fit, in order:

1. **Convergence/singularity** -- checked first; nothing else here is worth
   reading if this fails outright. If lme4 raises a singular-fit or
   convergence warning, refit with every available optimizer
   (`lme4::allFit()`); if all optimizers agree on the estimates, the
   warning is the known `bobyqa`-near-boundary false positive and is
   logged as safe to ignore. If they disagree, it's logged as needing a
   simpler random-effects structure.
2/3. **Residuals vs. fitted, and QQ** -- via `DHARMa::simulateResiduals()` +
   `plot()`, which simulates from the fitted model's actual distributional
   assumptions rather than treating the model as plain OLS (appropriate
   here since the response is Gaussian conditional on the REs, not
   marginally).
4. **In-group residuals** -- `DHARMa::plotResiduals()` against each
   requested grouping variable (household, seed, ...), to catch
   structure a model's random intercept should have absorbed but didn't.
5. **Random-effect level counts** -- flags any grouping variable with
   fewer than 5 levels, since a variance component estimated from that
   few groups is not trustworthy (this notebook's `seed` axis, n=3, is a
   known example -- treat its variance component as a rough magnitude,
   not a precise number).
6. **Collinearity** -- `car::vif()` on the fixed-effect design matrix,
   skipped (with a note) when there's only one fixed-effect term, since
   VIF isn't defined for that case.

Every call appends one row to `diag_log`, printed as a single summary
table in the final section -- so the whole notebook's rigor status is
scannable in one place instead of re-read per-section.

**On top of this, every fixed-effect p-value reported anywhere in this
notebook uses `robust_coef_table()`** (defined in Section 1/Setup, since
Section 6 already needs it): cluster-robust (CR2, Satterthwaite) standard
errors instead of the model-based ones, which assume correctly-specified,
homoscedastic, Gaussian residuals -- an assumption the diagnostics above
confirm doesn't fully hold even after the Section 4 log-transform for
several architectures. `clubSandwich::vcovCR()` doesn't support this
notebook's crossed `(1|household)+(1|seed)` structure directly ("Non-nested
random effects detected", confirmed by calling it); the workaround --
clustering by `household` alone via a simplified refit, verified to give
an identical fixed-effect point estimate to the full crossed model -- is
explained in that function's own comment.
"""))

cells.append(code("""\
diag_log <- list()

run_diagnostics <- function(model, group_vars = c("household"), label = "", data = NULL) {
  cat("\\n==== Diagnostics:", label, "====\\n")
  verdict <- "ok"

  sing <- isSingular(model)
  conv_msgs <- model@optinfo$conv$lme4$messages
  if (sing) cat("WARNING: singular fit (a variance component is ~0).\\n")
  if (!is.null(conv_msgs)) cat("Convergence message(s):", paste(conv_msgs, collapse = "; "), "\\n")

  if (sing || !is.null(conv_msgs)) {
    af <- tryCatch(suppressWarnings(allFit(model, verbose = FALSE)), error = function(e) NULL)
    if (!is.null(af)) {
      ests <- sapply(af, function(x) if (inherits(x, "merMod")) fixef(x)[1] else NA)
      ests <- ests[!is.na(ests)]
      spread <- if (length(ests) > 1) diff(range(ests)) else 0
      denom <- max(abs(mean(ests)), 1e-8)
      if (length(ests) > 1 && spread / denom < 0.01) {
        cat("  -> cross-optimizer check: estimates agree within 1% across", length(ests),
            "optimizers -- safe to treat the warning as a boundary artifact, not a real fitting failure.\\n")
        verdict <- "singular_but_explained"
      } else {
        cat("  -> cross-optimizer check: estimates DISAGREE across optimizers -- treat this",
            "model's random-effects structure with caution; consider simplifying it.\\n")
        verdict <- "needs_review"
      }
    } else {
      verdict <- "needs_review"
    }
  }

  # DHARMa simulation cost scales with n_obs * n_sim -- Section 13's
  # household-day model (425k rows) would take a prohibitively long time
  # at the default n=250, which defeats the point of a notebook meant to
  # be re-run interactively. Fall back to base residual/QQ plots (near-
  # instant) above that size instead of silently hanging the cell.
  n_obs <- nrow(model@frame)
  n_sim <- if (n_obs > 50000) 0 else 250
  if (n_sim == 0) cat("  (", n_obs, "rows -- skipping DHARMa simulation for speed, using base plots instead)\\n")
  sim <- if (n_sim > 0) tryCatch(simulateResiduals(model, n = n_sim, plot = FALSE), error = function(e) NULL) else NULL
  if (!is.null(sim)) {
    plot(sim)
    if (!is.null(data)) {
      for (g in group_vars) {
        if (g %in% names(data)) {
          plotResiduals(sim, form = data[[g]], main = paste(label, "--", g))
        }
      }
    }
  } else {
    cat("  (DHARMa simulation failed -- falling back to base residual/QQ plots)\\n")
    qqnorm(resid(model), main = paste("Residual Q-Q:", label)); qqline(resid(model))
    plot(fitted(model), resid(model), main = paste("Resid vs fitted:", label)); abline(h = 0, lty = 2)
  }

  if (!is.null(data)) {
    for (g in group_vars) {
      if (g %in% names(data)) {
        n_lev <- n_distinct(data[[g]])
        flag <- if (n_lev < 5) " <-- WARNING: fewer than 5 levels, variance estimate is unstable" else ""
        cat("  levels(", g, ") =", n_lev, flag, "\\n")
      }
    }
  }

  n_fixed <- length(fixef(model)) - 1
  if (n_fixed >= 2) {
    v <- tryCatch(car::vif(model), error = function(e) NULL)
    if (!is.null(v)) { cat("  VIF:\\n"); print(v) } else cat("  (vif() could not be computed)\\n")
  } else {
    cat("  (collinearity check skipped --", n_fixed, "fixed-effect term(s), VIF needs >= 2)\\n")
  }

  diag_log[[length(diag_log) + 1]] <<- tibble(label = label, verdict = verdict, singular = sing)
  invisible(verdict)
}
"""))

cells.append(code("""\
# Retrofit: run the toolkit over all 7 Section-4 single-vs-dual models
# (previously only CVAE got any diagnostics at all, in Section 8).
for (arch in archs) {
  run_diagnostics(models[[arch]], group_vars = c("household", "seed"),
                   label = paste("Sec4/9 single-vs-dual:", arch), data = data_by_arch[[arch]])
}
"""))

cells.append(md("""\
## 9. Summary table

Final side-by-side: paired test (seed-averaged, simple) vs. mixed model
(seed modeled properly) vs. random-slope LRT (is the effect homogeneous),
all Holm-corrected across the 7-architecture family.
"""))

cells.append(code("""\
final_summary <- comparison %>%
  left_join(lrt_table %>% select(arch, p_lrt_holm), by = "arch") %>%
  rename(wilcoxon_p_holm = p_wilcoxon_holm, lmm_pct_change = pct_change,
         lmm_p_holm = p_lmm_holm, random_slope_lrt_p_holm = p_lrt_holm)
final_summary
"""))

# ============================================================================
# Section 10: Physical consistency (hard mask x soft physics-loss-weight)
# ============================================================================
cells.append(md("""\
## 10. Physical consistency: hard mask x soft physics-loss-weight (2x2)

Same per-household LMM approach, now with **two crossed fixed-effect
factors** instead of one: `mask` (hard-masked physically-impossible
timesteps dropped, yes/no) and `physics_weight` (soft loss-level penalty,
0.0 or 0.3), dual-read, weather off -- the design from the "physical
consistency" ablation. Model:

`log(rmse) ~ mask * physics_weight + (1 | household)` (no `(1|seed)` --
see Sections 4/5: boundary-degenerate for every architecture)

The `mask * physics_weight` interaction term tests whether the soft
penalty's effect depends on whether the hard mask is also applied (e.g. if
the hard mask already removes most physically-impossible timesteps, the
soft penalty might have less left to do).

**`physics_weight` is only a real factor for the 4 trainable architectures**
(CVAE/GNN/LSTM/MLP) -- KNN/Linear/SVR have no loss function for a
loss-level penalty to act on. Checked directly: KNN's pw=0.0 vs. pw=0.3
predictions differ by <0.1% (noise-floor only, e.g. 204.111W vs. 204.109W
for one household/seed), confirming it as a degenerate factor for those 3.
They get a `mask`-only model below instead of the full 2x2, so their
results aren't diluted by a "second level" that doesn't actually vary.

**The mask's actual target metric isn't RMSE** -- the stated goal was
reducing physically-impossible predictions, not improving accuracy, so
this section also fits the same model shape against
`export_violation_rate` and `nexport_violation_mag`
(`custom_graphgym/metric/regression.py`'s `export_violation()`, already
computed per household/run, just not previously fed into this notebook)
for the 4 trainable architectures, to test the claim the intervention was
actually for.
"""))

cells.append(code("""\
prefix <- list(cvae = "baseline_cvae", gnn = "earne_learned_corr", lstm = "baseline_lstm",
               mlp = "baseline_mlp", linear = "baseline_linear", svr = "baseline_svr", knn = "baseline_knn")
nomask_mid <- list(cvae = "_dual_nomask", lstm = "_dual_nomask", mlp = "_dual_nomask",
                   gnn = "_dual", linear = "_dual", svr = "_dual", knn = "_dual")

physmask_run_names <- function(arch) {
  p <- prefix[[arch]]; nm <- nomask_mid[[arch]]
  list(
    nomask_pw0  = paste0(p, nm, "-wx=False"),
    nomask_pw03 = paste0(p, nm, "_pw03"),
    mask_pw0    = paste0(p, "_dual_physmask-pw=0.0"),
    mask_pw03   = paste0(p, "_dual_physmask-pw=0.3")
  )
}

build_long_physmask <- function(arch) {
  rn <- physmask_run_names(arch)
  sub <- df_hh %>%
    filter(run_name %in% unlist(rn)) %>%
    mutate(
      mask = if_else(run_name %in% c(rn$mask_pw0, rn$mask_pw03), "masked", "unmasked"),
      physics_weight = if_else(run_name %in% c(rn$nomask_pw03, rn$mask_pw03), "pw03", "pw0")
    ) %>%
    select(household = user_id, seed, mask, physics_weight, rmse = value)

  # keep households present in all 4 cells
  common <- sub %>%
    group_by(household) %>%
    summarize(n_cell = n_distinct(paste(mask, physics_weight))) %>%
    filter(n_cell == 4) %>%
    pull(household)
  sub <- sub %>% filter(household %in% common)

  sub$household <- factor(sub$household)
  sub$seed <- factor(sub$seed)
  sub$mask <- factor(sub$mask, levels = c("unmasked", "masked"))
  sub$physics_weight <- factor(sub$physics_weight, levels = c("pw0", "pw03"))
  sub
}

physmask_data <- setNames(lapply(archs, build_long_physmask), archs)
sapply(physmask_data, nrow)  # n_households * 3 seeds * 4 cells, per architecture
"""))

cells.append(code("""\
trainable_physmask_archs <- c("cvae", "gnn", "lstm", "mlp")

fit_physmask_lmm <- function(arch) {
  d <- physmask_data[[arch]]
  # No (1|seed) -- see Section 4/5: it's a boundary-degenerate variance
  # component for every architecture, and modeling it was exactly what
  # produced the needs_review/singular flags for several of these.
  if (arch %in% trainable_physmask_archs) {
    lmer(log(rmse) ~ mask * physics_weight + (1 | household), data = d, REML = TRUE)
  } else {
    # physics_weight is degenerate for non-trainable baselines (see markdown above) -- mask-only model.
    lmer(log(rmse) ~ mask + (1 | household), data = d, REML = TRUE)
  }
}
physmask_models <- setNames(lapply(archs, fit_physmask_lmm), archs)
for (arch in archs) {
  run_diagnostics(physmask_models[[arch]], group_vars = c("household", "seed"),
                   label = paste("Sec10 physmask:", arch), data = physmask_data[[arch]])
}
summary(physmask_models[["cvae"]])
"""))

cells.append(code("""\
physmask_fixed_effects <- function(arch) {
  ct <- robust_coef_table(formula(physmask_models[[arch]], fixed.only = TRUE), physmask_data[[arch]])
  get_row <- function(name) ct[ct$Coef == name, ]
  has_pw <- arch %in% trainable_physmask_archs
  mask_row <- get_row("maskmasked")
  pw_row <- if (has_pw) get_row("physics_weightpw03") else NULL
  int_row <- if (has_pw) get_row("maskmasked:physics_weightpw03") else NULL
  tibble(
    arch = arch,
    mask_pct_change = 100 * (exp(mask_row$beta) - 1), p_mask = mask_row$p_Satt,
    pw_pct_change = if (has_pw) 100 * (exp(pw_row$beta) - 1) else NA_real_,
    p_pw = if (has_pw) pw_row$p_Satt else NA_real_,
    interaction = if (has_pw) int_row$beta else NA_real_,
    p_interaction = if (has_pw) int_row$p_Satt else NA_real_
  )
}

holm_ignoring_na <- function(p) {
  out <- rep(NA_real_, length(p))
  ok <- !is.na(p)
  out[ok] <- p.adjust(p[ok], method = "holm")
  out
}

physmask_results <- bind_rows(lapply(archs, physmask_fixed_effects))
physmask_results$p_mask_holm <- holm_ignoring_na(physmask_results$p_mask)
physmask_results$p_pw_holm <- holm_ignoring_na(physmask_results$p_pw)
physmask_results$p_interaction_holm <- holm_ignoring_na(physmask_results$p_interaction)
physmask_results
"""))

cells.append(md("""\
**Reading this table**: `mask_pct_change`/`pw_pct_change` are
back-transformed from the log-scale model (`100*(exp(estimate)-1)`), so
they read directly as "% change in RMSE." A negative `mask_pct_change`
means the hard mask *reduces* RMSE (good -- the "always helps" finding
from the earlier descriptive summary, now with a formal p-value on the
right scale). A *positive* `pw_pct_change` means the soft physics-loss
penalty *increases* RMSE (the "actively harmful" finding) -- expect this
to be large and significant for CVAE/GNN/LSTM/MLP; KNN/Linear/SVR show
`NA` for `pw_pct_change`/`interaction` by construction now (degenerate
factor, excluded from the model rather than reported as a spurious zero).
"""))

cells.append(md("""\
### 10a-hetero. Does masking change error *variance*, not just error *mean*?

The expected mechanism here: masking removes the noisiest (physically-
impossible) timesteps from the RMSE calculation *by construction*, so
the masked/unmasked groups plausibly have genuinely different residual
variance, not just different means -- checked directly via the same
`hetero_check()` used in Section 6b, stratified on the full
`mask x physics_weight` cell (4 groups for trainable archs, 2 for
KNN/Linear/SVR).
"""))

cells.append(code("""\
hetero_results_10 <- bind_rows(lapply(archs, function(arch) {
  d <- physmask_data[[arch]]
  if (arch %in% trainable_physmask_archs) {
    d$cell <- interaction(d$mask, d$physics_weight)
    hc <- hetero_check(log(rmse) ~ mask * physics_weight, d, strata_col = "cell", term = "maskmasked")
  } else {
    hc <- hetero_check(log(rmse) ~ mask, d, strata_col = "mask", term = "maskmasked")
  }
  hc$arch <- arch
  hc
})) %>% select(arch, everything())
hetero_results_10
"""))

cells.append(md("""\
### 10b. The metric the mask was actually for: physical-plausibility violations

Same `mask * physics_weight` model shape, fit against
`export_violation_rate` and `nexport_violation_mag` instead of `rmse`, for
the 4 trainable architectures only. Also log-transformed (both are
strictly positive, no zeros, but still right-skewed -- skew 0.85/1.0, far
milder than RMSE's 5-6.7 but non-trivial). This is the direct test of the
intervention's stated goal -- compare `mask_pct_change` here against
`rmse`'s `mask_pct_change` above: a real win looks like "violations drop
significantly, RMSE is flat or only mildly worse," not "RMSE improves."
"""))

cells.append(code("""\
violation_metrics <- c("export_violation_rate", "nexport_violation_mag")
df_hh_violations <- read_csv("../notebooks/metrics_per_household.csv", show_col_types = FALSE) %>%
  filter(target == "pv", metric %in% violation_metrics)

build_long_physmask_metric <- function(arch, metric_name) {
  rn <- physmask_run_names(arch)
  sub <- df_hh_violations %>%
    filter(metric == metric_name, run_name %in% unlist(rn)) %>%
    mutate(
      mask = if_else(run_name %in% c(rn$mask_pw0, rn$mask_pw03), "masked", "unmasked"),
      physics_weight = if_else(run_name %in% c(rn$nomask_pw03, rn$mask_pw03), "pw03", "pw0")
    ) %>%
    select(household = user_id, seed, mask, physics_weight, rmse = value)  # reuse `rmse` as the generic response column name
  common <- sub %>% group_by(household) %>%
    summarize(n_cell = n_distinct(paste(mask, physics_weight))) %>%
    filter(n_cell == 4) %>% pull(household)
  sub <- sub %>% filter(household %in% common)
  sub$household <- factor(sub$household); sub$seed <- factor(sub$seed)
  sub$mask <- factor(sub$mask, levels = c("unmasked", "masked"))
  sub$physics_weight <- factor(sub$physics_weight, levels = c("pw0", "pw03"))
  sub
}

violation_results <- bind_rows(lapply(trainable_physmask_archs, function(arch) {
  bind_rows(lapply(violation_metrics, function(mn) {
    d <- build_long_physmask_metric(arch, mn)
    m <- lmer(log(rmse) ~ mask * physics_weight + (1 | household), data = d, REML = TRUE)  # no (1|seed) -- see Sections 4/5
    run_diagnostics(m, group_vars = c("household", "seed"), label = paste("Sec10b", arch, mn), data = d)
    ct <- robust_coef_table(formula(m, fixed.only = TRUE), d)
    mask_row <- ct[ct$Coef == "maskmasked", ]; pw_row <- ct[ct$Coef == "physics_weightpw03", ]
    tibble(arch = arch, response = mn,
           mask_pct_change = 100 * (exp(mask_row$beta) - 1), p_mask = mask_row$p_Satt,
           pw_pct_change = 100 * (exp(pw_row$beta) - 1), p_pw = pw_row$p_Satt)
  }))
}))
violation_results$p_mask_holm <- holm_ignoring_na(violation_results$p_mask)
violation_results$p_pw_holm <- holm_ignoring_na(violation_results$p_pw)

combined_mask_table <- bind_rows(
  physmask_results %>% filter(arch %in% trainable_physmask_archs) %>%
    transmute(arch, response = "rmse", mask_pct_change, p_mask_holm),
  violation_results %>% transmute(arch, response, mask_pct_change, p_mask_holm)
) %>% arrange(arch, response)
combined_mask_table
"""))

# ============================================================================
# Section 11: Cold-start (seen vs. held-out households)
# ============================================================================
cells.append(md("""\
## 11. Cold-start: seen vs. held-out households

Only the 4 node-agnostic architectures (CVAE/GNN/LSTM/MLP) have a
held-out population at all -- Linear/SVR/KNN are node-locked (one fit per
training household) and are architecturally incapable of scoring an
unseen household, so they're excluded from this section entirely (not a
data gap, a real structural limitation already established earlier).

This is an **unpaired** population contrast, unlike every previous
section: held-out households never appear in the seen population, so
there's no household-level pairing to exploit, and `household` as a
random effect is implicitly nested within `population` rather than
crossed with it (no household ID is shared between the two groups).
Reference condition: dual-read, hard-masked, weather off
(`<arch>_dual_physmask-pw=0.0`).

`log(rmse) ~ population + (1 | household)` (log-transformed for the same
right-skew reason as every other section -- see Section 4; no `(1|seed)`
for the same boundary-degeneracy reason, also Section 4/5).
"""))

cells.append(code("""\
df_ho <- read_csv("../notebooks/held_out_metrics_per_household.csv", show_col_types = FALSE) %>%
  filter(target == "pv", metric == "rmse")

cold_start_archs <- c("cvae", "gnn", "lstm", "mlp")
ref_run <- function(arch) paste0(prefix[[arch]], "_dual_physmask-pw=0.0")

build_long_coldstart <- function(arch) {
  rn <- ref_run(arch)
  seen <- df_hh %>% filter(run_name == rn) %>%
    mutate(population = "seen") %>% select(household = user_id, seed, population, rmse = value)
  held_out <- df_ho %>% filter(run_name == rn) %>%
    mutate(population = "held_out") %>% select(household = user_id, seed, population, rmse = value)
  out <- bind_rows(seen, held_out)
  out$household <- factor(paste(out$population, out$household))  # disambiguate in case of any id collision
  out$seed <- factor(out$seed)
  out$population <- factor(out$population, levels = c("seen", "held_out"))
  out
}

coldstart_data <- setNames(lapply(cold_start_archs, build_long_coldstart), cold_start_archs)
sapply(coldstart_data, function(d) table(d$population) / 3)  # n households per population (/3 seeds)
"""))

cells.append(code("""\
fit_coldstart_lmm <- function(arch) {
  d <- coldstart_data[[arch]]
  lmer(log(rmse) ~ population + (1 | household), data = d, REML = TRUE)  # no (1|seed) -- see Sections 4/5
}
coldstart_models <- setNames(lapply(cold_start_archs, fit_coldstart_lmm), cold_start_archs)
for (arch in cold_start_archs) {
  run_diagnostics(coldstart_models[[arch]], group_vars = c("household", "seed"),
                   label = paste("Sec11 coldstart:", arch), data = coldstart_data[[arch]])
}

coldstart_results <- bind_rows(lapply(cold_start_archs, function(arch) {
  ct <- robust_coef_table(formula(coldstart_models[[arch]], fixed.only = TRUE), coldstart_data[[arch]])
  row <- ct[ct$Coef == "populationheld_out", ]
  tibble(arch = arch, held_out_pct_change = 100 * (exp(row$beta) - 1), p = row$p_Satt)
}))
coldstart_results$p_holm <- p.adjust(coldstart_results$p, method = "holm")
coldstart_results
"""))

cells.append(md("""\
A positive `held_out_pct_change` means held-out households score *worse*
(cold-start penalty, the expected direction); a significant *negative*
effect (as found descriptively for GNN/LSTM/MLP earlier -- held-out scored
*better* than seen) would be the population-difficulty artifact already
flagged, not genuine positive transfer, and is worth treating with the
same suspicion here as it was in the earlier descriptive pass.
"""))

cells.append(md("""\
### 11b. Does seen vs. held-out have different error variance?

Expected mechanism: held-out households are a harder, more variable
population by definition (never trained on), so their errors plausibly
have different spread, not just a different average.
"""))

cells.append(code("""\
hetero_results_11 <- bind_rows(lapply(cold_start_archs, function(arch) {
  hc <- hetero_check(log(rmse) ~ population, coldstart_data[[arch]],
                      strata_col = "population", term = "populationheld_out")
  hc$arch <- arch
  hc
})) %>% select(arch, everything())
hetero_results_11
"""))

# ============================================================================
# Section 12: Real-time / pseudo-1-min resolution sweep
# ============================================================================
cells.append(md("""\
## 12. Real-time / resolution sweep

**Previously** `time_axis_1min_months_long.csv` had no household column
(the streaming harness scored the whole fleet pooled per tick), so this
section used a cross-architecture paired test (n=6-7) instead of the
per-household LMM every other section uses. **Fixed**: `time_axis_1min_sweep.py`
now retains each tick's node identity through accumulation and scores
per household (in addition to the pooled "ALL" row, kept for backward
compatibility), so this section uses the exact same
`rmse ~ condition + (1 | household) + (1 | seed)` template as Sections
9-11 -- real per-household variance, not a seed/architecture-only proxy.

Households need `>= 50` valid ticks under a condition to get their own
row (sparse real-1-min mapping coverage otherwise gives an unstable
per-household RMSE -- see `time_axis_1min_sweep.py`'s
`MIN_TICKS_PER_HOUSEHOLD`); the "ALL" pooled row is excluded from the LMM
data (it's not a real household, just the old behavior kept for
reference) and reported separately below for continuity with earlier
results.

**Scoped to CVAE, LSTM, and KNN only** (not all 7) -- this rerun is the
same per-tick-simulation cost as the original sweep, now run per
household, so re-running it for all 7 wasn't worth the GPU time twice.
CVAE and LSTM are this project's two recurrent/sequential ("high-risk
for cadence mismatch") architectures; KNN is the one cache-based,
non-trainable baseline kept as a representative contrast from the
"low-risk" class (GNN/MLP/Linear/SVR), rather than re-running every
member of that class.

**Seed count now varies by architecture**: CVAE has been rescored with 3
seeds; LSTM/KNN still have only 1 (their seed-1/2 files predate the
per-household upgrade and carry no `household` column, so they're
unusable here and skipped -- not treated as zero data). The model below
is fit per-architecture and only adds `(1 | seed)` where more than one
seed level actually exists (see the per-arch check just below) --
`lme4` errors outright if asked to estimate a variance component from a
single level, so this can't be a single notebook-wide formula choice.
LSTM/KNN's p-values therefore still carry seed-to-seed training noise
unquantified for those two archs specifically. (The `log()` is the
same right-skew fix as every other section -- see Section 4.)

**Restricted to June** (the high-PV month) for every architecture, not
just CVAE. CVAE's own seed files only ever contain June rows (that's how
they were rescored), but LSTM's and KNN's still carry BOTH January and
June -- without this filter, `group_by(household)` would silently
average a household's low-PV January RMSE together with its high-PV June
RMSE for LSTM/KNN only, while CVAE's number stayed pure June. That
mismatch previously made LSTM look far more competitive at the 5-min/
1-min points than it really is in June (e.g. LSTM's control_5min_frozen
median: 98W in January vs 303W in June -- pooling both gives ~201W, which
is what this section used to report). Filtering every architecture to
June first is what makes the cross-architecture comparison apples-to-
apples.
"""))

cells.append(code("""\
df_ta_all <- read_csv("../notebooks/time_axis_1min_months_long.csv", show_col_types = FALSE) %>%
  filter(target == "pv", metric == "rmse", period == "june") %>%
  rename(rmse = value)

# pooled "ALL" row, kept for continuity with the pre-fix version of this section
df_ta_pooled <- df_ta_all %>% filter(household == "ALL") %>%
  group_by(arch, condition) %>% summarize(rmse = mean(rmse), .groups = "drop") %>%
  pivot_wider(names_from = condition, values_from = rmse)
df_ta_pooled
"""))

cells.append(code("""\
df_ta <- df_ta_all %>% filter(household != "ALL")
df_ta$household <- factor(df_ta$household)

realtime_lmm_archs <- sort(unique(df_ta$arch))
# Seed-level count varies PER ARCHITECTURE (e.g. KNN is deterministic, seed
# 0 only; gradient-trained archs have 3) -- must be checked per-arch, not
# once globally, since a global check that passes (any arch with >1 seed)
# would still try to fit (1 | seed) for a single-seed arch and lme4 errors
# outright ("grouping factors must have > 1 sampled level").
cat("time-axis seed levels per arch:\\n")
for (a in realtime_lmm_archs) {
  n <- n_distinct(df_ta$seed[df_ta$arch == a])
  cat(" ", a, "-", n, "seed level(s) --",
      if (n > 1) "fitting (1 | seed) as a crossed random effect." else
        "single-seed scope (see Section 12 markdown) -- (1 | seed) dropped, lme4 cannot estimate a variance component from one level.", "\\n")
}

fit_realtime_lmm <- function(arch) {
  d <- df_ta %>% filter(arch == !!arch) %>% mutate(condition = droplevels(factor(condition)))
  if (n_distinct(d$seed) > 1) {
    lmer(log(rmse) ~ condition + (1 | household) + (1 | seed), data = d, REML = TRUE)
  } else {
    lmer(log(rmse) ~ condition + (1 | household), data = d, REML = TRUE)
  }
}
realtime_models <- setNames(lapply(realtime_lmm_archs, fit_realtime_lmm), realtime_lmm_archs)

realtime_lmm_results <- bind_rows(lapply(realtime_lmm_archs, function(arch) {
  m <- realtime_models[[arch]]
  d <- df_ta %>% filter(arch == !!arch) %>% mutate(condition = droplevels(factor(condition)))
  diag_group_vars <- if (n_distinct(d$seed) > 1) c("household", "seed") else c("household")
  run_diagnostics(m, group_vars = diag_group_vars, label = paste("Sec12 realtime:", arch), data = d)
  ct <- robust_coef_table(formula(m, fixed.only = TRUE), d)
  ct <- ct[ct$Coef != "(Intercept)", ]
  tibble(arch = arch, contrast = ct$Coef, pct_change = 100 * (exp(ct$beta) - 1), p = ct$p_Satt)
}))
realtime_lmm_results$p_holm <- p.adjust(realtime_lmm_results$p, method = "holm")
realtime_lmm_results
"""))

cells.append(md("""\
**Reading this table**: `contrast` is each condition vs. `control_5min_frozen`
(the reference level) within that architecture, so a significant
`conditionmixed_1min_frozen` row means the mixed-cadence window
meaningfully changes RMSE (`pct_change`, back-transformed from the
log-scale model) relative to the clean 5-min control for that
architecture, with real household-level variance behind the p-value this
time (not a 6-7-architecture sign test). KNN has no `*_finetuned` rows
(no trainable weights), so its contribution to the table is shorter than
the other 6's -- expected, not a gap.
"""))

cells.append(md("""\
### 12b. Does the resolution condition change error variance?

Expected mechanism: a mixed-cadence window and online fine-tuning both
change how much information the model has at prediction time, which
plausibly changes error spread as well as error mean. Only reports the
LRT preference (not a per-contrast p-value table like Section 6b/10a/11b)
since this section already has multiple condition contrasts per
architecture rather than one binary factor.
"""))

cells.append(code("""\
hetero_results_12 <- bind_rows(lapply(realtime_lmm_archs, function(arch) {
  d <- df_ta %>% filter(arch == !!arch) %>% mutate(condition = droplevels(factor(condition)))
  if (n_distinct(d$condition) < 2) return(NULL)
  m_equal  <- nlme::lme(log(rmse) ~ condition, random = ~1 | household, data = d, method = "REML")
  m_hetero <- nlme::lme(log(rmse) ~ condition, random = ~1 | household,
                        weights = nlme::varIdent(form = ~1 | condition), data = d, method = "REML")
  lrt_p <- anova(m_equal, m_hetero)[["p-value"]][2]
  tibble(arch = arch, strata = "condition", lrt_p_hetero_vs_equal = lrt_p, hetero_preferred = lrt_p < 0.05)
}))
hetero_results_12
"""))

cells.append(md("""\
Where `hetero_preferred = TRUE`, treat Section 12's `p_holm` column for
that architecture as approximate -- the fully correct fix would re-derive
every contrast from `m_hetero` the same way Section 6b/10a/11b do for
their single-term cases, not done here since it would mean re-deriving
all 3-4 contrasts per architecture under the heteroscedastic model
rather than reading off one term directly.
"""))

# ============================================================================
# Section 13: Covariates and failure modes (household x DAY, not household-static)
# ============================================================================
cells.append(md("""\
## 13. What predicts high RMSE? Covariates and failure modes

Flips the question around: instead of "does condition X change RMSE,"
this asks "which properties predict a household-day being hard to
disaggregate in the first place" -- the failure-mode question.

**This section was originally built with weather covariates collapsed to
one static number per household (mean clear-sky index, mean cloud cover
over the whole window) -- which is wrong, and was caught and corrected.**
A static per-household number is perfectly collinear with household
identity at the row level the model actually fits on, so it carries zero
*within*-household information; the model can only ever attribute it to
between-household variation, and `(1 | household)` silently absorbs
everything else, including whatever real weather-driven signal existed.
`capacity_w` is fine to leave static (it's a genuine physical property of
the installation that doesn't change day to day); the weather covariates
are not.

**The fix**: `household_day_failure_mode_data.csv` was built from real
per-timestep inference (`scratch_build_daily_failure_mode_data.py`, all 7
architectures, all 3 seeds, reference condition) aggregated to
**household x local-day**, not household-static -- 425,649 rows, ~329
distinct days per household, with weather (`csi_day`, `cloud_day`) and
data coverage (`coverage_day`) computed fresh for *that specific day*, so
they genuinely vary within a household rather than being one repeated
constant. Outcome is `log(rmse_day + 1)` (same right-skew rationale as
before, now at the day level; the `+1` is a standard epsilon so the ~0.2%
of household-days with `rmse_day == 0` -- legitimate "perfect day" cells,
not an error -- don't send `log(0) = -Inf` into the model).

A **`(1 | date)`** random effect is added on top of household/arch/seed:
weather on a given day is shared across every household (it's regional,
not household-specific), so a household-day's error is correlated with
every *other* household's error on that same day -- exactly the kind of
clustering a crossed random effect exists to absorb. Omitting it here
would reintroduce a version of the same pseudo-replication problem this
whole notebook exists to avoid, just along the day axis instead of the
seed axis.

`log(rmse_day + 1) ~ scale(log(capacity_w)) + scale(coverage_day) + scale(csi_day) + scale(cloud_day) + (1 | household) + (1 | arch) + (1 | seed) + (1 | date)`

**Stratification note, checked directly rather than assumed**: this pools
all 7 architectures, so it's capped at **62 households**, not the full
~103-114 the node-agnostic architectures (CVAE/GNN/LSTM/MLP) could
otherwise cover. The cause is structural, not a data-quality gap: Linear/
SVR/KNN are node-locked (one fit per training household) and only ever
have predictions for their fixed 62-household training population, so
pooling all 7 architectures into one `(1 | arch)` model necessarily
restricts to the intersection every architecture can actually score.
`household_covariates.csv` (an earlier, now-unused, static-per-household
artifact this section no longer reads) had a separate, smaller
11-household gap for three distinct and unrelated reasons -- a coverage
gap specific to a different (narrower) scoring window, a population-
membership mismatch, and one unresolved case -- but since that file isn't
part of the current pipeline, it's not relevant to this section's actual
sample; noted here only so it isn't mistaken for the same thing if it
resurfaces.
"""))

cells.append(code("""\
failure_mode_data <- read_csv("../notebooks/household_day_failure_mode_data.csv", show_col_types = FALSE) %>%
  filter(!is.na(csi_day), coverage_day <= 1.0) %>%  # a handful of DST-transition days tick over 96/day slightly; drop rather than let them distort coverage_day
  mutate(household = factor(household), arch = factor(arch), seed = factor(seed), date = factor(date))
nrow(failure_mode_data)

# 950 rows (0.2%) have rmse_day == 0 exactly -- legitimate "perfect day"
# cells (e.g. an all-night/near-zero-generation day the model matched
# exactly), not a data error, but log(0) = -Inf breaks lmer's fit outright
# (confirmed: \"Error in mkRespMod(...): NA/NaN/Inf in 'y'\" on the first
# run of this section). Standard log1p-style fix: log(rmse_day + 1) --
# the 1W epsilon is negligible against the real scale here (median
# rmse_day ~214W) and only matters for exactly the days it's meant to.
"""))

cells.append(code("""\
m_null <- lmer(log(rmse_day + 1) ~ 1 + (1 | household) + (1 | arch) + (1 | seed) + (1 | date),
               data = failure_mode_data, REML = TRUE)
m_covariates <- lmer(
  log(rmse_day + 1) ~ scale(log(capacity_w)) + scale(coverage_day) + scale(csi_day) + scale(cloud_day)
                + (1 | household) + (1 | arch) + (1 | seed) + (1 | date),
  data = failure_mode_data, REML = TRUE
)
run_diagnostics(m_covariates, group_vars = c("household", "arch", "seed", "date"),
                 label = "Sec13 covariates", data = failure_mode_data)
summary(m_covariates)
"""))

cells.append(md("""\
**Fixed-effect signs to expect**: positive `capacity_w` coefficient
(bigger systems, bigger absolute error -- the known bias, should survive
unchanged from the static version). `coverage_day`, `csi_day`, and
`cloud_day` are now testing something genuinely new -- whether a
*specific day's* weather/data-quality predicts *that day's* error for a
*given* household, which the static version could never actually ask.
"""))

cells.append(code("""\
# How much of the between-household variance do these covariates explain,
# now that they're day-resolved rather than household-static? Compare
# sigma^2_household before (m_null) vs. after (m_covariates). Also report
# sigma^2_date -- how much of the TOTAL variance is "this day was hard for
# everyone" (regional weather), separate from "this household is hard
# regardless of day."
vc_null <- as.data.frame(VarCorr(m_null))
vc_cov  <- as.data.frame(VarCorr(m_covariates))

household_var_null <- vc_null$vcov[vc_null$grp == "household"]
household_var_cov  <- vc_cov$vcov[vc_cov$grp == "household"]
date_var_cov <- vc_cov$vcov[vc_cov$grp == "date"]
total_var_cov <- sum(vc_cov$vcov)

tibble(
  household_variance_before = household_var_null,
  household_variance_after  = household_var_cov,
  pct_household_explained_by_covariates = 100 * (1 - household_var_cov / household_var_null),
  pct_total_variance_from_shared_day_effects = 100 * date_var_cov / total_var_cov
)
"""))

cells.append(md("""\
**Compare this `pct_household_explained_by_covariates` number to whatever
the static-covariate version of this section reported earlier in this
notebook's history (around 87%).** If it's now much lower, that confirms
the diagnosis directly: most of that 87% was `capacity_w` doing
legitimate work, and the weather terms were contributing little to
nothing when static -- here they have a real chance to earn their
coefficients, with real within-household variation to be tested against.
"""))

cells.append(md("""\
## 14. Failure-mode diagnostics: which households are worse than their covariates predict?

The household random intercepts from `m_covariates` are each household's
*remaining* deviation from the fleet average, after already controlling
for its capacity, that specific day's coverage, and that specific day's
weather. A household with a large intercept here isn't explained by any
of the known covariates -- it's failing (or succeeding) for some *other*
reason, and is the right place to look for a genuinely new failure mode
(bad metering, an unusual load profile, a miscalibrated inverter, etc.)
rather than something this model already accounts for.
"""))

cells.append(code("""\
re_cov <- ranef(m_covariates, condVar = TRUE)$household
se_cov <- sqrt(attr(re_cov, "postVar")[1, 1, ])
unexplained_df <- tibble(household = rownames(re_cov), residual_intercept = re_cov[, 1], se = se_cov) %>%
  arrange(desc(abs(residual_intercept)))

head(unexplained_df, 10)  # the 10 households least explained by capacity/coverage/weather
"""))

cells.append(code("""\
ggplot(unexplained_df %>% mutate(household = factor(household, levels = household[order(residual_intercept)])),
       aes(x = household, y = residual_intercept)) +
  geom_pointrange(aes(ymin = residual_intercept - 1.96 * se, ymax = residual_intercept + 1.96 * se), size = 0.15) +
  geom_hline(yintercept = 0, linetype = "dashed", color = "red") +
  coord_flip() +
  labs(title = "Unexplained per-household log(RMSE) deviation, after controlling for capacity/day-coverage/day-weather",
       x = NULL, y = "Residual household effect") +
  theme_minimal(base_size = 6)
"""))

cells.append(md("""\
## 15. Bonus: do shared-day effects line up with real weather extremes?

A sanity check on the `(1 | date)` random effect itself -- the days with
the largest positive intercepts should be the ones where the *whole
fleet* struggled, which a real regional weather event should produce
(e.g. a widely-cloudy day). This doesn't require any new data beyond
what's already loaded.
"""))

cells.append(code("""\
re_date <- ranef(m_covariates, condVar = TRUE)$date
date_df <- tibble(date = rownames(re_date), day_intercept = re_date[, 1]) %>%
  arrange(desc(day_intercept))

# join each day's fleet-average csi/cloud for context
day_weather <- failure_mode_data %>%
  group_by(date) %>%
  summarize(mean_csi_that_day = mean(csi_day), mean_cloud_that_day = mean(cloud_day))

head(date_df %>% left_join(day_weather, by = "date"), 10)
"""))

# ============================================================================
# Section 16: direct 7-architecture comparison
# ============================================================================
cells.append(md("""\
## 16. Direct 7-architecture comparison

Every earlier section compares *conditions within* an architecture (or
pools architecture as a nuisance random effect in Section 13). This
section treats architecture itself as the fixed effect of interest, fixed
to the same reference condition Section 13 uses
(`<arch>_dual_physmask-pw=0.0`), with Holm-corrected pairwise contrasts
across all 7:

`log(rmse) ~ arch + (1 | household)` (log-transformed, same right-skew
fix as every other section -- see Section 4; no `(1|seed)`, same
boundary-degeneracy reason, Section 4/5). `emmeans()` below detects the
`log()` wrapper on the response automatically and `type = "response"`
back-transforms the estimated marginal means and contrasts to original
RMSE units/ratios, so the table reads directly in Watts rather than
log-Watts.
"""))

cells.append(code("""\
build_arch_compare <- function(arch) {
  rn <- paste0(prefix[[arch]], "_dual_physmask-pw=0.0")
  df_hh %>% filter(run_name == rn) %>%
    transmute(household = user_id, seed, arch = arch, rmse = value)
}
arch_compare_data <- bind_rows(lapply(archs, build_arch_compare))

# same households across all 7 architectures, for a fair same-n comparison of the arch fixed effect
common_hh <- arch_compare_data %>% group_by(household) %>%
  summarize(n_arch = n_distinct(arch)) %>% filter(n_arch == length(archs)) %>% pull(household)
arch_compare_data <- arch_compare_data %>% filter(household %in% common_hh)
arch_compare_data$household <- factor(arch_compare_data$household)
arch_compare_data$seed <- factor(arch_compare_data$seed)
arch_compare_data$arch <- factor(arch_compare_data$arch)
n_distinct(arch_compare_data$household)
"""))

cells.append(code("""\
m_arch <- lmer(log(rmse) ~ arch + (1 | household), data = arch_compare_data, REML = TRUE)
run_diagnostics(m_arch, group_vars = c("household", "seed"), label = "Sec16 arch comparison", data = arch_compare_data)
summary(m_arch)
"""))

cells.append(code("""\
# type = "response" back-transforms from log(rmse) to rmse: emmean columns
# are in Watts, contrast "estimate" columns are RATIOS (e.g. 0.8 = 20% lower), not Watt differences.
# clubSandwich's cluster-robust vcov feeds emmeans directly now -- m_arch
# already has only (1|household), so no separate "simple" refit is needed
# here (unlike the crossed-RE era, where this step used to exist).
V_arch <- vcovCR(m_arch, cluster = arch_compare_data$household, type = "CR2")
arch_pairwise <- emmeans(m_arch, pairwise ~ arch, adjust = "holm", type = "response", vcov. = V_arch)
arch_pairwise
"""))

cells.append(md("""\
Sundael stays **out** of this model deliberately -- it's a deterministic
per-household physics fit, not a trained-with-seeds architecture, so it
has exactly one point estimate per household rather than the repeated
(household x seed) observations every other architecture contributes
here; folding it in as an 8th `arch` level would misrepresent it as
having the same replication structure as the other 7. It's compared
separately, with its own paired test, in Section 17.
"""))

# ============================================================================
# Section 17: Sundael vs. every architecture (paired, outside the LMM)
# ============================================================================
cells.append(md("""\
## 17. Sundael vs. each of the 7 architectures (paired Wilcoxon + t-test)

Extends the earlier CVAE-vs-Sundael probe (p_wilcoxon ~ 0.00036, n=62) to
all 7 architectures, household-level, seed-averaged -- the appropriate
test given Sundael has no seed or condition axis to cross with (see
Section 16's note). Reference condition for each architecture: the same
`<arch>_dual_physmask-pw=0.0` run, seed-averaged per household, paired
against Sundael's `sundael_ref` point estimate for that same household.
"""))

cells.append(code("""\
sundael_vs_arch <- function(arch) {
  rn <- paste0(prefix[[arch]], "_dual_physmask-pw=0.0")
  arch_d <- df_hh %>% filter(run_name == rn) %>%
    group_by(household = user_id) %>% summarize(rmse = mean(value), .groups = "drop")
  sun_d <- df_hh %>% filter(run_name == "sundael_ref") %>%
    group_by(household = user_id) %>% summarize(rmse_sun = mean(value), .groups = "drop")
  wide <- inner_join(arch_d, sun_d, by = "household")
  t_res <- t.test(wide$rmse, wide$rmse_sun, paired = TRUE)
  w_res <- wilcox.test(wide$rmse, wide$rmse_sun, paired = TRUE)
  tibble(arch = arch, n = nrow(wide), mean_delta_vs_sundael = mean(wide$rmse - wide$rmse_sun),
         p_t = t_res$p.value, p_wilcoxon = w_res$p.value)
}

sundael_comparison <- bind_rows(lapply(archs, sundael_vs_arch))
sundael_comparison$p_wilcoxon_holm <- p.adjust(sundael_comparison$p_wilcoxon, method = "holm")
sundael_comparison
"""))

cells.append(md("""\
A negative `mean_delta_vs_sundael` means that architecture beats Sundael
on average (lower RMSE); the CVAE row should reproduce the earlier
p~0.00036 finding closely (not necessarily identically -- this re-derives
it from `metrics_per_household.csv` fresh rather than reusing the saved
probe output, so minor numerical differences are expected, large ones are not).
"""))

# ============================================================================
# Section 18: diagnostics summary
# ============================================================================
cells.append(md("""\
## 18. Diagnostics summary

One row per model fit across the whole notebook (`diag_log`, populated by
every `run_diagnostics()` call above) -- the scannable rigor checklist:
which models are clean, which had a singular/convergence warning that was
checked and explained away, and which genuinely need a simpler
random-effects structure before their p-values should be trusted.
"""))

cells.append(code("""\
diagnostics_summary <- bind_rows(diag_log)
diagnostics_summary
"""))

cells.append(code("""\
needs_review <- diagnostics_summary %>% filter(verdict == "needs_review")
if (nrow(needs_review) > 0) {
  cat("Models flagged needs_review -- do not trust these p-values without simplifying the RE structure:\\n")
  print(needs_review)
} else {
  cat("No model fit in this notebook is flagged needs_review.\\n")
}
"""))

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {
            "display_name": "R (lme4 analysis)",
            "language": "R",
            "name": "ir-lme4",
        },
        "language_info": {
            "name": "R",
            "codemirror_mode": "r",
            "pygments_lexer": "r",
            "mimetype": "text/x-r-source",
            "file_extension": ".r",
        },
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

out = Path("notebooks/lme4_mixed_effects_analysis.ipynb")
out.write_text(json.dumps(nb, indent=1))
print(f"wrote {out} ({len(cells)} cells)")
