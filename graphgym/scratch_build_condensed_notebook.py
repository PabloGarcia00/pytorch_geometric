"""Builds notebooks/condition_tests_condensed.ipynb -- a condensed,
publication-table-oriented companion to lme4_mixed_effects_analysis.ipynb.

Design choices (per explicit request):
  - Stratified: one LMM per architecture per condition, fit in a plain
    for-loop with the model formula written out inline -- no fit_xxx()
    wrapper functions hiding what's actually being fit.
  - No (1|seed): dropped from every model (see the full notebook's
    Sections 4/5 -- seed contributes <0.3% variance everywhere and is
    boundary-degenerate for several architectures).
  - Cluster-robust (CR2, Satterthwaite) inference throughout, via
    clubSandwich::coef_test() called directly on each model -- no
    simplify-and-refit step needed here (unlike the full notebook),
    since every model here already has only (1|household).
  - Structure: build the full per-predictor tables first (one per
    condition), then a final section collapsing each to the reduced
    3-column publication format.
"""
import json
from pathlib import Path

def md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src.splitlines(keepends=True)}

def code(src):
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": src.splitlines(keepends=True)}

cells = []

cells.append(md("""\
# Condition Tests: Single/Dual, Physics Mask, Cold-Start, Real-Time

Condensed companion to `lme4_mixed_effects_analysis.ipynb` -- same
conclusions, stripped to just the four condition tests and their result
tables. Every model is `log(rmse) ~ <condition> + (1 | household)`,
fit **separately per architecture** (stratified, not pooled -- see that
notebook's discussion of why), with cluster-robust (CR2, Satterthwaite)
standard errors throughout.

Structure: full per-predictor tables first (one section per condition),
then a final section collapsing each to the reduced reporting format
(`model | RMSE before | RMSE after | p_holm`) for the paper's main text
-- median condition values (not mean -- raw RMSE is strongly right-skewed/bimodal, and the log-scale LMM mathematically targets the median/geometric mean anyway, so this keeps the table consistent with what the model actually tests) in Watts, not a back-transformed log-scale ratio,
so the significance test and the practical magnitude are both legible
without needing to explain the log-transform to a reviewer.

Run with the **R (lme4 analysis)** kernel (`.conda-lme4` / `ir-lme4`).
"""))

cells.append(md("## 1. Setup"))

cells.append(code("""\
library(readr)
library(dplyr)
library(tidyr)
library(lme4)
library(lmerTest)
library(clubSandwich)
library(tibble)
library(ggplot2)

options(dplyr.summarise.inform = FALSE)

if (!requireNamespace("clubSandwich", quietly = TRUE)) {
  install.packages("clubSandwich", repos = "https://cloud.r-project.org")
}

# Bootstrap CI over HOUSEHOLDS (not seeds, not a log-scale back-transform):
# household-to-household variation is the main source of variance in this
# data (95-99% of total, confirmed in the full notebook's Section 5), so
# this is the natural, directly-interpretable uncertainty to plot -- no
# model assumptions to explain, just "if we'd sampled different households,
# how much would the median move."
boot_median_ci <- function(x, B = 2000) {
  n <- length(x)
  boot_medians <- replicate(B, median(sample(x, n, replace = TRUE)))
  tibble(median = median(x), ci_low = unname(quantile(boot_medians, 0.025)),
         ci_high = unname(quantile(boot_medians, 0.975)))
}
"""))

cells.append(md("## 2. Data"))

cells.append(code("""\
df_hh <- read_csv("../notebooks/metrics_per_household.csv", show_col_types = FALSE)
df_ho <- read_csv("../notebooks/held_out_metrics_per_household.csv", show_col_types = FALSE)
df_ta <- read_csv("../notebooks/time_axis_1min_months_long.csv", show_col_types = FALSE) %>%
  # June only, not January+June pooled: January is winter/near-zero-PV, so
  # pooling it in deflates RMSE in absolute Watts (checked directly --
  # January median 106W vs June median 261W, pooled sits at ~180W). June
  # (high-generation summer) is the operationally meaningful period and
  # matches the original figure's scale.
  filter(target == "pv", metric == "rmse", household != "ALL", period == "june") %>%
  rename(rmse = value)

archs <- c("cvae", "gnn", "lstm", "mlp", "linear", "svr", "knn")
trainable_archs <- c("cvae", "gnn", "lstm", "mlp")  # have a real physics_weight knob

prefix <- list(cvae = "baseline_cvae", gnn = "earne_learned_corr", lstm = "baseline_lstm",
               mlp = "baseline_mlp", linear = "baseline_linear", svr = "baseline_svr", knn = "baseline_knn")
"""))

# ============================================================================
# Section 3: Single vs Dual
# ============================================================================
cells.append(md("""\
## 3. Single vs. Dual (metering regime)

`log(rmse) ~ condition + (1 | household)`, fit separately per architecture.
"""))

cells.append(code("""\
pairs <- list(
  cvae   = c(single = "baseline_cvae_single_csi-wx=False",      dual = "baseline_cvae_dual_nomask-wx=False"),
  gnn    = c(single = "earne_learned_corr_single_csi-wx=False", dual = "earne_learned_corr_dual-wx=False"),
  lstm   = c(single = "baseline_lstm_single_csi-wx=False",      dual = "baseline_lstm_dual_nomask-wx=False"),
  mlp    = c(single = "baseline_mlp_single_csi-wx=False",       dual = "baseline_mlp_dual_nomask-wx=False"),
  linear = c(single = "baseline_linear_single_csi-wx=False",    dual = "baseline_linear_dual-wx=False"),
  svr    = c(single = "baseline_svr_single_csi-wx=False",       dual = "baseline_svr_dual-wx=False"),
  knn    = c(single = "baseline_knn_single_csi-wx=False",       dual = "baseline_knn_dual-wx=False")
)

results_single_dual <- list()

for (arch in archs) {
  p <- pairs[[arch]]
  d <- df_hh %>%
    filter(target == "pv", metric == "rmse", run_name %in% c(p["single"], p["dual"])) %>%
    mutate(condition = if_else(run_name == p["single"], "single", "dual")) %>%
    select(household = user_id, seed, condition, rmse = value)

  common <- d %>% group_by(household) %>% summarize(n = n_distinct(condition)) %>%
    filter(n == 2) %>% pull(household)
  d <- d %>% filter(household %in% common)
  d$household <- factor(d$household)
  d$condition <- factor(d$condition, levels = c("single", "dual"))

  # ---- model ----
  m <- lmer(log(rmse) ~ condition + (1 | household), data = d, REML = TRUE)

  ct <- as.data.frame(coef_test(m, vcov = "CR2", cluster = d$household, test = "Satterthwaite"))
  row <- ct[ct$Coef == "conditiondual", ]

  results_single_dual[[arch]] <- tibble(
    arch = arch, predictor = "conditiondual",
    rmse_single = median(d$rmse[d$condition == "single"]),
    rmse_dual   = median(d$rmse[d$condition == "dual"]),
    estimate = row$beta, se = row$SE, df = row$df_Satt, t = row$tstat, p = row$p_Satt
  )
}

table1_full <- bind_rows(results_single_dual)
table1_full$p_holm  <- p.adjust(table1_full$p, method = "holm")
table1_full$ci_low  <- table1_full$estimate - qt(0.975, table1_full$df) * table1_full$se
table1_full$ci_high <- table1_full$estimate + qt(0.975, table1_full$df) * table1_full$se
table1_full
"""))

# ============================================================================
# Section 4: Physics mask
# ============================================================================
cells.append(md("""\
## 4. Physics Mask

`log(rmse) ~ mask * physics_weight + (1 | household)` for the 4 trainable
architectures; `log(rmse) ~ mask + (1 | household)` for KNN/Linear/SVR
(`physics_weight` has no loss function to act on for these -- confirmed
degenerate, <0.1% prediction change between pw levels). Same two formulas
also fit against `export_violation_rate` and `nexport_violation_mag`
(trainable architectures only) -- the metric the mask was actually for.
"""))

cells.append(code("""\
nomask_mid <- list(cvae = "_dual_nomask", lstm = "_dual_nomask", mlp = "_dual_nomask",
                   gnn = "_dual", linear = "_dual", svr = "_dual", knn = "_dual")

results_rmse <- list()
results_evr  <- list()   # export_violation_rate
results_evm  <- list()   # nexport_violation_mag

for (arch in archs) {
  p <- prefix[[arch]]; nm <- nomask_mid[[arch]]
  rn <- list(
    nomask_pw0  = paste0(p, nm, "-wx=False"),
    nomask_pw03 = paste0(p, nm, "_pw03"),
    mask_pw0    = paste0(p, "_dual_physmask-pw=0.0"),
    mask_pw03   = paste0(p, "_dual_physmask-pw=0.3")
  )
  is_trainable <- arch %in% trainable_archs
  metrics_to_fit <- if (is_trainable) c("rmse", "export_violation_rate", "nexport_violation_mag") else "rmse"

  for (metric_name in metrics_to_fit) {
    d <- df_hh %>%
      filter(target == "pv", metric == metric_name, run_name %in% unlist(rn)) %>%
      mutate(
        mask = if_else(run_name %in% c(rn$mask_pw0, rn$mask_pw03), "masked", "unmasked"),
        physics_weight = if_else(run_name %in% c(rn$nomask_pw03, rn$mask_pw03), "pw03", "pw0")
      ) %>%
      select(household = user_id, seed, mask, physics_weight, rmse = value)

    common <- d %>% group_by(household) %>%
      summarize(n_cell = n_distinct(paste(mask, physics_weight))) %>%
      filter(n_cell == 4) %>% pull(household)  # all 4 run_name variants exist for every arch,
      # even non-trainable (physics_weight is degenerate in effect, not in data availability)
    d <- d %>% filter(household %in% common)
    d$household <- factor(d$household)
    d$mask <- factor(d$mask, levels = c("unmasked", "masked"))
    d$physics_weight <- factor(d$physics_weight, levels = c("pw0", "pw03"))

    # ---- model ----
    if (is_trainable) {
      m <- lmer(log(rmse) ~ mask * physics_weight + (1 | household), data = d, REML = TRUE)
    } else {
      m <- lmer(log(rmse) ~ mask + (1 | household), data = d, REML = TRUE)
    }

    ct <- as.data.frame(coef_test(m, vcov = "CR2", cluster = d$household, test = "Satterthwaite"))
    row <- ct[ct$Coef == "maskmasked", ]

    result_row <- tibble(
      arch = arch, metric = metric_name, predictor = "maskmasked",
      value_nomask = median(d$rmse[d$mask == "unmasked"]),
      value_mask   = median(d$rmse[d$mask == "masked"]),
      estimate = row$beta, se = row$SE, df = row$df_Satt, t = row$tstat, p = row$p_Satt
    )

    if (metric_name == "rmse") {
      results_rmse[[arch]] <- result_row
    } else if (metric_name == "export_violation_rate") {
      results_evr[[arch]] <- result_row
    } else {
      results_evm[[arch]] <- result_row
    }
  }
}

add_ci_holm <- function(tbl) {
  tbl$p_holm  <- p.adjust(tbl$p, method = "holm")
  tbl$ci_low  <- tbl$estimate - qt(0.975, tbl$df) * tbl$se
  tbl$ci_high <- tbl$estimate + qt(0.975, tbl$df) * tbl$se
  tbl
}

table2_rmse <- add_ci_holm(bind_rows(results_rmse))
table2_evr  <- add_ci_holm(bind_rows(results_evr))
table2_evm  <- add_ci_holm(bind_rows(results_evm))

table2_rmse
"""))

cells.append(code("""\
table2_evr
"""))

cells.append(code("""\
table2_evm
"""))

cells.append(code("""\
# recombine when needed (e.g. for the condensed summary table below)
table2_full <- bind_rows(table2_rmse, table2_evr, table2_evm)
table2_full
"""))

# ============================================================================
# Section 5: Cold start
# ============================================================================
cells.append(md("""\
## 5. Cold Start (seen vs. held-out households)

`log(rmse) ~ population + (1 | household)`. Only the 4 node-agnostic
architectures (CVAE/GNN/LSTM/MLP) have a held-out population --
Linear/SVR/KNN are node-locked and structurally can't score an unseen
household.
"""))

cells.append(code("""\
cold_start_archs <- c("cvae", "gnn", "lstm", "mlp")
results_coldstart <- list()

for (arch in cold_start_archs) {
  rn <- paste0(prefix[[arch]], "_dual_physmask-pw=0.0")
  seen <- df_hh %>% filter(target == "pv", metric == "rmse", run_name == rn) %>%
    mutate(population = "seen") %>% select(household = user_id, seed, population, rmse = value)
  held_out <- df_ho %>% filter(target == "pv", metric == "rmse", run_name == rn) %>%
    mutate(population = "held_out") %>% select(household = user_id, seed, population, rmse = value)
  d <- bind_rows(seen, held_out)
  d$household <- factor(paste(d$population, d$household))  # disambiguate any id collision
  d$population <- factor(d$population, levels = c("seen", "held_out"))

  # ---- model ----
  m <- lmer(log(rmse) ~ population + (1 | household), data = d, REML = TRUE)

  ct <- as.data.frame(coef_test(m, vcov = "CR2", cluster = d$household, test = "Satterthwaite"))
  row <- ct[ct$Coef == "populationheld_out", ]

  results_coldstart[[arch]] <- tibble(
    arch = arch, predictor = "populationheld_out",
    rmse_indist    = median(d$rmse[d$population == "seen"]),
    rmse_coldstart = median(d$rmse[d$population == "held_out"]),
    estimate = row$beta, se = row$SE, df = row$df_Satt, t = row$tstat, p = row$p_Satt
  )
}

table3_full <- bind_rows(results_coldstart)
table3_full$p_holm  <- p.adjust(table3_full$p, method = "holm")
table3_full$ci_low  <- table3_full$estimate - qt(0.975, table3_full$df) * table3_full$se
table3_full$ci_high <- table3_full$estimate + qt(0.975, table3_full$df) * table3_full$se
table3_full
"""))

# ============================================================================
# Section 6: Real-time
# ============================================================================
cells.append(md("""\
## 6. Real-Time / Resolution Sweep

**Sequential**, not reference-coded: `log(rmse) ~ condition + (1 | household)`
with `condition` as an ordered factor (`MASS::contr.sdif` successive-difference
contrasts), so each row tests one step of the deployment chain against the
step immediately before it, not all against one fixed reference:

`control_15min_frozen -> control_5min_frozen -> mixed_1min_frozen -> mixed_1min_finetuned`

The 15-min step reuses the already-scored main-line checkpoints
(`{arch}_dual_physmask-pw=0.0`, seed 0 -- the same checkpoints used in
Sections 3-5; confirmed `seq_len=96` i.e. 15-min native, vs. the other
three steps' `res_eval_*_5min_dualmask` checkpoints at `seq_len=288`,
5-min native) -- no new inference needed. Scoped to CVAE/LSTM/KNN (see
the full notebook for why); KNN has no finetuned arm (no trainable
weights), so it only contributes the first step.
"""))

cells.append(code("""\
main_prefix <- list(cvae = "baseline_cvae", lstm = "baseline_lstm", knn = "baseline_knn")

df_15min <- df_hh %>%
  filter(target == "pv", metric == "rmse", seed == 0,
         run_name %in% paste0(unlist(main_prefix), "_dual_physmask-pw=0.0")) %>%
  mutate(arch = names(main_prefix)[match(run_name, paste0(unlist(main_prefix), "_dual_physmask-pw=0.0"))],
         condition = "control_15min_frozen", household = as.character(user_id), rmse = value) %>%
  dplyr::select(arch, household, condition, rmse)

df_ta_full <- bind_rows(
  df_ta %>% dplyr::select(arch, household, condition, rmse),
  df_15min
)

seq_levels <- c("control_15min_frozen", "control_5min_frozen", "mixed_1min_frozen", "mixed_1min_finetuned")
res_labels <- c("15", "5", "1", "1F")  # same order as seq_levels
realtime_archs <- sort(unique(df_ta_full$arch))
results_realtime <- list()

for (arch in realtime_archs) {
  d <- df_ta_full %>% filter(arch == !!arch, condition %in% seq_levels) %>%
    mutate(household = factor(household))
  d$condition <- droplevels(factor(d$condition, levels = seq_levels))
  if (nlevels(d$condition) < 2) next

  contrasts(d$condition) <- MASS::contr.sdif(nlevels(d$condition))

  # ---- model ----
  m <- lmer(log(rmse) ~ condition + (1 | household), data = d, REML = TRUE)

  ct <- as.data.frame(coef_test(m, vcov = "CR2", cluster = d$household, test = "Satterthwaite"))
  ct <- ct[ct$Coef != "(Intercept)", ]

  cond_means <- d %>% group_by(condition) %>% summarize(m = median(rmse)) %>%
    arrange(match(condition, seq_levels))  # preserve deployment order regardless of factor internals

  results_realtime[[arch]] <- tibble(
    arch = arch, predictor = ct$Coef,
    res_from = res_labels[seq_len(nrow(ct))], res_to = res_labels[seq_len(nrow(ct)) + 1],
    rmse_from = cond_means$m[-nrow(cond_means)], rmse_to = cond_means$m[-1],
    estimate = ct$beta, se = ct$SE, df = ct$df_Satt, t = ct$tstat, p = ct$p_Satt
  )
}

table4_full <- bind_rows(results_realtime)
table4_full$p_holm  <- p.adjust(table4_full$p, method = "holm")
table4_full$ci_low  <- table4_full$estimate - qt(0.975, table4_full$df) * table4_full$se
table4_full$ci_high <- table4_full$estimate + qt(0.975, table4_full$df) * table4_full$se
table4_full
"""))

cells.append(md("""\
## 6b. Real-Time accuracy with bootstrap CI (for the line plot)

Same `df_ta_full` data as Section 6, but no model -- just the household
median RMSE and its bootstrap CI at each resolution level, directly
(this is what Section 6's significance test is for; this is what the
plot's error bars are for -- two different jobs, not redundant).
"""))

cells.append(code("""\
realtime_ci <- list()

for (arch in realtime_archs) {
  d <- df_ta_full %>% filter(arch == !!arch, condition %in% seq_levels)
  for (lvl in seq_levels) {
    x <- d$rmse[d$condition == lvl]
    if (length(x) == 0) next
    ci <- boot_median_ci(x)
    realtime_ci[[paste(arch, lvl)]] <- bind_cols(
      tibble(arch = arch, resolution = res_labels[match(lvl, seq_levels)]), ci
    )
  }
}

realtime_ci_full <- bind_rows(realtime_ci) %>%
  mutate(resolution = factor(resolution, levels = res_labels))
realtime_ci_full
"""))

cells.append(code("""\
ggplot(realtime_ci_full, aes(x = resolution, y = median, color = arch, group = arch)) +
  geom_errorbar(aes(ymin = ci_low, ymax = ci_high), width = 0.1) +
  geom_line(linetype = "dotted") +
  geom_point(size = 2.5) +
  labs(x = "Resolution", y = "RMSE (W)", color = NULL,
       title = "RMSE by resolution / fine-tuning") +
  theme_minimal()
"""))

cells.append(md("""\
## 6c. Real-Time compute time

From `time_axis_latency.csv` (already-benchmarked, per-tick latency x
ticks/24h) -- a deterministic benchmark, not a per-household statistic,
so no CI/error band here (matches the source figure).
"""))

cells.append(code("""\
df_latency <- read_csv("../notebooks/time_axis_latency.csv", show_col_types = FALSE)

compute_time <- df_latency %>%
  filter(arch %in% realtime_archs, resolution %in% c("15min", "5min", "1min")) %>%
  mutate(resolution_label = recode(resolution, "15min" = "15", "5min" = "5", "1min" = "1")) %>%
  select(arch, resolution_label, sec_per_day) %>%
  arrange(factor(resolution_label, levels = c("15", "5", "1")), arch)
compute_time
"""))

cells.append(code("""\
ggplot(compute_time %>% mutate(resolution_label = factor(resolution_label, levels = c("15", "5", "1"))),
       aes(x = resolution_label, y = sec_per_day, fill = arch)) +
  geom_col(position = position_dodge(width = 0.8), width = 0.7) +
  labs(x = "Resolution", y = "Time (s / 24h)", fill = NULL,
       title = "Compute time per 24h window by resolution") +
  theme_minimal()
"""))

# ============================================================================
# Section 7: Sundael vs. CVAE/KNN
# ============================================================================
cells.append(md("""\
## 7. Sundael (physics baseline) vs. CVAE/KNN

Sundael has no seed (deterministic per-household physics fit) and no
`condition` factor, so it can't enter the LMM framework used everywhere
else -- paired Wilcoxon + t-test instead (household-level, seed-averaged
for the trained model side), same approach as the full notebook's
equivalent section. CVAE/KNN use the same masked, dual-channel,
weather-off reference config as every other section
(`{arch}_dual_physmask-pw=0.0`); Sundael compared in both its
configurations -- `csi` (clear-sky index, no empirical cloud correction)
and `ref` (empirical cloud-cover correction).
"""))

cells.append(code("""\
sundael_variants <- c(csi = "sundael_clearsky", ref = "sundael_ref")
compare_archs <- c("cvae", "knn")
results_sundael <- list()

for (arch in compare_archs) {
  rn <- paste0(prefix[[arch]], "_dual_physmask-pw=0.0")
  arch_d <- df_hh %>% filter(target == "pv", metric == "rmse", run_name == rn) %>%
    group_by(household = user_id) %>% summarize(rmse_model = mean(value))
  # computed ONCE per arch, not per Sundael variant -- the model's own CI
  # doesn't depend on which Sundael variant it's being compared against;
  # recomputing it per-variant gave two different random bootstrap draws
  # for the "same" bar, which silently broke dedup downstream.
  model_ci <- boot_median_ci(arch_d$rmse_model)

  for (variant_label in names(sundael_variants)) {
    sun_d <- df_hh %>% filter(target == "pv", metric == "rmse", run_name == sundael_variants[variant_label]) %>%
      select(household = user_id, rmse_sundael = value)

    paired <- inner_join(arch_d, sun_d, by = "household")

    t_res <- t.test(paired$rmse_model, paired$rmse_sundael, paired = TRUE)
    w_res <- wilcox.test(paired$rmse_model, paired$rmse_sundael, paired = TRUE)
    sundael_ci <- boot_median_ci(paired$rmse_sundael)

    results_sundael[[paste(arch, variant_label)]] <- tibble(
      model = arch, sundael_variant = variant_label, n = nrow(paired),
      rmse_model = model_ci$median, rmse_model_ci_low = model_ci$ci_low, rmse_model_ci_high = model_ci$ci_high,
      rmse_sundael = sundael_ci$median, rmse_sundael_ci_low = sundael_ci$ci_low, rmse_sundael_ci_high = sundael_ci$ci_high,
      t = unname(t_res$statistic), df = unname(t_res$parameter), p_t = t_res$p.value,
      p_wilcoxon = w_res$p.value
    )
  }
}

table5_full <- bind_rows(results_sundael)
table5_full$p_wilcoxon_holm <- p.adjust(table5_full$p_wilcoxon, method = "holm")
table5_full
"""))

cells.append(code("""\
# 4 bars, not 6: Sundael's own bars computed ONCE directly (its RMSE/CI
# don't depend on which model it's being paired against -- building them
# from the per-model `paired` tables duplicated them with slightly
# different bootstrap draws per pairing, which is what produced the extra,
# near-duplicate bars before).
sundael_only_bars <- bind_rows(lapply(names(sundael_variants), function(variant_label) {
  x <- df_hh %>% filter(target == "pv", metric == "rmse", run_name == sundael_variants[variant_label]) %>% pull(value)
  ci <- boot_median_ci(x)
  tibble(category = paste0("Sundael (", variant_label, ")"), rmse = ci$median, ci_low = ci$ci_low, ci_high = ci$ci_high)
}))

model_bars <- table5_full %>%
  distinct(model, .keep_all = TRUE) %>%  # one row per model, regardless of variant
  transmute(category = toupper(model), rmse = rmse_model, ci_low = rmse_model_ci_low, ci_high = rmse_model_ci_high)

sundael_plot_data <- bind_rows(sundael_only_bars, model_bars) %>%
  mutate(category = factor(category, levels = c("Sundael (csi)", "Sundael (ref)", "CVAE", "KNN")))

ggplot(sundael_plot_data, aes(x = category, y = rmse, fill = category)) +
  geom_col(width = 0.6, position = "identity") +  # explicit: never silently stack duplicate rows
  geom_errorbar(aes(ymin = ci_low, ymax = ci_high), width = 0.15) +
  labs(x = NULL, y = "RMSE (W)", fill = NULL, title = "Sundael vs. CVAE/KNN") +
  theme_minimal() + theme(legend.position = "none")
"""))

# ============================================================================
# Section 8: Condensed summary tables (for the paper's main text)
# ============================================================================
cells.append(md("""\
## 8. Condensed Summary Tables

Reduced to the format intended for the paper's main text --
`model | RMSE before | RMSE after | p_holm` -- **median** condition values
in Watts (or native units for export_violation_rate/nexport_violation_mag;
not the mean -- raw RMSE is strongly right-skewed/bimodal, and the
log-scale LMM mathematically targets the median/geometric mean, so this
keeps the table consistent with what the model actually tests),
not a back-transformed log-scale ratio: the significance test and the
practical magnitude are both legible without explaining the log-transform
to a reviewer. The full predictor/SE/df/t/CI tables above (log scale) are
the appendix material.
"""))

cells.append(code("""\
summary1 <- table1_full %>%
  select(model = arch, rmse_single, rmse_dual, p_holm)
summary1
"""))

cells.append(code("""\
summary2 <- table2_full %>%
  select(model = arch, metric, value_nomask, value_mask, p_holm)
summary2
"""))

cells.append(code("""\
summary3 <- table3_full %>%
  select(model = arch, rmse_indist, rmse_coldstart, p_holm)
summary3
"""))

cells.append(code("""\
# resolution ladder, wide: one row per model, 15/5/1/1F all visible at once
summary4 <- table4_full %>%
  group_by(arch) %>%
  summarize(
    rmse_15 = rmse_from[res_from == "15"][1],
    rmse_5  = rmse_to[res_from == "15"][1],
    rmse_1  = rmse_to[res_from == "5"][1],
    rmse_1f = rmse_to[res_from == "1"][1],
    p_15_5  = p_holm[res_from == "15"][1],
    p_5_1   = p_holm[res_from == "5"][1],
    p_1_1f  = p_holm[res_from == "1"][1],
    .groups = "drop"
  ) %>%
  rename(model = arch)
summary4
"""))

cells.append(code("""\
summary5 <- table5_full %>%
  select(model, sundael_variant, rmse_model, rmse_sundael, p_holm = p_wilcoxon_holm)
summary5
"""))

cells.append(code("""\
# compute time, wide: one row per model, 15/5/1 all visible at once -- no
# p-value column (deterministic benchmark, not a significance test)
summary6 <- compute_time %>%
  pivot_wider(names_from = resolution_label, values_from = sec_per_day, names_prefix = "sec_") %>%
  select(model = arch, sec_15, sec_5, sec_1)
summary6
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

out = Path("notebooks/condition_tests_condensed.ipynb")
out.write_text(json.dumps(nb, indent=1))
print(f"wrote {out} ({len(cells)} cells)")
