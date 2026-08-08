#!/usr/bin/env Rscript

# Fit LASSO and regression-tree models for permit review time.
# Run after 01_build_dataset.R:
#   Rscript 02_fit_models.R

suppressPackageStartupMessages({
  library(data.table)
  library(ggplot2)
  library(glmnet)
  library(rpart)
  library(Matrix)
})

data_path <- file.path("data", "processed", "permit_review_model_2017_2023.csv")
figures_dir <- "figures"
results_dir <- "results"
dir.create(figures_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(results_dir, recursive = TRUE, showWarnings = FALSE)

if (!file.exists(data_path)) {
  stop("Processed data not found. Run Rscript 01_build_dataset.R first.")
}

dt <- fread(data_path, showProgress = FALSE)
dt[, application_date := as.IDate(application_date)]

categorical_predictors <- c(
  "permit_type", "structure_group", "work_group", "current_use_group",
  "proposed_use_group", "postal_zone", "district", "application_month",
  "application_weekday"
)
for (column in categorical_predictors) {
  dt[, (column) := factor(get(column))]
}

gfa_columns <- c(
  "assembly", "institutional", "residential", "business_and_personal_services",
  "mercantile", "industrial", "interior_alterations", "demolition"
)
for (column in gfa_columns) {
  dt[, paste0("log_", column) := log1p(pmax(get(column), 0))]
}

numeric_predictors <- c(
  "season_sin", "season_cos", "year_index", "revision_number", "is_revision",
  "description_characters", "description_words", "use_change",
  "log_estimated_cost", "cost_missing", "log_units_created", "log_units_lost",
  "dwelling_units_created_missing", "dwelling_units_lost_missing",
  paste0("log_", gfa_columns), "log_gfa_total", "gfa_components_nonzero", "gfa_missing",
  "applications_prev30", "type_applications_prev30", "recent_review_mean90",
  "applications_prev30_missing", "type_applications_prev30_missing",
  "recent_review_mean90_missing"
)

if (!all(complete.cases(dt[, c("log_review_days", categorical_predictors, numeric_predictors), with = FALSE]))) {
  stop("Modeling columns contain missing values after preprocessing.")
}

tuning_train <- dt[application_year <= 2021]
validation <- dt[application_year == 2022]
final_train <- dt[application_year <= 2022]
test <- dt[application_year == 2023]

message("Building sparse LASSO design matrix...")
lasso_formula <- as.formula(paste(
  "~ 0 +",
  paste(c(categorical_predictors, numeric_predictors), collapse = " + ")
))
x_all <- sparse.model.matrix(lasso_formula, data = dt)
y_log <- dt$log_review_days

idx_tune <- dt$application_year <= 2021
idx_validation <- dt$application_year == 2022
idx_final <- dt$application_year <= 2022
idx_test <- dt$application_year == 2023

message("Tuning LASSO on 2017-2021 and validating on 2022...")
set.seed(444)
lasso_path <- glmnet(
  x_all[idx_tune, , drop = FALSE],
  y_log[idx_tune],
  alpha = 1,
  nlambda = 80,
  standardize = TRUE
)
lasso_validation_log <- predict(
  lasso_path,
  newx = x_all[idx_validation, , drop = FALSE],
  s = lasso_path$lambda
)
lasso_validation_days <- pmax(expm1(lasso_validation_log), 0)
lasso_validation_mae <- colMeans(abs(lasso_validation_days - validation$review_days))
best_lambda <- lasso_path$lambda[which.min(lasso_validation_mae)]

lasso_final <- glmnet(
  x_all[idx_final, , drop = FALSE],
  y_log[idx_final],
  alpha = 1,
  lambda = best_lambda,
  standardize = TRUE
)
pred_lasso_log <- as.numeric(predict(
  lasso_final,
  newx = x_all[idx_test, , drop = FALSE],
  s = best_lambda
))
pred_lasso <- pmax(expm1(pred_lasso_log), 0)

lasso_coef <- as.matrix(coef(lasso_final, s = best_lambda))
lasso_coefficients <- data.table(
  feature = rownames(lasso_coef),
  coefficient = as.numeric(lasso_coef[, 1])
)[feature != "(Intercept)" & coefficient != 0]
lasso_coefficients[, absolute_coefficient := abs(coefficient)]
setorder(lasso_coefficients, -absolute_coefficient)
fwrite(lasso_coefficients, file.path(results_dir, "lasso_coefficients.csv"))

collapse_top <- function(x, maximum_levels = 20L) {
  x <- as.character(x)
  counts <- sort(table(x), decreasing = TRUE)
  keep <- names(counts)[seq_len(min(length(counts), maximum_levels - 1L))]
  factor(ifelse(x %in% keep, x, "Other"))
}

# rpart is easier to interpret with a compact set of categorical levels.
dt[, structure_tree := collapse_top(structure_group, 20L)]
dt[, work_tree := collapse_top(work_group, 20L)]
tree_categorical <- c(
  "permit_type", "structure_tree", "work_tree", "current_use_group",
  "proposed_use_group", "postal_zone", "district", "application_month",
  "application_weekday"
)
tree_predictors <- c(tree_categorical, numeric_predictors)
tree_formula <- as.formula(paste("log_review_days ~", paste(tree_predictors, collapse = " + ")))

tuning_train_tree <- dt[application_year <= 2021]
validation_tree <- dt[application_year == 2022]
final_train_tree <- dt[application_year <= 2022]
test_tree <- dt[application_year == 2023]

message("Tuning regression tree on 2017-2021 and validating on 2022...")
tree_path <- rpart(
  tree_formula,
  data = tuning_train_tree,
  method = "anova",
  control = rpart.control(
    cp = 0.0002,
    minsplit = 800,
    minbucket = 300,
    maxdepth = 10,
    xval = 0
  )
)
candidate_cp <- unique(tree_path$cptable[, "CP"])
tree_validation_mae <- vapply(candidate_cp, function(cp_value) {
  candidate_tree <- prune(tree_path, cp = cp_value)
  prediction <- pmax(expm1(predict(candidate_tree, newdata = validation_tree)), 0)
  mean(abs(prediction - validation_tree$review_days))
}, numeric(1))
best_cp <- candidate_cp[which.min(tree_validation_mae)]

tree_final <- rpart(
  tree_formula,
  data = final_train_tree,
  method = "anova",
  control = rpart.control(
    cp = best_cp,
    minsplit = 800,
    minbucket = 300,
    maxdepth = 10,
    xval = 0
  )
)
pred_tree_log <- as.numeric(predict(tree_final, newdata = test_tree))
pred_tree <- pmax(expm1(pred_tree_log), 0)

tree_importance <- data.table(
  feature = names(tree_final$variable.importance),
  importance = as.numeric(tree_final$variable.importance)
)
tree_importance[, relative_importance := importance / sum(importance)]
setorder(tree_importance, -importance)
fwrite(tree_importance, file.path(results_dir, "tree_variable_importance.csv"))

# Application-time benchmark: the historical median for the permit type.
type_medians <- final_train[, .(type_median = median(review_days)), by = permit_type]
overall_median <- median(final_train$review_days)
test_predictions <- merge(
  test[, .(
    permit_num, revision_num, application_date, application_year, permit_type,
    review_days, log_review_days, applications_prev30
  )],
  type_medians,
  by = "permit_type",
  all.x = TRUE,
  sort = FALSE
)
test_predictions[is.na(type_median), type_median := overall_median]
test_predictions[, `:=`(
  lasso = pred_lasso,
  regression_tree = pred_tree,
  lasso_log = pred_lasso_log,
  regression_tree_log = pred_tree_log
)]
setorder(test_predictions, application_date, permit_num, revision_num)
fwrite(test_predictions, file.path(results_dir, "test_predictions_2023.csv"))

score_model <- function(actual, predicted, actual_log, predicted_log) {
  error <- actual - predicted
  data.table(
    MAE_days = mean(abs(error)),
    Median_AE_days = median(abs(error)),
    RMSE_days = sqrt(mean(error^2)),
    Log_R_squared = 1 - sum((actual_log - predicted_log)^2) /
      sum((actual_log - mean(actual_log))^2),
    Within_30_days_percent = 100 * mean(abs(error) <= 30)
  )
}

metrics <- rbindlist(list(
  cbind(
    model = "Permit-type median",
    score_model(
      test_predictions$review_days,
      test_predictions$type_median,
      test_predictions$log_review_days,
      log1p(test_predictions$type_median)
    )
  ),
  cbind(
    model = "LASSO",
    score_model(
      test_predictions$review_days,
      test_predictions$lasso,
      test_predictions$log_review_days,
      test_predictions$lasso_log
    )
  ),
  cbind(
    model = "Regression tree",
    score_model(
      test_predictions$review_days,
      test_predictions$regression_tree,
      test_predictions$log_review_days,
      test_predictions$regression_tree_log
    )
  )
), use.names = TRUE)
fwrite(metrics, file.path(results_dir, "model_metrics.csv"))

# Operational triage evaluation. Flagging is a prioritization diagnostic, not
# evidence that early intervention would causally shorten review times.
triage_score <- function(actual, predicted, model_name, flag_fraction) {
  # Use an exact-size ranked group; deterministic first-tie handling prevents a
  # coarse benchmark with many equal predictions from flagging most records.
  flagged <- frank(-predicted, ties.method = "first") <= ceiling(length(predicted) * flag_fraction)
  long_review <- actual > 180
  precision <- mean(long_review[flagged])
  recall <- sum(long_review & flagged) / sum(long_review)
  base_rate <- mean(long_review)
  data.table(
    model = model_name,
    flagged_fraction = flag_fraction,
    flagged_applications = sum(flagged),
    long_review_threshold_days = 180,
    long_review_base_rate_percent = 100 * base_rate,
    precision_percent = 100 * precision,
    recall_percent = 100 * recall,
    lift = precision / base_rate,
    median_actual_days_flagged = median(actual[flagged])
  )
}

triage <- rbindlist(lapply(c(0.10, 0.20), function(fraction) {
  rbindlist(list(
    triage_score(test_predictions$review_days, test_predictions$type_median, "Permit-type median", fraction),
    triage_score(test_predictions$review_days, test_predictions$lasso, "LASSO", fraction),
    triage_score(test_predictions$review_days, test_predictions$regression_tree, "Regression tree", fraction)
  ))
}))
fwrite(triage, file.path(results_dir, "triage_metrics.csv"))

# Calibration by predicted LASSO decile.
test_predictions[, lasso_decile := cut(
  frank(lasso, ties.method = "average") / .N,
  breaks = seq(0, 1, by = 0.1),
  include.lowest = TRUE,
  labels = paste0("D", 1:10)
)]
calibration <- test_predictions[, .(
  applications = .N,
  median_predicted_days = as.numeric(median(lasso)),
  median_actual_days = as.numeric(median(review_days)),
  p90_actual_days = as.numeric(quantile(review_days, 0.90)),
  over_180_days_percent = 100 * mean(review_days > 180)
), by = lasso_decile]
calibration[, decile_number := as.integer(sub("D", "", lasso_decile))]
setorder(calibration, decile_number)
fwrite(calibration, file.path(results_dir, "lasso_calibration_deciles.csv"))

# Figure 1: observed variation by permit type.
permit_summary <- dt[, .(
  applications = .N,
  median_days = as.numeric(median(review_days)),
  p90_days = as.numeric(quantile(review_days, 0.90))
), by = permit_type]
permit_summary[, permit_type := reorder(permit_type, median_days)]
p1 <- ggplot(permit_summary, aes(median_days, permit_type)) +
  geom_segment(aes(xend = p90_days, yend = permit_type), linewidth = 1.2, colour = "#bdd7e7") +
  geom_point(aes(colour = "Median"), size = 2.5) +
  geom_point(aes(x = p90_days, colour = "90th percentile"), size = 2.5) +
  scale_colour_manual(values = c("Median" = "#08519c", "90th percentile" = "#cb181d")) +
  labs(
    title = "Permit review time differs sharply by application type",
    subtitle = "Issued Toronto permit applications, 2017-2023",
    x = "Calendar days from application to issuance",
    y = NULL,
    colour = NULL
  ) +
  theme_minimal(base_size = 11) +
  theme(legend.position = "top", plot.title.position = "plot")
ggsave(file.path(figures_dir, "01_review_time_by_permit_type.png"), p1,
  width = 9, height = 6.5, dpi = 180, bg = "white"
)

# Figure 2: honest out-of-time test performance.
metrics_plot <- melt(
  metrics,
  id.vars = "model",
  measure.vars = c("MAE_days", "Median_AE_days"),
  variable.name = "metric",
  value.name = "error_days"
)
metrics_plot[, model := factor(
  model,
  levels = c("Permit-type median", "LASSO", "Regression tree")
)]
metrics_plot[, metric := factor(
  metric,
  levels = c("MAE_days", "Median_AE_days"),
  labels = c("Mean absolute error", "Median absolute error")
)]
p2 <- ggplot(metrics_plot, aes(model, error_days, fill = metric)) +
  geom_col(position = "dodge", width = 0.7) +
  geom_text(
    aes(label = sprintf("%.1f", error_days)),
    position = position_dodge(width = 0.7),
    vjust = -0.25,
    size = 3.4
  ) +
  scale_fill_manual(values = c("Mean absolute error" = "#3182bd", "Median absolute error" = "#e6550d")) +
  scale_y_continuous(expand = expansion(mult = c(0, 0.12))) +
  labs(
    title = "Forecast error on the untouched 2023 application cohort",
    x = NULL,
    y = "Absolute error (days)",
    fill = NULL
  ) +
  theme_minimal(base_size = 12) +
  theme(legend.position = "top", plot.title.position = "plot")
ggsave(file.path(figures_dir, "02_model_performance.png"), p2,
  width = 8.5, height = 5, dpi = 180, bg = "white"
)

# Figure 3: predicted-risk calibration.
p3 <- ggplot(calibration, aes(decile_number)) +
  geom_col(aes(y = median_actual_days), fill = "#3182bd", width = 0.7) +
  geom_line(aes(y = median_predicted_days), colour = "#e6550d", linewidth = 1) +
  geom_point(aes(y = median_predicted_days), colour = "#e6550d", size = 2) +
  scale_x_continuous(breaks = 1:10) +
  labs(
    title = "LASSO separates low- and high-delay applications",
    subtitle = "2023 test applications; D10 is the highest predicted-delay group",
    x = "Predicted review-time decile",
    y = "Median review time (days)",
    caption = "Blue bars: observed median. Orange line: predicted median; ranking is stronger than calibration."
  ) +
  theme_minimal(base_size = 12) +
  theme(plot.title.position = "plot")
ggsave(file.path(figures_dir, "03_lasso_calibration.png"), p3,
  width = 8.5, height = 5, dpi = 180, bg = "white"
)

# Figure 4: monthly cohort estimates for planning and public timelines.
monthly <- test_predictions[, .(
  actual_median = as.numeric(median(review_days)),
  lasso_median = as.numeric(median(lasso)),
  tree_median = as.numeric(median(regression_tree))
), by = .(month = as.IDate(format(application_date, "%Y-%m-01")))]
monthly_long <- melt(
  monthly,
  id.vars = "month",
  variable.name = "series",
  value.name = "median_days"
)
monthly_long[, series := factor(
  series,
  levels = c("actual_median", "lasso_median", "tree_median"),
  labels = c("Actual", "LASSO", "Regression tree")
)]
p4 <- ggplot(monthly_long, aes(month, median_days, colour = series)) +
  geom_line(linewidth = 0.9) +
  geom_point(size = 1.8) +
  scale_colour_manual(values = c("Actual" = "#111111", "LASSO" = "#3182bd", "Regression tree" = "#e6550d")) +
  labs(
    title = "Monthly cohorts reveal remaining calibration drift",
    subtitle = "Median review time for application-month cohorts in the 2023 test year",
    x = NULL,
    y = "Median review time (days)",
    colour = NULL
  ) +
  theme_minimal(base_size = 12) +
  theme(legend.position = "top", plot.title.position = "plot")
ggsave(file.path(figures_dir, "04_monthly_review_time.png"), p4,
  width = 8.5, height = 5, dpi = 180, bg = "white"
)

findings <- c(
  "STAT 444 Toronto permit review-time project: initial results",
  sprintf("Generated: %s", Sys.time()),
  sprintf("Tuning train: %s rows (2017-2021)", format(nrow(tuning_train), big.mark = ",")),
  sprintf("Validation: %s rows (2022)", format(nrow(validation), big.mark = ",")),
  sprintf("Final training: %s rows (2017-2022)", format(nrow(final_train), big.mark = ",")),
  sprintf("Untouched test: %s rows (2023)", format(nrow(test), big.mark = ",")),
  sprintf("Selected LASSO lambda: %.8f", best_lambda),
  sprintf("Selected tree cp: %.8f", best_cp),
  "",
  "Test metrics:",
  paste(capture.output(print(metrics)), collapse = "\n"),
  "",
  "Triage metrics:",
  paste(capture.output(print(triage)), collapse = "\n"),
  "",
  "Interpretation boundary: flagging long-review applications measures prioritization",
  "performance only. It does not estimate the causal effect of adding staff or pre-screening."
)
writeLines(findings, file.path(results_dir, "initial_findings.txt"))
message(paste(findings, collapse = "\n"))
