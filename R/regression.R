# All 8 Supervised Regression analyses for `jaspMachineLearningNg` (Part 1):
#   1. mlRegressionBoosting       (gbm::gbm, n.cores = 1L)
#   2. mlRegressionDecisionTree   (rpart::rpart)
#   3. mlRegressionKnn            (kknn::kknn / cv.kknn / train.kknn)
#   4. mlRegressionLinear         (stats::lm)
#   5. mlRegressionNeuralNetwork  (neuralnet::neuralnet + GA topology opt)
#   6. mlRegressionRandomForest   (randomForest::randomForest)
#   7. mlRegressionRegularized    (glmnet::cv.glmnet, parallel = FALSE)
#   8. mlRegressionSvm            (e1071::svm)

# ── Shared Regression Report Assembly Helper ──────────────────────────────────

.ml_reg_make_formula <- function(predictor_safes, intercept = TRUE) {
  rhs <- paste(predictor_safes, collapse = " + ")
  f_str <- if (isTRUE(intercept)) paste("y ~", rhs) else paste("y ~ 0 +", rhs)
  stats::as.formula(f_str, env = baseenv())
}

.ml_reg_empty_summary <- function(report, title, min_preds = 1L) {
  report$table(
    id = "model_summary",
    title = sprintf("Model Summary: %s", title),
    columns = list(
      jaspNg::jasp_col("n_train", "n(Train)", "int"),
      jaspNg::jasp_col("n_test",  "n(Test)",  "int"),
      jaspNg::jasp_col("test_mse", "Test MSE", "number")
    ),
    rows = list(),
    footnotes = c(
      sprintf("Please provide a target variable and at least %d feature variable(s).", as.integer(min_preds))
    )
  )
  report
}

.ml_reg_emit_common_outputs <- function(report, data, opts, fit_res, prep,
                                        algorithm, model_type_label, meta = list(),
                                        fi_extra_cols = NULL, fi_extra_df = NULL,
                                        summary_footnotes = list()) {
  # 1. Data Split Plot
  if (isTRUE(opts$data_split_plot)) {
    is_cv <- !identical(opts$model_optimization, "manual") &&
      (opts$model_valid %in% c("validationKFold", "validationLeaveOneOut")) &&
      !(algorithm %in% c("randomForest", "regularized", "decisionTree", "neuralNetwork", "svm"))
    sp_plot <- .ml_plot_data_split(
      n_train = if (is_cv) fit_res$n_valid else fit_res$n_train,
      n_valid = if (identical(opts$model_optimization, "manual") || is_cv) NULL else fit_res$n_valid,
      n_test  = fit_res$n_test,
      is_cv   = is_cv
    )
    report$plot(id = "data_split_plot", title = "Data Split", spec_or_chart = sp_plot, width = 560L, height = 110L)
  }

  # 2. Model Performance Metrics Table
  if (isTRUE(opts$validation_measures)) {
    .ml_emit_regression_metrics_table(report, fit_res$test_real, fit_res$test_pred)
  }

  # 3. Feature Importance Table
  if (isTRUE(opts$feature_importance_table)) {
    .ml_emit_feature_importance_table(
      report     = report,
      algorithm  = algorithm,
      model      = fit_res$model,
      train_x    = fit_res$train_df[, prep$predictor_safes, drop = FALSE],
      train_y    = fit_res$train_df[[prep$target_safe]],
      prep       = prep,
      n_perm     = opts$feature_importance_permutations,
      set_seed   = opts$set_seed,
      seed       = opts$seed,
      meta       = meta,
      extra_cols = fi_extra_cols,
      extra_df   = fi_extra_df
    )
  }

  # 4. Additive Explanations (SHAP) Table
  if (isTRUE(opts$table_shap)) {
    .ml_emit_shap_table(
      report    = report,
      algorithm = algorithm,
      model     = fit_res$model,
      train_x   = fit_res$train_df[, prep$predictor_safes, drop = FALSE],
      train_y   = fit_res$train_df[[prep$target_safe]],
      test_x    = fit_res$test_df[, prep$predictor_safes, drop = FALSE],
      prep      = prep,
      from_idx  = opts$from_index,
      to_idx    = opts$to_index,
      set_seed  = opts$set_seed,
      seed      = opts$seed,
      meta      = meta
    )
  }

  # 5. Predicted Performance Plot
  if (isTRUE(opts$predicted_performance_plot)) {
    test_rids <- prep$complete_row_ids[fit_res$test_idx]
    pp_plot <- .ml_plot_predicted_performance(
      obs     = fit_res$test_real,
      pred    = fit_res$test_pred,
      row_ids = test_rids
    )
    report$plot(id = "predicted_performance_plot", title = "Predictive Performance Plot",
                spec_or_chart = pp_plot, width = 420L, height = 320L)
  }

  # 6. Declarative output columns (predictions & test indicator)
  if (isTRUE(opts$add_predictions) && nzchar(trimws(opts$predictions_column))) {
    .ml_emit_output_column(
      report      = report,
      target_ds   = data,
      key         = "predictions",
      name        = opts$predictions_column,
      values      = as.numeric(fit_res$all_pred),
      row_ids     = prep$complete_row_ids,
      column_type = "scale",
      description = sprintf("Predicted %s (%s)", prep$target_display, model_type_label)
    )
  }

  if (isTRUE(opts$add_indicator) && identical(opts$holdout_data, "holdoutManual") &&
      nzchar(trimws(opts$test_indicator_column))) {
    .ml_emit_output_column(
      report      = report,
      target_ds   = data,
      key         = "test_indicator",
      name        = opts$test_indicator_column,
      values      = factor(as.character(fit_res$test_indicator), levels = c("0", "1")),
      row_ids     = prep$complete_row_ids,
      column_type = "nominal",
      levels      = c("0", "1"),
      description = "Generated holdout test set indicator (0 = train/validation, 1 = test)"
    )
  }

  # 7. Save trained model as serialized dataset
  if (isTRUE(opts$save_model)) {
    bundle <- .ml_build_model_bundle(
      purpose          = "regression",
      algorithm        = algorithm,
      model_type_label = model_type_label,
      model            = fit_res$model,
      prep             = prep,
      n_train          = fit_res$n_train,
      meta             = meta,
      train_df         = fit_res$train_df,
      train_y          = fit_res$train_df[[prep$target_safe]]
    )
    .ml_emit_saved_model(report, opts, bundle)
  }
}

# ══════════════════════════════════════════════════════════════════════════════
# 1. mlRegressionBoosting (`gbm::gbm`, n.cores = 1L)
# ══════════════════════════════════════════════════════════════════════════════

#' Options schema for Boosting Regression.
#' @export
mlRegressionBoostingOptions <- do.call(jaspNg::jasp_options, c(
  .ml_regression_common_opt_fields(include_weights = FALSE),
  list(
    out_of_bag_improvement_plot = jaspNg::opt_bool(default = FALSE, alias = "outOfBagImprovementPlot"),
    deviance_plot               = jaspNg::opt_bool(default = FALSE, alias = "deviancePlot"),
    relative_influence_plot     = jaspNg::opt_bool(default = FALSE, alias = "relativeInfluencePlot"),
    shrinkage                   = jaspNg::opt_number(default = 0.1, min = 0.0001, max = 1),
    interaction_depth           = jaspNg::opt_int(default = 1L, min = 1L, alias = "interactionDepth"),
    min_observations_in_node    = jaspNg::opt_int(default = 10L, min = 1L, alias = "minObservationsInNode"),
    bagging_fraction            = jaspNg::opt_proportion(default = 0.5, alias = "baggingFraction"),
    distance                    = jaspNg::opt_enum(c("gaussian", "laplace", "tdist"), default = "gaussian"),
    model_optimization          = jaspNg::opt_enum(c("manual", "optimized"), default = "optimized", alias = "modelOptimization"),
    no_of_trees                 = jaspNg::opt_int(default = 100L, min = 1L, alias = "noOfTrees"),
    max_trees                   = jaspNg::opt_int(default = 100L, min = 1L, alias = "maxTrees")
  )
))

.ml_reg_boosting_step <- jaspNg::jasp_step(cache = "auto") %jasp%
  function(data_view, target_col, predictor_cols, indicator_col, holdout_data,
           test_data_manual, model_optimization, model_valid, validation_data_manual,
           no_of_folds, scale_variables, set_seed, seed,
           shrinkage, interaction_depth, min_observations_in_node, bagging_fraction,
           distance, no_of_trees, max_trees) {
    .ml_with_single_process({
      prep <- .ml_prepare_supervised_data(
        data = data_view, target_col = target_col, predictor_cols = predictor_cols,
        indicator_col = indicator_col, holdout_mode = holdout_data,
        scale_vars = scale_variables, allow_nominal_predictors = TRUE, purpose = "regression"
      )
      if (!isTRUE(prep$ready)) return(list(error = prep$error))
      df <- prep$df
      n <- nrow(df)

      jaspNg::jasp_with_optional_seed(set_seed, seed, {
        sp <- .ml_split_indices(
          n = n, holdout_data = holdout_data, test_data_manual = test_data_manual,
          indicator = prep$indicator, model_optimization = model_optimization,
          validation_data_manual = validation_data_manual
        )
        tv_df <- df[sp$train_valid_idx, , drop = FALSE]
        test_df <- df[sp$test_idx, , drop = FALSE]

        if (identical(model_optimization, "manual")) {
          train_df <- tv_df
          valid_df <- NULL
          cv_folds <- 0L
        } else {
          if (identical(model_valid, "validationKFold")) {
            if (no_of_folds > nrow(tv_df)) {
              return(list(error = sprintf("Number of folds (%d) exceeds available training/validation rows (%d).", no_of_folds, nrow(tv_df))))
            }
            cv_folds <- as.integer(no_of_folds)
            train_df <- tv_df
            valid_df <- tv_df
          } else {
            cv_folds <- 0L
            train_df <- df[sp$train_idx, , drop = FALSE]
            valid_df <- df[sp$valid_idx, , drop = FALSE]
          }
        }

        err_t <- .ml_check_new_factor_levels(train_df, test_df, "test", prep$safe_to_display, prep$predictor_safes)
        if (!is.null(err_t)) return(list(error = err_t))
        if (!is.null(valid_df)) {
          err_v <- .ml_check_new_factor_levels(train_df, valid_df, "validation", prep$safe_to_display, prep$predictor_safes)
          if (!is.null(err_v)) return(list(error = err_v))
        }

        bag_f <- .ml_prop(bagging_fraction, 0.5)
        if (nrow(train_df) * bag_f <= 2 * min_observations_in_node + 1) {
          max_ok <- max(1L, floor((nrow(train_df) * bag_f - 1) / 2))
          return(list(error = sprintf(
            "Min. observations in node (%d) is too large for %d training rows and %.0f%% bagging fraction (maximum allowed: %d).",
            min_observations_in_node, nrow(train_df), bag_f * 100, max_ok
          )))
        }

        form <- .ml_reg_make_formula(prep$predictor_safes, intercept = TRUE)
        n_trees_init <- if (identical(model_optimization, "manual")) as.integer(no_of_trees) else as.integer(max_trees)

        fit <- .ml_quiet(gbm::gbm(
          formula           = form,
          data              = train_df[, c("y", prep$predictor_safes), drop = FALSE],
          distribution      = distance,
          n.trees           = n_trees_init,
          shrinkage         = shrinkage,
          interaction.depth = as.integer(interaction_depth),
          n.minobsinnode    = as.integer(min_observations_in_node),
          bag.fraction      = bag_f,
          cv.folds          = cv_folds,
          n.cores           = 1L
        ))

        cv_err_out <- if (!is.null(fit$cv.error)) as.numeric(fit$cv.error) else numeric(0)
        if (identical(model_optimization, "optimized")) {
          opt_trees <- suppressWarnings(as.integer(.ml_quiet(gbm::gbm.perf(fit, plot.it = FALSE, method = "OOB"))[1L]))
          if (is.na(opt_trees) || opt_trees < 1L) opt_trees <- 1L
          if (length(cv_err_out) >= opt_trees) {
            cv_err_out <- cv_err_out[seq_len(opt_trees)]
          }
          fit <- .ml_quiet(gbm::gbm(
            formula           = form,
            data              = train_df[, c("y", prep$predictor_safes), drop = FALSE],
            distribution      = distance,
            n.trees           = opt_trees,
            shrinkage         = shrinkage,
            interaction.depth = as.integer(interaction_depth),
            n.minobsinnode    = as.integer(min_observations_in_node),
            bag.fraction      = bag_f,
            cv.folds          = 0L,
            n.cores           = 1L
          ))
          n_trees_final <- opt_trees
          valid_pred <- as.numeric(.ml_quiet(gbm::predict.gbm(fit, newdata = valid_df, n.trees = n_trees_final, type = "response")))
          valid_mse <- mean((valid_pred - valid_df$y)^2)
        } else {
          n_trees_final <- n_trees_init
          valid_mse <- NA_real_
        }

        all_pred <- as.numeric(.ml_quiet(gbm::predict.gbm(fit, newdata = df, n.trees = n_trees_final, type = "response")))
        test_pred <- all_pred[sp$test_idx]
        test_real <- test_df$y
        rel_inf <- .ml_quiet(summary(fit, plotit = FALSE))
        clean_fit <- .ml_clean_model_for_export(fit)

        list(
          error          = NULL,
          model          = clean_fit,
          n_trees        = as.integer(n_trees_final),
          cv_folds       = as.integer(cv_folds),
          test_mse       = mean((test_pred - test_real)^2),
          valid_mse      = valid_mse,
          n_train        = nrow(train_df),
          n_valid        = if (!is.null(valid_df)) nrow(valid_df) else 0L,
          n_test         = nrow(test_df),
          test_idx       = sp$test_idx,
          test_real      = test_real,
          test_pred      = test_pred,
          all_pred       = all_pred,
          test_indicator = sp$test_indicator,
          train_df       = train_df,
          test_df        = test_df,
          rel_inf        = data.frame(safe_var = as.character(rel_inf$var), rel_inf = as.numeric(rel_inf$rel.inf), stringsAsFactors = FALSE),
          oob_improve    = as.numeric(fit$oobag.improve),
          train_error    = as.numeric(fit$train.error),
          cv_error       = cv_err_out
        )
      })
    })
  }

#' Boosting Regression analysis.
#' @export
mlRegressionBoosting <- jaspNg::jasp_analysis(
  "mlRegressionBoosting",
  options = mlRegressionBoostingOptions,
  input_mode = "single"
) %jasp% function(data, opts) {
  report <- jaspNg::jasp_report()
  preds <- unique(.ml_nonempty_str(opts$predictors))
  tgt <- .ml_nonempty_str(opts$target)
  if (length(tgt) == 0L || length(preds) < 2L) {
    return(.ml_reg_empty_summary(report, "Boosting Regression", min_preds = 2L))
  }

  ind_col <- if (identical(opts$holdout_data, "testSetIndicator")) opts$test_set_indicator_variable else NULL
  sel_cols <- unique(c(tgt[1L], preds, .ml_nonempty_str(ind_col)))
  sub_view <- data$select(sel_cols)

  prep <- .ml_prepare_supervised_data(
    data = sub_view, target_col = tgt[1L], predictor_cols = preds,
    indicator_col = ind_col, holdout_mode = opts$holdout_data,
    scale_vars = opts$scale_variables, allow_nominal_predictors = TRUE, purpose = "regression"
  )
  if (!isTRUE(prep$ready)) {
    report$callout(id = "validation_error", content = prep$error, level = "error", title = "Boosting Regression")
    return(report)
  }

  res <- .ml_reg_boosting_step(
    data_view                = sub_view,
    target_col               = tgt[1L],
    predictor_cols           = preds,
    indicator_col            = ind_col,
    holdout_data             = opts$holdout_data,
    test_data_manual         = opts$test_data_manual,
    model_optimization       = opts$model_optimization,
    model_valid              = opts$model_valid,
    validation_data_manual   = opts$validation_data_manual,
    no_of_folds              = opts$no_of_folds,
    scale_variables          = opts$scale_variables,
    set_seed                 = opts$set_seed,
    seed                     = opts$seed,
    shrinkage                = opts$shrinkage,
    interaction_depth        = opts$interaction_depth,
    min_observations_in_node = opts$min_observations_in_node,
    bagging_fraction         = opts$bagging_fraction,
    distance                 = opts$distance,
    no_of_trees              = opts$no_of_trees,
    max_trees                = opts$max_trees
  )
  if (!is.null(res$error)) {
    report$callout(id = "analysis_error", content = res$error, level = "error", title = "Boosting Regression")
    return(report)
  }

  dist_lbl <- switch(opts$distance, "gaussian" = "Gaussian", "laplace" = "Laplace", "tdist" = "t")
  is_opt <- !identical(opts$model_optimization, "manual")
  disp_n_train <- res$n_train
  disp_n_valid <- res$n_valid
  if (is_opt && identical(opts$model_valid, "validationKFold")) {
    disp_n_valid <- as.integer(floor(res$n_valid / opts$no_of_folds))
    disp_n_train <- as.integer(res$n_train - disp_n_valid)
  }

  sum_cols <- list(
    jaspNg::jasp_col("trees", "Trees", "int"),
    jaspNg::jasp_col("shrinkage", "Shrinkage", "number"),
    jaspNg::jasp_col("distribution", "Loss function", "string"),
    jaspNg::jasp_col("n_train", "n(Train)", "int")
  )
  sum_row <- list(
    trees = res$n_trees, shrinkage = opts$shrinkage,
    distribution = dist_lbl, n_train = disp_n_train
  )
  if (is_opt) {
    sum_cols[[length(sum_cols) + 1L]] <- jaspNg::jasp_col("n_valid", "n(Validation)", "int")
    sum_row$n_valid <- disp_n_valid
  }
  sum_cols[[length(sum_cols) + 1L]] <- jaspNg::jasp_col("n_test", "n(Test)", "int")
  sum_row$n_test <- res$n_test
  if (is_opt) {
    sum_cols[[length(sum_cols) + 1L]] <- jaspNg::jasp_col("valid_mse", "Validation MSE", "number")
    sum_row$valid_mse <- res$valid_mse
  }
  sum_cols[[length(sum_cols) + 1L]] <- jaspNg::jasp_col("test_mse", "Test MSE", "number")
  sum_row$test_mse <- res$test_mse

  fns <- character(0)
  if (is_opt) {
    fns <- c(fns, "The model is optimized with respect to the out-of-bag mean squared error.")
  }
  if (isTRUE(opts$save_model)) {
    fns <- c(fns, sprintf(
      "The trained model is exported as dataset '%s'.",
      if (nzchar(trimws(opts$saved_model_title))) opts$saved_model_title else "Trained ML Model"
    ))
  }
  report$table(id = "model_summary", title = "Model Summary: Boosting Regression",
               columns = sum_cols, rows = list(sum_row), footnotes = if (length(fns) > 0L) fns else NULL)

  meta <- list(n_trees = res$n_trees, shrinkage = opts$shrinkage, distance = opts$distance)
  fi_extra_cols <- list(jaspNg::jasp_col("rel_inf", "Relative Influence", "number"))
  .ml_reg_emit_common_outputs(
    report = report, data = data, opts = opts, fit_res = res, prep = prep,
    algorithm = "boosting", model_type_label = "Boosting", meta = meta,
    fi_extra_cols = fi_extra_cols, fi_extra_df = res$rel_inf
  )

  # Boosting-specific plots
  if (isTRUE(opts$out_of_bag_improvement_plot)) {
    if (length(res$oob_improve) <= 1L) {
      report$callout(id = "oob_plot_warn", content = "Plotting not possible: The model is based on only a single tree.",
                     level = "info", title = "Out-of-bag Improvement Plot")
    } else {
      p_oob <- .ml_plot_boosting_oob(
        trees = seq_along(res$oob_improve),
        oob_improve = res$oob_improve,
        y_label = sprintf("OOB Change in %s Deviance", dist_lbl)
      )
      report$plot(id = "oob_improvement_plot", title = "Out-of-bag Improvement Plot", spec_or_chart = p_oob)
    }
  }

  if (isTRUE(opts$deviance_plot)) {
    dev_series <- list("Out-of-bag" = res$train_error)
    if (length(res$cv_error) == length(res$train_error)) {
      dev_series[["Cross-validated"]] <- res$cv_error
    }
    p_dev <- .ml_plot_optim_curve(
      x_vals       = seq_along(res$train_error),
      series_list  = dev_series,
      x_label      = "Number of Trees",
      y_label      = sprintf("%s Deviance", dist_lbl),
      series_title = "Deviance",
      show_legend  = length(dev_series) > 1L,
      zero_rule    = TRUE
    )
    report$plot(id = "deviance_plot", title = "Deviance Plot", spec_or_chart = p_dev)
  }

  if (isTRUE(opts$relative_influence_plot) && nrow(res$rel_inf) > 0L) {
    disp_vars <- unname(prep$safe_to_display[res$rel_inf$safe_var])
    p_ri <- .ml_plot_importance_bars(disp_vars, res$rel_inf$rel_inf, x_label = "Relative Influence")
    report$plot(id = "relative_influence_plot", title = "Relative Influence Plot", spec_or_chart = p_ri)
  }

  report
}

# ══════════════════════════════════════════════════════════════════════════════
# 2. mlRegressionDecisionTree (`rpart::rpart`)
# ══════════════════════════════════════════════════════════════════════════════

#' Options schema for Decision Tree Regression.
#' @export
mlRegressionDecisionTreeOptions <- do.call(jaspNg::jasp_options, c(
  .ml_regression_common_opt_fields(include_weights = FALSE),
  list(
    splits_table               = jaspNg::opt_bool(default = FALSE, alias = "splitsTable"),
    splits_tree_table          = jaspNg::opt_bool(default = TRUE, alias = "splitsTreeTable"),
    optim_plot                 = jaspNg::opt_bool(default = FALSE, alias = "optimPlot"),
    decision_tree_plot         = jaspNg::opt_bool(default = FALSE, alias = "decisionTreePlot"),
    min_observations_for_split = jaspNg::opt_int(default = 20L, min = 2L, alias = "minObservationsForSplit"),
    min_observations_in_node   = jaspNg::opt_int(default = 7L, min = 1L, alias = "minObservationsInNode"),
    interaction_depth          = jaspNg::opt_int(default = 30L, min = 1L, max = 30L, alias = "interactionDepth"),
    model_optimization         = jaspNg::opt_enum(c("manual", "optimized"), default = "optimized", alias = "modelOptimization"),
    complexity_parameter       = jaspNg::opt_number(default = 0.01, min = 0, alias = "complexityParameter"),
    max_complexity_parameter   = jaspNg::opt_number(default = 1, min = 0, alias = "maxComplexityParameter")
  )
))

.ml_reg_dt_step <- jaspNg::jasp_step(cache = "auto") %jasp%
  function(data_view, target_col, predictor_cols, indicator_col, holdout_data,
           test_data_manual, model_optimization, validation_data_manual,
           scale_variables, set_seed, seed,
           min_obs_split, min_obs_node, interaction_depth, cp_manual, max_cp) {
    .ml_with_single_process({
      prep <- .ml_prepare_supervised_data(
        data = data_view, target_col = target_col, predictor_cols = predictor_cols,
        indicator_col = indicator_col, holdout_mode = holdout_data,
        scale_vars = scale_variables, allow_nominal_predictors = TRUE, purpose = "regression"
      )
      if (!isTRUE(prep$ready)) return(list(error = prep$error))
      df <- prep$df
      n <- nrow(df)

      jaspNg::jasp_with_optional_seed(set_seed, seed, {
        sp <- .ml_split_indices(
          n = n, holdout_data = holdout_data, test_data_manual = test_data_manual,
          indicator = prep$indicator, model_optimization = model_optimization,
          validation_data_manual = validation_data_manual
        )
        train_df <- df[sp$train_idx, , drop = FALSE]
        test_df <- df[sp$test_idx, , drop = FALSE]
        valid_df <- if (identical(model_optimization, "optimized")) df[sp$valid_idx, , drop = FALSE] else NULL

        err_t <- .ml_check_new_factor_levels(train_df, test_df, "test", prep$safe_to_display, prep$predictor_safes)
        if (!is.null(err_t)) return(list(error = err_t))
        if (!is.null(valid_df)) {
          err_v <- .ml_check_new_factor_levels(train_df, valid_df, "validation", prep$safe_to_display, prep$predictor_safes)
          if (!is.null(err_v)) return(list(error = err_v))
        }

        form <- .ml_reg_make_formula(prep$predictor_safes, intercept = TRUE)
        maxdepth <- min(30L, max(1L, as.integer(interaction_depth)))

        cp_grid <- numeric(0)
        valid_store <- numeric(0)
        train_store <- numeric(0)
        valid_mse <- NA_real_

        if (identical(model_optimization, "manual")) {
          best_cp <- as.numeric(cp_manual)
        } else {
          cp_grid <- seq(0, max(0, as.numeric(max_cp)), by = 0.01)
          valid_store <- numeric(length(cp_grid))
          train_store <- numeric(length(cp_grid))
          for (i in seq_along(cp_grid)) {
            jaspNg::jasp_check_cancelled()
            f_i <- rpart::rpart(
              formula = form, data = train_df, method = "anova", x = TRUE, y = TRUE,
              control = rpart::rpart.control(
                minsplit  = as.integer(min_obs_split),
                minbucket = as.integer(min_obs_node),
                maxdepth  = maxdepth,
                cp        = cp_grid[i]
              )
            )
            valid_store[i] <- mean((as.numeric(stats::predict(f_i, newdata = valid_df)) - valid_df$y)^2)
            train_store[i] <- mean((as.numeric(stats::predict(f_i, newdata = train_df)) - train_df$y)^2)
          }
          best_cp <- cp_grid[which.min(valid_store)]
        }

        fit <- rpart::rpart(
          formula = form, data = train_df, method = "anova", x = TRUE, y = TRUE,
          control = rpart::rpart.control(
            minsplit  = as.integer(min_obs_split),
            minbucket = as.integer(min_obs_node),
            maxdepth  = maxdepth,
            cp        = best_cp
          )
        )
        if (!is.null(valid_df)) {
          valid_mse <- mean((as.numeric(stats::predict(fit, newdata = valid_df)) - valid_df$y)^2)
        }
        test_pred <- as.numeric(stats::predict(fit, newdata = test_df))
        all_pred <- as.numeric(stats::predict(fit, newdata = df))
        n_splits <- if (!is.null(fit$splits)) nrow(fit$splits) else 0L

        var_imp <- fit$variable.importance
        vi_df <- if (!is.null(var_imp) && length(var_imp) > 0L) {
          ord <- order(var_imp, decreasing = TRUE)
          vals <- as.numeric(var_imp[ord])
          data.frame(
            safe_var = names(var_imp)[ord],
            rel_imp  = vals / sum(vals) * 100,
            stringsAsFactors = FALSE
          )
        } else {
          data.frame(safe_var = character(0), rel_imp = numeric(0), stringsAsFactors = FALSE)
        }

        clean_fit <- .ml_clean_model_for_export(fit)

        list(
          error          = NULL,
          model          = clean_fit,
          penalty        = best_cp,
          n_splits       = as.integer(n_splits),
          test_mse       = mean((test_pred - test_df$y)^2),
          valid_mse      = valid_mse,
          n_train        = nrow(train_df),
          n_valid        = if (!is.null(valid_df)) nrow(valid_df) else 0L,
          n_test         = nrow(test_df),
          test_idx       = sp$test_idx,
          test_real      = test_df$y,
          test_pred      = test_pred,
          all_pred       = all_pred,
          test_indicator = sp$test_indicator,
          train_df       = train_df,
          test_df        = test_df,
          var_imp        = vi_df,
          cp_grid        = cp_grid,
          valid_store    = valid_store,
          train_store    = train_store
        )
      })
    })
  }

#' Decision Tree Regression analysis.
#' @export
mlRegressionDecisionTree <- jaspNg::jasp_analysis(
  "mlRegressionDecisionTree",
  options = mlRegressionDecisionTreeOptions,
  input_mode = "single"
) %jasp% function(data, opts) {
  report <- jaspNg::jasp_report()
  preds <- unique(.ml_nonempty_str(opts$predictors))
  tgt <- .ml_nonempty_str(opts$target)
  if (length(tgt) == 0L || length(preds) < 1L) {
    return(.ml_reg_empty_summary(report, "Decision Tree Regression", min_preds = 1L))
  }

  ind_col <- if (identical(opts$holdout_data, "testSetIndicator")) opts$test_set_indicator_variable else NULL
  sel_cols <- unique(c(tgt[1L], preds, .ml_nonempty_str(ind_col)))
  sub_view <- data$select(sel_cols)

  prep <- .ml_prepare_supervised_data(
    data = sub_view, target_col = tgt[1L], predictor_cols = preds,
    indicator_col = ind_col, holdout_mode = opts$holdout_data,
    scale_vars = opts$scale_variables, allow_nominal_predictors = TRUE, purpose = "regression"
  )
  if (!isTRUE(prep$ready)) {
    report$callout(id = "validation_error", content = prep$error, level = "error", title = "Decision Tree Regression")
    return(report)
  }

  res <- .ml_reg_dt_step(
    data_view              = sub_view,
    target_col             = tgt[1L],
    predictor_cols         = preds,
    indicator_col          = ind_col,
    holdout_data           = opts$holdout_data,
    test_data_manual       = opts$test_data_manual,
    model_optimization     = opts$model_optimization,
    validation_data_manual = opts$validation_data_manual,
    scale_variables        = opts$scale_variables,
    set_seed               = opts$set_seed,
    seed                   = opts$seed,
    min_obs_split          = opts$min_observations_for_split,
    min_obs_node           = opts$min_observations_in_node,
    interaction_depth      = opts$interaction_depth,
    cp_manual              = opts$complexity_parameter,
    max_cp                 = opts$max_complexity_parameter
  )
  if (!is.null(res$error)) {
    report$callout(id = "analysis_error", content = res$error, level = "error", title = "Decision Tree Regression")
    return(report)
  }

  is_opt <- !identical(opts$model_optimization, "manual")
  sum_cols <- list(
    jaspNg::jasp_col("penalty", "Complexity penalty", "number"),
    jaspNg::jasp_col("splits", "Splits", "int"),
    jaspNg::jasp_col("n_train", "n(Train)", "int")
  )
  sum_row <- list(penalty = res$penalty, splits = res$n_splits, n_train = res$n_train)
  if (is_opt) {
    sum_cols[[length(sum_cols) + 1L]] <- jaspNg::jasp_col("n_valid", "n(Validation)", "int")
    sum_row$n_valid <- res$n_valid
  }
  sum_cols[[length(sum_cols) + 1L]] <- jaspNg::jasp_col("n_test", "n(Test)", "int")
  sum_row$n_test <- res$n_test
  if (is_opt) {
    sum_cols[[length(sum_cols) + 1L]] <- jaspNg::jasp_col("valid_mse", "Validation MSE", "number")
    sum_row$valid_mse <- res$valid_mse
  }
  sum_cols[[length(sum_cols) + 1L]] <- jaspNg::jasp_col("test_mse", "Test MSE", "number")
  sum_row$test_mse <- res$test_mse

  fns <- character(0)
  if (isTRUE(opts$save_model)) {
    fns <- c(fns, sprintf(
      "The trained model is exported as dataset '%s'.",
      if (nzchar(trimws(opts$saved_model_title))) opts$saved_model_title else "Trained ML Model"
    ))
  }
  report$table(id = "model_summary", title = "Model Summary: Decision Tree Regression",
               columns = sum_cols, rows = list(sum_row), footnotes = if (length(fns) > 0L) fns else NULL)

  has_vi <- nrow(res$var_imp) > 0L
  .ml_reg_emit_common_outputs(
    report = report, data = data, opts = opts, fit_res = res, prep = prep,
    algorithm = "decisionTree", model_type_label = "Decision tree",
    meta = list(penalty = res$penalty, n_splits = res$n_splits),
    fi_extra_cols = if (has_vi) list(jaspNg::jasp_col("rel_imp", "Relative Importance", "number")) else NULL,
    fi_extra_df   = if (has_vi) res$var_imp else NULL
  )

  # Splits in Tree Table
  if (isTRUE(opts$splits_table)) {
    sp_mat <- res$model$splits
    if (is.null(sp_mat) || nrow(sp_mat) == 0L) {
      report$table(
        id = "splits_table", title = "Splits in Tree",
        columns = list(
          jaspNg::jasp_col("predictor", "", "string"),
          jaspNg::jasp_col("count", "Obs. in Split", "int"),
          jaspNg::jasp_col("index", "Split Point", "number"),
          jaspNg::jasp_col("improve", "Improvement", "number")
        ),
        rows = list(),
        footnotes = c("No splits were made in the tree.")
      )
    } else {
      sp_fns <- character(0)
      if (isTRUE(opts$splits_tree_table)) {
        sp_fns <- c(sp_fns, "For each level of the tree, only the split with the highest improvement in deviance is shown.")
        sp_pos <- sp_mat[sp_mat[, 1L] > 0, , drop = FALSE]
        if (nrow(sp_pos) > 0L) {
          df_sp <- as.data.frame(sp_pos)
          df_sp$var_safe <- rownames(sp_pos)
          grp <- if (nrow(sp_pos) == 1L) 1L else c(1L, 1L + cumsum(sp_pos[-1L, 1L] != sp_pos[-nrow(sp_pos), 1L]))
          sp_list <- split(df_sp, grp)
          sp_rows <- lapply(sp_list, function(g) {
            best <- g[which.max(g[["improve"]]), , drop = FALSE]
            list(
              predictor = unname(prep$safe_to_display[best$var_safe[1L]]),
              count     = as.integer(best$count[1L]),
              index     = as.numeric(best$index[1L]),
              improve   = as.numeric(best$improve[1L])
            )
          })
        } else {
          sp_rows <- list()
        }
      } else {
        rnames <- rownames(sp_mat)
        sp_rows <- lapply(seq_len(nrow(sp_mat)), function(i) {
          list(
            predictor = unname(prep$safe_to_display[rnames[i]] %||% rnames[i]),
            count     = as.integer(sp_mat[i, 1L]),
            index     = as.numeric(sp_mat[i, 4L]),
            improve   = as.numeric(sp_mat[i, 3L])
          )
        })
      }
      report$table(
        id = "splits_table", title = "Splits in Tree",
        columns = list(
          jaspNg::jasp_col("predictor", "", "string"),
          jaspNg::jasp_col("count", "Obs. in Split", "int"),
          jaspNg::jasp_col("index", "Split Point", "number"),
          jaspNg::jasp_col("improve", "Improvement", "number")
        ),
        rows = sp_rows,
        footnotes = sp_fns
      )
    }
  }

  # Optimization Plot
  if (isTRUE(opts$optim_plot) && is_opt && length(res$cp_grid) > 0L) {
    opt_idx <- which.min(res$valid_store)
    p_opt <- .ml_plot_optim_curve(
      x_vals      = res$cp_grid,
      series_list = list("Validation set" = res$valid_store, "Training set" = res$train_store),
      x_label     = "Complexity Penalty",
      y_label     = "Mean Squared Error",
      opt_x       = res$penalty,
      opt_y       = res$valid_store[opt_idx],
      opt_label   = "Optimal cp"
    )
    report$plot(id = "optim_plot", title = "Mean Squared Error Plot", spec_or_chart = p_opt)
  }

  # Decision Tree Plot
  if (isTRUE(opts$decision_tree_plot)) {
    if (is.null(res$model$splits) || nrow(res$model$splits) == 0L) {
      report$callout(id = "tree_plot_empty", content = "Plotting not possible: No splits were made in the tree.",
                     level = "info", title = "Decision Tree Plot")
    } else {
      p_tree <- .ml_plot_decision_tree(res$model, prep$safe_to_display, purpose = "regression")
      if (!is.null(p_tree)) {
        report$plot(id = "decision_tree_plot", title = "Decision Tree Plot", spec_or_chart = p_tree, width = 600L, height = 420L)
      }
    }
  }

  report
}

# ══════════════════════════════════════════════════════════════════════════════
# 3. mlRegressionKnn (`kknn`)
# ══════════════════════════════════════════════════════════════════════════════

#' Options schema for K-Nearest Neighbors Regression.
#' @export
mlRegressionKnnOptions <- do.call(jaspNg::jasp_options, c(
  .ml_regression_common_opt_fields(include_weights = FALSE),
  list(
    error_vs_k_plot           = jaspNg::opt_bool(default = FALSE, alias = "errorVsKPlot"),
    weights_plot              = jaspNg::opt_bool(default = FALSE, alias = "weightsPlot"),
    weights                   = jaspNg::opt_enum(
      c("rectangular", "triangular", "epanechnikov", "biweight", "triweight",
        "cos", "inv", "gaussian", "rank", "optimal"),
      default = "rectangular"
    ),
    distance_parameter_manual = jaspNg::opt_any(default = "2", alias = "distanceParameterManual"),
    model_optimization        = jaspNg::opt_enum(c("manual", "optimized"), default = "optimized", alias = "modelOptimization"),
    no_of_nearest_neighbours  = jaspNg::opt_int(default = 3L, min = 1L, alias = "noOfNearestNeighbours"),
    max_nearest_neighbors     = jaspNg::opt_int(default = 10L, min = 1L, alias = "maxNearestNeighbors")
  )
))

.ml_reg_knn_step <- jaspNg::jasp_step(cache = "auto") %jasp%
  function(data_view, target_col, predictor_cols, indicator_col, holdout_data,
           test_data_manual, model_optimization, model_valid, validation_data_manual,
           no_of_folds, scale_variables, set_seed, seed,
           kernel, distance_p, k_manual, k_max) {
    .ml_with_single_process({
      prep <- .ml_prepare_supervised_data(
        data = data_view, target_col = target_col, predictor_cols = predictor_cols,
        indicator_col = indicator_col, holdout_mode = holdout_data,
        scale_vars = scale_variables, allow_nominal_predictors = TRUE, purpose = "regression"
      )
      if (!isTRUE(prep$ready)) return(list(error = prep$error))
      df <- prep$df
      n <- nrow(df)
      dist_num <- suppressWarnings(as.numeric(as.character(distance_p)[1L]))
      if (is.na(dist_num) || !is.finite(dist_num) || dist_num <= 0) dist_num <- 2

      jaspNg::jasp_with_optional_seed(set_seed, seed, {
        sp <- .ml_split_indices(
          n = n, holdout_data = holdout_data, test_data_manual = test_data_manual,
          indicator = prep$indicator, model_optimization = model_optimization,
          validation_data_manual = validation_data_manual
        )
        tv_df <- df[sp$train_valid_idx, , drop = FALSE]
        test_df <- df[sp$test_idx, , drop = FALSE]

        form <- .ml_reg_make_formula(prep$predictor_safes, intercept = TRUE)
        valid_store <- numeric(0)
        train_store <- numeric(0)
        valid_mse <- NA_real_

        .ml_with_kknn_contrasts({
          if (identical(model_optimization, "manual")) {
            train_df <- tv_df
            valid_df <- NULL
            err_t <- .ml_check_new_factor_levels(train_df, test_df, "test", prep$safe_to_display, prep$predictor_safes)
            if (!is.null(err_t)) return(list(error = err_t))
            nn <- as.integer(k_manual)
            if (nn >= nrow(train_df)) {
              return(list(error = sprintf("Specified nearest neighbors (%d) must be less than training set size (%d).", nn, nrow(train_df))))
            }
            test_fit <- kknn::kknn(formula = form, train = train_df, test = test_df,
                                   k = nn, distance = dist_num, kernel = kernel, scale = FALSE)
          } else {
            if (identical(model_valid, "validationManual")) {
              train_df <- df[sp$train_idx, , drop = FALSE]
              valid_df <- df[sp$valid_idx, , drop = FALSE]
              err_t <- .ml_check_new_factor_levels(train_df, test_df, "test", prep$safe_to_display, prep$predictor_safes)
              if (!is.null(err_t)) return(list(error = err_t))
              err_v <- .ml_check_new_factor_levels(train_df, valid_df, "validation", prep$safe_to_display, prep$predictor_safes)
              if (!is.null(err_v)) return(list(error = err_v))
              if (k_max >= nrow(train_df)) {
                return(list(error = sprintf("Max nearest neighbors (%d) must be less than training set size (%d).", k_max, nrow(train_df))))
              }
              nn_range <- seq_len(as.integer(k_max))
              valid_store <- numeric(length(nn_range))
              train_store <- numeric(length(nn_range))
              for (k_i in nn_range) {
                jaspNg::jasp_check_cancelled()
                vf <- kknn::kknn(formula = form, train = train_df, test = valid_df, k = k_i,
                                 distance = dist_num, kernel = kernel, scale = FALSE)
                valid_store[k_i] <- mean((vf$fitted.values - valid_df$y)^2)
                tf <- kknn::kknn(formula = form, train = train_df, test = train_df, k = k_i,
                                 distance = dist_num, kernel = kernel, scale = FALSE)
                train_store[k_i] <- mean((tf$fitted.values - train_df$y)^2)
              }
              nn <- nn_range[which.min(valid_store)]
              valid_mse <- valid_store[nn]
              test_fit <- kknn::kknn(formula = form, train = train_df, test = test_df, k = nn,
                                     distance = dist_num, kernel = kernel, scale = FALSE)
            } else if (identical(model_valid, "validationKFold")) {
              train_df <- tv_df
              valid_df <- tv_df
              err_t <- .ml_check_new_factor_levels(train_df, test_df, "test", prep$safe_to_display, prep$predictor_safes)
              if (!is.null(err_t)) return(list(error = err_t))
              if (no_of_folds > nrow(tv_df)) {
                return(list(error = sprintf("Number of folds (%d) exceeds available rows (%d).", no_of_folds, nrow(tv_df))))
              }
              min_fold_train <- floor(nrow(tv_df) * (no_of_folds - 1L) / no_of_folds)
              if (k_max >= min_fold_train) {
                return(list(error = sprintf("Max nearest neighbors (%d) must be less than per-fold training size (%d).", k_max, min_fold_train)))
              }
              nn_range <- seq_len(as.integer(k_max))
              valid_store <- numeric(length(nn_range))
              for (k_i in nn_range) {
                jaspNg::jasp_check_cancelled()
                cvf <- kknn::cv.kknn(formula = form, data = tv_df, distance = dist_num,
                                     kernel = kernel, kcv = as.integer(no_of_folds), k = k_i, scale = FALSE)
                valid_store[k_i] <- mean((as.numeric(cvf[[1L]][, 1L]) - as.numeric(cvf[[1L]][, 2L]))^2)
              }
              nn <- nn_range[which.min(valid_store)]
              valid_mse <- valid_store[nn]
              test_fit <- kknn::kknn(formula = form, train = tv_df, test = test_df, k = nn,
                                     distance = dist_num, kernel = kernel, scale = FALSE)
            } else {
              # Leave-one-out CV
              train_df <- tv_df
              valid_df <- tv_df
              err_t <- .ml_check_new_factor_levels(train_df, test_df, "test", prep$safe_to_display, prep$predictor_safes)
              if (!is.null(err_t)) return(list(error = err_t))
              if (k_max >= (nrow(tv_df) - 1L)) {
                return(list(error = sprintf("Max nearest neighbors (%d) must be less than %d.", k_max, nrow(tv_df) - 1L)))
              }
              nn_range <- seq_len(as.integer(k_max))
              loo_fit <- kknn::train.kknn(formula = form, data = tv_df, ks = nn_range,
                                          scale = FALSE, distance = dist_num, kernel = kernel)
              valid_store <- as.numeric(loo_fit$MEAN.SQU)
              nn <- nn_range[which.min(valid_store)]
              valid_mse <- valid_store[nn]
              test_fit <- kknn::kknn(formula = form, train = tv_df, test = test_df, k = nn,
                                     distance = dist_num, kernel = kernel, scale = FALSE)
            }
          }

          all_pred <- as.numeric(kknn::kknn(formula = form, train = train_df, test = df,
                                            k = nn, distance = dist_num, kernel = kernel, scale = FALSE)$fitted.values)
          # Store train.kknn model for seamless predict() in DALEX & mlPrediction
          pred_model <- kknn::train.kknn(formula = form, data = train_df, ks = nn,
                                         distance = dist_num, kernel = kernel, scale = FALSE)
          clean_model <- .ml_clean_model_for_export(pred_model)

          test_pred <- as.numeric(test_fit$fitted.values)
          list(
            error          = NULL,
            model          = clean_model,
            nn             = as.integer(nn),
            kernel         = kernel,
            distance       = dist_num,
            test_mse       = mean((test_pred - test_df$y)^2),
            valid_mse      = valid_mse,
            n_train        = nrow(train_df),
            n_valid        = if (!is.null(valid_df)) nrow(valid_df) else 0L,
            n_test         = nrow(test_df),
            test_idx       = sp$test_idx,
            test_real      = test_df$y,
            test_pred      = test_pred,
            all_pred       = all_pred,
            test_indicator = sp$test_indicator,
            train_df       = train_df,
            test_df        = test_df,
            valid_store    = valid_store,
            train_store    = train_store
          )
        })
      })
    })
  }

#' K-Nearest Neighbors Regression analysis.
#' @export
mlRegressionKnn <- jaspNg::jasp_analysis(
  "mlRegressionKnn",
  options = mlRegressionKnnOptions,
  input_mode = "single"
) %jasp% function(data, opts) {
  report <- jaspNg::jasp_report()
  preds <- unique(.ml_nonempty_str(opts$predictors))
  tgt <- .ml_nonempty_str(opts$target)
  if (length(tgt) == 0L || length(preds) < 1L) {
    return(.ml_reg_empty_summary(report, "K-Nearest Neighbors Regression", min_preds = 1L))
  }

  ind_col <- if (identical(opts$holdout_data, "testSetIndicator")) opts$test_set_indicator_variable else NULL
  sel_cols <- unique(c(tgt[1L], preds, .ml_nonempty_str(ind_col)))
  sub_view <- data$select(sel_cols)

  prep <- .ml_prepare_supervised_data(
    data = sub_view, target_col = tgt[1L], predictor_cols = preds,
    indicator_col = ind_col, holdout_mode = opts$holdout_data,
    scale_vars = opts$scale_variables, allow_nominal_predictors = TRUE, purpose = "regression"
  )
  if (!isTRUE(prep$ready)) {
    report$callout(id = "validation_error", content = prep$error, level = "error", title = "K-Nearest Neighbors Regression")
    return(report)
  }

  res <- .ml_reg_knn_step(
    data_view              = sub_view,
    target_col             = tgt[1L],
    predictor_cols         = preds,
    indicator_col          = ind_col,
    holdout_data           = opts$holdout_data,
    test_data_manual       = opts$test_data_manual,
    model_optimization     = opts$model_optimization,
    model_valid            = opts$model_valid,
    validation_data_manual = opts$validation_data_manual,
    no_of_folds            = opts$no_of_folds,
    scale_variables        = opts$scale_variables,
    set_seed               = opts$set_seed,
    seed                   = opts$seed,
    kernel                 = opts$weights,
    distance_p             = opts$distance_parameter_manual,
    k_manual               = opts$no_of_nearest_neighbours,
    k_max                  = opts$max_nearest_neighbors
  )
  if (!is.null(res$error)) {
    report$callout(id = "analysis_error", content = res$error, level = "error", title = "K-Nearest Neighbors Regression")
    return(report)
  }

  is_opt <- !identical(opts$model_optimization, "manual")
  disp_n_train <- res$n_train
  disp_n_valid <- res$n_valid
  if (is_opt && identical(opts$model_valid, "validationKFold")) {
    disp_n_valid <- as.integer(floor(res$n_valid / opts$no_of_folds))
    disp_n_train <- as.integer(res$n_train - disp_n_valid)
  } else if (is_opt && identical(opts$model_valid, "validationLeaveOneOut")) {
    disp_n_valid <- 1L
    disp_n_train <- as.integer(res$n_train - 1L)
  }

  dist_lbl <- if (res$distance == 1) "Manhattan" else "Euclidean"
  sum_cols <- list(
    jaspNg::jasp_col("nn", "Nearest neighbors", "int"),
    jaspNg::jasp_col("weights", "Weights", "string"),
    jaspNg::jasp_col("distance", "Distance", "string"),
    jaspNg::jasp_col("n_train", "n(Train)", "int")
  )
  sum_row <- list(nn = res$nn, weights = res$kernel, distance = dist_lbl, n_train = disp_n_train)
  if (is_opt) {
    sum_cols[[length(sum_cols) + 1L]] <- jaspNg::jasp_col("n_valid", "n(Validation)", "int")
    sum_row$n_valid <- disp_n_valid
  }
  sum_cols[[length(sum_cols) + 1L]] <- jaspNg::jasp_col("n_test", "n(Test)", "int")
  sum_row$n_test <- res$n_test
  if (is_opt) {
    sum_cols[[length(sum_cols) + 1L]] <- jaspNg::jasp_col("valid_mse", "Validation MSE", "number")
    sum_row$valid_mse <- res$valid_mse
  }
  sum_cols[[length(sum_cols) + 1L]] <- jaspNg::jasp_col("test_mse", "Test MSE", "number")
  sum_row$test_mse <- res$test_mse

  fns <- character(0)
  if (is_opt) {
    fns <- c(fns, "The model is optimized with respect to the validation set mean squared error.")
    if (res$nn == opts$max_nearest_neighbors) {
      fns <- c(fns, "The optimum number of nearest neighbors is the maximum number. You might want to adjust the range of optimization.")
    }
  }
  if (isTRUE(opts$save_model)) {
    fns <- c(fns, sprintf(
      "The trained model is exported as dataset '%s'.",
      if (nzchar(trimws(opts$saved_model_title))) opts$saved_model_title else "Trained ML Model"
    ))
  }
  report$table(id = "model_summary", title = "Model Summary: K-Nearest Neighbors Regression",
               columns = sum_cols, rows = list(sum_row), footnotes = if (length(fns) > 0L) fns else NULL)

  .ml_reg_emit_common_outputs(
    report = report, data = data, opts = opts, fit_res = res, prep = prep,
    algorithm = "knn", model_type_label = "K-nearest neighbors",
    meta = list(k = res$nn, kernel = res$kernel, distance = res$distance)
  )

  # Error vs K Plot
  if (isTRUE(opts$error_vs_k_plot) && is_opt && length(res$valid_store) > 0L) {
    s_list <- if (length(res$train_store) == length(res$valid_store)) {
      list("Validation set" = res$valid_store, "Training set" = res$train_store)
    } else {
      list("Training and validation set" = res$valid_store)
    }
    p_k <- .ml_plot_optim_curve(
      x_vals      = seq_along(res$valid_store),
      series_list = s_list,
      x_label     = "Number of Nearest Neighbors",
      y_label     = "Mean Squared Error",
      opt_x       = res$nn,
      opt_y       = res$valid_store[res$nn],
      opt_label   = "Optimal k"
    )
    report$plot(id = "error_vs_k_plot", title = "Mean Squared Error Plot", spec_or_chart = p_k)
  }

  # Weight Function Plot
  if (isTRUE(opts$weights_plot)) {
    w_lbl <- switch(opts$weights,
      "rectangular" = "Rectangular", "triangular" = "Triangular",
      "epanechnikov" = "Epanechnikov", "biweight" = "Biweight",
      "triweight" = "Triweight", "cos" = "Cosine", "inv" = "Inverse",
      "gaussian" = "Gaussian", "rank" = "Rank", "optimal" = "Optimal"
    )
    if (opts$weights %in% c("rank", "optimal")) {
      report$callout(id = "weights_plot_info",
                     content = "The selected weighting scheme cannot be visualized separately from the data.",
                     level = "info", title = sprintf("%s Weight Function", w_lbl))
    } else {
      w_fn <- switch(opts$weights,
        "rectangular"  = function(x) rep(1, length(x)),
        "triangular"   = function(x) 1 - x,
        "epanechnikov" = function(x) 0.75 * (1 - x^2),
        "biweight"     = function(x) stats::dbeta((x + 1) / 2, shape1 = 3, shape2 = 3),
        "triweight"    = function(x) stats::dbeta((x + 1) / 2, shape1 = 4, shape2 = 4),
        "cos"          = function(x) cos(x * pi / 2),
        "inv"          = function(x) 1 / x,
        "gaussian"     = function(x) stats::dnorm(x)
      )
      xs <- seq(0.001, 1, length.out = 200L)
      ys <- w_fn(xs) / w_fn(0.001)[1L]
      p_w <- .ml_plot_function_curve(xs, ys, x_label = "Proportion of Max. Distance",
                                     y_label = "Relative Weight", x_domain = c(0, 1), y_domain = c(0, 1))
      report$plot(id = "weights_plot", title = sprintf("%s Weight Function", w_lbl), spec_or_chart = p_w)
    }
  }

  report
}

# ══════════════════════════════════════════════════════════════════════════════
# 4. mlRegressionLinear (`stats::lm`)
# ══════════════════════════════════════════════════════════════════════════════

#' Options schema for Linear Regression (ML).
#' @export
mlRegressionLinearOptions <- do.call(jaspNg::jasp_options, c(
  .ml_regression_common_opt_fields(include_weights = TRUE),
  list(
    coef_table                = jaspNg::opt_bool(default = FALSE, alias = "coefTable"),
    coef_table_conf_int       = jaspNg::opt_bool(default = FALSE, alias = "coefTableConfInt"),
    coef_table_conf_int_level = jaspNg::opt_ci(default = 0.95, alias = "coefTableConfIntLevel"),
    formula                   = jaspNg::opt_bool(default = FALSE),
    intercept                 = jaspNg::opt_bool(default = TRUE),
    model_optimization        = jaspNg::opt_enum(c("manual", "optimized"), default = "manual", alias = "modelOptimization"),
    manual                    = jaspNg::opt_bool(default = TRUE)
  )
))

.ml_decode_lm_term_names <- function(fit, safe_to_display) {
  raw_names <- names(stats::coef(fit))
  xlevels <- fit$xlevels %||% list()
  out <- character(length(raw_names))
  for (i in seq_along(raw_names)) {
    rn <- raw_names[i]
    if (identical(rn, "(Intercept)")) {
      out[i] <- "(Intercept)"
      next
    }
    if (rn %in% names(safe_to_display)) {
      out[i] <- unname(safe_to_display[[rn]])
      next
    }
    # Match factor prefix from xlevels cleanly
    matched <- FALSE
    for (fn in names(xlevels)) {
      if (startsWith(rn, fn)) {
        lvl <- substr(rn, nchar(fn) + 1L, nchar(rn))
        if (lvl %in% xlevels[[fn]]) {
          out[i] <- sprintf("%s (%s)", unname(safe_to_display[[fn]] %||% fn), lvl)
          matched <- TRUE
          break
        }
      }
    }
    if (!matched) out[i] <- rn
  }
  out
}

.ml_reg_linear_step <- jaspNg::jasp_step(cache = "auto") %jasp%
  function(data_view, target_col, predictor_cols, weights_col, indicator_col,
           holdout_data, test_data_manual, scale_variables, intercept, set_seed, seed) {
    .ml_with_single_process({
      prep <- .ml_prepare_supervised_data(
        data = data_view, target_col = target_col, predictor_cols = predictor_cols,
        weights_col = weights_col, indicator_col = indicator_col, holdout_mode = holdout_data,
        scale_vars = scale_variables, allow_nominal_predictors = TRUE, purpose = "regression"
      )
      if (!isTRUE(prep$ready)) return(list(error = prep$error))
      df <- prep$df
      n <- nrow(df)

      jaspNg::jasp_with_optional_seed(set_seed, seed, {
        sp <- .ml_split_indices(
          n = n, holdout_data = holdout_data, test_data_manual = test_data_manual,
          indicator = prep$indicator, model_optimization = "manual"
        )
        train_df <- df[sp$train_idx, , drop = FALSE]
        test_df <- df[sp$test_idx, , drop = FALSE]
        err_t <- .ml_check_new_factor_levels(train_df, test_df, "test", prep$safe_to_display, prep$predictor_safes)
        if (!is.null(err_t)) return(list(error = err_t))

        form <- .ml_reg_make_formula(prep$predictor_safes, intercept = intercept)
        w_tr <- if (!is.null(prep$weights)) prep$weights[sp$train_idx] else NULL
        fit <- if (is.null(w_tr)) {
          stats::lm(form, data = train_df)
        } else {
          tr_w <- train_df
          tr_w$`.ml_w_` <- w_tr
          stats::lm(form, data = tr_w, weights = `.ml_w_`)
        }
        sm <- summary(fit)
        coef_mat <- sm$coefficients
        all_coefs <- stats::coef(fit)
        term_labels <- .ml_decode_lm_term_names(fit, prep$safe_to_display)

        # Align full coefficient vector (including any rank-deficient NA rows)
        full_df <- data.frame(
          term        = term_labels,
          raw_name    = names(all_coefs),
          coefficient = as.numeric(all_coefs),
          se          = NA_real_,
          t_stat      = NA_real_,
          p_val       = NA_real_,
          stringsAsFactors = FALSE
        )
        m_idx <- match(rownames(coef_mat), full_df$raw_name)
        ok_m <- !is.na(m_idx)
        full_df$se[m_idx[ok_m]]     <- as.numeric(coef_mat[ok_m, 2L])
        full_df$t_stat[m_idx[ok_m]] <- as.numeric(coef_mat[ok_m, 3L])
        full_df$p_val[m_idx[ok_m]]  <- as.numeric(coef_mat[ok_m, 4L])

        test_pred <- suppressWarnings(as.numeric(stats::predict(fit, newdata = test_df)))
        all_pred <- suppressWarnings(as.numeric(stats::predict(fit, newdata = df)))
        df_resid <- as.numeric(fit$df.residual)
        clean_fit <- .ml_clean_model_for_export(fit)

        list(
          error          = NULL,
          model          = clean_fit,
          coef_df        = full_df,
          df_resid       = df_resid,
          r_squared      = as.numeric(sm$r.squared),
          adj_r_squared  = as.numeric(sm$adj.r.squared),
          test_mse       = mean((test_pred - test_df$y)^2),
          n_train        = nrow(train_df),
          n_valid        = 0L,
          n_test         = nrow(test_df),
          test_idx       = sp$test_idx,
          test_real      = test_df$y,
          test_pred      = test_pred,
          all_pred       = all_pred,
          test_indicator = sp$test_indicator,
          train_df       = train_df,
          test_df        = test_df
        )
      })
    })
  }

.ml_format_regression_equation <- function(target_disp, terms, coefs, has_intercept = TRUE) {
  valid <- is.finite(coefs)
  terms <- terms[valid]
  coefs <- coefs[valid]
  if (length(coefs) == 0L) return(sprintf("%s = 0", target_disp))
  parts <- character(0)
  for (i in seq_along(coefs)) {
    v <- round(coefs[i], 3L)
    if (i == 1L && isTRUE(has_intercept) && identical(terms[i], "(Intercept)")) {
      parts <- c(parts, sprintf("%.3f", v))
    } else {
      sign_str <- if (length(parts) == 0L) {
        if (v < 0) "-" else ""
      } else {
        if (v < 0) " - " else " + "
      }
      parts <- c(parts, sprintf("%s%.3f \u00D7 %s", sign_str, abs(v), terms[i]))
    }
  }
  paste0(target_disp, " = ", paste(parts, collapse = ""))
}

#' Linear Regression (ML) analysis.
#' @export
mlRegressionLinear <- jaspNg::jasp_analysis(
  "mlRegressionLinear",
  options = mlRegressionLinearOptions,
  input_mode = "single"
) %jasp% function(data, opts) {
  report <- jaspNg::jasp_report()
  preds <- unique(.ml_nonempty_str(opts$predictors))
  tgt <- .ml_nonempty_str(opts$target)
  if (length(tgt) == 0L || length(preds) < 1L) {
    return(.ml_reg_empty_summary(report, "Linear Regression", min_preds = 1L))
  }

  w_col <- .ml_nonempty_str(opts$weights)
  w_col <- if (length(w_col) >= 1L) w_col[1L] else NULL
  ind_col <- if (identical(opts$holdout_data, "testSetIndicator")) opts$test_set_indicator_variable else NULL
  sel_cols <- unique(c(tgt[1L], preds, w_col, .ml_nonempty_str(ind_col)))
  sub_view <- data$select(sel_cols)

  prep <- .ml_prepare_supervised_data(
    data = sub_view, target_col = tgt[1L], predictor_cols = preds,
    weights_col = w_col, indicator_col = ind_col, holdout_mode = opts$holdout_data,
    scale_vars = opts$scale_variables, allow_nominal_predictors = TRUE, purpose = "regression"
  )
  if (!isTRUE(prep$ready)) {
    report$callout(id = "validation_error", content = prep$error, level = "error", title = "Linear Regression")
    return(report)
  }

  res <- .ml_reg_linear_step(
    data_view        = sub_view,
    target_col       = tgt[1L],
    predictor_cols   = preds,
    weights_col      = w_col,
    indicator_col    = ind_col,
    holdout_data     = opts$holdout_data,
    test_data_manual = opts$test_data_manual,
    scale_variables  = opts$scale_variables,
    intercept        = opts$intercept,
    set_seed         = opts$set_seed,
    seed             = opts$seed
  )
  if (!is.null(res$error)) {
    report$callout(id = "analysis_error", content = res$error, level = "error", title = "Linear Regression")
    return(report)
  }

  fns <- character(0)
  if (isTRUE(opts$save_model)) {
    fns <- c(fns, sprintf(
      "The trained model is exported as dataset '%s'.",
      if (nzchar(trimws(opts$saved_model_title))) opts$saved_model_title else "Trained ML Model"
    ))
  }
  report$table(
    id = "model_summary",
    title = "Model Summary: Linear Regression",
    columns = list(
      jaspNg::jasp_col("n_train",  "n(Train)",       "int"),
      jaspNg::jasp_col("n_test",   "n(Test)",        "int"),
      jaspNg::jasp_col("test_mse", "Test MSE",       "number"),
      jaspNg::jasp_col("rsq",      "R\u00B2",        "number"),
      jaspNg::jasp_col("adj_rsq",  "Adjusted R\u00B2", "number")
    ),
    rows = list(list(
      n_train  = res$n_train,
      n_test   = res$n_test,
      test_mse = res$test_mse,
      rsq      = res$r_squared,
      adj_rsq  = res$adj_r_squared
    )),
    footnotes = if (length(fns) > 0L) fns else NULL
  )

  # Regression Coefficients Table (CI computed dynamically outside cached step)
  if (isTRUE(opts$coef_table)) {
    cdf <- res$coef_df
    ci_lvl <- .ml_ci_level(opts$coef_table_conf_int_level, 0.95)
    t_crit <- if (is.finite(res$df_resid) && res$df_resid > 0) stats::qt(1 - (1 - ci_lvl) / 2, df = res$df_resid) else NA_real_
    c_cols <- list(
      jaspNg::jasp_col("var", "", "string"),
      jaspNg::jasp_col("coef", "Coefficient (\u03B2)", "number"),
      jaspNg::jasp_col("se", "Standard Error", "number"),
      jaspNg::jasp_col("t", "t", "number"),
      jaspNg::jasp_col("p", "p", "pvalue")
    )
    if (isTRUE(opts$coef_table_conf_int)) {
      ot <- sprintf("%g%% Confidence interval", round(ci_lvl * 100, 3L))
      c_cols[[length(c_cols) + 1L]] <- jaspNg::jasp_col("lower", "Lower", "number", overtitle = ot)
      c_cols[[length(c_cols) + 1L]] <- jaspNg::jasp_col("upper", "Upper", "number", overtitle = ot)
    }
    c_rows <- lapply(seq_len(nrow(cdf)), function(i) {
      r <- list(
        var  = cdf$term[i],
        coef = cdf$coefficient[i],
        se   = cdf$se[i],
        t    = cdf$t_stat[i],
        p    = cdf$p_val[i]
      )
      if (isTRUE(opts$coef_table_conf_int)) {
        r$lower <- cdf$coefficient[i] - t_crit * cdf$se[i]
        r$upper <- cdf$coefficient[i] + t_crit * cdf$se[i]
      }
      r
    })
    c_fn <- if (isTRUE(opts$scale_variables)) {
      "The regression coefficients for numeric features are standardized."
    } else {
      "The regression coefficients are unstandardized."
    }
    report$table(id = "coef_table", title = "Regression Coefficients",
                 columns = c_cols, rows = c_rows, footnotes = c(c_fn))

    if (isTRUE(opts$formula)) {
      eq <- .ml_format_regression_equation(prep$target_display, cdf$term, cdf$coefficient, opts$intercept)
      report$text(id = "regression_equation", title = "Regression Equation", content = eq, format = "plain")
    }
  }

  .ml_reg_emit_common_outputs(
    report = report, data = data, opts = opts, fit_res = res, prep = prep,
    algorithm = "linear", model_type_label = "Linear",
    meta = list(intercept = opts$intercept)
  )

  report
}

# ══════════════════════════════════════════════════════════════════════════════
# 5. mlRegressionNeuralNetwork (`neuralnet::neuralnet`)
# ══════════════════════════════════════════════════════════════════════════════

#' Options schema for Neural Network Regression.
#' @export
mlRegressionNeuralNetworkOptions <- do.call(jaspNg::jasp_options, c(
  .ml_regression_common_opt_fields(include_weights = FALSE),
  list(
    coefficients_table       = jaspNg::opt_bool(default = FALSE, alias = "coefficientsTable"),
    mean_squared_error_plot  = jaspNg::opt_bool(default = FALSE, alias = "meanSquaredErrorPlot"),
    activation_function_plot = jaspNg::opt_bool(default = FALSE, alias = "activationFunctionPlot"),
    network_graph            = jaspNg::opt_bool(default = FALSE, alias = "networkGraph"),
    actfct                   = jaspNg::opt_enum(
      c("linear", "binary", "sigmoid", "sin", "cosin", "arctan", "tanh", "relu",
        "softplus", "softsign", "elu", "lrelu", "silu", "mish", "gaussian", "gelu"),
      default = "sigmoid"
    ),
    algorithm                = jaspNg::opt_enum(c("backprop", "rprop+", "rprop-", "sag", "slr"), default = "rprop+"),
    learning_rate            = jaspNg::opt_number(default = 0.05, min = 0, alias = "learningRate"),
    loss_function            = jaspNg::opt_enum(c("sumOfSquares", "crossEntropy"), default = "sumOfSquares", alias = "lossFunction"),
    threshold                = jaspNg::opt_number(default = 1, min = 1e-9),
    max_training_repetitions = jaspNg::opt_int(default = 100000L, min = 1L, alias = "maxTrainingRepetitions"),
    model_optimization       = jaspNg::opt_enum(c("manual", "optimized"), default = "optimized", alias = "modelOptimization"),
    layers                   = jaspNg::opt_any(default = list(list(nodes = 1L))),
    population_size          = jaspNg::opt_int(default = 20L, min = 4L, alias = "populationSize"),
    max_generations          = jaspNg::opt_int(default = 10L, min = 1L, alias = "maxGenerations"),
    max_layers               = jaspNg::opt_int(default = 10L, min = 1L, alias = "maxLayers"),
    max_nodes                = jaspNg::opt_int(default = 10L, min = 1L, alias = "maxNodes"),
    selection_method         = jaspNg::opt_enum(c("roulette", "universal", "rank", "tournament", "random"), default = "roulette", alias = "selectionMethod"),
    candidates               = jaspNg::opt_int(default = 5L, min = 1L),
    crossover_method         = jaspNg::opt_enum(c("uniform", "onepoint", "multipoint"), default = "uniform", alias = "crossoverMethod"),
    mutation_method          = jaspNg::opt_enum(c("random", "swap", "scramble", "inversion"), default = "random", alias = "mutationMethod"),
    mutation_rate            = jaspNg::opt_proportion(default = 0.1, alias = "mutationRate"),
    survival_method          = jaspNg::opt_enum(c("fitness", "age", "random"), default = "fitness", alias = "survivalMethod"),
    elitism                  = jaspNg::opt_bool(default = TRUE),
    elitism_proportion       = jaspNg::opt_proportion(default = 0.1, alias = "elitismProportion")
  )
))

# Construct activation functions strictly in baseenv() so neuralnet objects stay tiny & CAS-safe
.ml_nn_act_fn <- function(name) {
  fn <- switch(name,
    "linear"   = function(x) x,
    "binary"   = function(x) ifelse(x < 0, 0, 1),
    "sigmoid"  = function(x) 1 / (1 + exp(-x)),
    "sin"      = function(x) sin(x),
    "cosin"    = function(x) cos(x),
    "arctan"   = function(x) atan(x),
    "tanh"     = function(x) tanh(x),
    "relu"     = function(x) ifelse(x < 0, 0, x),
    "softplus" = function(x) log(1 + exp(x)),
    "softsign" = function(x) x / (abs(x) + 1),
    "elu"      = function(x) ifelse(x <= 0, exp(x) - 1, x),
    "lrelu"    = function(x) ifelse(x < 0, 0.01 * x, x),
    "silu"     = function(x) x / (1 + exp(-x)),
    "mish"     = function(x) x * tanh(log(1 + exp(x))),
    "gaussian" = function(x) exp(1) * (-x^2),
    "gelu"     = function(x) 0.5 * x * (1 + tanh(sqrt(2 / pi) * (x + 0.044715 * x^3))),
    function(x) 1 / (1 + exp(-x))
  )
  environment(fn) <- baseenv()
  fn
}

.ml_nn_act_label <- function(name) {
  switch(name,
    "linear" = "Linear", "binary" = "Binary", "sigmoid" = "Logistic Sigmoid",
    "sin" = "Sine", "cosin" = "Cosine", "arctan" = "Inverse Tangent",
    "tanh" = "Hyperbolic Tangent", "relu" = "ReLU", "softplus" = "Softplus",
    "softsign" = "Softsign", "elu" = "ELU", "lrelu" = "Leaky ReLU",
    "silu" = "SiLU", "mish" = "Mish", "gaussian" = "Gaussian", "gelu" = "GeLU",
    name
  )
}

.ml_parse_nn_layers <- function(layers_opt) {
  if (is.null(layers_opt) || length(layers_opt) == 0L) return(1L)
  if (is.numeric(layers_opt)) {
    v <- as.integer(layers_opt)
    v <- v[!is.na(v) & v >= 1L]
    return(if (length(v) > 0L) v else 1L)
  }
  if (is.list(layers_opt)) {
    if ("value" %in% names(layers_opt)) layers_opt <- layers_opt$value
    v <- vapply(layers_opt, function(item) {
      if (is.list(item) && !is.null(item$nodes)) as.integer(item$nodes)[1L]
      else suppressWarnings(as.integer(item)[1L])
    }, integer(1L))
    v <- v[!is.na(v) & v >= 1L]
    return(if (length(v) > 0L) v else 1L)
  }
  1L
}

.ml_nn_ga_step <- function(population, max_layers, max_nodes, selection_method, candidates,
                           crossover_method, mutation_method, mutation_rate,
                           survival_method, elitism, elitism_prop) {
  pop_n <- length(population)
  fitness <- vapply(population, function(m) m$fitness, numeric(1L))
  fitness[!is.finite(fitness) | fitness <= 0] <- 1e-12

  # Parent selection
  n_pairs <- max(1L, as.integer(ceiling(pop_n / 3)))
  parents <- vector("list", n_pairs)
  for (i in seq_len(n_pairs)) {
    if (selection_method == "roulette") {
      p1 <- sample.int(pop_n, 1L, prob = fitness)
      rem <- seq_len(pop_n)[-p1]
      p2 <- if (length(rem) == 1L) rem else sample(rem, 1L, prob = fitness[rem])
    } else if (selection_method == "universal") {
      ps <- sample.int(pop_n, 2L, prob = fitness, replace = FALSE)
      p1 <- ps[1L]; p2 <- ps[2L]
    } else if (selection_method == "rank") {
      rnk <- rank(-fitness, ties.method = "first")
      probs <- 1 / rnk
      p1 <- sample.int(pop_n, 1L, prob = probs)
      rem <- seq_len(pop_n)[-p1]
      p2 <- if (length(rem) == 1L) rem else sample(rem, 1L, prob = probs[rem])
    } else if (selection_method == "tournament") {
      k_c <- min(max(1L, as.integer(candidates)), pop_n - 1L)
      c1 <- sample.int(pop_n, k_c, replace = FALSE)
      p1 <- c1[which.max(fitness[c1])]
      rem <- seq_len(pop_n)[-p1]
      c2 <- sample(rem, min(k_c, length(rem)), replace = FALSE)
      p2 <- c2[which.max(fitness[c2])]
    } else {
      ps <- sample.int(pop_n, 2L, replace = FALSE)
      p1 <- ps[1L]; p2 <- ps[2L]
    }
    parents[[i]] <- list(population[[p1]], population[[p2]])
  }

  # Crossover
  children <- list()
  for (i in seq_along(parents)) {
    s1 <- parents[[i]][[1L]]$structure
    s2 <- parents[[i]][[2L]]$structure
    if (crossover_method == "onepoint") {
      c1 <- c(s1[seq_len(ceiling(length(s1) / 2))], s2[seq_len(ceiling(length(s2) / 2))])
      c2 <- c(s2[seq_len(ceiling(length(s2) / 2))], s1[seq_len(ceiling(length(s1) / 2))])
      c1 <- c1[seq_len(min(length(c1), max_layers))]
      c2 <- c2[seq_len(min(length(c2), max_layers))]
    } else if (crossover_method == "multipoint" && max_layers >= 3L) {
      p1_pad <- c(s1, rep(0L, max(0L, max_layers - length(s1))))
      p2_pad <- c(s2, rep(0L, max(0L, max_layers - length(s2))))
      pts <- sort(sample.int(max_layers - 1L, 2L))
      c1 <- integer(max_layers); c2 <- integer(max_layers)
      tog <- TRUE
      for (j in seq_len(max_layers)) {
        if (j %in% pts) tog <- !tog
        c1[j] <- if (tog) p1_pad[j] else p2_pad[j]
        c2[j] <- if (tog) p2_pad[j] else p1_pad[j]
      }
      c1 <- c1[c1 > 0L]; c2 <- c2[c2 > 0L]
    } else {
      p1_pad <- c(s1, rep(0L, max(0L, max_layers - length(s1))))
      p2_pad <- c(s2, rep(0L, max(0L, max_layers - length(s2))))
      idx_even <- seq_len(max_layers) %% 2L == 0L
      c1 <- ifelse(idx_even, p1_pad, p2_pad)
      c2 <- ifelse(idx_even, p2_pad, p1_pad)
      c1 <- c1[c1 > 0L]; c2 <- c2[c2 > 0L]
    }
    if (length(c1) == 0L) c1 <- 1L
    if (length(c2) == 0L) c2 <- 1L
    children[[length(children) + 1L]] <- list(structure = as.integer(c1), age = 0L, fitness = NA_real_)
    children[[length(children) + 1L]] <- list(structure = as.integer(c2), age = 0L, fitness = NA_real_)
  }

  # Mutation
  m_prob <- .ml_prop(mutation_rate, 0.1)
  for (i in seq_along(children)) {
    ch <- children[[i]]$structure
    if (stats::runif(1L) < m_prob) {
      if (mutation_method == "random" || length(ch) == 1L) {
        loc <- sample.int(length(ch), 1L)
        ch[loc] <- sample.int(max_nodes, 1L)
      } else if (mutation_method == "swap") {
        locs <- sample.int(length(ch), 2L, replace = FALSE)
        ch[locs] <- rev(ch[locs])
      } else if (mutation_method == "scramble") {
        locs <- sort(sample.int(length(ch), 2L, replace = FALSE))
        ch[locs[1L]:locs[2L]] <- sample(ch[locs[1L]:locs[2L]])
      } else if (mutation_method == "inversion") {
        locs <- sort(sample.int(length(ch), 2L, replace = FALSE))
        ch[locs[1L]:locs[2L]] <- rev(ch[locs[1L]:locs[2L]])
      }
    }
    children[[i]]$structure <- as.integer(ch)
  }

  # Survivors
  elites <- list()
  elite_idx <- integer(0)
  if (isTRUE(elitism)) {
    n_el <- min(pop_n - 1L, max(1L, as.integer(ceiling(pop_n * .ml_prop(elitism_prop, 0.1)))))
    elite_idx <- order(-fitness)[seq_len(n_el)]
    elites <- population[elite_idx]
  }
  max_children <- max(0L, pop_n - length(elites))
  if (length(children) > max_children) children <- children[seq_len(max_children)]
  req_surv <- max(0L, pop_n - length(elites) - length(children))
  pool <- if (length(elite_idx) > 0L) population[-elite_idx] else population

  surv <- list()
  if (req_surv > 0L && length(pool) > 0L) {
    take <- min(req_surv, length(pool))
    if (survival_method == "age") {
      ages <- vapply(pool, function(m) m$age, integer(1L))
      surv <- pool[order(ages)[seq_len(take)]]
    } else if (survival_method == "fitness") {
      pfit <- vapply(pool, function(m) m$fitness, numeric(1L))
      surv <- pool[order(-pfit)[seq_len(take)]]
    } else {
      surv <- pool[sample.int(length(pool), take, replace = FALSE)]
    }
  }
  c(elites, surv, children)
}

.ml_parse_nn_weights <- function(fit, structure, safe_to_display, target_display) {
  rmat <- fit$result.matrix
  if (is.null(rmat) || nrow(rmat) == 0L) {
    return(data.frame(
      from_node = character(0), from_layer = character(0),
      to_node = character(0), to_layer = character(0),
      from_key = character(0), to_key = character(0),
      weight = numeric(0), stringsAsFactors = FALSE
    ))
  }
  step_idx <- which(rownames(rmat) == "steps")
  w_rows <- if (length(step_idx) >= 1L && step_idx[1L] < nrow(rmat)) {
    rmat[(step_idx[1L] + 1L):nrow(rmat), 1L]
  } else {
    rmat[, 1L]
  }
  wnames <- names(w_rows)
  parts <- strsplit(wnames, split = "[.]to[.]")
  raw_from <- vapply(parts, function(p) p[1L], character(1L))
  raw_to   <- vapply(parts, function(p) if (length(p) >= 2L) p[2L] else "", character(1L))

  n_w <- length(w_rows)
  from_node <- character(n_w); from_layer <- character(n_w)
  to_node   <- character(n_w); to_layer   <- character(n_w)
  from_key  <- character(n_w); to_key     <- character(n_w)
  L <- length(structure)

  for (i in seq_len(n_w)) {
    rf <- raw_from[i]; rt <- raw_to[i]
    # Parse destination layer/node
    if (grepl("^[0-9]+layhid[0-9]+$", rt)) {
      sp <- strsplit(rt, "layhid", fixed = TRUE)[[1L]]
      dl <- as.integer(sp[1L]); dn <- as.integer(sp[2L])
      to_layer[i] <- as.character(dl)
      to_node[i]  <- paste0("Hidden ", dn)
      to_key[i]   <- sprintf("H%d_%d", dl, dn)
    } else {
      dl <- L + 1L
      to_layer[i] <- "output"
      to_node[i]  <- if (rt %in% names(safe_to_display)) unname(safe_to_display[[rt]]) else target_display
      to_key[i]   <- to_node[i]
    }
    # Parse source layer/node
    if (identical(rf, "Intercept")) {
      from_node[i]  <- "Intercept"
      from_layer[i] <- NA_character_
      from_key[i]   <- sprintf("Bias_%d", dl)
    } else if (grepl("^[0-9]+layhid[0-9]+$", rf)) {
      sp <- strsplit(rf, "layhid", fixed = TRUE)[[1L]]
      sl <- as.integer(sp[1L]); sn <- as.integer(sp[2L])
      from_layer[i] <- as.character(sl)
      from_node[i]  <- paste0("Hidden ", sn)
      from_key[i]   <- sprintf("H%d_%d", sl, sn)
    } else {
      from_layer[i] <- "input"
      from_node[i]  <- if (rf %in% names(safe_to_display)) unname(safe_to_display[[rf]]) else rf
      from_key[i]   <- from_node[i]
    }
  }

  data.frame(
    from_node  = from_node,
    from_layer = from_layer,
    to_node    = to_node,
    to_layer   = to_layer,
    from_key   = from_key,
    to_key     = to_key,
    weight     = as.numeric(w_rows),
    stringsAsFactors = FALSE
  )
}

.ml_reg_nn_step <- jaspNg::jasp_step(cache = "auto") %jasp%
  function(data_view, target_col, predictor_cols, indicator_col, holdout_data,
           test_data_manual, model_optimization, validation_data_manual,
           scale_variables, set_seed, seed,
           actfct_name, algorithm, learning_rate, threshold, max_rep,
           manual_structure, pop_size, max_gen, max_layers, max_nodes,
           sel_method, candidates, cross_method, mut_method, mut_rate,
           surv_method, elitism, elitism_prop) {
    .ml_with_single_process({
      prep <- .ml_prepare_supervised_data(
        data = data_view, target_col = target_col, predictor_cols = predictor_cols,
        indicator_col = indicator_col, holdout_mode = holdout_data,
        scale_vars = scale_variables, allow_nominal_predictors = FALSE, purpose = "regression"
      )
      if (!isTRUE(prep$ready)) return(list(error = prep$error))
      df <- prep$df
      n <- nrow(df)

      jaspNg::jasp_with_optional_seed(set_seed, seed, {
        sp <- .ml_split_indices(
          n = n, holdout_data = holdout_data, test_data_manual = test_data_manual,
          indicator = prep$indicator, model_optimization = model_optimization,
          validation_data_manual = validation_data_manual
        )
        train_df <- df[sp$train_idx, , drop = FALSE]
        test_df <- df[sp$test_idx, , drop = FALSE]
        valid_df <- if (identical(model_optimization, "optimized")) df[sp$valid_idx, , drop = FALSE] else NULL

        form <- .ml_reg_make_formula(prep$predictor_safes, intercept = TRUE)
        act_fn <- .ml_nn_act_fn(actfct_name)

        fit_one <- function(hidden_vec) {
          .ml_quiet(neuralnet::neuralnet(
            formula       = form,
            data          = train_df,
            hidden        = as.integer(hidden_vec),
            learningrate  = learning_rate,
            threshold     = threshold,
            stepmax       = as.integer(max_rep),
            rep           = 1L,
            startweights  = NULL,
            algorithm     = algorithm,
            err.fct       = "sse",
            act.fct       = act_fn,
            linear.output = TRUE
          ))
        }

        gen_rows <- list()
        valid_mse <- NA_real_

        if (identical(model_optimization, "manual")) {
          structure <- as.integer(manual_structure)
          fit <- tryCatch(fit_one(structure), error = function(e) e)
          if (inherits(fit, "error") || is.null(fit$result.matrix)) {
            return(list(error = sprintf(
              "The neural network did not converge within %d training repetitions.", as.integer(max_rep)
            )))
          }
        } else {
          # Genetic algorithm topology optimization
          population <- lapply(seq_len(as.integer(pop_size)), function(i) {
            list(
              structure = sample.int(as.integer(max_nodes), size = sample.int(as.integer(max_layers), 1L), replace = TRUE),
              age       = 0L,
              fitness   = NA_real_
            )
          })
          best_overall_mse <- Inf
          best_structure <- population[[1L]]$structure

          for (gen in seq_len(as.integer(max_gen))) {
            jaspNg::jasp_check_cancelled()
            v_mses <- rep(Inf, length(population))
            t_mses <- rep(NA_real_, length(population))
            for (i in seq_along(population)) {
              f_i <- tryCatch(fit_one(population[[i]]$structure), error = function(e) NULL)
              if (!is.null(f_i) && !is.null(f_i$result.matrix)) {
                vp <- tryCatch(as.numeric(stats::predict(f_i, newdata = valid_df)), error = function(e) NULL)
                tp <- tryCatch(as.numeric(stats::predict(f_i, newdata = train_df)), error = function(e) NULL)
                if (!is.null(vp) && all(is.finite(vp))) {
                  v_mses[i] <- mean((vp - valid_df$y)^2)
                  t_mses[i] <- if (!is.null(tp) && all(is.finite(tp))) mean((tp - train_df$y)^2) else NA_real_
                  population[[i]]$fitness <- 1 / max(v_mses[i], 1e-12)
                } else {
                  population[[i]]$fitness <- 1e-12
                }
              } else {
                population[[i]]$fitness <- 1e-12
              }
              population[[i]]$age <- population[[i]]$age + 1L
            }
            if (all(!is.finite(v_mses))) {
              return(list(error = sprintf(
                "No candidate neural network converged within %d training repetitions.", as.integer(max_rep)
              )))
            }
            b_idx <- which.min(v_mses)
            if (v_mses[b_idx] < best_overall_mse) {
              best_overall_mse <- v_mses[b_idx]
              best_structure <- population[[b_idx]]$structure
            }
            ok_v <- is.finite(v_mses)
            gen_rows[[gen]] <- data.frame(
              gen        = gen,
              valid_mean = mean(v_mses[ok_v]),
              valid_sd   = if (sum(ok_v) > 1L) stats::sd(v_mses[ok_v]) else 0,
              train_mean = mean(t_mses[is.finite(t_mses)]),
              train_sd   = if (sum(is.finite(t_mses)) > 1L) stats::sd(t_mses[is.finite(t_mses)]) else 0,
              stringsAsFactors = FALSE
            )
            if (gen < max_gen) {
              population <- .ml_nn_ga_step(
                population = population, max_layers = as.integer(max_layers),
                max_nodes = as.integer(max_nodes), selection_method = sel_method,
                candidates = as.integer(candidates), crossover_method = cross_method,
                mutation_method = mut_method, mutation_rate = mut_rate,
                survival_method = surv_method, elitism = elitism, elitism_prop = elitism_prop
              )
            }
          }
          structure <- as.integer(best_structure)
          fit <- tryCatch(fit_one(structure), error = function(e) e)
          if (inherits(fit, "error") || is.null(fit$result.matrix)) {
            return(list(error = sprintf(
              "Final neural network did not converge within %d training repetitions.", as.integer(max_rep)
            )))
          }
          valid_pred <- as.numeric(stats::predict(fit, newdata = valid_df))
          valid_mse <- mean((valid_pred - valid_df$y)^2)
        }

        test_pred <- as.numeric(stats::predict(fit, newdata = test_df))
        all_pred <- as.numeric(stats::predict(fit, newdata = df))
        w_df <- .ml_parse_nn_weights(fit, structure, prep$safe_to_display, prep$target_display)
        clean_fit <- .ml_clean_model_for_export(fit)

        list(
          error          = NULL,
          model          = clean_fit,
          structure      = structure,
          n_layers       = length(structure),
          n_nodes        = sum(structure),
          test_mse       = mean((test_pred - test_df$y)^2),
          valid_mse      = valid_mse,
          n_train        = nrow(train_df),
          n_valid        = if (!is.null(valid_df)) nrow(valid_df) else 0L,
          n_test         = nrow(test_df),
          test_idx       = sp$test_idx,
          test_real      = test_df$y,
          test_pred      = test_pred,
          all_pred       = all_pred,
          test_indicator = sp$test_indicator,
          train_df       = train_df,
          test_df        = test_df,
          weights_df     = w_df,
          gen_df         = if (length(gen_rows) > 0L) do.call(rbind, gen_rows) else data.frame()
        )
      })
    })
  }

#' Neural Network Regression analysis.
#' @export
mlRegressionNeuralNetwork <- jaspNg::jasp_analysis(
  "mlRegressionNeuralNetwork",
  options = mlRegressionNeuralNetworkOptions,
  input_mode = "single"
) %jasp% function(data, opts) {
  report <- jaspNg::jasp_report()
  preds <- unique(.ml_nonempty_str(opts$predictors))
  tgt <- .ml_nonempty_str(opts$target)
  if (length(tgt) == 0L || length(preds) < 1L) {
    return(.ml_reg_empty_summary(report, "Neural Network Regression", min_preds = 1L))
  }

  ind_col <- if (identical(opts$holdout_data, "testSetIndicator")) opts$test_set_indicator_variable else NULL
  sel_cols <- unique(c(tgt[1L], preds, .ml_nonempty_str(ind_col)))
  sub_view <- data$select(sel_cols)

  prep <- .ml_prepare_supervised_data(
    data = sub_view, target_col = tgt[1L], predictor_cols = preds,
    indicator_col = ind_col, holdout_mode = opts$holdout_data,
    scale_vars = opts$scale_variables, allow_nominal_predictors = FALSE, purpose = "regression"
  )
  if (!isTRUE(prep$ready)) {
    report$callout(id = "validation_error", content = prep$error, level = "error", title = "Neural Network Regression")
    return(report)
  }

  manual_structure <- .ml_parse_nn_layers(opts$layers)
  res <- .ml_reg_nn_step(
    data_view              = sub_view,
    target_col             = tgt[1L],
    predictor_cols         = preds,
    indicator_col          = ind_col,
    holdout_data           = opts$holdout_data,
    test_data_manual       = opts$test_data_manual,
    model_optimization     = opts$model_optimization,
    validation_data_manual = opts$validation_data_manual,
    scale_variables        = opts$scale_variables,
    set_seed               = opts$set_seed,
    seed                   = opts$seed,
    actfct_name            = opts$actfct,
    algorithm              = opts$algorithm,
    learning_rate          = opts$learning_rate,
    threshold              = opts$threshold,
    max_rep                = opts$max_training_repetitions,
    manual_structure       = manual_structure,
    pop_size               = opts$population_size,
    max_gen                = opts$max_generations,
    max_layers             = opts$max_layers,
    max_nodes              = opts$max_nodes,
    sel_method             = opts$selection_method,
    candidates             = opts$candidates,
    cross_method           = opts$crossover_method,
    mut_method             = opts$mutation_method,
    mut_rate               = opts$mutation_rate,
    surv_method            = opts$survival_method,
    elitism                = opts$elitism,
    elitism_prop           = opts$elitism_proportion
  )
  if (!is.null(res$error)) {
    report$callout(id = "analysis_error", content = res$error, level = "error", title = "Neural Network Regression")
    return(report)
  }

  is_opt <- !identical(opts$model_optimization, "manual")
  sum_cols <- list(
    jaspNg::jasp_col("layers", "Hidden Layers", "int"),
    jaspNg::jasp_col("nodes", "Nodes", "int"),
    jaspNg::jasp_col("n_train", "n(Train)", "int")
  )
  sum_row <- list(layers = res$n_layers, nodes = res$n_nodes, n_train = res$n_train)
  if (is_opt) {
    sum_cols[[length(sum_cols) + 1L]] <- jaspNg::jasp_col("n_valid", "n(Validation)", "int")
    sum_row$n_valid <- res$n_valid
  }
  sum_cols[[length(sum_cols) + 1L]] <- jaspNg::jasp_col("n_test", "n(Test)", "int")
  sum_row$n_test <- res$n_test
  if (is_opt) {
    sum_cols[[length(sum_cols) + 1L]] <- jaspNg::jasp_col("valid_mse", "Validation MSE", "number")
    sum_row$valid_mse <- res$valid_mse
  }
  sum_cols[[length(sum_cols) + 1L]] <- jaspNg::jasp_col("test_mse", "Test MSE", "number")
  sum_row$test_mse <- res$test_mse

  fns <- c(
    if (is_opt) "The model is optimized with respect to the validation set mean squared error."
    else "The model is optimized with respect to the sum of squares."
  )
  if (isTRUE(opts$save_model)) {
    fns <- c(fns, sprintf(
      "The trained model is exported as dataset '%s'.",
      if (nzchar(trimws(opts$saved_model_title))) opts$saved_model_title else "Trained ML Model"
    ))
  }
  report$table(id = "model_summary", title = "Model Summary: Neural Network Regression",
               columns = sum_cols, rows = list(sum_row), footnotes = fns)

  .ml_reg_emit_common_outputs(
    report = report, data = data, opts = opts, fit_res = res, prep = prep,
    algorithm = "neuralNetwork", model_type_label = "Neural network",
    meta = list(structure = res$structure, actfct = opts$actfct)
  )

  # Network Weights Table
  if (isTRUE(opts$coefficients_table) && nrow(res$weights_df) > 0L) {
    wdf <- res$weights_df
    w_rows <- lapply(seq_len(nrow(wdf)), function(i) {
      list(
        from_node  = wdf$from_node[i],
        from_layer = if (is.na(wdf$from_layer[i])) NULL else wdf$from_layer[i],
        arrow      = "\u2192",
        to_node    = wdf$to_node[i],
        to_layer   = wdf$to_layer[i],
        weight     = wdf$weight[i]
      )
    })
    report$table(
      id = "network_weights", title = "Network Weights",
      columns = list(
        jaspNg::jasp_col("from_node",  "Node",   "string"),
        jaspNg::jasp_col("from_layer", "Layer",  "string"),
        jaspNg::jasp_col("arrow",      "",       "string"),
        jaspNg::jasp_col("to_node",    "Node",   "string"),
        jaspNg::jasp_col("to_layer",   "Layer",  "string"),
        jaspNg::jasp_col("weight",     "Weight", "number")
      ),
      rows = w_rows,
      footnotes = c(
        sprintf("The weights are input for the %s activation function.", tolower(.ml_nn_act_label(opts$actfct)))
      )
    )
  }

  # Genetic optimization MSE plot
  if (isTRUE(opts$mean_squared_error_plot) && is_opt && nrow(res$gen_df) > 0L) {
    gdf <- res$gen_df
    rib <- rbind(
      data.frame(x = gdf$gen, ymin = gdf$valid_mean - gdf$valid_sd, ymax = gdf$valid_mean + gdf$valid_sd, series = "Validation set", stringsAsFactors = FALSE),
      data.frame(x = gdf$gen, ymin = gdf$train_mean - gdf$train_sd, ymax = gdf$train_mean + gdf$train_sd, series = "Training set", stringsAsFactors = FALSE)
    )
    p_gen <- .ml_plot_optim_curve(
      x_vals      = gdf$gen,
      series_list = list("Validation set" = gdf$valid_mean, "Training set" = gdf$train_mean),
      x_label     = "Generation",
      y_label     = "Mean Squared Error",
      ribbon_df   = rib
    )
    report$plot(id = "mse_generation_plot", title = "Mean Squared Error Plot", spec_or_chart = p_gen)
  }

  # Activation function plot
  if (isTRUE(opts$activation_function_plot)) {
    afn <- .ml_nn_act_fn(opts$actfct)
    xs <- seq(-6, 6, length.out = 200L)
    ys <- afn(xs)
    y_dom <- if (opts$actfct %in% c("sigmoid", "tanh", "sin", "cosin", "binary", "softsign")) c(-1.1, 1.1) else NULL
    p_act <- .ml_plot_function_curve(xs, ys, x_label = "Input", y_label = "Output",
                                     x_domain = c(-6, 6), y_domain = y_dom)
    report$plot(id = "activation_function_plot",
                title = sprintf("%s Activation Function", .ml_nn_act_label(opts$actfct)),
                spec_or_chart = p_act)
  }

  # Network structure diagram
  if (isTRUE(opts$network_graph)) {
    p_net <- .ml_plot_neural_network(
      weights_df    = res$weights_df,
      input_labels  = prep$predictor_displays,
      structure     = res$structure,
      output_labels = prep$target_display
    )
    report$plot(id = "network_structure_plot", title = "Network Structure Plot",
                spec_or_chart = p_net, width = 600L, height = 440L)
  }

  report
}

# ══════════════════════════════════════════════════════════════════════════════
# 6. mlRegressionRandomForest (`randomForest::randomForest`)
# ══════════════════════════════════════════════════════════════════════════════

#' Options schema for Random Forest Regression.
#' @export
mlRegressionRandomForestOptions <- do.call(jaspNg::jasp_options, c(
  .ml_regression_common_opt_fields(include_weights = FALSE),
  list(
    trees_vs_model_error_plot = jaspNg::opt_bool(default = FALSE, alias = "treesVsModelErrorPlot"),
    accuracy_decrease_plot    = jaspNg::opt_bool(default = FALSE, alias = "accuracyDecreasePlot"),
    purity_increase_plot      = jaspNg::opt_bool(default = FALSE, alias = "purityIncreasePlot"),
    bagging_fraction          = jaspNg::opt_proportion(default = 0.5, alias = "baggingFraction"),
    no_of_predictors          = jaspNg::opt_enum(c("auto", "manual"), default = "auto", alias = "noOfPredictors"),
    number_of_predictors      = jaspNg::opt_int(default = 1L, min = 1L, alias = "numberOfPredictors"),
    model_optimization        = jaspNg::opt_enum(c("manual", "optimized"), default = "optimized", alias = "modelOptimization"),
    no_of_trees               = jaspNg::opt_int(default = 100L, min = 1L, alias = "noOfTrees"),
    max_trees                 = jaspNg::opt_int(default = 100L, min = 1L, alias = "maxTrees")
  )
))

.ml_reg_rf_step <- jaspNg::jasp_step(cache = "auto") %jasp%
  function(data_view, target_col, predictor_cols, indicator_col, holdout_data,
           test_data_manual, model_optimization, validation_data_manual,
           scale_variables, set_seed, seed,
           bagging_fraction, no_of_predictors, number_of_predictors,
           no_of_trees, max_trees) {
    .ml_with_single_process({
      prep <- .ml_prepare_supervised_data(
        data = data_view, target_col = target_col, predictor_cols = predictor_cols,
        indicator_col = indicator_col, holdout_mode = holdout_data,
        scale_vars = scale_variables, allow_nominal_predictors = TRUE, purpose = "regression"
      )
      if (!isTRUE(prep$ready)) return(list(error = prep$error))
      df <- prep$df
      n <- nrow(df)
      p_cnt <- length(prep$predictor_safes)
      mtry_val <- if (identical(no_of_predictors, "manual")) {
        max(1L, min(p_cnt, as.integer(number_of_predictors)))
      } else {
        max(1L, as.integer(floor(sqrt(p_cnt))))
      }

      jaspNg::jasp_with_optional_seed(set_seed, seed, {
        sp <- .ml_split_indices(
          n = n, holdout_data = holdout_data, test_data_manual = test_data_manual,
          indicator = prep$indicator, model_optimization = model_optimization,
          validation_data_manual = validation_data_manual
        )
        train_df <- df[sp$train_idx, , drop = FALSE]
        test_df <- df[sp$test_idx, , drop = FALSE]
        valid_df <- if (identical(model_optimization, "optimized")) df[sp$valid_idx, , drop = FALSE] else NULL

        err_t <- .ml_check_new_factor_levels(train_df, test_df, "test", prep$safe_to_display, prep$predictor_safes)
        if (!is.null(err_t)) return(list(error = err_t))
        if (!is.null(valid_df)) {
          err_v <- .ml_check_new_factor_levels(train_df, valid_df, "validation", prep$safe_to_display, prep$predictor_safes)
          if (!is.null(err_v)) return(list(error = err_v))
        }

        x_tr <- train_df[, prep$predictor_safes, drop = FALSE]
        y_tr <- train_df$y
        x_te <- test_df[, prep$predictor_safes, drop = FALSE]
        y_te <- test_df$y
        samp_n <- max(1L, min(nrow(train_df), as.integer(ceiling(.ml_prop(bagging_fraction, 0.5) * nrow(train_df)))))

        valid_mse <- NA_real_
        valid_oob_curve <- numeric(0)

        if (identical(model_optimization, "manual")) {
          nt_final <- as.integer(no_of_trees)
          test_fit <- randomForest::randomForest(
            x = x_tr, y = y_tr, xtest = x_te, ytest = y_te,
            ntree = nt_final, mtry = mtry_val, sampsize = samp_n,
            importance = TRUE, keep.forest = TRUE
          )
        } else {
          x_va <- valid_df[, prep$predictor_safes, drop = FALSE]
          y_va <- valid_df$y
          valid_fit <- randomForest::randomForest(
            x = x_tr, y = y_tr, xtest = x_va, ytest = y_va,
            ntree = as.integer(max_trees), mtry = mtry_val, sampsize = samp_n,
            importance = TRUE, keep.forest = TRUE
          )
          oob_err <- valid_fit$mse
          mins <- which(oob_err == min(oob_err, na.rm = TRUE))
          nt_final <- as.integer(mins[length(mins)])
          valid_mse <- mean((as.numeric(valid_fit$test$predicted) - y_va)^2)
          valid_oob_curve <- as.numeric(valid_fit$mse[seq_len(nt_final)])
          test_fit <- randomForest::randomForest(
            x = x_tr, y = y_tr, xtest = x_te, ytest = y_te,
            ntree = nt_final, mtry = mtry_val, sampsize = samp_n,
            importance = TRUE, keep.forest = TRUE
          )
        }

        train_fit <- randomForest::randomForest(
          x = x_tr, y = y_tr, xtest = x_tr, ytest = y_tr,
          ntree = nt_final, mtry = mtry_val, sampsize = samp_n,
          importance = TRUE, keep.forest = TRUE
        )

        test_pred <- as.numeric(test_fit$test$predicted)
        all_pred <- as.numeric(stats::predict(test_fit, newdata = df[, prep$predictor_safes, drop = FALSE]))
        imp_mat <- test_fit$importance
        vi_df <- data.frame(
          safe_var     = rownames(imp_mat),
          mean_decr_acc = as.numeric(imp_mat[, 1L]),
          inc_purity   = as.numeric(imp_mat[, 2L]),
          stringsAsFactors = FALSE
        )
        vi_df <- vi_df[order(vi_df$inc_purity, decreasing = TRUE), , drop = FALSE]
        rownames(vi_df) <- NULL

        # Strip test slot on saved model so export stays compact
        save_mdl <- test_fit
        save_mdl$test <- NULL
        clean_fit <- .ml_clean_model_for_export(save_mdl)

        list(
          error           = NULL,
          model           = clean_fit,
          n_trees         = as.integer(nt_final),
          mtry            = as.integer(mtry_val),
          oob_error       = as.numeric(test_fit$mse[length(test_fit$mse)]),
          test_mse        = mean((test_pred - y_te)^2),
          valid_mse       = valid_mse,
          n_train         = nrow(train_df),
          n_valid         = if (!is.null(valid_df)) nrow(valid_df) else 0L,
          n_test          = nrow(test_df),
          test_idx        = sp$test_idx,
          test_real       = y_te,
          test_pred       = test_pred,
          all_pred        = all_pred,
          test_indicator  = sp$test_indicator,
          train_df        = train_df,
          test_df         = test_df,
          var_imp         = vi_df,
          train_oob_curve = as.numeric(train_fit$mse),
          valid_oob_curve = valid_oob_curve
        )
      })
    })
  }

#' Random Forest Regression analysis.
#' @export
mlRegressionRandomForest <- jaspNg::jasp_analysis(
  "mlRegressionRandomForest",
  options = mlRegressionRandomForestOptions,
  input_mode = "single"
) %jasp% function(data, opts) {
  report <- jaspNg::jasp_report()
  preds <- unique(.ml_nonempty_str(opts$predictors))
  tgt <- .ml_nonempty_str(opts$target)
  if (length(tgt) == 0L || length(preds) < 2L) {
    return(.ml_reg_empty_summary(report, "Random Forest Regression", min_preds = 2L))
  }

  ind_col <- if (identical(opts$holdout_data, "testSetIndicator")) opts$test_set_indicator_variable else NULL
  sel_cols <- unique(c(tgt[1L], preds, .ml_nonempty_str(ind_col)))
  sub_view <- data$select(sel_cols)

  prep <- .ml_prepare_supervised_data(
    data = sub_view, target_col = tgt[1L], predictor_cols = preds,
    indicator_col = ind_col, holdout_mode = opts$holdout_data,
    scale_vars = opts$scale_variables, allow_nominal_predictors = TRUE, purpose = "regression"
  )
  if (!isTRUE(prep$ready)) {
    report$callout(id = "validation_error", content = prep$error, level = "error", title = "Random Forest Regression")
    return(report)
  }

  res <- .ml_reg_rf_step(
    data_view              = sub_view,
    target_col             = tgt[1L],
    predictor_cols         = preds,
    indicator_col          = ind_col,
    holdout_data           = opts$holdout_data,
    test_data_manual       = opts$test_data_manual,
    model_optimization     = opts$model_optimization,
    validation_data_manual = opts$validation_data_manual,
    scale_variables        = opts$scale_variables,
    set_seed               = opts$set_seed,
    seed                   = opts$seed,
    bagging_fraction       = opts$bagging_fraction,
    no_of_predictors       = opts$no_of_predictors,
    number_of_predictors   = opts$number_of_predictors,
    no_of_trees            = opts$no_of_trees,
    max_trees              = opts$max_trees
  )
  if (!is.null(res$error)) {
    report$callout(id = "analysis_error", content = res$error, level = "error", title = "Random Forest Regression")
    return(report)
  }

  is_opt <- !identical(opts$model_optimization, "manual")
  sum_cols <- list(
    jaspNg::jasp_col("trees", "Trees", "int"),
    jaspNg::jasp_col("preds", "Features per split", "int"),
    jaspNg::jasp_col("n_train", "n(Train)", "int")
  )
  sum_row <- list(trees = res$n_trees, preds = res$mtry, n_train = res$n_train)
  if (is_opt) {
    sum_cols[[length(sum_cols) + 1L]] <- jaspNg::jasp_col("n_valid", "n(Validation)", "int")
    sum_row$n_valid <- res$n_valid
  }
  sum_cols[[length(sum_cols) + 1L]] <- jaspNg::jasp_col("n_test", "n(Test)", "int")
  sum_row$n_test <- res$n_test
  if (is_opt) {
    sum_cols[[length(sum_cols) + 1L]] <- jaspNg::jasp_col("valid_mse", "Validation MSE", "number")
    sum_row$valid_mse <- res$valid_mse
  }
  sum_cols[[length(sum_cols) + 1L]] <- jaspNg::jasp_col("test_mse", "Test MSE", "number")
  sum_cols[[length(sum_cols) + 1L]] <- jaspNg::jasp_col("oob", "OOB Error", "number")
  sum_row$test_mse <- res$test_mse
  sum_row$oob <- res$oob_error

  fns <- character(0)
  if (is_opt) {
    fns <- c(fns, "The model is optimized with respect to the out-of-bag mean squared error.")
  }
  if (isTRUE(opts$save_model)) {
    fns <- c(fns, sprintf(
      "The trained model is exported as dataset '%s'.",
      if (nzchar(trimws(opts$saved_model_title))) opts$saved_model_title else "Trained ML Model"
    ))
  }
  report$table(id = "model_summary", title = "Model Summary: Random Forest Regression",
               columns = sum_cols, rows = list(sum_row), footnotes = if (length(fns) > 0L) fns else NULL)

  fi_cols <- list(
    jaspNg::jasp_col("mean_decr_acc", "Mean decrease in accuracy", "number"),
    jaspNg::jasp_col("inc_purity",    "Total increase in node purity", "number")
  )
  .ml_reg_emit_common_outputs(
    report = report, data = data, opts = opts, fit_res = res, prep = prep,
    algorithm = "randomForest", model_type_label = "Random forest",
    meta = list(n_trees = res$n_trees, mtry = res$mtry),
    fi_extra_cols = fi_cols, fi_extra_df = res$var_imp
  )

  # Out-of-bag error plot
  if (isTRUE(opts$trees_vs_model_error_plot)) {
    s_list <- if (is_opt && length(res$valid_oob_curve) == length(res$train_oob_curve)) {
      list("Validation set" = res$valid_oob_curve, "Training set" = res$train_oob_curve)
    } else {
      list("Training set" = res$train_oob_curve)
    }
    p_oob <- .ml_plot_optim_curve(
      x_vals      = seq_along(res$train_oob_curve),
      series_list = s_list,
      x_label     = "Number of Trees",
      y_label     = "Out-of-bag Mean Squared Error",
      show_legend = length(s_list) > 1L
    )
    report$plot(id = "oob_error_plot", title = "Out-of-bag Mean Squared Error Plot", spec_or_chart = p_oob)
  }

  # Mean decrease in accuracy bar plot
  if (isTRUE(opts$accuracy_decrease_plot)) {
    disp_vars <- unname(prep$safe_to_display[res$var_imp$safe_var])
    p_acc <- .ml_plot_importance_bars(disp_vars, res$var_imp$mean_decr_acc, x_label = "Mean Decrease in Accuracy")
    report$plot(id = "accuracy_decrease_plot", title = "Mean Decrease in Accuracy", spec_or_chart = p_acc)
  }

  # Total increase in node purity bar plot
  if (isTRUE(opts$purity_increase_plot)) {
    disp_vars <- unname(prep$safe_to_display[res$var_imp$safe_var])
    p_pur <- .ml_plot_importance_bars(disp_vars, res$var_imp$inc_purity, x_label = "Total Increase in Node Purity")
    report$plot(id = "purity_increase_plot", title = "Total Increase in Node Purity", spec_or_chart = p_pur)
  }

  report
}

# ══════════════════════════════════════════════════════════════════════════════
# 7. mlRegressionRegularized (`glmnet::cv.glmnet`, parallel = FALSE)
# ══════════════════════════════════════════════════════════════════════════════

#' Options schema for Regularized Linear Regression.
#' @export
mlRegressionRegularizedOptions <- do.call(jaspNg::jasp_options, c(
  .ml_regression_common_opt_fields(include_weights = TRUE),
  list(
    coef_table                = jaspNg::opt_bool(default = FALSE, alias = "coefTable"),
    coef_table_conf_int       = jaspNg::opt_bool(default = FALSE, alias = "coefTableConfInt"),
    coef_table_conf_int_level = jaspNg::opt_ci(default = 0.95, alias = "coefTableConfIntLevel"),
    formula                   = jaspNg::opt_bool(default = FALSE),
    variable_trace            = jaspNg::opt_bool(default = FALSE, alias = "variableTrace"),
    variable_trace_legend     = jaspNg::opt_bool(default = TRUE, alias = "variableTraceLegend"),
    lambda_evaluation         = jaspNg::opt_bool(default = FALSE, alias = "lambdaEvaluation"),
    lambda_evaluation_legend  = jaspNg::opt_bool(default = TRUE, alias = "lambdaEvaluationLegend"),
    convergence_threshold     = jaspNg::opt_number(default = 1e-7, min = 0, alias = "convergenceThreshold"),
    penalty                   = jaspNg::opt_enum(c("lasso", "ridge", "elasticNet"), default = "lasso"),
    alpha                     = jaspNg::opt_number(default = 0.5, min = 0, max = 1),
    intercept                 = jaspNg::opt_bool(default = TRUE),
    model_optimization        = jaspNg::opt_enum(c("manual", "optMin", "opt1SE"), default = "optMin", alias = "modelOptimization"),
    manual                    = jaspNg::opt_bool(default = FALSE),
    opt_min                   = jaspNg::opt_bool(default = TRUE, alias = "optMin"),
    opt_1se                   = jaspNg::opt_bool(default = FALSE, alias = "opt1SE"),
    lambda                    = jaspNg::opt_number(default = 1, min = 0)
  )
))

.ml_reg_regularized_step <- jaspNg::jasp_step(cache = "auto") %jasp%
  function(data_view, target_col, predictor_cols, weights_col, indicator_col,
           holdout_data, test_data_manual, model_optimization, validation_data_manual,
           scale_variables, set_seed, seed,
           penalty, alpha_val, intercept, lambda_manual, conv_thresh) {
    .ml_with_single_process({
      prep <- .ml_prepare_supervised_data(
        data = data_view, target_col = target_col, predictor_cols = predictor_cols,
        weights_col = weights_col, indicator_col = indicator_col, holdout_mode = holdout_data,
        scale_vars = scale_variables, allow_nominal_predictors = FALSE, purpose = "regression"
      )
      if (!isTRUE(prep$ready)) return(list(error = prep$error))
      df <- prep$df
      n <- nrow(df)
      weights_all <- if (!is.null(prep$weights)) prep$weights else rep(1, n)

      alpha_num <- switch(penalty, "ridge" = 0, "lasso" = 1, "elasticNet" = as.numeric(alpha_val))
      thresh_num <- max(1e-12, as.numeric(conv_thresh))

      jaspNg::jasp_with_optional_seed(set_seed, seed, {
        sp <- .ml_split_indices(
          n = n, holdout_data = holdout_data, test_data_manual = test_data_manual,
          indicator = prep$indicator, model_optimization = model_optimization,
          validation_data_manual = validation_data_manual
        )
        train_df <- df[sp$train_idx, , drop = FALSE]
        test_df <- df[sp$test_idx, , drop = FALSE]
        valid_df <- if (!identical(model_optimization, "manual")) df[sp$valid_idx, , drop = FALSE] else NULL

        x_tr <- as.matrix(train_df[, prep$predictor_safes, drop = FALSE])
        y_tr <- train_df$y
        w_tr <- weights_all[sp$train_idx]
        x_te <- as.matrix(test_df[, prep$predictor_safes, drop = FALSE])
        x_all <- as.matrix(df[, prep$predictor_safes, drop = FALSE])

        if (nrow(x_tr) < 3L) {
          return(list(error = "At least 3 training observations are required for cross-validated regularized regression."))
        }
        nfolds <- min(10L, max(3L, nrow(x_tr)))

        fit <- .ml_quiet(glmnet::cv.glmnet(
          x            = x_tr,
          y            = y_tr,
          nfolds       = nfolds,
          type.measure = "deviance",
          family       = "gaussian",
          weights      = w_tr,
          alpha        = alpha_num,
          standardize  = FALSE,
          intercept    = isTRUE(intercept),
          thresh       = thresh_num,
          parallel     = FALSE
        ))

        lam <- switch(model_optimization,
          "manual" = as.numeric(lambda_manual),
          "optMin" = as.numeric(fit$lambda.min),
          "opt1SE" = as.numeric(fit$lambda.1se)
        )

        pred_exact <- function(new_x) {
          as.numeric(.ml_quiet(stats::predict(
            fit, newx = new_x, s = lam, type = "link", exact = TRUE,
            x = x_tr, y = y_tr, weights = w_tr, alpha = alpha_num,
            standardize = FALSE, intercept = isTRUE(intercept), thresh = thresh_num
          )))
        }

        test_pred <- pred_exact(x_te)
        all_pred <- pred_exact(x_all)
        valid_mse <- if (!is.null(valid_df)) {
          vp <- pred_exact(as.matrix(valid_df[, prep$predictor_safes, drop = FALSE]))
          mean((vp - valid_df$y)^2)
        } else {
          NA_real_
        }

        coef_mat <- as.matrix(.ml_quiet(stats::coef(
          fit, s = lam, exact = TRUE, x = x_tr, y = y_tr, weights = w_tr,
          alpha = alpha_num, standardize = FALSE, intercept = isTRUE(intercept), thresh = thresh_num
        )))
        coef_vals <- as.numeric(coef_mat[, 1L])
        coef_names <- rownames(coef_mat)
        if (!isTRUE(intercept)) {
          coef_vals <- coef_vals[-1L]
          coef_names <- coef_names[-1L]
        }
        disp_terms <- vapply(coef_names, function(nm) {
          if (identical(nm, "(Intercept)")) "(Intercept)" else unname(prep$safe_to_display[[nm]] %||% nm)
        }, character(1L), USE.NAMES = FALSE)

        clean_fit <- .ml_clean_model_for_export(fit)

        list(
          error          = NULL,
          model          = clean_fit,
          lambda         = lam,
          lambda_min     = as.numeric(fit$lambda.min),
          lambda_1se     = as.numeric(fit$lambda.1se),
          alpha          = alpha_num,
          test_mse       = mean((test_pred - test_df$y)^2),
          valid_mse      = valid_mse,
          n_train        = nrow(train_df),
          n_valid        = if (!is.null(valid_df)) nrow(valid_df) else 0L,
          n_test         = nrow(test_df),
          test_idx       = sp$test_idx,
          test_real      = test_df$y,
          test_pred      = test_pred,
          all_pred       = all_pred,
          test_indicator = sp$test_indicator,
          train_df       = train_df,
          test_df        = test_df,
          coef_df        = data.frame(term = disp_terms, coef = coef_vals, stringsAsFactors = FALSE),
          beta_mat       = as.matrix(fit$glmnet.fit$beta),
          path_lambda    = as.numeric(fit$glmnet.fit$lambda),
          cv_df          = data.frame(lambda = as.numeric(fit$lambda), MSE = as.numeric(fit$cvm), sd = as.numeric(fit$cvsd), stringsAsFactors = FALSE)
        )
      })
    })
  }

#' Regularized Linear Regression analysis.
#' @export
mlRegressionRegularized <- jaspNg::jasp_analysis(
  "mlRegressionRegularized",
  options = mlRegressionRegularizedOptions,
  input_mode = "single"
) %jasp% function(data, opts) {
  report <- jaspNg::jasp_report()
  preds <- unique(.ml_nonempty_str(opts$predictors))
  tgt <- .ml_nonempty_str(opts$target)
  if (length(tgt) == 0L || length(preds) < 2L) {
    return(.ml_reg_empty_summary(report, "Regularized Linear Regression", min_preds = 2L))
  }

  w_col <- .ml_nonempty_str(opts$weights)
  w_col <- if (length(w_col) >= 1L) w_col[1L] else NULL
  ind_col <- if (identical(opts$holdout_data, "testSetIndicator")) opts$test_set_indicator_variable else NULL
  sel_cols <- unique(c(tgt[1L], preds, w_col, .ml_nonempty_str(ind_col)))
  sub_view <- data$select(sel_cols)

  prep <- .ml_prepare_supervised_data(
    data = sub_view, target_col = tgt[1L], predictor_cols = preds,
    weights_col = w_col, indicator_col = ind_col, holdout_mode = opts$holdout_data,
    scale_vars = opts$scale_variables, allow_nominal_predictors = FALSE, purpose = "regression"
  )
  if (!isTRUE(prep$ready)) {
    report$callout(id = "validation_error", content = prep$error, level = "error", title = "Regularized Linear Regression")
    return(report)
  }

  res <- .ml_reg_regularized_step(
    data_view              = sub_view,
    target_col             = tgt[1L],
    predictor_cols         = preds,
    weights_col            = w_col,
    indicator_col          = ind_col,
    holdout_data           = opts$holdout_data,
    test_data_manual       = opts$test_data_manual,
    model_optimization     = opts$model_optimization,
    validation_data_manual = opts$validation_data_manual,
    scale_variables        = opts$scale_variables,
    set_seed               = opts$set_seed,
    seed                   = opts$seed,
    penalty                = opts$penalty,
    alpha_val              = opts$alpha,
    intercept              = opts$intercept,
    lambda_manual          = opts$lambda,
    conv_thresh            = opts$convergence_threshold
  )
  if (!is.null(res$error)) {
    report$callout(id = "analysis_error", content = res$error, level = "error", title = "Regularized Linear Regression")
    return(report)
  }

  pen_lbl <- switch(opts$penalty, "ridge" = "L2 (Ridge)", "lasso" = "L1 (Lasso)", "elasticNet" = "Elastic Net")
  is_opt <- !identical(opts$model_optimization, "manual")

  sum_cols <- list(jaspNg::jasp_col("penalty", "Penalty", "string"))
  sum_row <- list(penalty = pen_lbl)
  if (identical(opts$penalty, "elasticNet")) {
    sum_cols[[length(sum_cols) + 1L]] <- jaspNg::jasp_col("alpha", "\u03B1", "number")
    sum_row$alpha <- res$alpha
  }
  sum_cols[[length(sum_cols) + 1L]] <- jaspNg::jasp_col("lambda", "\u03BB", "number")
  sum_cols[[length(sum_cols) + 1L]] <- jaspNg::jasp_col("n_train", "n(Train)", "int")
  sum_row$lambda <- res$lambda
  sum_row$n_train <- res$n_train
  if (is_opt) {
    sum_cols[[length(sum_cols) + 1L]] <- jaspNg::jasp_col("n_valid", "n(Validation)", "int")
    sum_row$n_valid <- res$n_valid
  }
  sum_cols[[length(sum_cols) + 1L]] <- jaspNg::jasp_col("n_test", "n(Test)", "int")
  sum_row$n_test <- res$n_test
  if (is_opt) {
    sum_cols[[length(sum_cols) + 1L]] <- jaspNg::jasp_col("valid_mse", "Validation MSE", "number")
    sum_row$valid_mse <- res$valid_mse
  }
  sum_cols[[length(sum_cols) + 1L]] <- jaspNg::jasp_col("test_mse", "Test MSE", "number")
  sum_row$test_mse <- res$test_mse

  fns <- character(0)
  if (is_opt) {
    fns <- c(fns, "The model is optimized with respect to the cross-validated mean squared error.")
  }
  if (res$lambda == 0) {
    fns <- c(fns, "When \u03BB is set to 0, linear regression is performed.")
  }
  if (isTRUE(opts$save_model)) {
    fns <- c(fns, sprintf(
      "The trained model is exported as dataset '%s'.",
      if (nzchar(trimws(opts$saved_model_title))) opts$saved_model_title else "Trained ML Model"
    ))
  }
  report$table(id = "model_summary", title = "Model Summary: Regularized Linear Regression",
               columns = sum_cols, rows = list(sum_row), footnotes = if (length(fns) > 0L) fns else NULL)

  # Coefficients Table
  if (isTRUE(opts$coef_table)) {
    cdf <- res$coef_df
    c_rows <- lapply(seq_len(nrow(cdf)), function(i) list(var = cdf$term[i], coef = cdf$coef[i]))
    report$table(
      id = "coef_table", title = "Regression Coefficients",
      columns = list(
        jaspNg::jasp_col("var", "", "string"),
        jaspNg::jasp_col("coef", "Coefficient (\u03B2)", "number")
      ),
      rows = c_rows
    )
    if (isTRUE(opts$formula)) {
      eq <- .ml_format_regression_equation(prep$target_display, cdf$term, cdf$coef, opts$intercept)
      report$text(id = "regression_equation", title = "Regression Equation", content = eq, format = "plain")
    }
  }

  .ml_reg_emit_common_outputs(
    report = report, data = data, opts = opts, fit_res = res, prep = prep,
    algorithm = "regularized", model_type_label = "Regularized linear regression",
    meta = list(lambda = res$lambda, penalty = pen_lbl, alpha = res$alpha)
  )

  # Variable Trace Plot
  if (isTRUE(opts$variable_trace)) {
    disp_feats <- unname(prep$safe_to_display[rownames(res$beta_mat)])
    p_tr <- .ml_plot_regularized_trace(
      lambda_vec     = res$path_lambda,
      beta_mat       = res$beta_mat,
      feature_labels = disp_feats,
      show_legend    = opts$variable_trace_legend
    )
    report$plot(id = "variable_trace_plot", title = "Variable Trace Plot", spec_or_chart = p_tr, width = 500L, height = 320L)
  }

  # Lambda Evaluation Plot
  if (isTRUE(opts$lambda_evaluation)) {
    p_lam <- .ml_plot_regularized_lambda(
      cv_df       = res$cv_df,
      lambda_min  = res$lambda_min,
      lambda_1se  = res$lambda_1se,
      show_legend = opts$lambda_evaluation_legend
    )
    report$plot(id = "lambda_evaluation_plot", title = "Lambda Evaluation Plot", spec_or_chart = p_lam, width = 500L, height = 320L)
  }

  report
}

# ══════════════════════════════════════════════════════════════════════════════
# 8. mlRegressionSvm (`e1071::svm`)
# ══════════════════════════════════════════════════════════════════════════════

#' Options schema for Support Vector Machine Regression.
#' @export
mlRegressionSvmOptions <- do.call(jaspNg::jasp_options, c(
  .ml_regression_common_opt_fields(include_weights = FALSE),
  list(
    support_vectors_table = jaspNg::opt_bool(default = FALSE, alias = "supportVectorsTable"),
    optim_plot            = jaspNg::opt_bool(default = FALSE, alias = "optimPlot"),
    weights               = jaspNg::opt_enum(c("linear", "radial", "polynomial", "sigmoid"), default = "linear"),
    degree                = jaspNg::opt_int(default = 3L, min = 1L),
    gamma                 = jaspNg::opt_number(default = 1, min = 0),
    complexity_parameter  = jaspNg::opt_number(default = 0, alias = "complexityParameter"),
    tolerance             = jaspNg::opt_number(default = 0.001, min = 1e-9),
    epsilon               = jaspNg::opt_number(default = 0.01, min = 0),
    model_optimization    = jaspNg::opt_enum(c("manual", "optimized"), default = "optimized", alias = "modelOptimization"),
    cost                  = jaspNg::opt_number(default = 1, min = 0.001),
    max_cost              = jaspNg::opt_number(default = 5, min = 0.01, alias = "maxCost")
  )
))

.ml_reg_svm_step <- jaspNg::jasp_step(cache = "auto") %jasp%
  function(data_view, target_col, predictor_cols, indicator_col, holdout_data,
           test_data_manual, model_optimization, validation_data_manual,
           scale_variables, set_seed, seed,
           kernel, degree, gamma_val, coef0_val, tolerance, epsilon,
           cost_manual, max_cost) {
    .ml_with_single_process({
      prep <- .ml_prepare_supervised_data(
        data = data_view, target_col = target_col, predictor_cols = predictor_cols,
        indicator_col = indicator_col, holdout_mode = holdout_data,
        scale_vars = scale_variables, allow_nominal_predictors = TRUE, purpose = "regression"
      )
      if (!isTRUE(prep$ready)) return(list(error = prep$error))
      df <- prep$df
      n <- nrow(df)

      jaspNg::jasp_with_optional_seed(set_seed, seed, {
        sp <- .ml_split_indices(
          n = n, holdout_data = holdout_data, test_data_manual = test_data_manual,
          indicator = prep$indicator, model_optimization = model_optimization,
          validation_data_manual = validation_data_manual
        )
        train_df <- df[sp$train_idx, , drop = FALSE]
        test_df <- df[sp$test_idx, , drop = FALSE]
        valid_df <- if (identical(model_optimization, "optimized")) df[sp$valid_idx, , drop = FALSE] else NULL

        err_t <- .ml_check_new_factor_levels(train_df, test_df, "test", prep$safe_to_display, prep$predictor_safes)
        if (!is.null(err_t)) return(list(error = err_t))
        if (!is.null(valid_df)) {
          err_v <- .ml_check_new_factor_levels(train_df, valid_df, "validation", prep$safe_to_display, prep$predictor_safes)
          if (!is.null(err_v)) return(list(error = err_v))
        }

        form <- .ml_reg_make_formula(prep$predictor_safes, intercept = TRUE)
        fit_svm <- function(c_val) {
          .ml_quiet(e1071::svm(
            formula   = form,
            data      = train_df,
            type      = "eps-regression",
            kernel    = kernel,
            cost      = c_val,
            tolerance = tolerance,
            epsilon   = epsilon,
            scale     = FALSE,
            degree    = as.integer(degree),
            gamma     = gamma_val,
            coef0     = coef0_val
          ))
        }

        cost_grid <- numeric(0)
        valid_store <- numeric(0)
        train_store <- numeric(0)
        valid_mse <- NA_real_

        if (identical(model_optimization, "manual")) {
          best_cost <- as.numeric(cost_manual)
        } else {
          mc <- max(0.01, as.numeric(max_cost))
          cost_grid <- if (mc <= 5 && n <= 400L) {
            seq(0.01, mc, by = 0.01)
          } else {
            seq(0.01, mc, length.out = 100L)
          }
          valid_store <- numeric(length(cost_grid))
          train_store <- numeric(length(cost_grid))
          for (i in seq_along(cost_grid)) {
            jaspNg::jasp_check_cancelled()
            f_i <- fit_svm(cost_grid[i])
            valid_store[i] <- mean((as.numeric(stats::predict(f_i, newdata = valid_df)) - valid_df$y)^2)
            train_store[i] <- mean((as.numeric(stats::predict(f_i, newdata = train_df)) - train_df$y)^2)
          }
          best_cost <- cost_grid[which.min(valid_store)]
        }

        fit <- fit_svm(best_cost)
        if (!is.null(valid_df)) {
          valid_mse <- mean((as.numeric(stats::predict(fit, newdata = valid_df)) - valid_df$y)^2)
        }
        test_pred <- as.numeric(stats::predict(fit, newdata = test_df))
        all_pred <- as.numeric(stats::predict(fit, newdata = df))

        sv_mat <- as.matrix(fit$SV)
        sv_idx <- as.integer(fit$index)
        ord_sv <- order(sv_idx)
        sv_idx <- sv_idx[ord_sv]
        sv_mat <- sv_mat[ord_sv, , drop = FALSE]
        clean_fit <- .ml_clean_model_for_export(fit)

        list(
          error          = NULL,
          model          = clean_fit,
          cost           = best_cost,
          n_sv           = nrow(sv_mat),
          sv_index       = sv_idx,
          sv_mat         = sv_mat,
          test_mse       = mean((test_pred - test_df$y)^2),
          valid_mse      = valid_mse,
          n_train        = nrow(train_df),
          n_valid        = if (!is.null(valid_df)) nrow(valid_df) else 0L,
          n_test         = nrow(test_df),
          test_idx       = sp$test_idx,
          test_real      = test_df$y,
          test_pred      = test_pred,
          all_pred       = all_pred,
          test_indicator = sp$test_indicator,
          train_df       = train_df,
          test_df        = test_df,
          cost_grid      = cost_grid,
          valid_store    = valid_store,
          train_store    = train_store
        )
      })
    })
  }

#' Support Vector Machine Regression analysis.
#' @export
mlRegressionSvm <- jaspNg::jasp_analysis(
  "mlRegressionSvm",
  options = mlRegressionSvmOptions,
  input_mode = "single"
) %jasp% function(data, opts) {
  report <- jaspNg::jasp_report()
  preds <- unique(.ml_nonempty_str(opts$predictors))
  tgt <- .ml_nonempty_str(opts$target)
  if (length(tgt) == 0L || length(preds) < 1L) {
    return(.ml_reg_empty_summary(report, "Support Vector Machine Regression", min_preds = 1L))
  }

  ind_col <- if (identical(opts$holdout_data, "testSetIndicator")) opts$test_set_indicator_variable else NULL
  sel_cols <- unique(c(tgt[1L], preds, .ml_nonempty_str(ind_col)))
  sub_view <- data$select(sel_cols)

  prep <- .ml_prepare_supervised_data(
    data = sub_view, target_col = tgt[1L], predictor_cols = preds,
    indicator_col = ind_col, holdout_mode = opts$holdout_data,
    scale_vars = opts$scale_variables, allow_nominal_predictors = TRUE, purpose = "regression"
  )
  if (!isTRUE(prep$ready)) {
    report$callout(id = "validation_error", content = prep$error, level = "error", title = "Support Vector Machine Regression")
    return(report)
  }

  res <- .ml_reg_svm_step(
    data_view              = sub_view,
    target_col             = tgt[1L],
    predictor_cols         = preds,
    indicator_col          = ind_col,
    holdout_data           = opts$holdout_data,
    test_data_manual       = opts$test_data_manual,
    model_optimization     = opts$model_optimization,
    validation_data_manual = opts$validation_data_manual,
    scale_variables        = opts$scale_variables,
    set_seed               = opts$set_seed,
    seed                   = opts$seed,
    kernel                 = opts$weights,
    degree                 = opts$degree,
    gamma_val              = opts$gamma,
    coef0_val              = opts$complexity_parameter,
    tolerance              = opts$tolerance,
    epsilon                = opts$epsilon,
    cost_manual            = opts$cost,
    max_cost               = opts$max_cost
  )
  if (!is.null(res$error)) {
    report$callout(id = "analysis_error", content = res$error, level = "error", title = "Support Vector Machine Regression")
    return(report)
  }

  is_opt <- !identical(opts$model_optimization, "manual")
  sum_cols <- list(
    jaspNg::jasp_col("cost", "Violation cost", "number"),
    jaspNg::jasp_col("vectors", "Support Vectors", "int"),
    jaspNg::jasp_col("n_train", "n(Train)", "int")
  )
  sum_row <- list(cost = res$cost, vectors = res$n_sv, n_train = res$n_train)
  if (is_opt) {
    sum_cols[[length(sum_cols) + 1L]] <- jaspNg::jasp_col("n_valid", "n(Validation)", "int")
    sum_row$n_valid <- res$n_valid
  }
  sum_cols[[length(sum_cols) + 1L]] <- jaspNg::jasp_col("n_test", "n(Test)", "int")
  sum_row$n_test <- res$n_test
  if (is_opt) {
    sum_cols[[length(sum_cols) + 1L]] <- jaspNg::jasp_col("valid_mse", "Validation MSE", "number")
    sum_row$valid_mse <- res$valid_mse
  }
  sum_cols[[length(sum_cols) + 1L]] <- jaspNg::jasp_col("test_mse", "Test MSE", "number")
  sum_row$test_mse <- res$test_mse

  fns <- character(0)
  if (isTRUE(opts$save_model)) {
    fns <- c(fns, sprintf(
      "The trained model is exported as dataset '%s'.",
      if (nzchar(trimws(opts$saved_model_title))) opts$saved_model_title else "Trained ML Model"
    ))
  }
  report$table(id = "model_summary", title = "Model Summary: Support Vector Machine Regression",
               columns = sum_cols, rows = list(sum_row), footnotes = if (length(fns) > 0L) fns else NULL)

  .ml_reg_emit_common_outputs(
    report = report, data = data, opts = opts, fit_res = res, prep = prep,
    algorithm = "svm", model_type_label = "Support vector machine",
    meta = list(cost = res$cost, kernel = opts$weights)
  )

  # Support Vectors Table
  if (isTRUE(opts$support_vectors_table) && nrow(res$sv_mat) > 0L) {
    sv_cnames <- colnames(res$sv_mat)
    sv_disp <- vapply(sv_cnames, function(cn) {
      if (cn %in% names(prep$safe_to_display)) return(unname(prep$safe_to_display[[cn]]))
      # Decode factor dummy column names e.g. x2level
      for (fn in names(prep$factor_levels)) {
        if (startsWith(cn, fn)) {
          lvl <- substr(cn, nchar(fn) + 1L, nchar(cn))
          if (lvl %in% prep$factor_levels[[fn]]) {
            return(sprintf("%s (%s)", unname(prep$safe_to_display[[fn]]), lvl))
          }
        }
      }
      cn
    }, character(1L), USE.NAMES = FALSE)

    sv_cols <- list(jaspNg::jasp_col("row", "Row", "int"))
    for (j in seq_along(sv_cnames)) {
      sv_cols[[length(sv_cols) + 1L]] <- jaspNg::jasp_col(sprintf("c_%d", j), sv_disp[j], "number")
    }
    sv_rows <- lapply(seq_len(nrow(res$sv_mat)), function(i) {
      r <- list(row = as.integer(res$sv_index[i]))
      for (j in seq_along(sv_cnames)) {
        r[[sprintf("c_%d", j)]] <- as.numeric(res$sv_mat[i, j])
      }
      r
    })
    report$table(id = "support_vectors_table", title = "Support Vectors", columns = sv_cols, rows = sv_rows)
  }

  # Optimization Plot
  if (isTRUE(opts$optim_plot) && is_opt && length(res$cost_grid) > 0L) {
    opt_idx <- which.min(res$valid_store)
    p_opt <- .ml_plot_optim_curve(
      x_vals      = res$cost_grid,
      series_list = list("Validation set" = res$valid_store, "Training set" = res$train_store),
      x_label     = "Cost of Constraints Violation",
      y_label     = "Mean Squared Error",
      opt_x       = res$cost,
      opt_y       = res$valid_store[opt_idx],
      opt_label   = "Optimal cost"
    )
    report$plot(id = "optim_plot", title = "Mean Squared Error Plot", spec_or_chart = p_opt)
  }

  report
}
