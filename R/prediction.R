# Multi-dataset Prediction analysis (`mlPrediction`) for `jaspMachineLearningNg`.
# Reads primary new dataset (`datasets$data`) + optional serialized trained model
# dataset (`datasets$trainedModel`) emitted via `saveModel` in any Regression or
# Classification analysis. Zero FileSelector controls, zero host disk I/O.

#' Options schema for Prediction (`mlPrediction`).
#' @export
mlPredictionOptions <- do.call(jaspNg::jasp_options, c(
  list(
    predictors                 = jaspNg::opt_vars(default = character(0)),
    predictions_table          = jaspNg::opt_bool(default = TRUE, alias = "predictionsTable"),
    from_index                 = jaspNg::opt_int(default = 1L, min = 1L, alias = "fromIndex"),
    to_index                   = jaspNg::opt_int(default = 20L, min = 1L, alias = "toIndex"),
    predictions_table_features = jaspNg::opt_bool(default = FALSE, alias = "predictionsTableFeatures"),
    table_shap                 = jaspNg::opt_bool(default = FALSE, alias = "tableShap")
  ),
  .ml_export_common_opt_fields()
))

.ml_prediction_step <- jaspNg::jasp_step(cache = "auto") %jasp%
  function(data_view, model_view, matched_orig_cols, matched_safes) {
    jaspNg::jasp_with_sandbox_guards({
      bundle <- tryCatch(.ml_deserialize_model_dataset(model_view), error = function(e) e)
      if (inherits(bundle, "error")) {
        return(list(error = sprintf("Failed to read trained model dataset: %s", conditionMessage(bundle))))
      }

      raw_df <- data_view$to_data_frame(include_row_id = TRUE)
      row_ids <- as.integer(raw_df[["__row_id"]])
      raw_df[["__row_id"]] <- NULL

      work_raw <- data.frame(row.names = seq_len(nrow(raw_df)))
      work_scaled <- data.frame(row.names = seq_len(nrow(raw_df)))
      safe_to_disp <- stats::setNames(bundle$predictor_displays, bundle$predictor_safes)

      for (i in seq_along(matched_safes)) {
        sv <- matched_safes[i]
        oc <- matched_orig_cols[i]
        disp <- unname(safe_to_disp[[sv]])
        ptype <- unname(bundle$predictor_types[[sv]] %||% "numeric")
        raw_col <- raw_df[[oc]]

        if (identical(ptype, "factor")) {
          tr_lvls <- as.character(bundle$factor_levels[[sv]])
          chr_val <- as.character(raw_col)
          non_na <- unique(chr_val[!is.na(chr_val) & nzchar(chr_val)])
          unseen <- setdiff(non_na, tr_lvls)
          if (length(unseen) > 0L) {
            return(list(error = sprintf(
              "Feature '%s' in the new dataset contains level(s) not present in the training set: %s.",
              disp, paste(unseen, collapse = ", ")
            )))
          }
          fac_val <- factor(chr_val, levels = tr_lvls)
          work_raw[[sv]] <- fac_val
          work_scaled[[sv]] <- fac_val
        } else {
          nc <- jaspNg::jasp_coerce_numeric(
            raw_col, label = disp,
            allow_ordinal_labels = TRUE, allow_na = TRUE, allow_inf = TRUE, error_mode = "list"
          )
          if (!isTRUE(nc$ok)) return(list(error = nc$error))
          v <- nc$value
          work_raw[[sv]] <- v
          if (!is.null(bundle$scaling) && sv %in% names(bundle$scaling$centers)) {
            mu <- as.numeric(bundle$scaling$centers[[sv]])
            sdv <- as.numeric(bundle$scaling$scales[[sv]])
            work_scaled[[sv]] <- if (is.finite(sdv) && sdv > 0) (v - mu) / sdv else (v - mu)
          } else {
            work_scaled[[sv]] <- v
          }
        }
      }

      complete_mask <- stats::complete.cases(work_scaled)
      work_raw <- work_raw[complete_mask, bundle$predictor_safes, drop = FALSE]
      work_scaled <- work_scaled[complete_mask, bundle$predictor_safes, drop = FALSE]
      complete_rids <- row_ids[complete_mask]
      rownames(work_raw) <- NULL
      rownames(work_scaled) <- NULL

      if (nrow(work_scaled) == 0L) {
        return(list(error = "No complete rows remain in the new dataset for the required features."))
      }

      preds <- tryCatch(.ml_predict_from_bundle(bundle, work_scaled), error = function(e) e)
      if (inherits(preds, "error")) {
        return(list(error = sprintf("Model prediction failed: %s", conditionMessage(preds))))
      }

      list(
        error            = NULL,
        n_new            = nrow(work_scaled),
        complete_row_ids = complete_rids,
        hard             = preds$hard,
        soft             = preds$soft,
        raw_features     = work_raw,
        scaled_features  = work_scaled
      )
    })
  }

.ml_pred_emit_summary_table <- function(report, bundle, n_new = NULL,
                                        missing_vars = character(0), unused_vars = character(0)) {
  purpose_lbl <- if (identical(bundle$purpose, "classification")) "Classification" else "Regression"
  alg <- bundle$algorithm
  meta <- bundle$meta %||% list()

  cols <- list(jaspNg::jasp_col("model", "Method", "string"))
  row <- list(model = bundle$model_type_label %||% alg)

  if (identical(alg, "knn") && !is.null(meta$k)) {
    cols[[length(cols) + 1L]] <- jaspNg::jasp_col("nn", "Nearest Neighbors", "int")
    row$nn <- jaspNg::jasp_cell_int(meta$k)
  } else if (identical(alg, "lda") && !is.null(meta$n_ld)) {
    cols[[length(cols) + 1L]] <- jaspNg::jasp_col("ld", "Linear Discriminants", "int")
    row$ld <- jaspNg::jasp_cell_int(meta$n_ld)
  } else if (identical(alg, "boosting")) {
    cols[[length(cols) + 1L]] <- jaspNg::jasp_col("trees", "Trees", "int")
    cols[[length(cols) + 1L]] <- jaspNg::jasp_col("shrinkage", "Shrinkage", "number")
    row$trees <- jaspNg::jasp_cell_int(meta$n_trees)
    row$shrinkage <- jaspNg::jasp_cell_num(meta$shrinkage)
  } else if (identical(alg, "randomForest")) {
    cols[[length(cols) + 1L]] <- jaspNg::jasp_col("trees", "Trees", "int")
    cols[[length(cols) + 1L]] <- jaspNg::jasp_col("mtry", "Features per split", "int")
    row$trees <- jaspNg::jasp_cell_int(meta$n_trees)
    row$mtry <- jaspNg::jasp_cell_int(meta$mtry)
  } else if (identical(alg, "regularized") && !is.null(meta$lambda)) {
    cols[[length(cols) + 1L]] <- jaspNg::jasp_col("lambda", "\u03BB", "number")
    row$lambda <- jaspNg::jasp_cell_num(meta$lambda)
  } else if (identical(alg, "logistic")) {
    cap1 <- function(s) paste0(toupper(substr(s, 1L, 1L)), substr(s, 2L, nchar(s)))
    cols[[length(cols) + 1L]] <- jaspNg::jasp_col("family", "Family", "string")
    cols[[length(cols) + 1L]] <- jaspNg::jasp_col("link", "Link", "string")
    row$family <- jaspNg::jasp_cell_str(cap1(as.character(meta$family %||% "binomial")))
    row$link <- jaspNg::jasp_cell_str(cap1(as.character(meta$link %||% "logit")))
  } else if (identical(alg, "decisionTree") && !is.null(meta$penalty)) {
    cols[[length(cols) + 1L]] <- jaspNg::jasp_col("penalty", "Complexity penalty", "number")
    row$penalty <- jaspNg::jasp_cell_num(meta$penalty)
  } else if (identical(alg, "svm") && !is.null(meta$cost)) {
    cols[[length(cols) + 1L]] <- jaspNg::jasp_col("cost", "Violation cost", "number")
    row$cost <- jaspNg::jasp_cell_num(meta$cost)
  } else if (identical(alg, "naiveBayes") && !is.null(meta$laplace)) {
    cols[[length(cols) + 1L]] <- jaspNg::jasp_col("smoothing", "Smoothing", "number")
    row$smoothing <- jaspNg::jasp_cell_num(meta$laplace)
  } else if (identical(alg, "neuralNetwork") && !is.null(meta$structure)) {
    cols[[length(cols) + 1L]] <- jaspNg::jasp_col("layers", "Hidden Layers", "int")
    cols[[length(cols) + 1L]] <- jaspNg::jasp_col("nodes", "Nodes", "int")
    row$layers <- jaspNg::jasp_cell_int(length(meta$structure))
    row$nodes <- jaspNg::jasp_cell_int(sum(meta$structure))
  }

  cols[[length(cols) + 1L]] <- jaspNg::jasp_col("ntrain", "n(Train)", "int")
  cols[[length(cols) + 1L]] <- jaspNg::jasp_col("nnew",   "n(New)",   "int")
  row$ntrain <- jaspNg::jasp_cell_int(bundle$n_train)
  row$nnew   <- jaspNg::jasp_cell_int(n_new)

  fns <- c(
    if (is.null(bundle$scaling)) {
      "The features in the new data are unscaled, consistent with the training set."
    } else {
      "The features in the new data are scaled the same as those in the training set."
    }
  )
  if (length(missing_vars) > 0L) {
    fns <- c(fns, sprintf(
      "The trained model is not applied because the following features are missing: %s.",
      paste(missing_vars, collapse = ", ")
    ))
  }
  if (length(unused_vars) > 0L) {
    fns <- c(fns, sprintf(
      "The following features are unused because they are not a feature variable in the trained model: %s.",
      paste(unused_vars, collapse = ", ")
    ))
  }

  report$table(
    id = "model_summary",
    title = sprintf("Loaded Model: %s", purpose_lbl),
    columns = cols,
    rows = list(row),
    footnotes = fns
  )
}

#' Machine Learning Prediction analysis (multi-dataset: `data` + optional `trainedModel`).
#' @export
mlPrediction <- jaspNg::jasp_analysis(
  "mlPrediction",
  options = mlPredictionOptions,
  input_mode = "multi"
) %jasp% function(datasets, opts) {
  report <- jaspNg::jasp_report()

  primary_ds <- jaspNg::jasp_resolve_dataset(datasets, slot = "data", index = 1L, fallback_first = TRUE)
  model_ds <- jaspNg::jasp_resolve_dataset(datasets, slot = "trainedModel")

  if (!.ml_is_trained_model_dataset(model_ds)) {
    if (.ml_is_trained_model_dataset(primary_ds)) {
      p_cols <- if (!is.null(primary_ds$fingerprints$ordered_fields) &&
                    length(primary_ds$fingerprints$ordered_fields) > 0L) {
        primary_ds$fingerprints$ordered_fields
      } else {
        primary_ds$columns
      }
      swapped_bundle <- tryCatch(.ml_deserialize_model_dataset(primary_ds$select(p_cols)), error = function(e) NULL)
      if (!is.null(swapped_bundle)) {
        .ml_pred_emit_summary_table(
          report, swapped_bundle, n_new = NULL,
          missing_vars = as.character(swapped_bundle$predictor_displays),
          unused_vars = character(0)
        )
      }
      report$callout(
        id = "prediction_hint",
        content = "The dataset currently bound to 'data' is a trained model, while 'trainedModel' is missing or not a trained model. Please bind the saved model dataset to the 'trainedModel' slot and bind your new observations to the 'data' slot.",
        level = "info",
        title = "Bind Trained Model to 'trainedModel' Slot"
      )
      return(report)
    }

    report$callout(
      id = "prediction_hint",
      content = "Attach a saved trained model dataset to the optional 'trainedModel' input slot (exported via 'Save trained model' in any Regression or Classification analysis) and select the matching feature columns.",
      level = "info",
      title = "Trained Model Required"
    )
    report$table(
      id = "model_summary",
      title = "Loaded Model",
      columns = list(jaspNg::jasp_col("method", "Method", "string")),
      rows = list()
    )
    return(report)
  }

  if (is.null(primary_ds)) {
    report$callout(
      id = "data_hint",
      content = "Attach a target dataset to the 'data' input slot to generate predictions.",
      level = "info",
      title = "New Dataset Required"
    )
    return(report)
  }

  # Read model bundle metadata
  m_cols <- if (!is.null(model_ds$fingerprints$ordered_fields) && length(model_ds$fingerprints$ordered_fields) > 0L) {
    model_ds$fingerprints$ordered_fields
  } else {
    model_ds$columns
  }
  model_view <- model_ds$select(m_cols)
  bundle <- tryCatch(.ml_deserialize_model_dataset(model_view), error = function(e) e)
  if (inherits(bundle, "error")) {
    report$callout(
      id = "model_load_error",
      content = sprintf("The dataset supplied to 'trainedModel' is not a valid JASP ML trained model: %s", conditionMessage(bundle)),
      level = "error",
      title = "Invalid Trained Model Dataset"
    )
    return(report)
  }

  # Match selected predictor columns by decoded display name against trained model predictors
  sel_preds <- unique(.ml_nonempty_str(opts$predictors))
  sel_displays <- if (length(sel_preds) > 0L) {
    vapply(sel_preds, primary_ds$display_name, character(1L), USE.NAMES = FALSE)
  } else {
    character(0)
  }

  req_displays <- as.character(bundle$predictor_displays)
  missing_vars <- setdiff(req_displays, sel_displays)
  unused_vars  <- setdiff(sel_displays, req_displays)
  is_cls <- identical(bundle$purpose, "classification")

  if (length(missing_vars) > 0L) {
    .ml_pred_emit_summary_table(report, bundle, n_new = NULL,
                                missing_vars = missing_vars, unused_vars = unused_vars)
    if (isTRUE(opts$predictions_table)) {
      report$table(
        id = "predictions_table",
        title = "Predictions for New Data",
        columns = list(
          jaspNg::jasp_col("row",  "Case",      "int"),
          jaspNg::jasp_col("pred", "Predicted", if (is_cls) "string" else "number")
        ),
        rows = list(),
        footnotes = c("Select all required features matching the trained model to compute predictions.")
      )
    }
    return(report)
  }

  # Map each required bundle feature to its column token in primary_ds
  match_idx <- match(req_displays, sel_displays)
  matched_orig <- sel_preds[match_idx]
  matched_safes <- as.character(bundle$predictor_safes)
  data_view <- primary_ds$select(matched_orig)

  res <- .ml_prediction_step(
    data_view         = data_view,
    model_view        = model_view,
    matched_orig_cols = matched_orig,
    matched_safes     = matched_safes
  )
  if (!is.null(res$error)) {
    .ml_pred_emit_summary_table(report, bundle, n_new = NULL,
                                missing_vars = missing_vars, unused_vars = unused_vars)
    report$callout(id = "prediction_error", content = res$error, level = "error", title = "Prediction Error")
    return(report)
  }

  # 1. Loaded Model Summary Table
  .ml_pred_emit_summary_table(report, bundle, n_new = res$n_new,
                              missing_vars = character(0), unused_vars = unused_vars)

  # 2. Predictions for New Data Table (bounded by fromIndex..toIndex)
  from_i <- max(1L, min(as.integer(opts$from_index), as.integer(opts$to_index), res$n_new))
  to_i   <- max(from_i, min(as.integer(opts$to_index), res$n_new))
  idx_seq <- seq.int(from_i, to_i)

  if (isTRUE(opts$predictions_table)) {
    p_cols <- list(
      jaspNg::jasp_col("row",  "Case",      "int"),
      jaspNg::jasp_col("pred", "Predicted", if (is_cls) "string" else "number")
    )
    if (isTRUE(opts$predictions_table_features)) {
      for (j in seq_along(matched_safes)) {
        sv <- matched_safes[j]
        ft <- unname(bundle$predictor_types[[sv]] %||% "numeric")
        p_cols[[length(p_cols) + 1L]] <- jaspNg::jasp_col(
          sv, req_displays[j], if (identical(ft, "factor")) "string" else "number"
        )
      }
    }
    p_df <- data.frame(
      row  = as.integer(idx_seq),
      pred = if (is_cls) as.character(res$hard[idx_seq]) else as.numeric(res$hard[idx_seq]),
      stringsAsFactors = FALSE
    )
    if (isTRUE(opts$predictions_table_features)) {
      for (sv in matched_safes) {
        v <- res$raw_features[[sv]][idx_seq]
        p_df[[sv]] <- if (is.factor(v) || is.character(v)) as.character(v) else as.numeric(v)
      }
    }
    report$table(id = "predictions_table", title = "Predictions for New Data", columns = p_cols, rows = p_df)
  }

  # 3. Additive Explanations (SHAP) Table for New Cases
  if (isTRUE(opts$table_shap)) {
    if (is.null(bundle$train_sample) || is.null(bundle$train_y)) {
      report$callout(id = "shap_unavailable",
                     content = "Additive explanations are unavailable because the saved model does not contain training reference observations.",
                     level = "info", title = "Additive Explanations")
    } else {
      safe_to_disp <- stats::setNames(req_displays, matched_safes)
      if (is_cls) {
        .ml_emit_cls_shap_table(
          report          = report,
          algorithm       = bundle$algorithm,
          model           = bundle$model,
          train_x         = bundle$train_sample[, matched_safes, drop = FALSE],
          train_y         = bundle$train_y,
          test_x          = res$scaled_features[, matched_safes, drop = FALSE],
          target_levels   = as.character(bundle$target_levels),
          predictor_safes = matched_safes,
          safe_to_display = safe_to_disp,
          from_idx        = from_i,
          to_idx          = to_i,
          set_seed        = TRUE,
          seed            = 1L,
          meta            = bundle$meta %||% list(),
          title           = "Additive Explanations for Predictions of New Cases"
        )
      } else {
        prep_stub <- list(predictor_safes = matched_safes, safe_to_display = safe_to_disp)
        .ml_emit_shap_table(
          report    = report,
          algorithm = bundle$algorithm,
          model     = bundle$model,
          train_x   = bundle$train_sample[, matched_safes, drop = FALSE],
          train_y   = bundle$train_y,
          test_x    = res$scaled_features[, matched_safes, drop = FALSE],
          prep      = prep_stub,
          from_idx  = from_i,
          to_idx    = to_i,
          set_seed  = TRUE,
          seed      = 1L,
          meta      = bundle$meta %||% list()
        )
      }
    }
  }

  # 4. Declarative Output Columns (hard predictions + optional classification probabilities)
  if (isTRUE(opts$add_predictions) && nzchar(trimws(opts$predictions_column))) {
    col_nm <- trimws(opts$predictions_column)
    if (is_cls) {
      tlvls <- as.character(bundle$target_levels)
      jaspNg::jasp_emit_output_column(
        report      = report,
        target      = primary_ds,
        key         = "predictions",
        name        = col_nm,
        values      = factor(as.character(res$hard), levels = tlvls),
        row_ids     = as.integer(res$complete_row_ids),
        column_type = "nominal",
        levels      = tlvls,
        description = sprintf("Predicted %s (%s)", bundle$target_display, bundle$model_type_label)
      )
      if (isTRUE(opts$add_probabilities) && !is.null(res$soft)) {
        soft_mat <- as.matrix(res$soft)
        for (j in seq_along(tlvls)) {
          cls_nm <- tlvls[j]
          jaspNg::jasp_emit_output_column(
            report      = report,
            target      = primary_ds,
            key         = sprintf("prob_%d", j),
            name        = cls_nm,
            prefix      = col_nm,
            values      = as.numeric(soft_mat[, j]),
            row_ids     = as.integer(res$complete_row_ids),
            column_type = "scale",
            description = sprintf("Predicted probability for class '%s' (%s)", cls_nm, bundle$model_type_label)
          )
        }
      }
    } else {
      jaspNg::jasp_emit_output_column(
        report      = report,
        target      = primary_ds,
        key         = "predictions",
        name        = col_nm,
        values      = as.numeric(res$hard),
        row_ids     = as.integer(res$complete_row_ids),
        column_type = "scale",
        description = sprintf("Predicted %s (%s)", bundle$target_display, bundle$model_type_label)
      )
    }
  }

  report
}
