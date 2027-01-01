# Shared helpers for `jaspMachineLearningNg` (Regression, Classification,
# Multi-Dataset Prediction, and Unsupervised Clustering).
# Built on Phase 1 shared primitives in `jaspNg`, `jaspGraphsNg`, and `jaspStatsNg`:
# strictly single-process, sandbox-safe, D11-safe, zero disk I/O, zero Rplots.pdf leaks.

`%||%` <- function(a, b) if (is.null(a)) b else a

# ── Sandbox guards & kknn contrast scoping ────────────────────────────────────

# kknn::kknn / train.kknn / cv.kknn invoke stats::model.matrix() which looks up
# "contr.dummy" and "contr.ordinal" on the search path by name. Attach a tiny
# ephemeral environment only for the duration of the kknn call.
.ml_with_kknn_contrasts <- function(expr) {
  env_name <- "jaspMLNg_kknn_contrasts"
  if (!(env_name %in% search())) {
    env <- new.env(parent = emptyenv())
    env$contr.dummy <- kknn::contr.dummy
    env$contr.ordinal <- kknn::contr.ordinal
    base::attach(env, name = env_name, warn.conflicts = FALSE)
    on.exit({
      if (env_name %in% search()) {
        try(base::detach(env_name, character.only = TRUE), silent = TRUE)
      }
    }, add = TRUE)
  }
  force(expr)
}

# Thin helper routing stdout + message capture through jaspNg::jasp_with_sandbox_guards()
# while also suppressing noisy CRAN warnings (gbm multinomial/OOB, glm/VGAM convergence).
.ml_quiet <- function(expr) {
  jaspNg::jasp_with_sandbox_guards(
    suppressWarnings(force(expr)),
    single_core = FALSE,
    null_device = FALSE,
    quiet = TRUE
  )
}

.ml_prop <- function(x, default = 0.2) {
  v <- suppressWarnings(as.numeric(x)[1L])
  if (is.na(v) || !is.finite(v)) return(default)
  if (v > 1 && v <= 100) v <- v / 100
  max(0, min(1, v))
}

.ml_ci_level <- function(x, default = 0.95) {
  v <- suppressWarnings(as.numeric(x)[1L])
  if (is.na(v) || !is.finite(v)) return(default)
  if (v > 1 && v < 100) v <- v / 100
  if (v <= 0 || v >= 1) return(default)
  v
}

.ml_nonempty_str <- function(x) {
  if (is.null(x) || length(x) == 0L) return(character(0))
  s <- as.character(unlist(x, use.names = FALSE))
  s[!is.na(s) & nzchar(trimws(s))]
}

.ml_save_model_footnote <- function(opts) {
  if (!isTRUE(opts$save_model)) return(character(0))
  title <- trimws(as.character(opts$saved_model_title %||% "")[1L])
  sprintf("The trained model is exported as dataset '%s'.", if (nzchar(title)) title else "Trained ML Model")
}

# Thin Base64 wrappers backed by jsonlite (retained for unit test compatibility)
.ml_base64_encode <- function(raw_vec) {
  if (!is.raw(raw_vec)) stop("Expected a raw vector for base64 encoding.", call. = FALSE)
  if (length(raw_vec) == 0L) return("")
  gsub("[\\r\\n]+", "", jsonlite::base64_enc(raw_vec), perl = TRUE)
}

.ml_base64_decode <- function(str) {
  s <- gsub("[\\r\\n\\s]+", "", paste(as.character(str), collapse = ""), perl = TRUE)
  if (!nzchar(s)) return(raw(0))
  jsonlite::base64_dec(s)
}

# Decode model term / coefficient / dummy column names via jaspNg::jasp_decode_model_term()
# with fallback for numeric-labeled character predictors lacking Arrow dictionary levels.
.ml_decode_model_terms <- function(raw_names, prep, extra_levels = NULL) {
  if (length(raw_names) == 0L) return(character(0))
  am <- list(to_orig = prep$safe_to_orig)
  decoded <- jaspNg::jasp_decode_model_term(raw_names, alias_map = am, data = prep$sub_view)

  fl_map <- extra_levels %||% prep$factor_levels
  if (length(fl_map) == 0L) return(decoded)
  for (i in seq_along(raw_names)) {
    if (!identical(decoded[i], raw_names[i])) next
    rn <- raw_names[i]
    for (fn in names(fl_map)) {
      if (startsWith(rn, fn)) {
        lvl <- substr(rn, nchar(fn) + 1L, nchar(rn))
        if (lvl %in% fl_map[[fn]]) {
          decoded[i] <- sprintf("%s (%s)", unname(prep$safe_to_display[[fn]] %||% fn), lvl)
          break
        }
      }
    }
  }
  decoded
}

.ml_is_categorical_col <- function(col_vec, meta = NULL) {
  mtype <- tolower(as.character((meta$column_type %||% meta$type %||% "")[1L]))
  if (is.factor(col_vec) || is.character(col_vec)) {
    if (identical(mtype, "scale")) return(FALSE)
    return(TRUE)
  }
  mtype %in% c("nominal", "ordinal")
}

# ── Supervised data preparation (D11-safe, scaling, validation) ───────────────

.ml_prepare_supervised_data <- function(data,
                                        target_col,
                                        predictor_cols,
                                        weights_col = NULL,
                                        indicator_col = NULL,
                                        holdout_mode = "holdoutManual",
                                        scale_vars = TRUE,
                                        allow_nominal_predictors = TRUE,
                                        purpose = c("regression", "classification")) {
  purpose <- match.arg(purpose)
  target_col <- .ml_nonempty_str(target_col)
  target_col <- if (length(target_col) >= 1L) target_col[1L] else NULL
  predictor_cols <- unique(.ml_nonempty_str(predictor_cols))
  weights_col <- .ml_nonempty_str(weights_col)
  weights_col <- if (length(weights_col) >= 1L) weights_col[1L] else NULL
  use_indicator <- identical(holdout_mode, "testSetIndicator") && length(.ml_nonempty_str(indicator_col)) >= 1L
  indicator_col <- if (use_indicator) .ml_nonempty_str(indicator_col)[1L] else NULL

  if (is.null(target_col) || length(predictor_cols) == 0L) {
    return(list(ready = FALSE, error = NULL))
  }

  if (!is.null(indicator_col) && indicator_col %in% predictor_cols) {
    return(list(
      ready = FALSE,
      error = sprintf(
        "The variable '%s' cannot be both a feature and a test set indicator.",
        data$display_name(indicator_col)
      )
    ))
  }

  needed_cols <- unique(c(target_col, predictor_cols, weights_col, indicator_col))
  sub_view <- data$select(needed_cols)
  raw_df <- sub_view$to_data_frame(include_row_id = TRUE)
  row_ids <- as.integer(raw_df[["__row_id"]])
  raw_df[["__row_id"]] <- NULL

  # Alias map: y for target, x1..xp for predictors, w_ml for weights, ind_ml for indicator
  pred_map <- jaspNg::jasp_alias_map(predictor_cols, prefix = "x")
  target_safe <- "y"
  pred_safes <- unname(pred_map$to_safe[predictor_cols])
  weights_safe <- if (!is.null(weights_col)) "w_ml" else NULL
  ind_safe <- if (!is.null(indicator_col)) "ind_ml" else NULL

  safe_to_orig <- stats::setNames(c(target_col, predictor_cols), c(target_safe, pred_safes))
  orig_to_safe <- stats::setNames(c(target_safe, pred_safes), c(target_col, predictor_cols))
  safe_to_display <- stats::setNames(
    vapply(c(target_col, predictor_cols), data$display_name, character(1L), USE.NAMES = FALSE),
    c(target_safe, pred_safes)
  )

  work_df <- data.frame(row.names = seq_len(nrow(raw_df)))
  target_levels <- NULL
  if (purpose == "regression") {
    tc <- jaspNg::jasp_coerce_numeric(
      raw_df[[target_col]], label = data$display_name(target_col),
      allow_ordinal_labels = TRUE, allow_na = TRUE, allow_inf = TRUE, error_mode = "list"
    )
    if (!isTRUE(tc$ok)) return(list(ready = FALSE, error = tc$error))
    work_df[[target_safe]] <- tc$value
  } else {
    t_fac <- jaspNg::jasp_to_factor(raw_df[[target_col]])
    target_levels <- levels(t_fac)
    work_df[[target_safe]] <- t_fac
  }

  pred_types <- stats::setNames(character(length(pred_safes)), pred_safes)
  factor_levels <- list()
  for (i in seq_along(predictor_cols)) {
    p_orig <- predictor_cols[i]
    p_safe <- pred_safes[i]
    p_disp <- safe_to_display[[p_safe]]
    p_meta <- tryCatch(data$column_meta(p_orig), error = function(e) NULL)
    is_cat <- .ml_is_categorical_col(raw_df[[p_orig]], p_meta)

    if (is_cat && isTRUE(allow_nominal_predictors)) {
      fac <- jaspNg::jasp_to_factor(raw_df[[p_orig]])
      work_df[[p_safe]] <- fac
      pred_types[[p_safe]] <- "factor"
      factor_levels[[p_safe]] <- levels(fac)
    } else {
      pc <- jaspNg::jasp_coerce_numeric(
        raw_df[[p_orig]], label = p_disp,
        allow_ordinal_labels = TRUE, allow_na = TRUE, allow_inf = TRUE, error_mode = "list"
      )
      if (!isTRUE(pc$ok)) {
        if (!isTRUE(allow_nominal_predictors)) {
          return(list(ready = FALSE, error = sprintf("Feature '%s' must be numeric for this algorithm.", p_disp)))
        }
        return(list(ready = FALSE, error = pc$error))
      }
      work_df[[p_safe]] <- pc$value
      pred_types[[p_safe]] <- "numeric"
    }
  }

  if (!is.null(weights_col)) {
    wc <- jaspNg::jasp_coerce_numeric(
      raw_df[[weights_col]], label = data$display_name(weights_col),
      allow_ordinal_labels = TRUE, allow_na = TRUE, allow_inf = TRUE, error_mode = "list"
    )
    if (!isTRUE(wc$ok)) return(list(ready = FALSE, error = wc$error))
    work_df[[weights_safe]] <- wc$value
  }

  if (!is.null(indicator_col)) {
    ic <- jaspNg::jasp_coerce_numeric(
      raw_df[[indicator_col]], label = data$display_name(indicator_col),
      allow_ordinal_labels = TRUE, allow_na = TRUE, allow_inf = TRUE, error_mode = "list"
    )
    if (!isTRUE(ic$ok)) return(list(ready = FALSE, error = ic$error))
    work_df[[ind_safe]] <- ic$value
  }

  complete_mask <- stats::complete.cases(work_df)
  work_df <- work_df[complete_mask, , drop = FALSE]
  complete_row_ids <- row_ids[complete_mask]
  rownames(work_df) <- NULL

  if (nrow(work_df) < 2L) {
    return(list(ready = FALSE, error = "Not enough complete observations (at least 2 complete rows are required)."))
  }

  check_cols <- c(if (purpose == "regression") target_safe else character(0), pred_safes[pred_types == "numeric"])
  for (cn in check_cols) {
    v <- work_df[[cn]]
    if (any(is.infinite(v))) {
      return(list(ready = FALSE, error = sprintf("Variable '%s' contains infinite values.", safe_to_display[[cn]])))
    }
    if (length(unique(v)) < 2L) {
      return(list(ready = FALSE, error = sprintf("Variable '%s' has zero variance after removing missing values.", safe_to_display[[cn]])))
    }
  }

  for (cn in pred_safes[pred_types == "factor"]) {
    lv <- jaspNg::jasp_factor_levels(work_df[[cn]], observed_only = TRUE)
    work_df[[cn]] <- factor(as.character(work_df[[cn]]), levels = lv)
    factor_levels[[cn]] <- lv
    if (length(lv) < 2L) {
      return(list(ready = FALSE, error = sprintf("Feature '%s' has fewer than 2 observed levels.", safe_to_display[[cn]])))
    }
    if (length(lv) == nrow(work_df)) {
      return(list(
        ready = FALSE,
        error = sprintf(
          "There is only one observation in each level of the factor '%s'; please remove this factor as a feature.",
          safe_to_display[[cn]]
        )
      ))
    }
  }

  if (purpose == "classification") {
    tlv <- jaspNg::jasp_factor_levels(work_df[[target_safe]], observed_only = TRUE)
    work_df[[target_safe]] <- factor(as.character(work_df[[target_safe]]), levels = tlv)
    target_levels <- tlv
    if (length(tlv) < 2L) {
      return(list(ready = FALSE, error = "The target variable must have at least 2 observed classes."))
    }
  }

  weights_vec <- NULL
  if (!is.null(weights_safe)) {
    w <- work_df[[weights_safe]]
    if (any(is.infinite(w)) || any(w < 0)) {
      return(list(ready = FALSE, error = sprintf("Weights variable '%s' must contain finite non-negative values.", data$display_name(weights_col))))
    }
    weights_vec <- w
    work_df[[weights_safe]] <- NULL
  }

  indicator_vec <- NULL
  if (!is.null(ind_safe)) {
    ind <- work_df[[ind_safe]]
    uind <- sort(unique(ind))
    if (length(uind) != 2L || !all(c(0, 1) %in% uind)) {
      return(list(ready = FALSE, error = "The test set indicator must be binary, containing only 0 (train/validation) and 1 (test)."))
    }
    indicator_vec <- as.integer(ind)
    work_df[[ind_safe]] <- NULL
  }

  scaling <- NULL
  num_preds <- pred_safes[pred_types == "numeric"]
  if (isTRUE(scale_vars) && length(num_preds) > 0L) {
    centers <- stats::setNames(numeric(length(num_preds)), num_preds)
    scales <- stats::setNames(numeric(length(num_preds)), num_preds)
    for (cn in num_preds) {
      mu <- mean(work_df[[cn]])
      sdv <- stats::sd(work_df[[cn]])
      centers[[cn]] <- mu
      scales[[cn]] <- sdv
      work_df[[cn]] <- if (is.finite(sdv) && sdv > 0) (work_df[[cn]] - mu) / sdv else (work_df[[cn]] - mu)
    }
    scaling <- list(centers = centers, scales = scales)
  }

  list(
    ready              = TRUE,
    error              = NULL,
    df                 = work_df,
    complete_row_ids   = complete_row_ids,
    target_col         = target_col,
    target_safe        = target_safe,
    target_display     = safe_to_display[[target_safe]],
    target_levels      = target_levels,
    predictor_cols     = predictor_cols,
    predictor_safes    = pred_safes,
    predictor_displays = unname(safe_to_display[pred_safes]),
    predictor_types    = pred_types,
    factor_levels      = factor_levels,
    safe_to_orig       = safe_to_orig,
    orig_to_safe       = orig_to_safe,
    safe_to_display    = safe_to_display,
    weights            = weights_vec,
    indicator          = indicator_vec,
    scaling            = scaling,
    sub_view           = sub_view
  )
}

# ── Train / Validation / Test split & factor level check ──────────────────────

.ml_check_new_factor_levels <- function(train_df, eval_df, set_type, safe_to_display, predictor_safes) {
  bad_msgs <- character(0)
  for (cn in predictor_safes) {
    if (!is.factor(eval_df[[cn]])) next
    missing_lvls <- setdiff(unique(as.character(eval_df[[cn]])), unique(as.character(train_df[[cn]])))
    if (length(missing_lvls) > 0L) {
      bad_msgs <- c(bad_msgs, sprintf("Factor: %s; Levels: %s", safe_to_display[[cn]], paste(missing_lvls, collapse = ", ")))
    }
  }
  if (length(bad_msgs) > 0L) {
    set_label <- switch(set_type, "test" = "test set", "validation" = "validation set", "new dataset")
    return(sprintf(
      "Some factors in the %s have levels that do not appear in the training set. Please use a different split/seed or remove rows with: %s",
      set_label, paste(bad_msgs, collapse = "; ")
    ))
  }
  NULL
}

.ml_split_indices <- function(n,
                              holdout_data = "holdoutManual",
                              test_data_manual = 0.2,
                              indicator = NULL,
                              model_optimization = "manual",
                              validation_data_manual = 0.2) {
  if (identical(holdout_data, "testSetIndicator") && !is.null(indicator)) {
    train_valid_idx <- which(indicator == 0L)
  } else {
    p_test <- .ml_prop(test_data_manual, 0.2)
    n_tv <- max(1L, min(n - 1L, as.integer(ceiling((1 - p_test) * n))))
    train_valid_idx <- sample.int(n, size = n_tv)
  }
  test_idx <- setdiff(seq_len(n), train_valid_idx)
  test_indicator <- rep.int(1L, n)
  test_indicator[train_valid_idx] <- 0L

  valid_rel_idx <- integer(0)
  train_idx <- train_valid_idx
  valid_idx <- integer(0)
  if (!identical(model_optimization, "manual") && length(train_valid_idx) >= 2L) {
    p_val <- .ml_prop(validation_data_manual, 0.2)
    n_val <- max(1L, min(length(train_valid_idx) - 1L, as.integer(ceiling(p_val * length(train_valid_idx)))))
    valid_rel_idx <- sample.int(length(train_valid_idx), size = n_val)
    valid_idx <- train_valid_idx[valid_rel_idx]
    train_idx <- train_valid_idx[-valid_rel_idx]
  }

  list(
    train_valid_idx = as.integer(train_valid_idx),
    train_idx       = as.integer(train_idx),
    valid_idx       = as.integer(valid_idx),
    valid_rel_idx   = as.integer(valid_rel_idx),
    test_idx        = as.integer(test_idx),
    test_indicator  = test_indicator
  )
}

# ── Model cleaning & artifact dataset codec (via jaspNg Phase 1 primitives) ───

.ml_strip_fn_envs <- function(obj, depth = 0L, max_depth = 8L) {
  if (depth >= max_depth || is.null(obj)) return(obj)
  if (is.function(obj)) {
    env <- environment(obj)
    if (!is.null(env) && !isNamespace(env) && !identical(env, baseenv()) && !identical(env, globalenv())) {
      environment(obj) <- baseenv()
    }
    return(obj)
  }
  if (is.list(obj) && !isS4(obj)) {
    attrs <- attributes(obj)
    raw_list <- unclass(obj)
    changed <- FALSE
    for (i in seq_along(raw_list)) {
      el <- raw_list[[i]]
      if (is.function(el) || (is.list(el) && !is.data.frame(el))) {
        raw_list[[i]] <- .ml_strip_fn_envs(el, depth + 1L, max_depth)
        changed <- TRUE
      }
    }
    if (changed) {
      attributes(raw_list) <- attrs
      return(raw_list)
    }
  }
  obj
}

.ml_clean_model_for_export <- function(model) {
  m <- .ml_strip_fn_envs(jaspNg::jasp_strip_model_env(model))
  if (inherits(m, "lm") || inherits(m, "rpart") || inherits(m, "nn")) {
    m$call <- NULL
  }
  m
}

.ml_build_model_bundle <- function(purpose,
                                   algorithm,
                                   model_type_label,
                                   model,
                                   prep,
                                   n_train,
                                   meta = list(),
                                   train_df = NULL,
                                   train_y = NULL,
                                   target_levels = NULL) {
  train_sample <- NULL
  train_y_sub <- NULL
  if (!is.null(train_df) && nrow(train_df) > 0L) {
    idx <- seq_len(min(nrow(train_df), 500L))
    train_sample <- as.data.frame(train_df[idx, prep$predictor_safes, drop = FALSE])
    rownames(train_sample) <- NULL
    if (!is.null(train_y)) train_y_sub <- train_y[idx]
  }

  list(
    format_version     = 1L,
    purpose            = as.character(purpose)[1L],
    algorithm          = as.character(algorithm)[1L],
    model_type_label   = as.character(model_type_label)[1L],
    model              = .ml_clean_model_for_export(model),
    target_display     = prep$target_display,
    target_safe        = prep$target_safe,
    predictor_displays = unname(as.character(prep$predictor_displays)),
    predictor_safes    = unname(as.character(prep$predictor_safes)),
    predictor_types    = prep$predictor_types,
    factor_levels      = prep$factor_levels,
    target_levels      = target_levels,
    scaling            = prep$scaling,
    n_train            = as.integer(n_train),
    meta               = meta,
    train_sample       = train_sample,
    train_y            = train_y_sub
  )
}

.ml_serialize_model_dataset <- function(model_bundle, chunk_size = 16000L) {
  if (!is.list(model_bundle) || is.null(model_bundle$algorithm)) {
    stop("model_bundle must be a valid list created by .ml_build_model_bundle().", call. = FALSE)
  }
  jaspNg::jasp_encode_artifact_dataset(
    obj        = model_bundle,
    format     = "jaspML_v1_gz_b64",
    meta       = list(
      algorithm = as.character(model_bundle$algorithm)[1L],
      purpose   = as.character(model_bundle$purpose)[1L]
    ),
    chunk_size = max(1000L, as.integer(chunk_size)[1L])
  )
}

.ml_rpart_n_splits <- function(fit) {
  if (is.null(fit)) return(0L)
  if (!is.null(fit$frame) && is.data.frame(fit$frame) && "var" %in% names(fit$frame)) {
    return(as.integer(sum(as.character(fit$frame$var) != "<leaf>")))
  }
  if (!is.null(fit$cptable) && is.matrix(fit$cptable) && nrow(fit$cptable) > 0L &&
      "nsplit" %in% colnames(fit$cptable)) {
    return(as.integer(fit$cptable[nrow(fit$cptable), "nsplit"]))
  }
  0L
}

.ml_is_trained_model_dataset <- function(ds) {
  if (is.null(ds)) return(FALSE)
  req_cols <- c("chunk_index", "total_chunks", "format", "meta_json", "payload")
  cols <- if (is.data.frame(ds)) {
    names(ds)
  } else if ((is.environment(ds) || is.list(ds)) && !is.null(ds[["columns"]])) {
    as.character(ds[["columns"]])
  } else {
    character(0)
  }
  if (length(cols) < length(req_cols)) return(FALSE)
  if (all(req_cols %in% cols)) return(TRUE)
  disp_fn <- if (is.environment(ds) || is.list(ds)) ds[["display_name"]] else NULL
  disp_names <- vapply(cols, function(cn) {
    d <- if (is.function(disp_fn)) tryCatch(disp_fn(cn), error = function(e) cn) else cn
    d <- if (is.character(d) && length(d) == 1L && !is.na(d) && nzchar(d)) d else cn
    jaspNg::jasp_decode(d)
  }, character(1L), USE.NAMES = FALSE)
  all(req_cols %in% disp_names)
}

.ml_deserialize_model_dataset <- function(ds) {
  if (is.null(ds)) {
    stop("Trained model dataset is NULL.", call. = FALSE)
  }
  # Ensure D11-encoded artifact column names are decoded to display names before delegating
  src <- ds
  if (!is.data.frame(ds) && (is.list(ds) || is.environment(ds)) && is.function(ds$to_data_frame)) {
    req_cols <- c("chunk_index", "total_chunks", "format", "meta_json", "payload")
    ds_cols <- tryCatch(ds$columns, error = function(e) NULL)
    if (!is.character(ds_cols) || !all(req_cols %in% ds_cols)) {
      df <- ds$to_data_frame(include_row_id = FALSE)
      if (is.function(ds$display_name)) {
        names(df) <- vapply(names(df), ds$display_name, character(1L), USE.NAMES = FALSE)
      }
      src <- df
    }
  }
  decoded <- jaspNg::jasp_decode_artifact_dataset(src, expected_format = "jaspML_v1_gz_b64")
  bundle <- decoded$object
  if (!is.list(bundle) || !identical(bundle$format_version, 1L)) {
    stop("Deserialized object is not a valid JASP ML v1 model bundle.", call. = FALSE)
  }
  bundle
}

# ── Unified probability & bundle prediction helpers ───────────────────────────

.ml_gbm_multinomial_probs <- function(fit, newdata, n_trees, target_levels = NULL) {
  raw <- .ml_quiet(gbm::predict.gbm(
    fit, newdata = newdata, n.trees = as.integer(n_trees), type = "response"
  ))
  d <- dim(raw)
  if (length(d) == 3L) {
    mat <- matrix(as.numeric(raw[, , 1L]), nrow = d[1L], ncol = d[2L])
    cn <- dimnames(raw)[[2L]]
    if (!is.null(cn)) colnames(mat) <- cn
  } else if (is.matrix(raw)) {
    mat <- raw
  } else {
    mat <- matrix(as.numeric(raw), nrow = nrow(newdata),
                  ncol = if (!is.null(target_levels)) length(target_levels) else 1L)
  }
  if (is.null(colnames(mat)) && !is.null(target_levels) && ncol(mat) == length(target_levels)) {
    colnames(mat) <- target_levels
  }
  if (!is.null(target_levels) && all(target_levels %in% colnames(mat))) {
    mat <- mat[, target_levels, drop = FALSE]
  }
  mat
}

.ml_nn_cls_encode <- function(df, predictor_safes, target_levels) {
  y_cols <- sprintf("y_cls_%d", seq_along(target_levels))
  y_chr <- as.character(df$y)
  out_df <- as.data.frame(df[, predictor_safes, drop = FALSE])
  for (j in seq_along(target_levels)) {
    out_df[[y_cols[j]]] <- as.numeric(y_chr == target_levels[j])
  }
  form <- stats::as.formula(
    sprintf("%s ~ %s", paste(y_cols, collapse = " + "), paste(predictor_safes, collapse = " + ")),
    env = baseenv()
  )
  list(df = out_df, formula = form, y_cols = y_cols)
}

.ml_nn_cls_predict_probs <- function(model, x_df, target_levels, meta = list()) {
  x_df <- as.data.frame(x_df)
  n_rows <- nrow(x_df)
  vars <- model$model.list$variables
  x_in <- if (!is.null(vars) && all(vars %in% colnames(x_df))) {
    x_df[, vars, drop = FALSE]
  } else {
    x_df
  }
  m <- stats::predict(model, newdata = x_in)
  if (is.null(dim(m))) {
    m <- matrix(as.numeric(m), nrow = n_rows, byrow = TRUE)
  }
  resp_cols <- as.character(model$model.list$response %||% character(0))
  # Map neuralnet output columns to class labels cleanly:
  # 1. Explicit metadata response_levels (when length matches ncol(m))
  # 2. Explicit one-hot columns y_cls_1..y_cls_K ordered by target_levels
  # 3. Fallback for legacy/direct factor-response neuralnet fits where CRAN
  #    neuralnet::neuralnet() builds columns via model.matrix(~response[, 1] - 1)
  #    in levels(factor(resp_cols)) sorted order despite mislabeling model.list$response
  if (!is.null(meta$response_levels) && length(meta$response_levels) == ncol(m)) {
    colnames(m) <- as.character(meta$response_levels)
  } else if (length(resp_cols) == ncol(m) && all(grepl("^y_cls_[0-9]+$", resp_cols))) {
    idx <- as.integer(sub("^y_cls_", "", resp_cols))
    if (all(!is.na(idx) & idx >= 1L & idx <= length(target_levels))) {
      colnames(m) <- target_levels[idx]
    } else if (ncol(m) == length(target_levels)) {
      colnames(m) <- target_levels
    }
  } else if (length(resp_cols) == ncol(m) && all(resp_cols %in% target_levels)) {
    colnames(m) <- levels(factor(resp_cols))
  } else if (ncol(m) == length(target_levels)) {
    colnames(m) <- target_levels
  }
  .ml_align_prob_matrix(m, n_rows = n_rows, target_levels = target_levels)
}

.ml_align_prob_matrix <- function(mat, n_rows, target_levels) {
  if (is.null(mat)) {
    out <- matrix(NA_real_, nrow = n_rows, ncol = length(target_levels))
    colnames(out) <- target_levels
    return(out)
  }
  if (!is.matrix(mat)) {
    mat <- if (is.data.frame(mat)) as.matrix(mat)
           else matrix(as.numeric(mat), nrow = n_rows, ncol = length(target_levels), byrow = TRUE)
  }
  storage.mode(mat) <- "double"
  if (is.null(colnames(mat)) && ncol(mat) == length(target_levels)) colnames(mat) <- target_levels
  if (!is.null(target_levels)) {
    out <- matrix(0, nrow = nrow(mat), ncol = length(target_levels))
    colnames(out) <- target_levels
    common <- intersect(target_levels, colnames(mat))
    if (length(common) > 0L) {
      out[, common] <- mat[, common, drop = FALSE]
    } else if (ncol(mat) == length(target_levels)) {
      out <- mat
      colnames(out) <- target_levels
    }
    mat <- out
  }
  mat
}

.ml_predict_classification_probs <- function(algorithm, model, x_df, target_levels, meta = list()) {
  x_df <- as.data.frame(x_df)
  n_rows <- nrow(x_df)
  mat <- switch(algorithm,
    "boosting" = {
      nt <- as.integer(meta$n_trees %||% model$n.trees)
      .ml_gbm_multinomial_probs(model, x_df, nt, target_levels = target_levels)
    },
    "decisionTree" = stats::predict(model, newdata = x_df, type = "prob"),
    "knn"          = .ml_with_kknn_contrasts(stats::predict(model, newdata = x_df, type = "prob")),
    "lda" = {
      p <- stats::predict(model, newdata = x_df)$posterior
      if (is.null(dim(p))) {
        p <- matrix(as.numeric(p), nrow = n_rows, byrow = TRUE)
        colnames(p) <- target_levels
      }
      p
    },
    "logistic" = {
      fam <- meta$family %||% if (inherits(model, "vglm")) "multinomial" else "binomial"
      if (identical(fam, "binomial")) {
        p1 <- pmin(1, pmax(0, suppressWarnings(as.numeric(stats::predict(model, newdata = x_df, type = "response")))))
        m <- cbind(1 - p1, p1)
        colnames(m) <- target_levels
        m
      } else {
        m <- .ml_quiet(VGAM::predictvglm(model, newdata = x_df, type = "response"))
        if (is.null(dim(m))) m <- matrix(as.numeric(m), nrow = n_rows, byrow = TRUE)
        if (is.null(colnames(m)) && ncol(m) == length(target_levels)) colnames(m) <- target_levels
        m
      }
    },
    "naiveBayes" = {
      m <- stats::predict(model, newdata = x_df, type = "raw")
      if (is.null(dim(m))) {
        m <- matrix(as.numeric(m), nrow = n_rows, byrow = TRUE)
        colnames(m) <- target_levels
      }
      bad <- apply(m, 1L, function(r) any(!is.finite(r)))
      if (any(bad)) m[bad, ] <- 1 / ncol(m)
      m
    },
    "neuralNetwork" = {
      .ml_nn_cls_predict_probs(model, x_df, target_levels = target_levels, meta = meta)
    },
    "randomForest" = stats::predict(model, newdata = x_df, type = "prob"),
    "svm" = {
      p_obj <- stats::predict(model, newdata = x_df, probability = TRUE)
      pr <- attr(p_obj, "probabilities")
      if (is.null(pr)) {
        pr <- matrix(0, nrow = n_rows, ncol = length(target_levels))
        colnames(pr) <- target_levels
        idx <- match(as.character(p_obj), target_levels)
        ok <- !is.na(idx)
        if (any(ok)) pr[cbind(which(ok), idx[ok])] <- 1
      }
      pr
    },
    stop(sprintf("Unsupported classification algorithm '%s'.", algorithm), call. = FALSE)
  )
  .ml_align_prob_matrix(mat, n_rows = n_rows, target_levels = target_levels)
}

.ml_predict_from_bundle <- function(bundle, newdata_safe) {
  alg <- bundle$algorithm
  purpose <- bundle$purpose
  mdl <- bundle$model
  x_df <- as.data.frame(newdata_safe[, bundle$predictor_safes, drop = FALSE])

  if (identical(purpose, "regression")) {
    pred <- switch(alg,
      "boosting" = {
        nt <- as.integer(bundle$meta$n_trees %||% mdl$n.trees)
        as.numeric(.ml_quiet(gbm::predict.gbm(mdl, newdata = x_df, n.trees = nt, type = "response")))
      },
      "knn" = .ml_with_kknn_contrasts(as.numeric(stats::predict(mdl, newdata = x_df))),
      "regularized" = {
        lam <- as.numeric(bundle$meta$lambda %||% mdl$lambda.min)
        as.numeric(stats::predict(mdl, newx = as.matrix(x_df), s = lam, type = "link"))
      },
      "decisionTree" = , "linear" = , "neuralNetwork" = , "randomForest" = , "svm" = {
        as.numeric(stats::predict(mdl, newdata = x_df))
      },
      stop(sprintf("Unsupported regression algorithm '%s' in model bundle.", alg), call. = FALSE)
    )
    return(list(hard = pred, soft = NULL))
  }

  if (identical(purpose, "classification")) {
    tlvls <- as.character(bundle$target_levels)
    soft <- .ml_predict_classification_probs(
      algorithm = alg, model = mdl, x_df = x_df,
      target_levels = tlvls, meta = bundle$meta %||% list()
    )
    hard <- factor(tlvls[max.col(soft, ties.method = "first")], levels = tlvls)
    return(list(hard = hard, soft = soft))
  }

  stop(sprintf("Prediction dispatch for purpose '%s' / algorithm '%s' is not registered.", purpose, alg), call. = FALSE)
}

# ── Regression evaluation metrics & shared DALEX explainers ───────────────────

.ml_regression_metrics <- function(obs, pred) {
  obs <- as.numeric(obs)
  pred <- as.numeric(pred)
  ok <- is.finite(obs) & is.finite(pred)
  obs <- obs[ok]; pred <- pred[ok]
  if (length(obs) == 0L) {
    return(list(mse = NA_real_, mse_scaled = NA_real_, rmse = NA_real_, mae = NA_real_, mape = NA_real_, r_squared = NA_real_))
  }
  mse <- mean((obs - pred)^2)
  sd_obs <- stats::sd(obs)
  sd_pred <- stats::sd(pred)
  has_var <- length(obs) > 1L && is.finite(sd_obs) && sd_obs > 0 && is.finite(sd_pred) && sd_pred > 0
  list(
    mse        = mse,
    mse_scaled = if (has_var) mean(((obs - mean(obs)) / sd_obs - (pred - mean(pred)) / sd_pred)^2) else NA_real_,
    rmse       = sqrt(mse),
    mae        = mean(abs(obs - pred)),
    mape       = mean(abs((obs - pred) / obs)),
    r_squared  = if (has_var) stats::cor(obs, pred)^2 else NA_real_
  )
}

.ml_emit_regression_metrics_table <- function(report, obs, pred) {
  m <- .ml_regression_metrics(obs, pred)
  fns <- c(
    if (is.na(m$r_squared)) "R\u00B2 cannot be computed due to lack of variance in the predictions.",
    if (!is.finite(m$mape)) "MAPE is undefined when observed test values contain zero."
  )
  report$table(
    id = "validation_measures",
    title = "Model Performance Metrics",
    columns = list(
      jaspNg::jasp_col("metric", "", "string"),
      jaspNg::jasp_col("value", "Value", "number")
    ),
    rows = data.frame(
      metric = c("MSE", "MSE(scaled)", "RMSE", "MAE / MAD", "MAPE", "R\u00B2"),
      value  = c(m$mse, m$mse_scaled, m$rmse, m$mae, if (is.finite(m$mape)) m$mape else NA_real_, m$r_squared),
      stringsAsFactors = FALSE
    ),
    footnotes = if (length(fns) > 0L) fns else NULL
  )
}

.ml_make_regression_explainer <- function(algorithm, model, train_x, train_y, meta = list()) {
  pred_fn <- switch(algorithm,
    "boosting" = {
      nt <- as.integer(meta$n_trees %||% model$n.trees)
      function(m, newdata) as.numeric(.ml_quiet(gbm::predict.gbm(m, newdata = newdata, n.trees = nt, type = "response")))
    },
    "knn"          = function(m, newdata) .ml_with_kknn_contrasts(as.numeric(stats::predict(m, newdata = newdata))),
    "randomForest" = function(m, newdata) as.numeric(stats::predict(m, newdata = newdata, type = "response")),
    "regularized" = {
      lam <- as.numeric(meta$lambda %||% model$lambda.min)
      function(m, newdata) as.numeric(stats::predict(m, newx = as.matrix(newdata), s = lam, type = "link"))
    },
    function(m, newdata) as.numeric(stats::predict(m, newdata = newdata))
  )
  .ml_quiet(DALEX::explain(
    model = model, type = "regression",
    data = as.data.frame(train_x), y = as.numeric(train_y),
    predict_function = pred_fn, verbose = FALSE
  ))
}

.ml_dalex_dropout_step <- jaspNg::jasp_step(cache = "auto") %jasp%
  function(algorithm, model, train_x, train_y, meta, n_perm, set_seed, seed) {
    jaspNg::jasp_with_sandbox_guards({
      jaspNg::jasp_with_optional_seed(set_seed, seed, {
        expl <- .ml_make_regression_explainer(algorithm, model, train_x, train_y, meta)
        fi <- .ml_quiet(DALEX::model_parts(expl, B = as.integer(n_perm)))
        agg <- stats::aggregate(fi[["dropout_loss"]], by = list(var = fi[["variable"]]), FUN = mean)
        stats::setNames(as.numeric(agg[["x"]]), as.character(agg[["var"]]))
      })
    })
  }

.ml_dalex_shap_step <- jaspNg::jasp_step(cache = "auto") %jasp%
  function(algorithm, model, train_x, train_y, test_x, meta, from_idx, to_idx, set_seed, seed) {
    jaspNg::jasp_with_sandbox_guards({
      jaspNg::jasp_with_optional_seed(set_seed, seed, {
        expl <- .ml_make_regression_explainer(algorithm, model, train_x, train_y, meta)
        n_test <- nrow(test_x)
        if (n_test == 0L) return(data.frame())
        from_i <- max(1L, min(as.integer(from_idx), as.integer(to_idx), n_test))
        to_i <- max(from_i, min(as.integer(to_idx), n_test))
        idx_seq <- seq.int(from_i, to_i)
        pnames <- colnames(test_x)
        out <- data.frame(
          case_id   = as.integer(idx_seq),
          predicted = rep(NA_real_, length(idx_seq)),
          base      = rep(NA_real_, length(idx_seq)),
          stringsAsFactors = FALSE
        )
        for (pn in pnames) out[[pn]] <- rep(NA_real_, length(idx_seq))
        for (k in seq_along(idx_seq)) {
          jaspNg::jasp_check_cancelled()
          obs_row <- as.data.frame(test_x[idx_seq[k], pnames, drop = FALSE])
          sh <- .ml_quiet(DALEX::predict_parts(expl, new_observation = obs_row))
          pred_val <- sh[sh[["variable"]] == "prediction", "contribution"]
          int_val <- sh[sh[["variable"]] == "intercept", "contribution"]
          out$predicted[k] <- if (length(pred_val) >= 1L) as.numeric(pred_val[1L]) else NA_real_
          out$base[k] <- if (length(int_val) >= 1L) as.numeric(int_val[1L]) else NA_real_
          for (pn in pnames) {
            cval <- sh[sh[["variable_name"]] == pn, "contribution"]
            out[[pn]][k] <- if (length(cval) >= 1L) sum(as.numeric(cval)) else NA_real_
          }
        }
        out
      })
    })
  }

.ml_make_cls_prob_fn <- function(algorithm, target_levels, meta = list()) {
  force(algorithm); force(target_levels); force(meta)
  function(m, newdata) {
    pr <- .ml_predict_classification_probs(algorithm, m, newdata, target_levels = target_levels, meta = meta)
    if (identical(algorithm, "neuralNetwork")) {
      pr <- pmax(pr, 1e-6)
      rs <- rowSums(pr)
      rs[!is.finite(rs) | rs <= 0] <- 1
      pr <- pr / rs
    }
    pr
  }
}

.ml_make_classification_explainer <- function(algorithm, model, train_x, train_y,
                                              target_levels, meta = list(),
                                              for_feature_importance = FALSE) {
  prob_fn <- .ml_make_cls_prob_fn(algorithm, target_levels, meta)
  y_fac <- factor(as.character(train_y), levels = target_levels)
  if (isTRUE(for_feature_importance) && length(target_levels) == 2L) {
    bin_fn <- function(m, newdata) as.numeric(prob_fn(m, newdata)[, 2L])
    return(.ml_quiet(DALEX::explain(
      model = model, type = "classification",
      data = as.data.frame(train_x), y = as.numeric(y_fac) - 1,
      predict_function = bin_fn, verbose = FALSE
    )))
  }
  .ml_quiet(DALEX::explain(
    model = model, type = "multiclass",
    data = as.data.frame(train_x), y = y_fac,
    predict_function = prob_fn, verbose = FALSE
  ))
}

.ml_dalex_cls_dropout_step <- jaspNg::jasp_step(cache = "auto") %jasp%
  function(algorithm, model, train_x, train_y, target_levels, meta, n_perm, set_seed, seed) {
    jaspNg::jasp_with_sandbox_guards({
      jaspNg::jasp_with_optional_seed(set_seed, seed, {
        expl <- .ml_make_classification_explainer(
          algorithm, model, train_x, train_y, target_levels, meta,
          for_feature_importance = TRUE
        )
        fi <- .ml_quiet(DALEX::model_parts(expl, B = as.integer(n_perm)))
        agg <- stats::aggregate(fi[["dropout_loss"]], by = list(var = fi[["variable"]]), FUN = mean)
        stats::setNames(as.numeric(agg[["x"]]), as.character(agg[["var"]]))
      })
    })
  }

.ml_dalex_cls_shap_step <- jaspNg::jasp_step(cache = "auto") %jasp%
  function(algorithm, model, train_x, train_y, test_x, target_levels, meta, from_idx, to_idx, set_seed, seed) {
    jaspNg::jasp_with_sandbox_guards({
      jaspNg::jasp_with_optional_seed(set_seed, seed, {
        expl <- .ml_make_classification_explainer(
          algorithm, model, train_x, train_y, target_levels, meta,
          for_feature_importance = FALSE
        )
        n_test <- nrow(test_x)
        if (n_test == 0L) return(data.frame())
        from_i <- max(1L, min(as.integer(from_idx), as.integer(to_idx), n_test))
        to_i <- max(from_i, min(as.integer(to_idx), n_test))
        idx_seq <- seq.int(from_i, to_i)
        pnames <- colnames(test_x)

        out <- data.frame(
          case_id   = as.integer(idx_seq),
          predicted = character(length(idx_seq)),
          base      = numeric(length(idx_seq)),
          stringsAsFactors = FALSE
        )
        for (pn in pnames) out[[pn]] <- numeric(length(idx_seq))

        for (k in seq_along(idx_seq)) {
          jaspNg::jasp_check_cancelled()
          obs_row <- as.data.frame(test_x[idx_seq[k], pnames, drop = FALSE])
          sh <- .ml_quiet(DALEX::predict_parts(expl, new_observation = obs_row))
          pred_rows <- sh[sh[["variable"]] == "prediction", , drop = FALSE]
          best_i <- if (nrow(pred_rows) >= 1L) which.max(as.numeric(pred_rows[["contribution"]])) else 1L
          best_lbl <- if (nrow(pred_rows) >= 1L) as.character(pred_rows[["label"]][best_i]) else ""
          sh_cls <- sh[as.character(sh[["label"]]) == best_lbl, , drop = FALSE]
          cls_name <- if (best_i <= length(target_levels)) target_levels[best_i] else as.character(best_i)
          pred_prob <- if (nrow(pred_rows) >= 1L) as.numeric(pred_rows[["contribution"]][best_i]) else NA_real_
          int_val <- sh_cls[sh_cls[["variable"]] == "intercept", "contribution"]

          out$predicted[k] <- if (is.finite(pred_prob)) sprintf("%s (%.3f)", cls_name, pred_prob) else cls_name
          out$base[k]      <- if (length(int_val) >= 1L) as.numeric(int_val[1L]) else NA_real_
          for (pn in pnames) {
            cval <- sh_cls[sh_cls[["variable_name"]] == pn, "contribution"]
            out[[pn]][k] <- if (length(cval) >= 1L) sum(as.numeric(cval)) else NA_real_
          }
        }
        out
      })
    })
  }

.ml_emit_feature_importance_common <- function(report, dl_vec, loss_desc, prep, n_perm,
                                               extra_cols = NULL, extra_df = NULL) {
  fns <- c(
    sprintf("Mean dropout loss (defined as %s) is based on %d permutations.", loss_desc, as.integer(n_perm)),
    if (is.null(dl_vec)) "Mean dropout loss could not be computed for this model."
  )
  if (!is.null(extra_df) && nrow(extra_df) > 0L) {
    order_safes <- as.character(extra_df$safe_var)
  } else {
    dl_vals <- if (!is.null(dl_vec)) unname(dl_vec[prep$predictor_safes]) else rep(NA_real_, length(prep$predictor_safes))
    order_safes <- prep$predictor_safes[order(dl_vals, decreasing = TRUE, na.last = TRUE)]
  }

  cols <- c(
    list(jaspNg::jasp_col("predictor", "", "string")),
    extra_cols,
    list(jaspNg::jasp_col("dl", "Mean dropout loss", "number"))
  )
  out_df <- data.frame(predictor = unname(prep$safe_to_display[order_safes]), stringsAsFactors = FALSE)
  if (!is.null(extra_df) && !is.null(extra_cols)) {
    for (ec in extra_cols) out_df[[ec$key]] <- extra_df[[ec$key]]
  }
  out_df$dl <- vapply(order_safes, function(sv) {
    if (!is.null(dl_vec) && sv %in% names(dl_vec)) as.numeric(dl_vec[[sv]]) else NA_real_
  }, numeric(1L), USE.NAMES = FALSE)

  report$table(
    id = "feature_importance", title = "Feature Importance Metrics",
    columns = cols, rows = out_df, footnotes = fns
  )
}

.ml_emit_feature_importance_table <- function(report, algorithm, model, train_x, train_y,
                                              prep, n_perm, set_seed, seed, meta = list(),
                                              extra_cols = NULL, extra_df = NULL) {
  dl_vec <- tryCatch(
    .ml_dalex_dropout_step(
      algorithm = algorithm, model = model, train_x = train_x, train_y = train_y,
      meta = meta, n_perm = as.integer(n_perm), set_seed = set_seed, seed = seed
    ),
    error = function(e) NULL
  )
  .ml_emit_feature_importance_common(
    report, dl_vec, "root mean squared error (RMSE)", prep, n_perm, extra_cols, extra_df
  )
}

.ml_emit_cls_feature_importance_table <- function(report, algorithm, model, train_x, train_y,
                                                  prep, n_perm, set_seed, seed, meta = list(),
                                                  extra_cols = NULL, extra_df = NULL) {
  dl_vec <- tryCatch(
    .ml_dalex_cls_dropout_step(
      algorithm = algorithm, model = model, train_x = train_x, train_y = train_y,
      target_levels = prep$target_levels, meta = meta,
      n_perm = as.integer(n_perm), set_seed = set_seed, seed = seed
    ),
    error = function(e) NULL
  )
  loss_desc <- if (length(prep$target_levels) == 2L) "1 - AUC" else "cross-entropy"
  .ml_emit_feature_importance_common(
    report, dl_vec, loss_desc, prep, n_perm, extra_cols, extra_df
  )
}

.ml_emit_shap_table <- function(report, algorithm, model, train_x, train_y, test_x,
                                prep, from_idx, to_idx, set_seed, seed, meta = list()) {
  shap_df <- tryCatch(
    .ml_dalex_shap_step(
      algorithm = algorithm, model = model, train_x = train_x, train_y = train_y,
      test_x = test_x, meta = meta, from_idx = from_idx, to_idx = to_idx,
      set_seed = set_seed, seed = seed
    ),
    error = function(e) e
  )
  if (inherits(shap_df, "error") || nrow(shap_df) == 0L) {
    msg <- if (inherits(shap_df, "error")) conditionMessage(shap_df) else "No cases available."
    report$callout(id = "shap_error", content = sprintf("Additive explanations could not be computed: %s", msg),
                   level = "warning", title = "Additive Explanations")
    return(invisible(NULL))
  }
  cols <- c(
    list(
      jaspNg::jasp_col("case_id", "Case", "int"),
      jaspNg::jasp_col("predicted", "Predicted", "number"),
      jaspNg::jasp_col("base", "Base", "number")
    ),
    lapply(prep$predictor_safes, function(sv) jaspNg::jasp_col(sv, unname(prep$safe_to_display[sv]), "number"))
  )
  report$table(
    id = "table_shap",
    title = "Additive Explanations for Predictions of Test Set Cases",
    columns = cols,
    rows = shap_df,
    footnotes = c("Displayed values represent feature contributions to the predicted value without features (column 'Base') for the test set.")
  )
}

.ml_emit_cls_shap_table <- function(report, algorithm, model, train_x, train_y, test_x,
                                    target_levels, predictor_safes, safe_to_display,
                                    from_idx, to_idx, set_seed, seed, meta = list(),
                                    title = "Additive Explanations for Predictions of Test Set Cases") {
  shap_df <- tryCatch(
    .ml_dalex_cls_shap_step(
      algorithm = algorithm, model = model, train_x = train_x, train_y = train_y,
      test_x = test_x, target_levels = target_levels, meta = meta,
      from_idx = from_idx, to_idx = to_idx, set_seed = set_seed, seed = seed
    ),
    error = function(e) e
  )
  if (inherits(shap_df, "error") || nrow(shap_df) == 0L) {
    msg <- if (inherits(shap_df, "error")) conditionMessage(shap_df) else "No cases available."
    report$callout(id = "shap_error", content = sprintf("Additive explanations could not be computed: %s", msg),
                   level = "warning", title = "Additive Explanations")
    return(invisible(NULL))
  }
  cols <- c(
    list(
      jaspNg::jasp_col("case_id", "Case", "int"),
      jaspNg::jasp_col("predicted", "Predicted (Prob.)", "string"),
      jaspNg::jasp_col("base", "Base", "number")
    ),
    lapply(predictor_safes, function(sv) jaspNg::jasp_col(sv, unname(safe_to_display[sv]), "number"))
  )
  report$table(
    id = "table_shap", title = title, columns = cols, rows = shap_df,
    footnotes = c("Displayed values represent feature contributions to the predicted class probability without features (column 'Base').")
  )
}

# ── Shared Regression / Classification Algorithm Report Helpers ───────────────

.ml_emit_splits_table <- function(report, model, prep, splits_tree_table, criterion_label) {
  sp_mat <- model$splits
  cols <- list(
    jaspNg::jasp_col("predictor", "", "string"),
    jaspNg::jasp_col("count", "Obs. in Split", "int"),
    jaspNg::jasp_col("index", "Split Point", "number"),
    jaspNg::jasp_col("improve", "Improvement", "number")
  )
  if (is.null(sp_mat) || nrow(sp_mat) == 0L) {
    report$table(id = "splits_table", title = "Splits in Tree", columns = cols,
                 rows = list(), footnotes = c("No splits were made in the tree."))
    return(invisible(NULL))
  }
  sp_fns <- character(0)
  if (isTRUE(splits_tree_table)) {
    sp_fns <- sprintf("For each level of the tree, only the split with the highest improvement in %s is shown.", criterion_label)
    sp_pos <- sp_mat[sp_mat[, 1L] > 0, , drop = FALSE]
    if (nrow(sp_pos) > 0L) {
      df_sp <- as.data.frame(sp_pos)
      df_sp$var_safe <- rownames(sp_pos)
      grp <- if (nrow(sp_pos) == 1L) 1L else c(1L, 1L + cumsum(sp_pos[-1L, 1L] != sp_pos[-nrow(sp_pos), 1L]))
      sp_rows <- lapply(split(df_sp, grp), function(g) {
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
    sp_rows <- data.frame(
      predictor = vapply(rnames, function(rn) unname(prep$safe_to_display[rn] %||% rn), character(1L), USE.NAMES = FALSE),
      count     = as.integer(sp_mat[, 1L]),
      index     = as.numeric(sp_mat[, 4L]),
      improve   = as.numeric(sp_mat[, 3L]),
      stringsAsFactors = FALSE
    )
  }
  report$table(
    id = "splits_table", title = "Splits in Tree", columns = cols, rows = sp_rows,
    footnotes = if (length(sp_fns) > 0L) sp_fns else NULL
  )
}

.ml_emit_knn_weights_plot <- function(report, weights_opt) {
  w_lbl <- switch(weights_opt,
    "rectangular" = "Rectangular", "triangular" = "Triangular",
    "epanechnikov" = "Epanechnikov", "biweight" = "Biweight",
    "triweight" = "Triweight", "cos" = "Cosine", "inv" = "Inverse",
    "gaussian" = "Gaussian", "rank" = "Rank", "optimal" = "Optimal"
  )
  if (weights_opt %in% c("rank", "optimal")) {
    report$callout(id = "weights_plot_info",
                   content = "The selected weighting scheme cannot be visualized separately from the data.",
                   level = "info", title = sprintf("%s Weight Function", w_lbl))
    return(invisible(NULL))
  }
  w_fn <- switch(weights_opt,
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

.ml_parse_nn_weights <- function(fit, structure, safe_to_display,
                                 target_display = NULL, output_labels = NULL,
                                 output_display = NULL) {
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
  parts <- strsplit(names(w_rows), split = "[.]to[.]")
  raw_from <- vapply(parts, function(p) p[1L], character(1L))
  raw_to   <- vapply(parts, function(p) if (length(p) >= 2L) paste(p[-1L], collapse = ".to.") else "", character(1L))

  n_w <- length(w_rows)
  from_node <- from_layer <- to_node <- to_layer <- from_key <- to_key <- character(n_w)
  L <- length(structure)

  for (i in seq_len(n_w)) {
    rf <- raw_from[i]; rt <- raw_to[i]
    if (grepl("^[0-9]+layhid[0-9]+$", rt)) {
      sp <- strsplit(rt, "layhid", fixed = TRUE)[[1L]]
      dl <- as.integer(sp[1L]); dn <- as.integer(sp[2L])
      to_layer[i] <- as.character(dl)
      to_node[i]  <- paste0("Hidden ", dn)
      to_key[i]   <- sprintf("H%d_%d", dl, dn)
    } else {
      dl <- L + 1L
      to_layer[i] <- "output"
      if (!is.null(output_labels)) {
        to_node[i] <- if (!is.null(output_display) && rt %in% names(output_display)) {
          unname(output_display[[rt]])
        } else {
          rt
        }
        to_key[i]  <- if (rt %in% names(output_labels)) unname(output_labels[[rt]]) else to_node[i]
      } else {
        to_node[i] <- if (rt %in% names(safe_to_display)) unname(safe_to_display[[rt]]) else target_display
        to_key[i]  <- to_node[i]
      }
    }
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
    from_node = from_node, from_layer = from_layer,
    to_node = to_node, to_layer = to_layer,
    from_key = from_key, to_key = to_key,
    weight = as.numeric(w_rows), stringsAsFactors = FALSE
  )
}

.ml_emit_nn_weights_table <- function(report, wdf, actfct) {
  if (is.null(wdf) || nrow(wdf) == 0L) return(invisible(NULL))
  tbl_df <- data.frame(
    from_node  = wdf$from_node,
    from_layer = wdf$from_layer,
    arrow      = rep("\u2192", nrow(wdf)),
    to_node    = wdf$to_node,
    to_layer   = wdf$to_layer,
    weight     = as.numeric(wdf$weight),
    stringsAsFactors = FALSE
  )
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
    rows = tbl_df,
    footnotes = c(sprintf("The weights are input for the %s activation function.", tolower(.ml_nn_act_label(actfct))))
  )
}

.ml_emit_nn_activation_plot <- function(report, actfct) {
  afn <- .ml_nn_act_fn(actfct)
  xs <- seq(-6, 6, length.out = 200L)
  ys <- afn(xs)
  y_dom <- if (actfct %in% c("sigmoid", "tanh", "sin", "cosin", "binary", "softsign")) c(-1.1, 1.1) else NULL
  p_act <- .ml_plot_function_curve(xs, ys, x_label = "Input", y_label = "Output",
                                   x_domain = c(-6, 6), y_domain = y_dom)
  report$plot(id = "activation_function_plot",
              title = sprintf("%s Activation Function", .ml_nn_act_label(actfct)),
              spec_or_chart = p_act)
}

.ml_emit_svm_sv_table <- function(report, sv_index, sv_mat, prep) {
  if (is.null(sv_mat) || nrow(sv_mat) == 0L) return(invisible(NULL))
  sv_cnames <- colnames(sv_mat)
  sv_disp <- .ml_decode_model_terms(sv_cnames, prep)
  sv_cols <- c(
    list(jaspNg::jasp_col("row", "Row", "int")),
    lapply(seq_along(sv_cnames), function(j) jaspNg::jasp_col(sprintf("c_%d", j), sv_disp[j], "number"))
  )
  sv_df <- data.frame(row = as.integer(sv_index), stringsAsFactors = FALSE)
  for (j in seq_along(sv_cnames)) sv_df[[sprintf("c_%d", j)]] <- as.numeric(sv_mat[, j])
  report$table(id = "support_vectors_table", title = "Support Vectors", columns = sv_cols, rows = sv_df)
}

# ── Declarative output helpers (via jaspNg::jasp_emit_output_column) ──────────

.ml_emit_soft_memberships <- function(report, target_ds, mat, prefix, row_ids) {
  pfx <- trimws(as.character(prefix %||% "")[1L])
  if (!nzchar(pfx) || is.null(mat)) return(invisible(0L))
  mat <- as.matrix(mat)
  k <- ncol(mat)
  for (j in seq_len(k)) {
    jaspNg::jasp_emit_output_column(
      report      = report,
      target      = target_ds,
      key         = sprintf("soft_membership_%d", j),
      name        = as.character(j),
      prefix      = pfx,
      values      = as.numeric(mat[, j]),
      row_ids     = as.integer(row_ids),
      column_type = "scale",
      description = sprintf("Soft membership / posterior probability for cluster %d", j)
    )
  }
  invisible(k)
}

.ml_emit_tsne_columns <- function(report, target_ds, coords, prefix, row_ids) {
  pfx <- trimws(as.character(prefix %||% "")[1L])
  if (!nzchar(pfx) || is.null(coords) || ncol(coords) < 2L) return(invisible(0L))
  for (j in 1:2) {
    jaspNg::jasp_emit_output_column(
      report      = report,
      target      = target_ds,
      key         = sprintf("tsne_dim_%d", j),
      name        = as.character(j),
      prefix      = pfx,
      values      = as.numeric(coords[, j]),
      row_ids     = as.integer(row_ids),
      column_type = "scale",
      description = sprintf("t-SNE embedding dimension %d", j)
    )
  }
  invisible(2L)
}

.ml_emit_saved_model <- function(report, opts, bundle) {
  if (!isTRUE(opts$save_model)) return(NULL)
  title <- trimws(as.character(opts$saved_model_title %||% "Trained ML Model")[1L])
  if (!nzchar(title)) title <- "Trained ML Model"
  model_df <- .ml_serialize_model_dataset(bundle)
  report$output_dataset(
    key = "trained_model",
    title = title,
    data = model_df,
    description = sprintf(
      "Serialized %s (%s) model trained on %d observations (%d chunk(s)). Supply to mlPrediction via the trainedModel slot.",
      bundle$model_type_label, bundle$purpose, bundle$n_train, nrow(model_df)
    )
  )
  sprintf("The trained model is exported as dataset '%s'.", title)
}

# ── Clustering preparation, sum-of-squares, metrics, and cached t-SNE ────────

.ml_prepare_clustering_data <- function(data, predictor_cols, scale_vars = TRUE) {
  predictor_cols <- unique(.ml_nonempty_str(predictor_cols))
  if (length(predictor_cols) < 2L) return(list(ready = FALSE, error = NULL))

  sub_view <- data$select(predictor_cols)
  raw_df <- sub_view$to_data_frame(include_row_id = TRUE)
  row_ids <- as.integer(raw_df[["__row_id"]])
  raw_df[["__row_id"]] <- NULL

  pred_map <- jaspNg::jasp_alias_map(predictor_cols, prefix = "x")
  pred_safes <- unname(pred_map$to_safe[predictor_cols])
  safe_to_display <- stats::setNames(
    vapply(predictor_cols, data$display_name, character(1L), USE.NAMES = FALSE),
    pred_safes
  )

  work_df <- data.frame(row.names = seq_len(nrow(raw_df)))
  for (i in seq_along(predictor_cols)) {
    p_orig <- predictor_cols[i]
    p_safe <- pred_safes[i]
    pc <- jaspNg::jasp_coerce_numeric(
      raw_df[[p_orig]], label = safe_to_display[[p_safe]],
      allow_ordinal_labels = TRUE, allow_na = TRUE, allow_inf = TRUE, error_mode = "list"
    )
    if (!isTRUE(pc$ok)) return(list(ready = FALSE, error = pc$error))
    work_df[[p_safe]] <- pc$value
  }

  complete_mask <- stats::complete.cases(work_df)
  work_df <- work_df[complete_mask, , drop = FALSE]
  complete_row_ids <- row_ids[complete_mask]
  rownames(work_df) <- NULL

  if (nrow(work_df) < 2L) {
    return(list(ready = FALSE, error = "Not enough complete observations (at least 2 rows are required)."))
  }
  for (cn in pred_safes) {
    if (any(is.infinite(work_df[[cn]]))) {
      return(list(ready = FALSE, error = sprintf("Feature '%s' contains infinite values.", safe_to_display[[cn]])))
    }
  }
  if (isTRUE(scale_vars)) {
    for (cn in pred_safes) {
      v <- work_df[[cn]]
      sdv <- stats::sd(v)
      work_df[[cn]] <- if (is.finite(sdv) && sdv > 0) (v - mean(v)) / sdv else (v - mean(v))
    }
  }

  list(
    ready              = TRUE,
    error              = NULL,
    df                 = work_df,
    mat                = as.matrix(work_df),
    complete_row_ids   = complete_row_ids,
    predictor_cols     = predictor_cols,
    predictor_safes    = pred_safes,
    predictor_displays = unname(safe_to_display[pred_safes]),
    safe_to_display    = safe_to_display,
    sub_view           = sub_view
  )
}

.ml_ss <- function(x) {
  m <- as.matrix(x)
  if (nrow(m) <= 1L) return(0)
  sum(scale(m, scale = FALSE)^2)
}

.ml_disttovar <- function(d) {
  vals <- as.numeric(d)
  if (length(vals) == 0L) return(0)
  mean(vals^2) / 2
}

.ml_tss <- function(d) {
  mat <- as.matrix(d)
  n <- nrow(mat)
  if (n <= 1L) return(0)
  .ml_disttovar(mat) * (n - 1)
}

.ml_sumsqr <- function(x, centers, clusters) {
  x_df <- as.data.frame(x)
  v <- as.matrix(centers)
  bwss <- .ml_ss(v[clusters, , drop = FALSE])
  wss <- vapply(split(x_df, clusters), function(sub) .ml_ss(as.matrix(sub)), numeric(1L))
  twss <- sum(wss)
  list(bss = bwss, wss = unname(wss), tot.within.ss = twss, tss = bwss + twss)
}

.ml_safe_silhouette <- function(clusters, dist_obj) {
  u <- unique(clusters)
  if (length(u) < 2L || length(clusters) < 3L) {
    return(list(avg.width = 0, clus.avg.widths = rep(0, max(1L, length(u)))))
  }
  sil <- cluster::silhouette(clusters, dist_obj)
  if (length(sil) == 1L && is.na(sil)) {
    return(list(avg.width = 0, clus.avg.widths = rep(0, length(u))))
  }
  s <- summary(sil)
  list(avg.width = as.numeric(s[["avg.width"]]), clus.avg.widths = as.numeric(s[["clus.avg.widths"]]))
}

.ml_tsne_step <- jaspNg::jasp_step(cache = "auto") %jasp%
  function(data_view, predictor_cols, scale_vars, set_seed, seed) {
    jaspNg::jasp_with_sandbox_guards({
      prep <- .ml_prepare_clustering_data(data_view, predictor_cols, scale_vars = scale_vars)
      if (!isTRUE(prep$ready)) {
        return(list(error = prep$error %||% "Insufficient data for t-SNE."))
      }
      mat <- prep$mat
      row_keys <- apply(mat, 1L, paste, collapse = "\x1f")
      unique_rows <- which(!duplicated(row_keys))
      if (length(unique_rows) < 5L) {
        return(list(error = "t-SNE requires at least 5 unique rows in the predictor data."))
      }
      perp <- max(1, min((length(unique_rows) - 1) / 3, length(unique_rows) / 4))
      coords_unique <- jaspNg::jasp_with_optional_seed(set_seed, seed, {
        .ml_quiet(Rtsne::Rtsne(
          mat[unique_rows, , drop = FALSE],
          perplexity = perp,
          check_duplicates = FALSE,
          num_threads = 1L
        )$Y)
      })
      coords <- coords_unique[match(row_keys, row_keys[unique_rows]), , drop = FALSE]
      list(error = NULL, coordinates = coords, unique_rows = as.integer(unique_rows))
    })
  }

# ── Shared QML option schema helpers ──────────────────────────────────────────

.ml_export_common_opt_fields <- function() {
  list(
    add_predictions         = jaspNg::opt_bool(default = FALSE, alias = "addPredictions"),
    predictions_column      = jaspNg::opt_string(default = "", alias = "predictionsColumn"),
    add_probabilities       = jaspNg::opt_bool(default = FALSE, alias = "addProbabilities"),
    add_soft_memberships    = jaspNg::opt_bool(default = FALSE, alias = "addSoftMemberships"),
    soft_memberships_column = jaspNg::opt_string(default = "", alias = "softMembershipsColumn"),
    add_tsne_coordinates    = jaspNg::opt_bool(default = FALSE, alias = "addTsneCoordinates"),
    tsne_coordinates_column = jaspNg::opt_string(default = "", alias = "tsneCoordinatesColumn"),
    save_model              = jaspNg::opt_bool(default = FALSE, alias = "saveModel"),
    saved_model_title       = jaspNg::opt_string(default = "Trained ML Model", alias = "savedModelTitle")
  )
}

.ml_supervised_base_opt_fields <- function() {
  c(
    list(
      target                          = jaspNg::opt_var(default = NULL),
      predictors                      = jaspNg::opt_vars(default = character(0)),
      validation_measures             = jaspNg::opt_bool(default = FALSE, alias = "validationMeasures"),
      feature_importance_table        = jaspNg::opt_bool(default = FALSE, alias = "featureImportanceTable"),
      feature_importance_permutations = jaspNg::opt_int(default = 50L, min = 1L, alias = "featureImportancePermutations"),
      table_shap                      = jaspNg::opt_bool(default = FALSE, alias = "tableShap"),
      from_index                      = jaspNg::opt_int(default = 1L, min = 1L, alias = "fromIndex"),
      to_index                        = jaspNg::opt_int(default = 5L, min = 1L, alias = "toIndex"),
      data_split_plot                 = jaspNg::opt_bool(default = TRUE, alias = "dataSplitPlot")
    ),
    .ml_export_common_opt_fields(),
    list(
      holdout_data                = jaspNg::opt_enum(c("holdoutManual", "testSetIndicator"), default = "holdoutManual", alias = "holdoutData"),
      test_data_manual            = jaspNg::opt_proportion(default = 0.2, alias = "testDataManual"),
      add_indicator               = jaspNg::opt_bool(default = FALSE, alias = "addIndicator"),
      test_indicator_column       = jaspNg::opt_string(default = "", alias = "testIndicatorColumn"),
      test_set_indicator_variable = jaspNg::opt_var(default = NULL, alias = "testSetIndicatorVariable"),
      model_valid                 = jaspNg::opt_enum(c("validationManual", "validationKFold", "validationLeaveOneOut"), default = "validationManual", alias = "modelValid"),
      validation_data_manual      = jaspNg::opt_proportion(default = 0.2, alias = "validationDataManual"),
      no_of_folds                 = jaspNg::opt_int(default = 5L, min = 2L, alias = "noOfFolds"),
      scale_variables             = jaspNg::opt_bool(default = TRUE, alias = "scaleVariables"),
      set_seed                    = jaspNg::opt_bool(default = FALSE, alias = "setSeed"),
      seed                        = jaspNg::opt_int(default = 1L, alias = "seed")
    )
  )
}

.ml_regression_common_opt_fields <- function(include_weights = FALSE) {
  fields <- c(
    .ml_supervised_base_opt_fields(),
    list(predicted_performance_plot = jaspNg::opt_bool(default = FALSE, alias = "predictedPerformancePlot"))
  )
  if (isTRUE(include_weights)) fields$weights <- jaspNg::opt_var(default = NULL)
  fields
}

.ml_classification_common_opt_fields <- function() {
  c(
    .ml_supervised_base_opt_fields(),
    list(
      confusion_table         = jaspNg::opt_bool(default = TRUE, alias = "confusionTable"),
      confusion_proportions   = jaspNg::opt_bool(default = FALSE, alias = "confusionProportions"),
      confusion_transpose     = jaspNg::opt_bool(default = FALSE, alias = "confusionTranspose"),
      class_proportions_table = jaspNg::opt_bool(default = FALSE, alias = "classProportionsTable"),
      roc_curve               = jaspNg::opt_bool(default = FALSE, alias = "rocCurve"),
      andrews_curve           = jaspNg::opt_bool(default = FALSE, alias = "andrewsCurve"),
      decision_boundary       = jaspNg::opt_bool(default = FALSE, alias = "decisionBoundary"),
      legend_shown            = jaspNg::opt_bool(default = TRUE, alias = "legendShown"),
      points_shown            = jaspNg::opt_bool(default = TRUE, alias = "pointsShown")
    )
  )
}

.ml_clustering_common_opt_fields <- function() {
  c(
    list(
      predictors                                        = jaspNg::opt_vars(default = character(0)),
      table_cluster_information                         = jaspNg::opt_bool(default = TRUE, alias = "tableClusterInformation"),
      table_cluster_information_within_sum_of_squares   = jaspNg::opt_bool(default = TRUE, alias = "tableClusterInformationWithinSumOfSquares"),
      table_cluster_information_silhouette_score        = jaspNg::opt_bool(default = FALSE, alias = "tableClusterInformationSilhouetteScore"),
      table_cluster_information_centroids               = jaspNg::opt_bool(default = FALSE, alias = "tableClusterInformationCentroids"),
      table_cluster_information_between_sum_of_squares  = jaspNg::opt_bool(default = FALSE, alias = "tableClusterInformationBetweenSumOfSquares"),
      table_cluster_information_total_sum_of_squares    = jaspNg::opt_bool(default = FALSE, alias = "tableClusterInformationTotalSumOfSquares"),
      validation_measures                               = jaspNg::opt_bool(default = FALSE, alias = "validationMeasures"),
      table_cluster_means                               = jaspNg::opt_bool(default = FALSE, alias = "tableClusterMeans"),
      elbow_method_plot                                 = jaspNg::opt_bool(default = FALSE, alias = "elbowMethodPlot"),
      tsne_cluster_plot                                 = jaspNg::opt_bool(default = FALSE, alias = "tsneClusterPlot"),
      tsne_cluster_plot_legend                          = jaspNg::opt_bool(default = TRUE, alias = "tsneClusterPlotLegend"),
      tsne_cluster_plot_labels                          = jaspNg::opt_bool(default = FALSE, alias = "tsneClusterPlotLabels"),
      matrix_plot                                       = jaspNg::opt_bool(default = FALSE, alias = "matrixPlot"),
      add_ellips                                        = jaspNg::opt_bool(default = FALSE, alias = "addEllips"),
      cluster_mean_plot                                 = jaspNg::opt_bool(default = FALSE, alias = "clusterMeanPlot"),
      cluster_mean_plot_bar_plot                        = jaspNg::opt_bool(default = TRUE, alias = "clusterMeanPlotBarPlot"),
      cluster_mean_plot_single_figure                   = jaspNg::opt_bool(default = TRUE, alias = "clusterMeanPlotSingleFigure"),
      cluster_density_plot                              = jaspNg::opt_bool(default = FALSE, alias = "clusterDensityPlot"),
      cluster_density_plot_single_figure                = jaspNg::opt_bool(default = TRUE, alias = "clusterDensityPlotSingleFigure")
    ),
    .ml_export_common_opt_fields(),
    list(
      scale_variables           = jaspNg::opt_bool(default = TRUE, alias = "scaleVariables"),
      set_seed                  = jaspNg::opt_bool(default = FALSE, alias = "setSeed"),
      seed                      = jaspNg::opt_int(default = 1L, alias = "seed"),
      model_optimization        = jaspNg::opt_enum(c("manual", "optimized"), default = "optimized", alias = "modelOptimization"),
      manual_number_of_clusters = jaspNg::opt_int(default = 3L, min = 2L, alias = "manualNumberOfClusters"),
      model_optimization_method = jaspNg::opt_enum(c("aic", "bic", "silhouette"), default = "bic", alias = "modelOptimizationMethod"),
      max_number_of_clusters    = jaspNg::opt_int(default = 10L, min = 2L, alias = "maxNumberOfClusters")
    )
  )
}
