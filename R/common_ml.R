# Shared helpers for `jaspMachineLearningNg` (Part 1: Regression & Clustering;
# designed for direct reuse by Part 2: Classification & mlPrediction).
# Strictly single-process, sandbox-safe, D11-safe, zero disk I/O, zero Rplots.pdf leaks.

`%||%` <- function(a, b) if (is.null(a)) b else a

# ── Single-process & graphics device guards ───────────────────────────────────

.ml_with_single_process <- function(expr) {
  old_mc <- getOption("mc.cores")
  options(mc.cores = 1L)
  prev_dev <- grDevices::dev.cur()
  grDevices::pdf(file = NULL)
  null_dev <- grDevices::dev.cur()
  on.exit({
    options(mc.cores = old_mc)
    if (null_dev %in% grDevices::dev.list()) {
      try(grDevices::dev.off(which = null_dev), silent = TRUE)
    }
    if (prev_dev > 1L && (prev_dev %in% grDevices::dev.list())) {
      try(grDevices::dev.set(which = prev_dev), silent = TRUE)
    }
  }, add = TRUE)
  force(expr)
}

# kknn::kknn / train.kknn / cv.kknn invoke stats::model.matrix() which looks up
# "contr.dummy" and "contr.ordinal" on the search path by name. Attach a tiny
# ephemeral environment only for the duration of the kknn call.
.ml_with_kknn_contrasts <- function(expr) {
  env_name <- "jaspMLNg_kknn_contrasts"
  already_attached <- env_name %in% search()
  if (!already_attached) {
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

.ml_quiet <- function(expr) {
  val <- NULL
  utils::capture.output({
    val <- suppressMessages(suppressWarnings(force(expr)))
  })
  val
}

.ml_safe_num <- function(x) {
  v <- suppressWarnings(as.numeric(x))
  if (length(v) == 0L) return(NA_real_)
  v[!is.finite(v)] <- NA_real_
  v
}

.ml_scalar_num <- function(x) {
  v <- suppressWarnings(as.numeric(x)[1L])
  if (is.null(v) || length(v) == 0L || is.na(v)) return(NA_real_)
  v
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

# ── Pure-R Base64 codec (zero extra dependencies) ─────────────────────────────

.ML_B64_CHARS <- c(LETTERS, letters, as.character(0:9), "+", "/")

.ml_base64_encode <- function(raw_vec) {
  if (!is.raw(raw_vec)) stop("Expected a raw vector for base64 encoding.", call. = FALSE)
  n <- length(raw_vec)
  if (n == 0L) return("")
  pad <- (3L - (n %% 3L)) %% 3L
  ints <- as.integer(raw_vec)
  if (pad > 0L) ints <- c(ints, integer(pad))
  m <- matrix(ints, nrow = 3L)
  b0 <- m[1L, ]
  b1 <- m[2L, ]
  b2 <- m[3L, ]
  c1 <- bitwShiftR(b0, 2L)
  c2 <- bitwOr(bitwShiftL(bitwAnd(b0, 3L), 4L), bitwShiftR(b1, 4L))
  c3 <- bitwOr(bitwShiftL(bitwAnd(b1, 15L), 2L), bitwShiftR(b2, 6L))
  c4 <- bitwAnd(b2, 63L)
  idx <- as.vector(rbind(c1, c2, c3, c4)) + 1L
  out <- .ML_B64_CHARS[idx]
  if (pad >= 1L) out[length(out)] <- "="
  if (pad == 2L) out[length(out) - 1L] <- "="
  paste(out, collapse = "")
}

.ml_base64_decode <- function(str) {
  s <- gsub("[^A-Za-z0-9+/=]", "", paste(as.character(str), collapse = ""))
  nchar_s <- nchar(s)
  if (nchar_s == 0L) return(raw(0))
  if (nchar_s %% 4L != 0L) stop("Invalid base64 payload length.", call. = FALSE)
  chars <- strsplit(s, "", fixed = TRUE)[[1L]]
  pad <- sum(utils::tail(chars, 2L) == "=")
  lut <- stats::setNames(0:63, .ML_B64_CHARS)
  vals <- unname(lut[chars])
  vals[chars == "="] <- 0L
  if (any(is.na(vals))) stop("Invalid base64 character encountered.", call. = FALSE)
  m <- matrix(as.integer(vals), nrow = 4L)
  b0 <- bitwOr(bitwShiftL(m[1L, ], 2L), bitwShiftR(m[2L, ], 4L))
  b1 <- bitwOr(bitwShiftL(bitwAnd(m[2L, ], 15L), 4L), bitwShiftR(m[3L, ], 2L))
  b2 <- bitwOr(bitwShiftL(bitwAnd(m[3L, ], 3L), 6L), m[4L, ])
  bytes <- as.vector(rbind(b0, b1, b2))
  if (pad > 0L) bytes <- bytes[seq_len(length(bytes) - pad)]
  as.raw(bytes)
}

# ── Numeric coercion with ordinal numeric label support ───────────────────────

.ml_coerce_numeric <- function(raw, label, allow_ordinal_labels = TRUE) {
  n <- length(raw)
  if (n == 0L) {
    return(list(value = numeric(0), error = NULL))
  }
  if (is.factor(raw) || is.character(raw)) {
    if (!isTRUE(allow_ordinal_labels)) {
      return(list(value = NULL, error = sprintf("Variable '%s' must be numeric.", label)))
    }
    raw_chr <- as.character(raw)
    trimmed <- ifelse(is.na(raw_chr), NA_character_, trimws(raw_chr))
    is_miss <- is.na(trimmed) | !nzchar(trimmed) | (trimmed %in% c("NA", "NaN"))
    parsed <- suppressWarnings(as.numeric(trimmed))
    if (any(!is_miss & is.na(parsed))) {
      return(list(
        value = NULL,
        error = sprintf("Variable '%s' contains non-numeric values and cannot be used as a continuous variable.", label)
      ))
    }
    parsed[is_miss] <- NA_real_
    return(list(value = as.numeric(parsed), error = NULL))
  }
  if (is.logical(raw)) {
    if (all(is.na(raw))) return(list(value = rep(NA_real_, n), error = NULL))
    return(list(value = as.numeric(raw), error = NULL))
  }
  vals <- jaspNg::jasp_to_numeric(raw)
  list(value = as.numeric(vals), error = NULL)
}

.ml_is_categorical_col <- function(col_vec, meta = NULL) {
  if (is.factor(col_vec) || is.character(col_vec)) {
    # Respect Arrow metadata if column is explicitly marked scale with numeric strings
    mtype <- tolower(as.character((meta$column_type %||% meta$type %||% "")[1L]))
    if (identical(mtype, "scale")) return(FALSE)
    return(TRUE)
  }
  mtype <- tolower(as.character((meta$column_type %||% meta$type %||% "")[1L]))
  if (mtype %in% c("nominal", "ordinal")) return(TRUE)
  FALSE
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

  # Alias map: y for target, x1..xp for predictors, w_ for weights, ind_ for indicator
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

  # Convert target
  work_df <- data.frame(row.names = seq_len(nrow(raw_df)))
  target_levels <- NULL
  if (purpose == "regression") {
    tc <- .ml_coerce_numeric(raw_df[[target_col]], data$display_name(target_col), allow_ordinal_labels = TRUE)
    if (!is.null(tc$error)) return(list(ready = FALSE, error = tc$error))
    work_df[[target_safe]] <- tc$value
  } else {
    t_fac <- jaspNg::jasp_to_factor(raw_df[[target_col]])
    target_levels <- levels(t_fac)
    work_df[[target_safe]] <- t_fac
  }

  # Convert predictors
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
      pc <- .ml_coerce_numeric(raw_df[[p_orig]], p_disp, allow_ordinal_labels = TRUE)
      if (!is.null(pc$error)) {
        if (!isTRUE(allow_nominal_predictors)) {
          return(list(
            ready = FALSE,
            error = sprintf("Feature '%s' must be numeric for this algorithm.", p_disp)
          ))
        }
        return(list(ready = FALSE, error = pc$error))
      }
      work_df[[p_safe]] <- pc$value
      pred_types[[p_safe]] <- "numeric"
    }
  }

  # Convert optional weights
  if (!is.null(weights_col)) {
    wc <- .ml_coerce_numeric(raw_df[[weights_col]], data$display_name(weights_col), allow_ordinal_labels = TRUE)
    if (!is.null(wc$error)) return(list(ready = FALSE, error = wc$error))
    work_df[[weights_safe]] <- wc$value
  }

  # Convert optional test set indicator
  if (!is.null(indicator_col)) {
    ic <- .ml_coerce_numeric(raw_df[[indicator_col]], data$display_name(indicator_col), allow_ordinal_labels = TRUE)
    if (!is.null(ic$error)) return(list(ready = FALSE, error = ic$error))
    work_df[[ind_safe]] <- ic$value
  }

  # Exclude rows with NA listwise across all active variables
  complete_mask <- stats::complete.cases(work_df)
  work_df <- work_df[complete_mask, , drop = FALSE]
  complete_row_ids <- row_ids[complete_mask]
  rownames(work_df) <- NULL

  if (nrow(work_df) < 2L) {
    return(list(
      ready = FALSE,
      error = "Not enough complete observations (at least 2 complete rows are required)."
    ))
  }

  # Check infinities & variance on numeric columns
  check_cols <- c(if (purpose == "regression") target_safe else character(0), pred_safes[pred_types == "numeric"])
  for (cn in check_cols) {
    v <- work_df[[cn]]
    if (any(is.infinite(v))) {
      return(list(
        ready = FALSE,
        error = sprintf("Variable '%s' contains infinite values.", safe_to_display[[cn]])
      ))
    }
    if (length(unique(v)) < 2L) {
      return(list(
        ready = FALSE,
        error = sprintf("Variable '%s' has zero variance after removing missing values.", safe_to_display[[cn]])
      ))
    }
  }

  # Check factor predictors (drop unused levels while preserving order; disallow unique-per-row factors)
  for (cn in pred_safes[pred_types == "factor"]) {
    lv <- jaspNg::jasp_factor_levels(work_df[[cn]], observed_only = TRUE)
    work_df[[cn]] <- factor(as.character(work_df[[cn]]), levels = lv)
    factor_levels[[cn]] <- lv
    if (length(lv) < 2L) {
      return(list(
        ready = FALSE,
        error = sprintf("Feature '%s' has fewer than 2 observed levels.", safe_to_display[[cn]])
      ))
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

  # Check weights
  weights_vec <- NULL
  if (!is.null(weights_safe)) {
    w <- work_df[[weights_safe]]
    if (any(is.infinite(w)) || any(w < 0)) {
      return(list(
        ready = FALSE,
        error = sprintf("Weights variable '%s' must contain finite non-negative values.", data$display_name(weights_col))
      ))
    }
    weights_vec <- w
    work_df[[weights_safe]] <- NULL
  }

  # Check test indicator
  indicator_vec <- NULL
  if (!is.null(ind_safe)) {
    ind <- work_df[[ind_safe]]
    uind <- sort(unique(ind))
    if (length(uind) != 2L || !all(c(0, 1) %in% uind)) {
      return(list(
        ready = FALSE,
        error = "The test set indicator must be binary, containing only 0 (train/validation) and 1 (test)."
      ))
    }
    indicator_vec <- as.integer(ind)
    work_df[[ind_safe]] <- NULL
  }

  # Optional Z-score scaling of numeric predictors (matching Classic .getJaspScaling / .scaleNumericData)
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
      if (is.finite(sdv) && sdv > 0) {
        work_df[[cn]] <- (work_df[[cn]] - mu) / sdv
      } else {
        work_df[[cn]] <- work_df[[cn]] - mu
      }
    }
    scaling <- list(centers = centers, scales = scales)
  }

  list(
    ready            = TRUE,
    error            = NULL,
    df               = work_df,
    complete_row_ids = complete_row_ids,
    target_col       = target_col,
    target_safe      = target_safe,
    target_display   = safe_to_display[[target_safe]],
    target_levels    = target_levels,
    predictor_cols   = predictor_cols,
    predictor_safes  = pred_safes,
    predictor_displays = unname(safe_to_display[pred_safes]),
    predictor_types  = pred_types,
    factor_levels    = factor_levels,
    safe_to_orig     = safe_to_orig,
    orig_to_safe     = orig_to_safe,
    safe_to_display  = safe_to_display,
    weights          = weights_vec,
    indicator        = indicator_vec,
    scaling          = scaling,
    sub_view         = sub_view
  )
}

# ── Train / Validation / Test split & factor level check ──────────────────────

.ml_check_new_factor_levels <- function(train_df, eval_df, set_type, safe_to_display, predictor_safes) {
  bad_msgs <- character(0)
  for (cn in predictor_safes) {
    if (!is.factor(eval_df[[cn]])) next
    tr_lvls <- unique(as.character(train_df[[cn]]))
    ev_lvls <- unique(as.character(eval_df[[cn]]))
    missing_lvls <- setdiff(ev_lvls, tr_lvls)
    if (length(missing_lvls) > 0L) {
      bad_msgs <- c(
        bad_msgs,
        sprintf("Factor: %s; Levels: %s", safe_to_display[[cn]], paste(missing_lvls, collapse = ", "))
      )
    }
  }
  if (length(bad_msgs) > 0L) {
    set_label <- switch(set_type,
      "test" = "test set",
      "validation" = "validation set",
      "new dataset"
    )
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

# ── Model cleaning, bundle serialization & deserialization (0 host disk I/O) ─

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
        new_el <- .ml_strip_fn_envs(el, depth + 1L, max_depth)
        raw_list[[i]] <- new_el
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
  m <- jaspNg::jasp_strip_model_env(model)
  m <- .ml_strip_fn_envs(m)
  if (inherits(m, "lm")) {
    # Drop heavy QR/effects residuals not needed for predict(), keeping full predict() support
    m$call <- NULL
  }
  if (inherits(m, "rpart")) {
    m$call <- NULL
  }
  if (inherits(m, "nn")) {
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
  # Store compact sample of training predictors + target (max 500 rows) for SHAP in mlPrediction
  train_sample <- NULL
  train_y_sub <- NULL
  if (!is.null(train_df) && nrow(train_df) > 0L) {
    keep_n <- min(nrow(train_df), 500L)
    idx <- seq_len(keep_n)
    train_sample <- as.data.frame(train_df[idx, prep$predictor_safes, drop = FALSE])
    rownames(train_sample) <- NULL
    if (!is.null(train_y)) {
      train_y_sub <- train_y[idx]
    }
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
  if (jaspNg::jasp_has_externalptr(model_bundle)) {
    stop("model_bundle contains an external pointer and cannot be serialized safely.", call. = FALSE)
  }
  chunk_size <- max(1000L, as.integer(chunk_size)[1L])
  raw_ser <- base::serialize(model_bundle, connection = NULL, version = 3L)
  raw_gz <- base::memCompress(raw_ser, type = "gzip")
  b64 <- .ml_base64_encode(raw_gz)
  total_len <- nchar(b64)
  n_chunks <- max(1L, as.integer(ceiling(total_len / chunk_size)))
  starts <- (seq_len(n_chunks) - 1L) * chunk_size + 1L
  ends <- pmin(seq_len(n_chunks) * chunk_size, total_len)
  chunks <- substring(b64, starts, ends)

  data.frame(
    chunk_index  = seq_len(n_chunks),
    total_chunks = rep.int(n_chunks, n_chunks),
    format       = rep("jaspML_v1_gz_b64", n_chunks),
    algorithm    = rep(as.character(model_bundle$algorithm)[1L], n_chunks),
    purpose      = rep(as.character(model_bundle$purpose)[1L], n_chunks),
    payload      = chunks,
    stringsAsFactors = FALSE
  )
}

.ml_deserialize_model_dataset <- function(ds) {
  if (is.null(ds)) {
    stop("Trained model dataset is NULL.", call. = FALSE)
  }
  if (is.data.frame(ds)) {
    df <- ds
    disp_names <- names(df)
  } else if ((is.list(ds) || is.environment(ds)) && is.function(ds$to_data_frame)) {
    df <- ds$to_data_frame(include_row_id = FALSE)
    disp_names <- vapply(names(df), ds$display_name, character(1L), USE.NAMES = FALSE)
  } else {
    stop("Expected a jasp_dataset/view or data.frame for the trained model dataset.", call. = FALSE)
  }
  names(df) <- disp_names

  req_cols <- c("chunk_index", "total_chunks", "format", "payload")
  missing_cols <- setdiff(req_cols, names(df))
  if (length(missing_cols) > 0L) {
    stop(sprintf(
      "Trained model dataset is missing required column(s): %s.",
      paste(missing_cols, collapse = ", ")
    ), call. = FALSE)
  }
  if (nrow(df) == 0L) {
    stop("Trained model dataset is empty.", call. = FALSE)
  }
  fmt <- unique(as.character(df$format))
  if (!identical(fmt, "jaspML_v1_gz_b64")) {
    stop(sprintf("Unsupported trained model format: '%s'.", paste(fmt, collapse = ", ")), call. = FALSE)
  }
  idx <- suppressWarnings(as.integer(as.character(df$chunk_index)))
  tot <- suppressWarnings(as.integer(as.character(df$total_chunks))[1L])
  if (any(is.na(idx)) || is.na(tot) || nrow(df) != tot) {
    stop("Trained model dataset chunks are incomplete or corrupted.", call. = FALSE)
  }
  ord <- order(idx)
  if (!identical(idx[ord], seq_len(tot))) {
    stop("Trained model dataset chunk indices are not contiguous 1..total_chunks.", call. = FALSE)
  }
  b64 <- paste(as.character(df$payload[ord]), collapse = "")
  raw_gz <- .ml_base64_decode(b64)
  raw_ser <- base::memDecompress(raw_gz, type = "gzip")
  bundle <- base::unserialize(raw_ser)
  if (!is.list(bundle) || !identical(bundle$format_version, 1L)) {
    stop("Deserialized object is not a valid JASP ML v1 model bundle.", call. = FALSE)
  }
  bundle
}

# Extract clean n x K probability matrix from multinomial gbm (safe for 1-row newdata)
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
    n_r <- nrow(newdata)
    n_c <- if (!is.null(target_levels)) length(target_levels) else 1L
    mat <- matrix(as.numeric(raw), nrow = n_r, ncol = n_c)
  }
  if (is.null(colnames(mat)) && !is.null(target_levels) && ncol(mat) == length(target_levels)) {
    colnames(mat) <- target_levels
  }
  if (!is.null(target_levels) && all(target_levels %in% colnames(mat))) {
    mat <- mat[, target_levels, drop = FALSE]
  }
  mat
}

# Standardize any n x K probability matrix to exact target_levels order + finite rows
.ml_align_prob_matrix <- function(mat, n_rows, target_levels) {
  if (is.null(mat)) {
    out <- matrix(NA_real_, nrow = n_rows, ncol = length(target_levels))
    colnames(out) <- target_levels
    return(out)
  }
  if (!is.matrix(mat)) {
    if (is.data.frame(mat)) {
      mat <- as.matrix(mat)
    } else {
      mat <- matrix(as.numeric(mat), nrow = n_rows, ncol = length(target_levels), byrow = TRUE)
    }
  }
  storage.mode(mat) <- "double"
  if (is.null(colnames(mat)) && ncol(mat) == length(target_levels)) {
    colnames(mat) <- target_levels
  }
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

# Unified classification probability predictor (safe for 1-row newdata & serialized bundles)
.ml_predict_classification_probs <- function(algorithm, model, x_df, target_levels, meta = list()) {
  x_df <- as.data.frame(x_df)
  n_rows <- nrow(x_df)
  mat <- switch(algorithm,
    "boosting" = {
      nt <- as.integer(meta$n_trees %||% model$n.trees)
      .ml_gbm_multinomial_probs(model, x_df, nt, target_levels = target_levels)
    },
    "decisionTree" = {
      stats::predict(model, newdata = x_df, type = "prob")
    },
    "knn" = {
      .ml_with_kknn_contrasts(stats::predict(model, newdata = x_df, type = "prob"))
    },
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
        p1 <- suppressWarnings(as.numeric(stats::predict(model, newdata = x_df, type = "response")))
        p1 <- pmin(1, pmax(0, p1))
        m <- cbind(1 - p1, p1)
        colnames(m) <- target_levels
        m
      } else {
        m <- .ml_quiet(VGAM::predictvglm(model, newdata = x_df, type = "response"))
        if (is.null(dim(m))) {
          m <- matrix(as.numeric(m), nrow = n_rows, byrow = TRUE)
        }
        if (is.null(colnames(m)) && ncol(m) == length(target_levels)) {
          colnames(m) <- target_levels
        }
        m
      }
    },
    "naiveBayes" = {
      m <- stats::predict(model, newdata = x_df, type = "raw")
      if (is.null(dim(m))) {
        m <- matrix(as.numeric(m), nrow = n_rows, byrow = TRUE)
        colnames(m) <- target_levels
      }
      # Replace NaN rows (possible when laplace = 0 and unseen category) with uniform fallback
      bad <- apply(m, 1L, function(r) any(!is.finite(r)))
      if (any(bad)) {
        m[bad, ] <- 1 / ncol(m)
      }
      m
    },
    "neuralNetwork" = {
      m <- stats::predict(model, newdata = x_df)
      if (is.null(dim(m))) {
        m <- matrix(as.numeric(m), nrow = n_rows, byrow = TRUE)
      }
      colnames(m) <- target_levels
      m
    },
    "randomForest" = {
      stats::predict(model, newdata = x_df, type = "prob")
    },
    "svm" = {
      p_obj <- stats::predict(model, newdata = x_df, probability = TRUE)
      pr <- attr(p_obj, "probabilities")
      if (is.null(pr)) {
        # Graceful fallback if probabilities were not estimated
        hard_chr <- as.character(p_obj)
        pr <- matrix(0, nrow = n_rows, ncol = length(target_levels))
        colnames(pr) <- target_levels
        idx <- match(hard_chr, target_levels)
        ok <- !is.na(idx)
        if (any(ok)) pr[cbind(which(ok), idx[ok])] <- 1
      }
      pr
    },
    stop(sprintf("Unsupported classification algorithm '%s'.", algorithm), call. = FALSE)
  )
  .ml_align_prob_matrix(mat, n_rows = n_rows, target_levels = target_levels)
}

# Predict using a deserialized model bundle on a safe-named, scaled data.frame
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
      "decisionTree" = {
        as.numeric(stats::predict(mdl, newdata = x_df))
      },
      "knn" = {
        .ml_with_kknn_contrasts(as.numeric(stats::predict(mdl, newdata = x_df)))
      },
      "linear" = {
        as.numeric(stats::predict(mdl, newdata = x_df))
      },
      "neuralNetwork" = {
        as.numeric(stats::predict(mdl, newdata = x_df))
      },
      "randomForest" = {
        as.numeric(stats::predict(mdl, newdata = x_df))
      },
      "regularized" = {
        lam <- as.numeric(bundle$meta$lambda %||% mdl$lambda.min)
        as.numeric(stats::predict(mdl, newx = as.matrix(x_df), s = lam, type = "link"))
      },
      "svm" = {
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
    hard_idx <- max.col(soft, ties.method = "first")
    hard <- factor(tlvls[hard_idx], levels = tlvls)
    return(list(hard = hard, soft = soft))
  }

  stop(sprintf("Prediction dispatch for purpose '%s' / algorithm '%s' is not registered.", purpose, alg), call. = FALSE)
}

# ── Regression evaluation metrics & shared tables / outputs ───────────────────

.ml_regression_metrics <- function(obs, pred) {
  obs <- as.numeric(obs)
  pred <- as.numeric(pred)
  ok <- is.finite(obs) & is.finite(pred)
  obs <- obs[ok]
  pred <- pred[ok]
  if (length(obs) == 0L) {
    return(list(mse = NA_real_, mse_scaled = NA_real_, rmse = NA_real_, mae = NA_real_, mape = NA_real_, r_squared = NA_real_))
  }
  mse <- mean((obs - pred)^2)
  sd_obs <- stats::sd(obs)
  sd_pred <- stats::sd(pred)
  mse_scaled <- if (length(obs) > 1L && is.finite(sd_obs) && sd_obs > 0 && is.finite(sd_pred) && sd_pred > 0) {
    mean(((obs - mean(obs)) / sd_obs - (pred - mean(pred)) / sd_pred)^2)
  } else {
    NA_real_
  }
  rmse <- sqrt(mse)
  mae <- mean(abs(obs - pred))
  mape <- if (any(obs == 0)) {
    mean(abs((obs - pred) / obs))
  } else {
    mean(abs((obs - pred) / obs))
  }
  r_squared <- if (length(obs) > 1L && is.finite(sd_obs) && sd_obs > 0 && is.finite(sd_pred) && sd_pred > 0) {
    stats::cor(obs, pred)^2
  } else {
    NA_real_
  }
  list(
    mse        = mse,
    mse_scaled = mse_scaled,
    rmse       = rmse,
    mae        = mae,
    mape       = mape,
    r_squared  = r_squared
  )
}

.ml_emit_regression_metrics_table <- function(report, obs, pred) {
  m <- .ml_regression_metrics(obs, pred)
  fns <- character(0)
  if (is.na(m$r_squared)) {
    fns <- c(fns, "R\u00B2 cannot be computed due to lack of variance in the predictions.")
  }
  if (!is.finite(m$mape)) {
    fns <- c(fns, "MAPE is undefined when observed test values contain zero.")
  }
  report$table(
    id = "validation_measures",
    title = "Model Performance Metrics",
    columns = list(
      jaspNg::jasp_col("metric", "", "string"),
      jaspNg::jasp_col("value", "Value", "number")
    ),
    rows = list(
      list(metric = "MSE",         value = m$mse),
      list(metric = "MSE(scaled)", value = m$mse_scaled),
      list(metric = "RMSE",        value = m$rmse),
      list(metric = "MAE / MAD",   value = m$mae),
      list(metric = "MAPE",        value = if (is.finite(m$mape)) m$mape else NA_real_),
      list(metric = "R\u00B2",     value = m$r_squared)
    ),
    footnotes = if (length(fns) > 0L) fns else NULL
  )
}

# Build DALEX explainer locally outside CAS return values so closures are never persisted
.ml_make_regression_explainer <- function(algorithm, model, train_x, train_y, meta = list()) {
  pred_fn <- switch(algorithm,
    "boosting" = {
      nt <- as.integer(meta$n_trees %||% model$n.trees)
      function(m, newdata) as.numeric(.ml_quiet(gbm::predict.gbm(m, newdata = newdata, n.trees = nt, type = "response")))
    },
    "decisionTree" = function(m, newdata) as.numeric(stats::predict(m, newdata = newdata)),
    "knn" = function(m, newdata) .ml_with_kknn_contrasts(as.numeric(stats::predict(m, newdata = newdata))),
    "linear" = function(m, newdata) as.numeric(stats::predict(m, newdata = newdata)),
    "neuralNetwork" = function(m, newdata) as.numeric(stats::predict(m, newdata = newdata)),
    "randomForest" = function(m, newdata) as.numeric(stats::predict(m, newdata = newdata, type = "response")),
    "regularized" = {
      lam <- as.numeric(meta$lambda %||% model$lambda.min)
      function(m, newdata) as.numeric(stats::predict(m, newx = as.matrix(newdata), s = lam, type = "link"))
    },
    "svm" = function(m, newdata) as.numeric(stats::predict(m, newdata = newdata)),
    function(m, newdata) as.numeric(stats::predict(m, newdata = newdata))
  )
  .ml_quiet(DALEX::explain(
    model = model,
    type = "regression",
    data = as.data.frame(train_x),
    y = as.numeric(train_y),
    predict_function = pred_fn,
    verbose = FALSE
  ))
}

.ml_dalex_dropout_step <- jaspNg::jasp_step(cache = "auto") %jasp%
  function(algorithm, model, train_x, train_y, meta, n_perm, set_seed, seed) {
    .ml_with_single_process({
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
    .ml_with_single_process({
      jaspNg::jasp_with_optional_seed(set_seed, seed, {
        expl <- .ml_make_regression_explainer(algorithm, model, train_x, train_y, meta)
        n_test <- nrow(test_x)
        if (n_test == 0L) return(data.frame())
        from_i <- max(1L, min(as.integer(from_idx), as.integer(to_idx), n_test))
        to_i <- max(from_i, min(as.integer(to_idx), n_test))
        idx_seq <- seq.int(from_i, to_i)
        pnames <- colnames(test_x)
        out <- matrix(NA_real_, nrow = length(idx_seq), ncol = 3L + length(pnames))
        colnames(out) <- c("case_id", "predicted", "base", pnames)
        for (k in seq_along(idx_seq)) {
          jaspNg::jasp_check_cancelled()
          obs_row <- as.data.frame(test_x[idx_seq[k], pnames, drop = FALSE])
          sh <- .ml_quiet(DALEX::predict_parts(expl, new_observation = obs_row))
          out[k, "case_id"] <- idx_seq[k]
          pred_val <- sh[sh[["variable"]] == "prediction", "contribution"]
          int_val <- sh[sh[["variable"]] == "intercept", "contribution"]
          out[k, "predicted"] <- if (length(pred_val) >= 1L) as.numeric(pred_val[1L]) else NA_real_
          out[k, "base"] <- if (length(int_val) >= 1L) as.numeric(int_val[1L]) else NA_real_
          for (pn in pnames) {
            cval <- sh[sh[["variable_name"]] == pn, "contribution"]
            out[k, pn] <- if (length(cval) >= 1L) sum(as.numeric(cval)) else NA_real_
          }
        }
        as.data.frame(out, stringsAsFactors = FALSE)
      })
    })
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
  fns <- c(
    sprintf("Mean dropout loss (defined as root mean squared error (RMSE)) is based on %d permutations.", as.integer(n_perm))
  )
  if (is.null(dl_vec)) {
    fns <- c(fns, "Mean dropout loss could not be computed for this model.")
  }

  if (!is.null(extra_df) && nrow(extra_df) > 0L) {
    order_safes <- as.character(extra_df$safe_var)
  } else {
    dl_vals <- if (!is.null(dl_vec)) unname(dl_vec[prep$predictor_safes]) else rep(NA_real_, length(prep$predictor_safes))
    ord <- order(dl_vals, decreasing = TRUE, na.last = TRUE)
    order_safes <- prep$predictor_safes[ord]
  }

  cols <- list(jaspNg::jasp_col("predictor", "", "string"))
  if (!is.null(extra_cols)) cols <- c(cols, extra_cols)
  cols <- c(cols, list(jaspNg::jasp_col("dl", "Mean dropout loss", "number")))

  rows <- lapply(seq_along(order_safes), function(i) {
    sv <- order_safes[i]
    row <- list(predictor = unname(prep$safe_to_display[sv]))
    if (!is.null(extra_df)) {
      for (ec in extra_cols) {
        row[[ec$key]] <- extra_df[[ec$key]][i]
      }
    }
    row$dl <- if (!is.null(dl_vec) && sv %in% names(dl_vec)) as.numeric(dl_vec[[sv]]) else NA_real_
    row
  })

  report$table(
    id = "feature_importance",
    title = "Feature Importance Metrics",
    columns = cols,
    rows = rows,
    footnotes = fns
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
  if (inherits(shap_df, "error")) {
    report$callout(
      id = "shap_error",
      content = sprintf("Additive explanations could not be computed: %s", conditionMessage(shap_df)),
      level = "warning",
      title = "Additive Explanations"
    )
    return(invisible(NULL))
  }
  cols <- list(
    jaspNg::jasp_col("case_id", "Case", "int"),
    jaspNg::jasp_col("predicted", "Predicted", "number"),
    jaspNg::jasp_col("base", "Base", "number")
  )
  for (sv in prep$predictor_safes) {
    cols[[length(cols) + 1L]] <- jaspNg::jasp_col(sv, unname(prep$safe_to_display[sv]), "number")
  }
  rows <- lapply(seq_len(nrow(shap_df)), function(i) {
    r <- list(
      case_id   = as.integer(shap_df$case_id[i]),
      predicted = as.numeric(shap_df$predicted[i]),
      base      = as.numeric(shap_df$base[i])
    )
    for (sv in prep$predictor_safes) {
      r[[sv]] <- as.numeric(shap_df[[sv]][i])
    }
    r
  })
  report$table(
    id = "table_shap",
    title = "Additive Explanations for Predictions of Test Set Cases",
    columns = cols,
    rows = rows,
    footnotes = c(
      "Displayed values represent feature contributions to the predicted value without features (column 'Base') for the test set."
    )
  )
}

# ── Declarative output helpers (columns & serialized model dataset) ──────────

.ml_emit_output_column <- function(report, target_ds, key, name, values, row_ids,
                                   column_type = "scale", levels = NULL, description = NULL) {
  nm <- trimws(as.character(name %||% "")[1L])
  if (!nzchar(nm)) return(invisible(FALSE))
  report$output_column(
    key = key,
    name = nm,
    values = values,
    target = target_ds,
    column_type = column_type,
    row_ids = as.integer(row_ids),
    levels = levels,
    description = description
  )
  invisible(TRUE)
}

.ml_emit_soft_memberships <- function(report, target_ds, mat, prefix, row_ids) {
  pfx <- trimws(as.character(prefix %||% "")[1L])
  if (!nzchar(pfx) || is.null(mat)) return(invisible(0L))
  mat <- as.matrix(mat)
  k <- ncol(mat)
  for (j in seq_len(k)) {
    .ml_emit_output_column(
      report = report,
      target_ds = target_ds,
      key = sprintf("soft_membership_%d", j),
      name = sprintf("%s_%d", pfx, j),
      values = as.numeric(mat[, j]),
      row_ids = row_ids,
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
    .ml_emit_output_column(
      report = report,
      target_ds = target_ds,
      key = sprintf("tsne_dim_%d", j),
      name = sprintf("%s_%d", pfx, j),
      values = as.numeric(coords[, j]),
      row_ids = row_ids,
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
  if (length(predictor_cols) < 2L) {
    return(list(ready = FALSE, error = NULL))
  }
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
    p_disp <- safe_to_display[[p_safe]]
    pc <- .ml_coerce_numeric(raw_df[[p_orig]], p_disp, allow_ordinal_labels = TRUE)
    if (!is.null(pc$error)) {
      return(list(ready = FALSE, error = pc$error))
    }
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
      if (is.finite(sdv) && sdv > 0) {
        work_df[[cn]] <- (v - mean(v)) / sdv
      } else {
        work_df[[cn]] <- v - mean(v)
      }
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
  split_list <- split(x_df, clusters)
  wss <- vapply(split_list, function(sub) .ml_ss(as.matrix(sub)), numeric(1L))
  twss <- sum(wss)
  tss <- bwss + twss
  list(bss = bwss, wss = unname(wss), tot.within.ss = twss, tss = tss)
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
  list(
    avg.width = as.numeric(s[["avg.width"]]),
    clus.avg.widths = as.numeric(s[["clus.avg.widths"]])
  )
}

.ml_tsne_step <- jaspNg::jasp_step(cache = "auto") %jasp%
  function(data_view, predictor_cols, scale_vars, set_seed, seed) {
    .ml_with_single_process({
      prep <- .ml_prepare_clustering_data(data_view, predictor_cols, scale_vars = scale_vars)
      if (!isTRUE(prep$ready)) {
        return(list(error = prep$error %||% "Insufficient data for t-SNE."))
      }
      mat <- prep$mat
      # Find unique rows deterministically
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
      match_idx <- match(row_keys, row_keys[unique_rows])
      coords <- coords_unique[match_idx, , drop = FALSE]
      list(
        error       = NULL,
        coordinates = coords,
        unique_rows = as.integer(unique_rows)
      )
    })
  }

# ── Shared QML option schema helpers ──────────────────────────────────────────

.ml_regression_common_opt_fields <- function(include_weights = FALSE) {
  fields <- list(
    target = jaspNg::opt_var(default = NULL),
    predictors = jaspNg::opt_vars(default = character(0)),
    # Tables
    validation_measures = jaspNg::opt_bool(default = FALSE, alias = "validationMeasures"),
    feature_importance_table = jaspNg::opt_bool(default = FALSE, alias = "featureImportanceTable"),
    feature_importance_permutations = jaspNg::opt_int(default = 50L, min = 1L, alias = "featureImportancePermutations"),
    table_shap = jaspNg::opt_bool(default = FALSE, alias = "tableShap"),
    from_index = jaspNg::opt_int(default = 1L, min = 1L, alias = "fromIndex"),
    to_index = jaspNg::opt_int(default = 5L, min = 1L, alias = "toIndex"),
    # Plots
    data_split_plot = jaspNg::opt_bool(default = TRUE, alias = "dataSplitPlot"),
    predicted_performance_plot = jaspNg::opt_bool(default = FALSE, alias = "predictedPerformancePlot"),
    # Export results
    add_predictions = jaspNg::opt_bool(default = FALSE, alias = "addPredictions"),
    predictions_column = jaspNg::opt_string(default = "", alias = "predictionsColumn"),
    add_probabilities = jaspNg::opt_bool(default = FALSE, alias = "addProbabilities"),
    add_soft_memberships = jaspNg::opt_bool(default = FALSE, alias = "addSoftMemberships"),
    soft_memberships_column = jaspNg::opt_string(default = "", alias = "softMembershipsColumn"),
    add_tsne_coordinates = jaspNg::opt_bool(default = FALSE, alias = "addTsneCoordinates"),
    tsne_coordinates_column = jaspNg::opt_string(default = "", alias = "tsneCoordinatesColumn"),
    save_model = jaspNg::opt_bool(default = FALSE, alias = "saveModel"),
    saved_model_title = jaspNg::opt_string(default = "Trained ML Model", alias = "savedModelTitle"),
    # Data split
    holdout_data = jaspNg::opt_enum(c("holdoutManual", "testSetIndicator"), default = "holdoutManual", alias = "holdoutData"),
    test_data_manual = jaspNg::opt_proportion(default = 0.2, alias = "testDataManual"),
    add_indicator = jaspNg::opt_bool(default = FALSE, alias = "addIndicator"),
    test_indicator_column = jaspNg::opt_string(default = "", alias = "testIndicatorColumn"),
    test_set_indicator_variable = jaspNg::opt_var(default = NULL, alias = "testSetIndicatorVariable"),
    model_valid = jaspNg::opt_enum(c("validationManual", "validationKFold", "validationLeaveOneOut"), default = "validationManual", alias = "modelValid"),
    validation_data_manual = jaspNg::opt_proportion(default = 0.2, alias = "validationDataManual"),
    no_of_folds = jaspNg::opt_int(default = 5L, min = 2L, alias = "noOfFolds"),
    # Algorithmic common
    scale_variables = jaspNg::opt_bool(default = TRUE, alias = "scaleVariables"),
    set_seed = jaspNg::opt_bool(default = FALSE, alias = "setSeed"),
    seed = jaspNg::opt_int(default = 1L, alias = "seed")
  )
  if (isTRUE(include_weights)) {
    fields$weights <- jaspNg::opt_var(default = NULL)
  }
  fields
}

# ── Classification DALEX explainers (Feature Importance & Additive Explanations) ─

.ml_make_cls_prob_fn <- function(algorithm, target_levels, meta = list()) {
  force(algorithm)
  force(target_levels)
  force(meta)
  function(m, newdata) {
    pr <- .ml_predict_classification_probs(algorithm, m, newdata, target_levels = target_levels, meta = meta)
    # Rescale neuralnet final layer output to [0, 1] simplex if outside [0, 1] for cross-entropy stability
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
      model = model,
      type = "classification",
      data = as.data.frame(train_x),
      y = as.numeric(y_fac) - 1,
      predict_function = bin_fn,
      verbose = FALSE
    )))
  }
  .ml_quiet(DALEX::explain(
    model = model,
    type = "multiclass",
    data = as.data.frame(train_x),
    y = y_fac,
    predict_function = prob_fn,
    verbose = FALSE
  ))
}

.ml_dalex_cls_dropout_step <- jaspNg::jasp_step(cache = "auto") %jasp%
  function(algorithm, model, train_x, train_y, target_levels, meta, n_perm, set_seed, seed) {
    .ml_with_single_process({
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
    .ml_with_single_process({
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
          case_id   = integer(length(idx_seq)),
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

          out$case_id[k]   <- as.integer(idx_seq[k])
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
  fns <- c(
    sprintf("Mean dropout loss (defined as %s) is based on %d permutations.", loss_desc, as.integer(n_perm))
  )
  if (is.null(dl_vec)) {
    fns <- c(fns, "Mean dropout loss could not be computed for this model.")
  }

  if (!is.null(extra_df) && nrow(extra_df) > 0L) {
    order_safes <- as.character(extra_df$safe_var)
  } else {
    dl_vals <- if (!is.null(dl_vec)) unname(dl_vec[prep$predictor_safes]) else rep(NA_real_, length(prep$predictor_safes))
    ord <- order(dl_vals, decreasing = TRUE, na.last = TRUE)
    order_safes <- prep$predictor_safes[ord]
  }

  cols <- list(jaspNg::jasp_col("predictor", "", "string"))
  if (!is.null(extra_cols)) cols <- c(cols, extra_cols)
  cols <- c(cols, list(jaspNg::jasp_col("dl", "Mean dropout loss", "number")))

  rows <- lapply(seq_along(order_safes), function(i) {
    sv <- order_safes[i]
    row <- list(predictor = unname(prep$safe_to_display[sv]))
    if (!is.null(extra_df)) {
      for (ec in extra_cols) {
        row[[ec$key]] <- extra_df[[ec$key]][i]
      }
    }
    row$dl <- if (!is.null(dl_vec) && sv %in% names(dl_vec)) as.numeric(dl_vec[[sv]]) else NA_real_
    row
  })

  report$table(
    id = "feature_importance",
    title = "Feature Importance Metrics",
    columns = cols,
    rows = rows,
    footnotes = fns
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
    report$callout(
      id = "shap_error",
      content = sprintf("Additive explanations could not be computed: %s", msg),
      level = "warning",
      title = "Additive Explanations"
    )
    return(invisible(NULL))
  }
  cols <- list(
    jaspNg::jasp_col("case_id", "Case", "int"),
    jaspNg::jasp_col("predicted", "Predicted (Prob.)", "string"),
    jaspNg::jasp_col("base", "Base", "number")
  )
  for (sv in predictor_safes) {
    cols[[length(cols) + 1L]] <- jaspNg::jasp_col(sv, unname(safe_to_display[sv]), "number")
  }
  rows <- lapply(seq_len(nrow(shap_df)), function(i) {
    r <- list(
      case_id   = as.integer(shap_df$case_id[i]),
      predicted = as.character(shap_df$predicted[i]),
      base      = as.numeric(shap_df$base[i])
    )
    for (sv in predictor_safes) {
      r[[sv]] <- as.numeric(shap_df[[sv]][i])
    }
    r
  })
  report$table(
    id = "table_shap",
    title = title,
    columns = cols,
    rows = rows,
    footnotes = c(
      "Displayed values represent feature contributions to the predicted class probability without features (column 'Base')."
    )
  )
}

.ml_classification_common_opt_fields <- function() {
  list(
    target = jaspNg::opt_var(default = NULL),
    predictors = jaspNg::opt_vars(default = character(0)),
    # Tables
    confusion_table = jaspNg::opt_bool(default = TRUE, alias = "confusionTable"),
    confusion_proportions = jaspNg::opt_bool(default = FALSE, alias = "confusionProportions"),
    confusion_transpose = jaspNg::opt_bool(default = FALSE, alias = "confusionTranspose"),
    class_proportions_table = jaspNg::opt_bool(default = FALSE, alias = "classProportionsTable"),
    validation_measures = jaspNg::opt_bool(default = FALSE, alias = "validationMeasures"),
    feature_importance_table = jaspNg::opt_bool(default = FALSE, alias = "featureImportanceTable"),
    feature_importance_permutations = jaspNg::opt_int(default = 50L, min = 1L, alias = "featureImportancePermutations"),
    table_shap = jaspNg::opt_bool(default = FALSE, alias = "tableShap"),
    from_index = jaspNg::opt_int(default = 1L, min = 1L, alias = "fromIndex"),
    to_index = jaspNg::opt_int(default = 5L, min = 1L, alias = "toIndex"),
    # Plots
    data_split_plot = jaspNg::opt_bool(default = TRUE, alias = "dataSplitPlot"),
    roc_curve = jaspNg::opt_bool(default = FALSE, alias = "rocCurve"),
    andrews_curve = jaspNg::opt_bool(default = FALSE, alias = "andrewsCurve"),
    decision_boundary = jaspNg::opt_bool(default = FALSE, alias = "decisionBoundary"),
    legend_shown = jaspNg::opt_bool(default = TRUE, alias = "legendShown"),
    points_shown = jaspNg::opt_bool(default = TRUE, alias = "pointsShown"),
    # Export results
    add_predictions = jaspNg::opt_bool(default = FALSE, alias = "addPredictions"),
    predictions_column = jaspNg::opt_string(default = "", alias = "predictionsColumn"),
    add_probabilities = jaspNg::opt_bool(default = FALSE, alias = "addProbabilities"),
    add_soft_memberships = jaspNg::opt_bool(default = FALSE, alias = "addSoftMemberships"),
    soft_memberships_column = jaspNg::opt_string(default = "", alias = "softMembershipsColumn"),
    add_tsne_coordinates = jaspNg::opt_bool(default = FALSE, alias = "addTsneCoordinates"),
    tsne_coordinates_column = jaspNg::opt_string(default = "", alias = "tsneCoordinatesColumn"),
    save_model = jaspNg::opt_bool(default = FALSE, alias = "saveModel"),
    saved_model_title = jaspNg::opt_string(default = "Trained ML Model", alias = "savedModelTitle"),
    # Data split
    holdout_data = jaspNg::opt_enum(c("holdoutManual", "testSetIndicator"), default = "holdoutManual", alias = "holdoutData"),
    test_data_manual = jaspNg::opt_proportion(default = 0.2, alias = "testDataManual"),
    add_indicator = jaspNg::opt_bool(default = FALSE, alias = "addIndicator"),
    test_indicator_column = jaspNg::opt_string(default = "", alias = "testIndicatorColumn"),
    test_set_indicator_variable = jaspNg::opt_var(default = NULL, alias = "testSetIndicatorVariable"),
    model_valid = jaspNg::opt_enum(c("validationManual", "validationKFold", "validationLeaveOneOut"), default = "validationManual", alias = "modelValid"),
    validation_data_manual = jaspNg::opt_proportion(default = 0.2, alias = "validationDataManual"),
    no_of_folds = jaspNg::opt_int(default = 5L, min = 2L, alias = "noOfFolds"),
    # Algorithmic common
    scale_variables = jaspNg::opt_bool(default = TRUE, alias = "scaleVariables"),
    set_seed = jaspNg::opt_bool(default = FALSE, alias = "setSeed"),
    seed = jaspNg::opt_int(default = 1L, alias = "seed")
  )
}

.ml_clustering_common_opt_fields <- function() {
  list(
    predictors = jaspNg::opt_vars(default = character(0)),
    # Tables
    table_cluster_information = jaspNg::opt_bool(default = TRUE, alias = "tableClusterInformation"),
    table_cluster_information_within_sum_of_squares = jaspNg::opt_bool(default = TRUE, alias = "tableClusterInformationWithinSumOfSquares"),
    table_cluster_information_silhouette_score = jaspNg::opt_bool(default = FALSE, alias = "tableClusterInformationSilhouetteScore"),
    table_cluster_information_centroids = jaspNg::opt_bool(default = FALSE, alias = "tableClusterInformationCentroids"),
    table_cluster_information_between_sum_of_squares = jaspNg::opt_bool(default = FALSE, alias = "tableClusterInformationBetweenSumOfSquares"),
    table_cluster_information_total_sum_of_squares = jaspNg::opt_bool(default = FALSE, alias = "tableClusterInformationTotalSumOfSquares"),
    validation_measures = jaspNg::opt_bool(default = FALSE, alias = "validationMeasures"),
    table_cluster_means = jaspNg::opt_bool(default = FALSE, alias = "tableClusterMeans"),
    # Plots
    elbow_method_plot = jaspNg::opt_bool(default = FALSE, alias = "elbowMethodPlot"),
    tsne_cluster_plot = jaspNg::opt_bool(default = FALSE, alias = "tsneClusterPlot"),
    tsne_cluster_plot_legend = jaspNg::opt_bool(default = TRUE, alias = "tsneClusterPlotLegend"),
    tsne_cluster_plot_labels = jaspNg::opt_bool(default = FALSE, alias = "tsneClusterPlotLabels"),
    matrix_plot = jaspNg::opt_bool(default = FALSE, alias = "matrixPlot"),
    add_ellips = jaspNg::opt_bool(default = FALSE, alias = "addEllips"),
    cluster_mean_plot = jaspNg::opt_bool(default = FALSE, alias = "clusterMeanPlot"),
    cluster_mean_plot_bar_plot = jaspNg::opt_bool(default = TRUE, alias = "clusterMeanPlotBarPlot"),
    cluster_mean_plot_single_figure = jaspNg::opt_bool(default = TRUE, alias = "clusterMeanPlotSingleFigure"),
    cluster_density_plot = jaspNg::opt_bool(default = FALSE, alias = "clusterDensityPlot"),
    cluster_density_plot_single_figure = jaspNg::opt_bool(default = TRUE, alias = "clusterDensityPlotSingleFigure"),
    # Export results
    add_predictions = jaspNg::opt_bool(default = FALSE, alias = "addPredictions"),
    predictions_column = jaspNg::opt_string(default = "", alias = "predictionsColumn"),
    add_probabilities = jaspNg::opt_bool(default = FALSE, alias = "addProbabilities"),
    add_soft_memberships = jaspNg::opt_bool(default = FALSE, alias = "addSoftMemberships"),
    soft_memberships_column = jaspNg::opt_string(default = "", alias = "softMembershipsColumn"),
    add_tsne_coordinates = jaspNg::opt_bool(default = FALSE, alias = "addTsneCoordinates"),
    tsne_coordinates_column = jaspNg::opt_string(default = "", alias = "tsneCoordinatesColumn"),
    save_model = jaspNg::opt_bool(default = FALSE, alias = "saveModel"),
    saved_model_title = jaspNg::opt_string(default = "Trained ML Model", alias = "savedModelTitle"),
    # Cluster determination & settings
    scale_variables = jaspNg::opt_bool(default = TRUE, alias = "scaleVariables"),
    set_seed = jaspNg::opt_bool(default = FALSE, alias = "setSeed"),
    seed = jaspNg::opt_int(default = 1L, alias = "seed"),
    model_optimization = jaspNg::opt_enum(c("manual", "optimized"), default = "optimized", alias = "modelOptimization"),
    manual_number_of_clusters = jaspNg::opt_int(default = 3L, min = 2L, alias = "manualNumberOfClusters"),
    model_optimization_method = jaspNg::opt_enum(c("aic", "bic", "silhouette"), default = "bic", alias = "modelOptimizationMethod"),
    max_number_of_clusters = jaspNg::opt_int(default = 10L, min = 2L, alias = "maxNumberOfClusters")
  )
}
