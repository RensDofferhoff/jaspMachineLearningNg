# All 9 Supervised Classification analyses for `jaspMachineLearningNg` (Part 2):
#   1. mlClassificationBoosting             (gbm::gbm, distribution = "multinomial", n.cores = 1L)
#   2. mlClassificationDecisionTree         (rpart::rpart, method = "class")
#   3. mlClassificationKnn                  (kknn::kknn / cv.kknn / train.kknn)
#   4. mlClassificationLda                  (MASS::lda)
#   5. mlClassificationLogisticMultinomial  (stats::glm binomial / VGAM::vglm multinomial)
#   6. mlClassificationNaiveBayes           (e1071::naiveBayes)
#   7. mlClassificationNeuralNetwork        (neuralnet::neuralnet + GA topology opt)
#   8. mlClassificationRandomForest         (randomForest::randomForest)
#   9. mlClassificationSvm                  (e1071::svm, C-classification, probability = TRUE)

# ── Shared Classification Helpers ─────────────────────────────────────────────

.ml_cls_empty_summary <- function(report, title, min_preds = 1L) {
  report$table(
    id = "model_summary",
    title = sprintf("Model Summary: %s", title),
    columns = list(
      jaspNg::jasp_col("n_train", "n(Train)", "int"),
      jaspNg::jasp_col("n_test",  "n(Test)",  "int"),
      jaspNg::jasp_col("test_acc", "Test Accuracy", "number")
    ),
    rows = list(),
    footnotes = c(
      sprintf("Please provide a target variable and at least %d feature variable(s).", as.integer(min_preds))
    )
  )
  report
}

.ml_cls_accuracy <- function(obs, pred) {
  o <- as.character(obs)
  p <- as.character(pred)
  ok <- !is.na(o) & !is.na(p)
  if (!any(ok)) return(NA_real_)
  mean(o[ok] == p[ok])
}

.ml_cls_confusion_matrix <- function(obs, pred, target_levels) {
  o <- factor(as.character(obs), levels = target_levels)
  p <- factor(as.character(pred), levels = target_levels)
  # Rows = Observed, Columns = Predicted
  tab <- table(Observed = o, Predicted = p)
  matrix(as.integer(tab), nrow = length(target_levels), ncol = length(target_levels),
         dimnames = list(Observed = target_levels, Predicted = target_levels))
}

.ml_cls_compute_roc_and_auc <- function(test_real, test_probs, target_levels) {
  k <- length(target_levels)
  auc_vec <- stats::setNames(rep(NA_real_, k), target_levels)
  roc_parts <- list()
  real_chr <- as.character(test_real)

  for (i in seq_len(k)) {
    cls <- target_levels[i]
    actual <- as.integer(real_chr == cls)
    if (length(unique(actual)) != 2L) next
    scores <- as.numeric(test_probs[, cls])
    if (any(!is.finite(scores))) {
      scores[!is.finite(scores)] <- 0
    }
    pred_obj <- tryCatch(ROCR::prediction(scores, actual), error = function(e) NULL)
    if (is.null(pred_obj)) next
    auc_val <- tryCatch(as.numeric(ROCR::performance(pred_obj, "auc")@y.values[[1L]]), error = function(e) NA_real_)
    auc_vec[[cls]] <- if (is.finite(auc_val)) auc_val else NA_real_
    perf <- tryCatch(ROCR::performance(pred_obj, "tpr", "fpr"), error = function(e) NULL)
    if (!is.null(perf)) {
      fpr_v <- as.numeric(unlist(perf@x.values))
      tpr_v <- as.numeric(unlist(perf@y.values))
      ok <- is.finite(fpr_v) & is.finite(tpr_v)
      if (any(ok)) {
        roc_parts[[length(roc_parts) + 1L]] <- data.frame(
          fpr         = fpr_v[ok],
          tpr         = tpr_v[ok],
          class_label = rep(cls, sum(ok)),
          order       = seq_len(sum(ok)),
          stringsAsFactors = FALSE
        )
      }
    }
  }
  roc_df <- if (length(roc_parts) > 0L) do.call(rbind, roc_parts) else data.frame(
    fpr = numeric(0), tpr = numeric(0), class_label = character(0), order = integer(0),
    stringsAsFactors = FALSE
  )
  list(auc = auc_vec, roc_df = roc_df)
}

.ml_cls_emit_confusion <- function(report, obs, pred, target_levels,
                                   proportions = FALSE, transpose = FALSE) {
  cm <- .ml_cls_confusion_matrix(obs, pred, target_levels)
  n_tot <- sum(cm)
  if (isTRUE(transpose)) {
    cm_disp <- t(cm)
    row_hdr <- "Predicted"
    col_overtitle <- "Observed"
    hm_x <- "Observed"
    hm_y <- "Predicted"
  } else {
    cm_disp <- cm
    row_hdr <- "Observed"
    col_overtitle <- "Predicted"
    hm_x <- "Predicted"
    hm_y <- "Observed"
  }

  if (isTRUE(proportions) && n_tot > 0L) {
    cm_val <- cm_disp / n_tot
    col_type <- "number"
    hm_lbl <- "Proportion"
    hm_fmt <- ".2f"
  } else {
    cm_val <- cm_disp
    col_type <- "int"
    hm_lbl <- "Count"
    hm_fmt <- ".0f"
  }

  cols <- list(
    jaspNg::jasp_col("grp_hdr", "", "string"),
    jaspNg::jasp_col("row_lbl", "", "string")
  )
  for (j in seq_along(target_levels)) {
    cols[[length(cols) + 1L]] <- jaspNg::jasp_col(
      sprintf("c_%d", j), target_levels[j], col_type, overtitle = col_overtitle
    )
  }

  rows <- lapply(seq_along(target_levels), function(i) {
    r <- list(
      grp_hdr = if (i == 1L) row_hdr else "",
      row_lbl = target_levels[i]
    )
    for (j in seq_along(target_levels)) {
      r[[sprintf("c_%d", j)]] <- if (identical(col_type, "int")) as.integer(cm_val[i, j]) else as.numeric(cm_val[i, j])
    }
    r
  })

  report$table(
    id = "confusion_table",
    title = "Confusion Matrix",
    columns = cols,
    rows = rows
  )

  # Accompanying VL6 confusion matrix heatmap
  hm <- .ml_plot_confusion_heatmap(
    row_labels    = target_levels,
    col_labels    = target_levels,
    counts_matrix = cm_val,
    value_label   = hm_lbl,
    value_format  = hm_fmt,
    x_label       = hm_x,
    y_label       = hm_y
  )
  report$plot(id = "confusion_heatmap", title = "Confusion Matrix Heatmap",
              spec_or_chart = hm, width = 400L, height = 340L)
}

.ml_cls_emit_class_proportions <- function(report, full_y, train_y, valid_y = NULL, test_y,
                                           target_levels, is_opt = FALSE, is_cv = FALSE) {
  prop_for <- function(vec) {
    tab <- table(factor(as.character(vec), levels = target_levels))
    s <- sum(tab)
    if (s <= 0L) rep(0, length(target_levels)) else as.numeric(tab) / s
  }
  p_all <- prop_for(full_y)
  p_tr  <- prop_for(train_y)
  p_te  <- prop_for(test_y)
  has_val <- isTRUE(is_opt) && !isTRUE(is_cv) && !is.null(valid_y) && length(valid_y) > 0L
  p_va  <- if (has_val) prop_for(valid_y) else NULL

  cols <- list(
    jaspNg::jasp_col("group", "", "string"),
    jaspNg::jasp_col("dataset", "Data Set", "number"),
    jaspNg::jasp_col("train", if (isTRUE(is_opt) && isTRUE(is_cv)) "Training and Validation Set" else "Training Set", "number")
  )
  if (has_val) {
    cols[[length(cols) + 1L]] <- jaspNg::jasp_col("valid", "Validation Set", "number")
  }
  cols[[length(cols) + 1L]] <- jaspNg::jasp_col("test", "Test Set", "number")

  rows <- lapply(seq_along(target_levels), function(i) {
    r <- list(group = target_levels[i], dataset = p_all[i], train = p_tr[i], test = p_te[i])
    if (has_val) r$valid <- p_va[i]
    r
  })
  report$table(id = "class_proportions", title = "Class Proportions", columns = cols, rows = rows)
}

.ml_cls_emit_metrics_table <- function(report, test_real, test_pred, auc_vec, target_levels) {
  real_chr <- as.character(test_real)
  pred_chr <- as.character(test_pred)
  k <- length(target_levels)

  safe_div <- function(a, b) {
    if (!is.finite(a) || !is.finite(b) || b == 0) NA_real_ else a / b
  }

  support   <- numeric(k)
  accuracy  <- numeric(k)
  precision <- numeric(k)
  recall    <- numeric(k)
  fpr       <- numeric(k)
  fdr       <- numeric(k)
  f1        <- numeric(k)
  mcc       <- numeric(k)
  auc       <- numeric(k)
  npv       <- numeric(k)
  tnr       <- numeric(k)
  fnr       <- numeric(k)
  foor      <- numeric(k)
  ts        <- numeric(k)
  stp       <- numeric(k)

  for (i in seq_len(k)) {
    lv <- target_levels[i]
    tp <- sum(pred_chr == lv & real_chr == lv)
    tn <- sum(pred_chr != lv & real_chr != lv)
    fn <- sum(pred_chr != lv & real_chr == lv)
    fp <- sum(pred_chr == lv & real_chr != lv)
    tot <- tp + tn + fn + fp

    support[i]   <- sum(real_chr == lv)
    accuracy[i]  <- safe_div(tp + tn, tot)
    precision[i] <- safe_div(tp, tp + fp)
    recall[i]    <- safe_div(tp, tp + fn)
    f1[i]        <- if (is.finite(precision[i]) && is.finite(recall[i]) && (precision[i] + recall[i]) > 0) {
      2 * precision[i] * recall[i] / (precision[i] + recall[i])
    } else NA_real_
    mcc_den <- sqrt(as.numeric(tp + fp) * as.numeric(tp + fn) * as.numeric(tn + fp) * as.numeric(tn + fn))
    mcc[i]       <- safe_div(as.numeric(tp) * as.numeric(tn) - as.numeric(fp) * as.numeric(fn), mcc_den)
    auc[i]       <- if (lv %in% names(auc_vec)) as.numeric(auc_vec[[lv]]) else NA_real_
    tnr[i]       <- safe_div(tn, tn + fp)
    npv[i]       <- safe_div(tn, tn + fn)
    fnr[i]       <- safe_div(fn, fn + tp)
    fpr[i]       <- safe_div(fp, fp + tn)
    fdr[i]       <- safe_div(fp, fp + tp)
    foor[i]      <- safe_div(fn, fn + tn)
    ts[i]        <- safe_div(tp, tp + fn + fp)
    stp[i]       <- safe_div(tp + fp, tot)
  }

  mean_na <- function(x) {
    fx <- x[is.finite(x)]
    if (length(fx) == 0L) NA_real_ else mean(fx)
  }
  wmean_na <- function(x, w) {
    ok <- is.finite(x) & is.finite(w)
    if (!any(ok) || sum(w[ok]) == 0) NA_real_ else sum(x[ok] * w[ok]) / sum(w[ok])
  }

  tot_sup <- sum(support, na.rm = TRUE)
  metrics_spec <- list(
    list(label = "Support",                              vals = c(support, tot_sup)),
    list(label = "Accuracy",                             vals = c(accuracy, mean_na(accuracy))),
    list(label = "Precision (Positive Predictive Value)", vals = c(precision, wmean_na(precision, support))),
    list(label = "Recall (True Positive Rate)",          vals = c(recall, wmean_na(recall, support))),
    list(label = "False Positive Rate",                  vals = c(fpr, mean_na(fpr))),
    list(label = "False Discovery Rate",                 vals = c(fdr, mean_na(fdr))),
    list(label = "F1 Score",                             vals = c(f1, wmean_na(f1, support))),
    list(label = "Matthews Correlation Coefficient",     vals = c(mcc, mean_na(mcc))),
    list(label = "Area Under Curve (AUC)",               vals = c(auc, mean_na(auc))),
    list(label = "Negative Predictive Value",            vals = c(npv, mean_na(npv))),
    list(label = "True Negative Rate",                   vals = c(tnr, mean_na(tnr))),
    list(label = "False Negative Rate",                  vals = c(fnr, mean_na(fnr))),
    list(label = "False Omission Rate",                  vals = c(foor, mean_na(foor))),
    list(label = "Threat Score",                         vals = c(ts, mean_na(ts))),
    list(label = "Statistical Parity",                   vals = c(stp, sum(stp, na.rm = TRUE)))
  )

  cols <- list(jaspNg::jasp_col("metric", "", "string"))
  for (j in seq_len(k)) {
    cols[[length(cols) + 1L]] <- jaspNg::jasp_col(sprintf("cls_%d", j), target_levels[j], "number")
  }
  cols[[length(cols) + 1L]] <- jaspNg::jasp_col("avg_total", "Average / Total", "number")

  rows <- lapply(metrics_spec, function(ms) {
    r <- list(metric = ms$label)
    for (j in seq_len(k)) {
      v <- ms$vals[j]
      r[[sprintf("cls_%d", j)]] <- if (is.finite(v)) v else NA_real_
    }
    va <- ms$vals[k + 1L]
    r$avg_total <- if (is.finite(va)) va else NA_real_
    r
  })

  report$table(
    id = "validation_measures",
    title = "Model Performance Metrics",
    columns = cols,
    rows = rows,
    footnotes = c("All metrics are calculated for every class against all other classes.")
  )
}

# Build Andrews curves data.frame across [-pi, pi]
.ml_build_andrews_df <- function(df, predictor_safes, target_safe, set_seed, seed,
                                 max_obs = 100L, n_pts = 60L) {
  n <- nrow(df)
  idx <- jaspNg::jasp_with_optional_seed(set_seed, seed, {
    if (n > max_obs) sample.int(n, size = max_obs) else seq_len(n)
  })
  x_mat <- matrix(0, nrow = length(idx), ncol = length(predictor_safes))
  for (j in seq_along(predictor_safes)) {
    col_v <- df[[predictor_safes[j]]][idx]
    x_mat[, j] <- as.numeric(col_v)
  }
  y_chr <- as.character(df[[target_safe]][idx])
  t_seq <- seq(-pi, pi, length.out = n_pts)
  m <- ncol(x_mat)

  # Vectorized Fourier basis matrix (m x n_pts)
  basis <- matrix(0, nrow = m, ncol = n_pts)
  basis[1L, ] <- 1
  if (m >= 2L) {
    for (j in 2:m) {
      freq <- j %/% 2L
      basis[j, ] <- if (j %% 2L == 1L) sin(freq * t_seq) else cos(freq * t_seq)
    }
  }
  vals_mat <- x_mat %*% basis # length(idx) x n_pts
  data.frame(
    t           = rep(t_seq, times = length(idx)),
    value       = as.numeric(t(vals_mat)),
    obs_id      = rep(as.character(seq_along(idx)), each = n_pts),
    class_label = rep(y_chr, each = n_pts),
    stringsAsFactors = FALSE
  )
}

# Fit 2D classifier on a pair of numeric predictors and predict grid classes
.ml_fit_2d_boundary_grid <- function(df_2d, target_levels, algorithm, hyper = list(),
                                     grid_n = 30L) {
  s1 <- colnames(df_2d)[2L]
  s2 <- colnames(df_2d)[3L]
  form2 <- stats::as.formula(sprintf("y ~ %s + %s", s1, s2), env = baseenv())

  x_brks <- jaspGraphsNg::jg_pretty_breaks(min(df_2d[[s1]]), max(df_2d[[s1]]), n = 4L)
  y_brks <- jaspGraphsNg::jg_pretty_breaks(min(df_2d[[s2]]), max(df_2d[[s2]]), n = 4L)
  x_seq <- seq(min(x_brks), max(x_brks), length.out = grid_n)
  y_seq <- seq(min(y_brks), max(y_brks), length.out = grid_n)
  grid_df <- expand.grid(x = x_seq, y = y_seq)
  grid_in <- data.frame(grid_df$x, grid_df$y)
  colnames(grid_in) <- c(s1, s2)

  preds <- tryCatch({
    switch(algorithm,
      "lda" = {
        fit2 <- MASS::lda(form2, data = df_2d, method = hyper$method %||% "moment", CV = FALSE)
        as.character(stats::predict(fit2, newdata = grid_in)$class)
      },
      "knn" = {
        .ml_with_kknn_contrasts({
          fit2 <- kknn::train.kknn(
            formula = form2, data = df_2d,
            ks = max(1L, min(nrow(df_2d) - 1L, as.integer(hyper$k %||% 3L))),
            distance = as.numeric(hyper$distance %||% 2),
            kernel = as.character(hyper$kernel %||% "rectangular"),
            scale = FALSE
          )
          as.character(stats::predict(fit2, newdata = grid_in))
        })
      },
      "randomForest" = {
        samp_n <- max(1L, min(nrow(df_2d), as.integer(ceiling(.ml_prop(hyper$bagging_fraction %||% 0.5, 0.5) * nrow(df_2d)))))
        fit2 <- randomForest::randomForest(
          x = df_2d[, c(s1, s2), drop = FALSE], y = df_2d$y,
          ntree = as.integer(hyper$n_trees %||% 50L),
          mtry = min(2L, max(1L, as.integer(hyper$mtry %||% 1L))),
          sampsize = samp_n, keep.forest = TRUE
        )
        as.character(stats::predict(fit2, newdata = grid_in))
      },
      "boosting" = {
        bag_f <- .ml_prop(hyper$bagging_fraction %||% 0.5, 0.5)
        min_obs <- max(1L, min(as.integer(hyper$min_obs_node %||% 10L),
                               floor((nrow(df_2d) * bag_f - 1) / 2)))
        nt <- max(1L, as.integer(hyper$n_trees %||% 25L))
        fit2 <- .ml_quiet(gbm::gbm(
          formula = form2, data = df_2d, distribution = "multinomial",
          n.trees = nt, shrinkage = as.numeric(hyper$shrinkage %||% 0.1),
          interaction.depth = as.integer(hyper$interaction_depth %||% 1L),
          n.minobsinnode = max(1L, as.integer(min_obs)),
          bag.fraction = bag_f, cv.folds = 0L, n.cores = 1L
        ))
        pr <- .ml_gbm_multinomial_probs(fit2, grid_in, nt, target_levels)
        target_levels[max.col(pr, ties.method = "first")]
      },
      "decisionTree" = {
        fit2 <- rpart::rpart(
          formula = form2, data = df_2d, method = "class",
          control = rpart::rpart.control(
            minsplit  = as.integer(hyper$min_obs_split %||% 20L),
            minbucket = as.integer(hyper$min_obs_node %||% 7L),
            maxdepth  = min(30L, max(1L, as.integer(hyper$interaction_depth %||% 30L))),
            cp        = as.numeric(hyper$penalty %||% 0.01)
          )
        )
        pr <- stats::predict(fit2, newdata = grid_in, type = "prob")
        colnames(pr)[max.col(pr, ties.method = "first")]
      },
      "svm" = {
        fit2 <- .ml_quiet(e1071::svm(
          formula = form2, data = df_2d, type = "C-classification",
          kernel = hyper$kernel %||% "linear",
          cost = as.numeric(hyper$cost %||% 1),
          tolerance = as.numeric(hyper$tolerance %||% 0.001),
          epsilon = as.numeric(hyper$epsilon %||% 0.01),
          scale = FALSE,
          degree = as.integer(hyper$degree %||% 3L),
          gamma = as.numeric(hyper$gamma %||% 1),
          coef0 = as.numeric(hyper$coef0 %||% 0)
        ))
        as.character(stats::predict(fit2, newdata = grid_in))
      },
      "naiveBayes" = {
        fit2 <- e1071::naiveBayes(form2, data = df_2d, laplace = as.numeric(hyper$laplace %||% 0))
        as.character(stats::predict(fit2, newdata = grid_in, type = "class"))
      },
      "logistic" = {
        form2_int <- stats::as.formula(
          if (isTRUE(hyper$intercept %||% TRUE)) sprintf("y ~ 1 + %s + %s", s1, s2) else sprintf("y ~ 0 + %s + %s", s1, s2),
          env = baseenv()
        )
        if (length(target_levels) == 2L) {
          fit2 <- .ml_quiet(stats::glm(form2_int, data = df_2d, family = stats::binomial(link = hyper$link %||% "logit")))
          p1 <- suppressWarnings(as.numeric(stats::predict(fit2, newdata = grid_in, type = "response")))
          target_levels[ifelse(is.finite(p1) & p1 >= 0.5, 2L, 1L)]
        } else {
          fit2 <- .ml_quiet(VGAM::vglm(form2_int, data = df_2d, family = VGAM::multinomial()))
          pr <- .ml_quiet(VGAM::predictvglm(fit2, newdata = grid_in, type = "response"))
          target_levels[max.col(pr, ties.method = "first")]
        }
      },
      "neuralNetwork" = {
        act_fn <- .ml_nn_act_fn(hyper$actfct %||% "sigmoid")
        fit2 <- .ml_quiet(neuralnet::neuralnet(
          formula = form2, data = df_2d,
          hidden = as.integer(hyper$structure %||% 1L),
          learningrate = as.numeric(hyper$learning_rate %||% 0.05),
          threshold = as.numeric(hyper$threshold %||% 1),
          stepmax = as.integer(hyper$max_rep %||% 100000L),
          rep = 1L, algorithm = hyper$algorithm %||% "rprop+",
          err.fct = "sse", act.fct = act_fn, linear.output = FALSE
        ))
        pr <- stats::predict(fit2, newdata = grid_in)
        target_levels[max.col(pr, ties.method = "first")]
      }
    )
  }, error = function(e) NULL)

  if (is.null(preds) || length(preds) != nrow(grid_df)) return(NULL)
  data.frame(x = grid_df$x, y = grid_df$y, pred_class = as.character(preds), stringsAsFactors = FALSE)
}

.ml_cls_boundary_step <- jaspNg::jasp_step(cache = "auto") %jasp%
  function(df_num, target_levels, num_safes, algorithm, hyper, set_seed, seed) {
    .ml_with_single_process({
      jaspNg::jasp_with_optional_seed(set_seed, seed, {
        l <- min(length(num_safes), 4L)
        grid_n <- if (l == 2L) 32L else 22L
        grids <- list()
        for (r in 2:l) {
          for (c_i in 1:(r - 1L)) {
            jaspNg::jasp_check_cancelled()
            s1 <- num_safes[c_i]
            s2 <- num_safes[r]
            sub2 <- df_num[, c("y", s1, s2), drop = FALSE]
            key <- sprintf("%d_%d", r, c_i)
            grids[[key]] <- .ml_fit_2d_boundary_grid(sub2, target_levels, algorithm, hyper, grid_n = grid_n)
          }
        }
        list(l = l, grids = grids)
      })
    })
  }

.ml_cls_emit_decision_boundary <- function(report, df, prep, algorithm, hyper, opts) {
  num_safes <- prep$predictor_safes[prep$predictor_types == "numeric"]
  if (length(num_safes) < 2L) {
    report$callout(
      id = "decision_boundary_info",
      content = "Cannot create decision boundary matrix: at least two numeric features are required.",
      level = "info",
      title = "Decision Boundary Matrix"
    )
    return(invisible(NULL))
  }

  l_use <- min(length(num_safes), 4L)
  num_use <- num_safes[seq_len(l_use)]
  df_num <- df[, c("y", num_use), drop = FALSE]
  b_res <- .ml_cls_boundary_step(
    df_num = df_num, target_levels = prep$target_levels, num_safes = num_use,
    algorithm = algorithm, hyper = hyper, set_seed = opts$set_seed, seed = opts$seed
  )

  disp_lbls <- unname(prep$safe_to_display[num_use])
  show_pts <- isTRUE(opts$points_shown)
  show_leg <- isTRUE(opts$legend_shown)

  if (l_use == 2L) {
    grd <- b_res$grids[["2_1"]]
    if (is.null(grd)) {
      report$callout(id = "decision_boundary_warn",
                     content = "Decision boundary could not be fitted for this feature pair.",
                     level = "warning", title = "Decision Boundary Matrix")
      return(invisible(NULL))
    }
    pts <- data.frame(
      x         = as.numeric(df_num[[num_use[1L]]]),
      y         = as.numeric(df_num[[num_use[2L]]]),
      obs_class = as.character(df_num$y),
      `_row_id` = as.integer(prep$complete_row_ids),
      stringsAsFactors = FALSE,
      check.names = FALSE
    )
    p_db <- .ml_plot_decision_boundary(
      grid_df      = grd,
      points_df    = pts,
      x_label      = disp_lbls[1L],
      y_label      = disp_lbls[2L],
      target_label = prep$target_display,
      class_levels = prep$target_levels,
      show_points  = show_pts,
      show_legend  = show_leg,
      width        = 440L,
      height       = 340L
    )
    report$plot(id = "decision_boundary_plot", title = "Decision Boundary Matrix",
                spec_or_chart = p_db, width = 440L, height = 340L)
    return(invisible(NULL))
  }

  cell_sz <- max(170L, min(230L, as.integer(580L / (l_use - 1L))))
  row_charts <- list()
  for (r in 2:l_use) {
    col_charts <- list()
    for (c_i in 1:(r - 1L)) {
      key <- sprintf("%d_%d", r, c_i)
      grd <- b_res$grids[[key]]
      if (is.null(grd)) next
      pts <- data.frame(
        x         = as.numeric(df_num[[num_use[c_i]]]),
        y         = as.numeric(df_num[[num_use[r]]]),
        obs_class = as.character(df_num$y),
        stringsAsFactors = FALSE
      )
      panel <- .ml_plot_decision_boundary(
        grid_df      = grd,
        points_df    = pts,
        x_label      = disp_lbls[c_i],
        y_label      = disp_lbls[r],
        target_label = prep$target_display,
        class_levels = prep$target_levels,
        show_points  = show_pts,
        show_legend  = show_leg,
        width        = cell_sz,
        height       = cell_sz
      )
      col_charts[[length(col_charts) + 1L]] <- panel
    }
    if (length(col_charts) > 0L) {
      row_charts[[length(row_charts) + 1L]] <- if (length(col_charts) == 1L) {
        col_charts[[1L]]
      } else {
        jaspGraphsNg::vl_hconcat(col_charts, spacing = 12L)
      }
    }
  }
  if (length(row_charts) == 0L) return(invisible(NULL))
  mat_chart <- if (length(row_charts) == 1L) {
    row_charts[[1L]]
  } else {
    c_out <- jaspGraphsNg::vl_vconcat(row_charts, spacing = 12L)
    if (show_leg) {
      c_out <- c_out |>
        jaspGraphsNg::vl_resolve_scale(color = "shared") |>
        jaspGraphsNg::vl_resolve_legend(color = "shared")
    }
    c_out
  }
  report$plot(id = "decision_boundary_plot", title = "Decision Boundary Matrix", spec_or_chart = mat_chart)
}

# ── Shared Classification Report Assembly Helper ──────────────────────────────

.ml_cls_emit_common_outputs <- function(report, data, opts, fit_res, prep,
                                        algorithm, model_type_label, meta = list(),
                                        boundary_hyper = list(),
                                        fi_extra_cols = NULL, fi_extra_df = NULL) {
  is_opt <- !identical(opts$model_optimization, "manual")
  is_cv <- is_opt &&
    (opts$model_valid %in% c("validationKFold", "validationLeaveOneOut")) &&
    !(algorithm %in% c("randomForest", "decisionTree", "neuralNetwork", "svm", "lda", "logistic", "naiveBayes"))

  # 1. Data Split Plot
  if (isTRUE(opts$data_split_plot)) {
    sp_plot <- .ml_plot_data_split(
      n_train = if (is_cv) fit_res$n_valid else fit_res$n_train,
      n_valid = if (!is_opt || is_cv) NULL else fit_res$n_valid,
      n_test  = fit_res$n_test,
      is_cv   = is_cv
    )
    report$plot(id = "data_split_plot", title = "Data Split", spec_or_chart = sp_plot, width = 560L, height = 110L)
  }

  # 2. Confusion Matrix Table + Heatmap
  if (isTRUE(opts$confusion_table)) {
    .ml_cls_emit_confusion(
      report        = report,
      obs           = fit_res$test_real,
      pred          = fit_res$test_pred,
      target_levels = prep$target_levels,
      proportions   = opts$confusion_proportions,
      transpose     = opts$confusion_transpose
    )
  }

  # 3. Class Proportions Table
  if (isTRUE(opts$class_proportions_table)) {
    .ml_cls_emit_class_proportions(
      report        = report,
      full_y        = prep$df[[prep$target_safe]],
      train_y       = fit_res$train_df[[prep$target_safe]],
      valid_y       = if (!is.null(fit_res$valid_df)) fit_res$valid_df[[prep$target_safe]] else NULL,
      test_y        = fit_res$test_real,
      target_levels = prep$target_levels,
      is_opt        = is_opt,
      is_cv         = is_cv
    )
  }

  # Compute ROC + AUC once (needed for validationMeasures and/or rocCurve)
  roc_info <- NULL
  if (isTRUE(opts$validation_measures) || isTRUE(opts$roc_curve)) {
    roc_info <- .ml_cls_compute_roc_and_auc(fit_res$test_real, fit_res$test_probs, prep$target_levels)
  }

  # 4. Model Performance Metrics Table
  if (isTRUE(opts$validation_measures)) {
    .ml_cls_emit_metrics_table(
      report        = report,
      test_real     = fit_res$test_real,
      test_pred     = fit_res$test_pred,
      auc_vec       = roc_info$auc,
      target_levels = prep$target_levels
    )
  }

  # 5. Feature Importance Table
  if (isTRUE(opts$feature_importance_table)) {
    .ml_emit_cls_feature_importance_table(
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

  # 6. Additive Explanations (SHAP) Table
  if (isTRUE(opts$table_shap)) {
    .ml_emit_cls_shap_table(
      report          = report,
      algorithm       = algorithm,
      model           = fit_res$model,
      train_x         = fit_res$train_df[, prep$predictor_safes, drop = FALSE],
      train_y         = fit_res$train_df[[prep$target_safe]],
      test_x          = fit_res$test_df[, prep$predictor_safes, drop = FALSE],
      target_levels   = prep$target_levels,
      predictor_safes = prep$predictor_safes,
      safe_to_display = prep$safe_to_display,
      from_idx        = opts$from_index,
      to_idx          = opts$to_index,
      set_seed        = opts$set_seed,
      seed            = opts$seed,
      meta            = meta
    )
  }

  # 7. ROC Curves Plot
  if (isTRUE(opts$roc_curve)) {
    if (is.null(roc_info) || nrow(roc_info$roc_df) == 0L) {
      report$callout(id = "roc_plot_info",
                     content = "ROC curves could not be computed because the test set contains fewer than 2 observed classes.",
                     level = "info", title = "ROC Curves Plot")
    } else {
      p_roc <- .ml_plot_roc_curves(roc_info$roc_df, target_label = prep$target_display)
      report$plot(id = "roc_curve_plot", title = "ROC Curves Plot",
                  spec_or_chart = p_roc, width = 460L, height = 340L)
    }
  }

  # 8. Andrews Curves Plot
  if (isTRUE(opts$andrews_curve)) {
    if (length(prep$predictor_safes) < 2L) {
      report$callout(id = "andrews_info",
                     content = "Andrews curves require a minimum of 2 feature variables.",
                     level = "info", title = "Andrews Curves Plot")
    } else {
      and_df <- .ml_build_andrews_df(
        df = prep$df, predictor_safes = prep$predictor_safes, target_safe = prep$target_safe,
        set_seed = opts$set_seed, seed = opts$seed
      )
      p_and <- .ml_plot_andrews_curves(and_df, target_label = prep$target_display)
      report$plot(id = "andrews_curve_plot", title = "Andrews Curves Plot",
                  spec_or_chart = p_and, width = 480L, height = 320L)
    }
  }

  # 9. Decision Boundary Matrix
  if (isTRUE(opts$decision_boundary)) {
    .ml_cls_emit_decision_boundary(report, prep$df, prep, algorithm, boundary_hyper, opts)
  }

  # 10. Declarative output columns (hard predictions, optional probabilities, test indicator)
  if (isTRUE(opts$add_predictions) && nzchar(trimws(opts$predictions_column))) {
    pred_col_name <- trimws(opts$predictions_column)
    .ml_emit_output_column(
      report      = report,
      target_ds   = data,
      key         = "predictions",
      name        = pred_col_name,
      values      = factor(as.character(fit_res$all_pred), levels = prep$target_levels),
      row_ids     = prep$complete_row_ids,
      column_type = "nominal",
      levels      = prep$target_levels,
      description = sprintf("Predicted %s (%s)", prep$target_display, model_type_label)
    )
    if (isTRUE(opts$add_probabilities) && !is.null(fit_res$all_probs)) {
      pr_mat <- as.matrix(fit_res$all_probs)
      for (j in seq_along(prep$target_levels)) {
        cls_nm <- prep$target_levels[j]
        .ml_emit_output_column(
          report      = report,
          target_ds   = data,
          key         = sprintf("prob_%d", j),
          name        = sprintf("%s_%s", pred_col_name, cls_nm),
          values      = as.numeric(pr_mat[, j]),
          row_ids     = prep$complete_row_ids,
          column_type = "scale",
          description = sprintf("Predicted probability for class '%s' (%s)", cls_nm, model_type_label)
        )
      }
    }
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

  # 11. Save trained model as serialized dataset
  if (isTRUE(opts$save_model)) {
    bundle <- .ml_build_model_bundle(
      purpose          = "classification",
      algorithm        = algorithm,
      model_type_label = model_type_label,
      model            = fit_res$model,
      prep             = prep,
      n_train          = fit_res$n_train,
      meta             = meta,
      train_df         = fit_res$train_df,
      train_y          = fit_res$train_df[[prep$target_safe]],
      target_levels    = prep$target_levels
    )
    .ml_emit_saved_model(report, opts, bundle)
  }
}

# ══════════════════════════════════════════════════════════════════════════════
# 1. mlClassificationBoosting (`gbm::gbm`, multinomial, n.cores = 1L)
# ══════════════════════════════════════════════════════════════════════════════

#' Options schema for Boosting Classification.
#' @export
mlClassificationBoostingOptions <- do.call(jaspNg::jasp_options, c(
  .ml_classification_common_opt_fields(),
  list(
    out_of_bag_improvement_plot = jaspNg::opt_bool(default = FALSE, alias = "outOfBagImprovementPlot"),
    deviance_plot               = jaspNg::opt_bool(default = FALSE, alias = "deviancePlot"),
    relative_influence_plot     = jaspNg::opt_bool(default = FALSE, alias = "relativeInfluencePlot"),
    shrinkage                   = jaspNg::opt_number(default = 0.1, min = 0.0001, max = 1),
    interaction_depth           = jaspNg::opt_int(default = 1L, min = 1L, alias = "interactionDepth"),
    min_observations_in_node    = jaspNg::opt_int(default = 10L, min = 1L, alias = "minObservationsInNode"),
    bagging_fraction            = jaspNg::opt_proportion(default = 0.5, alias = "baggingFraction"),
    model_optimization          = jaspNg::opt_enum(c("manual", "optimized"), default = "optimized", alias = "modelOptimization"),
    no_of_trees                 = jaspNg::opt_int(default = 100L, min = 1L, alias = "noOfTrees"),
    max_trees                   = jaspNg::opt_int(default = 100L, min = 1L, alias = "maxTrees")
  )
))

.ml_cls_boosting_step <- jaspNg::jasp_step(cache = "auto") %jasp%
  function(data_view, target_col, predictor_cols, indicator_col, holdout_data,
           test_data_manual, model_optimization, model_valid, validation_data_manual,
           no_of_folds, scale_variables, set_seed, seed,
           shrinkage, interaction_depth, min_observations_in_node, bagging_fraction,
           no_of_trees, max_trees) {
    .ml_with_single_process({
      prep <- .ml_prepare_supervised_data(
        data = data_view, target_col = target_col, predictor_cols = predictor_cols,
        indicator_col = indicator_col, holdout_mode = holdout_data,
        scale_vars = scale_variables, allow_nominal_predictors = TRUE, purpose = "classification"
      )
      if (!isTRUE(prep$ready)) return(list(error = prep$error))
      df <- prep$df
      n <- nrow(df)
      tlvls <- prep$target_levels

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
        } else if (identical(model_valid, "validationKFold")) {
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

        if (length(unique(as.character(train_df$y))) < 2L) {
          return(list(error = "Training set contains fewer than 2 target classes; adjust the split or seed."))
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

        fit <- tryCatch(.ml_quiet(gbm::gbm(
          formula           = form,
          data              = train_df[, c("y", prep$predictor_safes), drop = FALSE],
          distribution      = "multinomial",
          n.trees           = n_trees_init,
          shrinkage         = shrinkage,
          interaction.depth = as.integer(interaction_depth),
          n.minobsinnode    = as.integer(min_observations_in_node),
          bag.fraction      = bag_f,
          cv.folds          = cv_folds,
          n.cores           = 1L
        )), error = function(e) e)
        if (inherits(fit, "error")) {
          return(list(error = sprintf("Boosting fit failed: %s", conditionMessage(fit))))
        }

        # B8-3a workaround: preserve CV error curve and refit with cv.folds = 0L so n.trees == 1L never crashes gbmCrossValErr
        cv_err_out <- if (!is.null(fit$cv.error)) as.numeric(fit$cv.error) else numeric(0)
        if (identical(model_optimization, "optimized")) {
          opt_trees <- suppressWarnings(as.integer(.ml_quiet(gbm::gbm.perf(fit, plot.it = FALSE, method = "OOB"))[1L]))
          if (is.na(opt_trees) || opt_trees < 1L) opt_trees <- 1L
          opt_trees <- min(opt_trees, n_trees_init)
          if (length(cv_err_out) >= opt_trees) {
            cv_err_out <- cv_err_out[seq_len(opt_trees)]
          }
          fit <- .ml_quiet(gbm::gbm(
            formula           = form,
            data              = train_df[, c("y", prep$predictor_safes), drop = FALSE],
            distribution      = "multinomial",
            n.trees           = opt_trees,
            shrinkage         = shrinkage,
            interaction.depth = as.integer(interaction_depth),
            n.minobsinnode    = as.integer(min_observations_in_node),
            bag.fraction      = bag_f,
            cv.folds          = 0L,
            n.cores           = 1L
          ))
          n_trees_final <- opt_trees
          v_probs <- .ml_gbm_multinomial_probs(fit, valid_df[, prep$predictor_safes, drop = FALSE], n_trees_final, tlvls)
          v_pred <- factor(tlvls[max.col(v_probs, ties.method = "first")], levels = tlvls)
          valid_acc <- .ml_cls_accuracy(valid_df$y, v_pred)
        } else {
          n_trees_final <- n_trees_init
          valid_acc <- NA_real_
        }

        all_probs <- .ml_gbm_multinomial_probs(fit, df[, prep$predictor_safes, drop = FALSE], n_trees_final, tlvls)
        all_pred <- factor(tlvls[max.col(all_probs, ties.method = "first")], levels = tlvls)
        test_probs <- all_probs[sp$test_idx, , drop = FALSE]
        test_pred <- all_pred[sp$test_idx]
        test_real <- test_df$y
        rel_inf <- .ml_quiet(summary(fit, plotit = FALSE))
        clean_fit <- .ml_clean_model_for_export(fit)

        list(
          error          = NULL,
          model          = clean_fit,
          n_trees        = as.integer(n_trees_final),
          cv_folds       = as.integer(cv_folds),
          test_acc       = .ml_cls_accuracy(test_real, test_pred),
          valid_acc      = valid_acc,
          n_train        = nrow(train_df),
          n_valid        = if (!is.null(valid_df)) nrow(valid_df) else 0L,
          n_test         = nrow(test_df),
          test_idx       = sp$test_idx,
          test_real      = test_real,
          test_pred      = test_pred,
          test_probs     = test_probs,
          all_pred       = all_pred,
          all_probs      = all_probs,
          test_indicator = sp$test_indicator,
          train_df       = train_df,
          valid_df       = valid_df,
          test_df        = test_df,
          rel_inf        = data.frame(safe_var = as.character(rel_inf$var), rel_inf = as.numeric(rel_inf$rel.inf), stringsAsFactors = FALSE),
          oob_improve    = as.numeric(fit$oobag.improve),
          train_error    = as.numeric(fit$train.error),
          cv_error       = cv_err_out
        )
      })
    })
  }

#' Boosting Classification analysis.
#' @export
mlClassificationBoosting <- jaspNg::jasp_analysis(
  "mlClassificationBoosting",
  options = mlClassificationBoostingOptions,
  input_mode = "single"
) %jasp% function(data, opts) {
  report <- jaspNg::jasp_report()
  preds <- unique(.ml_nonempty_str(opts$predictors))
  tgt <- .ml_nonempty_str(opts$target)
  if (length(tgt) == 0L || length(preds) < 2L) {
    return(.ml_cls_empty_summary(report, "Boosting Classification", min_preds = 2L))
  }

  ind_col <- if (identical(opts$holdout_data, "testSetIndicator")) opts$test_set_indicator_variable else NULL
  sel_cols <- unique(c(tgt[1L], preds, .ml_nonempty_str(ind_col)))
  sub_view <- data$select(sel_cols)

  prep <- .ml_prepare_supervised_data(
    data = sub_view, target_col = tgt[1L], predictor_cols = preds,
    indicator_col = ind_col, holdout_mode = opts$holdout_data,
    scale_vars = opts$scale_variables, allow_nominal_predictors = TRUE, purpose = "classification"
  )
  if (!isTRUE(prep$ready)) {
    report$callout(id = "validation_error", content = prep$error, level = "error", title = "Boosting Classification")
    return(report)
  }

  res <- .ml_cls_boosting_step(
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
    no_of_trees              = opts$no_of_trees,
    max_trees                = opts$max_trees
  )
  if (!is.null(res$error)) {
    report$callout(id = "analysis_error", content = res$error, level = "error", title = "Boosting Classification")
    return(report)
  }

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
    jaspNg::jasp_col("n_train", "n(Train)", "int")
  )
  sum_row <- list(trees = res$n_trees, shrinkage = opts$shrinkage, n_train = disp_n_train)
  if (is_opt) {
    sum_cols[[length(sum_cols) + 1L]] <- jaspNg::jasp_col("n_valid", "n(Validation)", "int")
    sum_row$n_valid <- disp_n_valid
  }
  sum_cols[[length(sum_cols) + 1L]] <- jaspNg::jasp_col("n_test", "n(Test)", "int")
  sum_row$n_test <- res$n_test
  if (is_opt) {
    sum_cols[[length(sum_cols) + 1L]] <- jaspNg::jasp_col("valid_acc", "Validation Accuracy", "number")
    sum_row$valid_acc <- res$valid_acc
  }
  sum_cols[[length(sum_cols) + 1L]] <- jaspNg::jasp_col("test_acc", "Test Accuracy", "number")
  sum_row$test_acc <- res$test_acc

  fns <- character(0)
  if (is_opt) fns <- c(fns, "The model is optimized with respect to the out-of-bag accuracy.")
  if (isTRUE(opts$save_model)) {
    fns <- c(fns, sprintf(
      "The trained model is exported as dataset '%s'.",
      if (nzchar(trimws(opts$saved_model_title))) opts$saved_model_title else "Trained ML Model"
    ))
  }
  report$table(id = "model_summary", title = "Model Summary: Boosting Classification",
               columns = sum_cols, rows = list(sum_row), footnotes = if (length(fns) > 0L) fns else NULL)

  meta <- list(n_trees = res$n_trees, shrinkage = opts$shrinkage)
  b_hyper <- list(
    n_trees = res$n_trees, shrinkage = opts$shrinkage,
    interaction_depth = opts$interaction_depth,
    min_obs_node = opts$min_observations_in_node,
    bagging_fraction = opts$bagging_fraction
  )
  .ml_cls_emit_common_outputs(
    report = report, data = data, opts = opts, fit_res = res, prep = prep,
    algorithm = "boosting", model_type_label = "Boosting", meta = meta,
    boundary_hyper = b_hyper,
    fi_extra_cols = list(jaspNg::jasp_col("rel_inf", "Relative Influence", "number")),
    fi_extra_df   = res$rel_inf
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
        y_label = "OOB Change in Multinomial Deviance"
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
      y_label      = "Multinomial Deviance",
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
# 2. mlClassificationDecisionTree (`rpart::rpart`, method = "class")
# ══════════════════════════════════════════════════════════════════════════════

#' Options schema for Decision Tree Classification.
#' @export
mlClassificationDecisionTreeOptions <- do.call(jaspNg::jasp_options, c(
  .ml_classification_common_opt_fields(),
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

.ml_cls_dt_step <- jaspNg::jasp_step(cache = "auto") %jasp%
  function(data_view, target_col, predictor_cols, indicator_col, holdout_data,
           test_data_manual, model_optimization, validation_data_manual,
           scale_variables, set_seed, seed,
           min_obs_split, min_obs_node, interaction_depth, cp_manual, max_cp) {
    .ml_with_single_process({
      prep <- .ml_prepare_supervised_data(
        data = data_view, target_col = target_col, predictor_cols = predictor_cols,
        indicator_col = indicator_col, holdout_mode = holdout_data,
        scale_vars = scale_variables, allow_nominal_predictors = TRUE, purpose = "classification"
      )
      if (!isTRUE(prep$ready)) return(list(error = prep$error))
      df <- prep$df
      n <- nrow(df)
      tlvls <- prep$target_levels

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
        valid_acc <- NA_real_

        if (identical(model_optimization, "manual")) {
          best_cp <- as.numeric(cp_manual)
        } else {
          cp_grid <- seq(0, max(0, as.numeric(max_cp)), by = 0.01)
          valid_store <- numeric(length(cp_grid))
          train_store <- numeric(length(cp_grid))
          for (i in seq_along(cp_grid)) {
            jaspNg::jasp_check_cancelled()
            f_i <- rpart::rpart(
              formula = form, data = train_df, method = "class", x = TRUE, y = TRUE,
              control = rpart::rpart.control(
                minsplit  = as.integer(min_obs_split),
                minbucket = as.integer(min_obs_node),
                maxdepth  = maxdepth,
                cp        = cp_grid[i]
              )
            )
            vp <- tlvls[max.col(stats::predict(f_i, newdata = valid_df, type = "prob"), ties.method = "first")]
            tp <- tlvls[max.col(stats::predict(f_i, newdata = train_df, type = "prob"), ties.method = "first")]
            valid_store[i] <- .ml_cls_accuracy(valid_df$y, vp)
            train_store[i] <- .ml_cls_accuracy(train_df$y, tp)
          }
          best_cp <- cp_grid[which.max(valid_store)]
        }

        fit <- rpart::rpart(
          formula = form, data = train_df, method = "class", x = TRUE, y = TRUE,
          control = rpart::rpart.control(
            minsplit  = as.integer(min_obs_split),
            minbucket = as.integer(min_obs_node),
            maxdepth  = maxdepth,
            cp        = best_cp
          )
        )
        if (!is.null(valid_df)) {
          vp <- tlvls[max.col(stats::predict(fit, newdata = valid_df, type = "prob"), ties.method = "first")]
          valid_acc <- .ml_cls_accuracy(valid_df$y, vp)
        }

        all_probs <- .ml_align_prob_matrix(stats::predict(fit, newdata = df, type = "prob"), nrow(df), tlvls)
        all_pred <- factor(tlvls[max.col(all_probs, ties.method = "first")], levels = tlvls)
        test_probs <- all_probs[sp$test_idx, , drop = FALSE]
        test_pred <- all_pred[sp$test_idx]
        n_splits <- if (!is.null(fit$splits)) nrow(fit$splits) else 0L

        var_imp <- fit$variable.importance
        vi_df <- if (!is.null(var_imp) && length(var_imp) > 0L) {
          ord <- order(var_imp, decreasing = TRUE)
          vals <- as.numeric(var_imp[ord])
          data.frame(safe_var = names(var_imp)[ord], rel_imp = vals / sum(vals) * 100, stringsAsFactors = FALSE)
        } else {
          data.frame(safe_var = character(0), rel_imp = numeric(0), stringsAsFactors = FALSE)
        }

        clean_fit <- .ml_clean_model_for_export(fit)

        list(
          error          = NULL,
          model          = clean_fit,
          penalty        = best_cp,
          n_splits       = as.integer(n_splits),
          test_acc       = .ml_cls_accuracy(test_df$y, test_pred),
          valid_acc      = valid_acc,
          n_train        = nrow(train_df),
          n_valid        = if (!is.null(valid_df)) nrow(valid_df) else 0L,
          n_test         = nrow(test_df),
          test_idx       = sp$test_idx,
          test_real      = test_df$y,
          test_pred      = test_pred,
          test_probs     = test_probs,
          all_pred       = all_pred,
          all_probs      = all_probs,
          test_indicator = sp$test_indicator,
          train_df       = train_df,
          valid_df       = valid_df,
          test_df        = test_df,
          var_imp        = vi_df,
          cp_grid        = cp_grid,
          valid_store    = valid_store,
          train_store    = train_store
        )
      })
    })
  }

#' Decision Tree Classification analysis.
#' @export
mlClassificationDecisionTree <- jaspNg::jasp_analysis(
  "mlClassificationDecisionTree",
  options = mlClassificationDecisionTreeOptions,
  input_mode = "single"
) %jasp% function(data, opts) {
  report <- jaspNg::jasp_report()
  preds <- unique(.ml_nonempty_str(opts$predictors))
  tgt <- .ml_nonempty_str(opts$target)
  if (length(tgt) == 0L || length(preds) < 1L) {
    return(.ml_cls_empty_summary(report, "Decision Tree Classification", min_preds = 1L))
  }

  ind_col <- if (identical(opts$holdout_data, "testSetIndicator")) opts$test_set_indicator_variable else NULL
  sel_cols <- unique(c(tgt[1L], preds, .ml_nonempty_str(ind_col)))
  sub_view <- data$select(sel_cols)

  prep <- .ml_prepare_supervised_data(
    data = sub_view, target_col = tgt[1L], predictor_cols = preds,
    indicator_col = ind_col, holdout_mode = opts$holdout_data,
    scale_vars = opts$scale_variables, allow_nominal_predictors = TRUE, purpose = "classification"
  )
  if (!isTRUE(prep$ready)) {
    report$callout(id = "validation_error", content = prep$error, level = "error", title = "Decision Tree Classification")
    return(report)
  }

  res <- .ml_cls_dt_step(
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
    report$callout(id = "analysis_error", content = res$error, level = "error", title = "Decision Tree Classification")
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
    sum_cols[[length(sum_cols) + 1L]] <- jaspNg::jasp_col("valid_acc", "Validation Accuracy", "number")
    sum_row$valid_acc <- res$valid_acc
  }
  sum_cols[[length(sum_cols) + 1L]] <- jaspNg::jasp_col("test_acc", "Test Accuracy", "number")
  sum_row$test_acc <- res$test_acc

  fns <- character(0)
  if (isTRUE(opts$save_model)) {
    fns <- c(fns, sprintf(
      "The trained model is exported as dataset '%s'.",
      if (nzchar(trimws(opts$saved_model_title))) opts$saved_model_title else "Trained ML Model"
    ))
  }
  report$table(id = "model_summary", title = "Model Summary: Decision Tree Classification",
               columns = sum_cols, rows = list(sum_row), footnotes = if (length(fns) > 0L) fns else NULL)

  has_vi <- nrow(res$var_imp) > 0L
  b_hyper <- list(
    min_obs_split = opts$min_observations_for_split,
    min_obs_node = opts$min_observations_in_node,
    interaction_depth = opts$interaction_depth,
    penalty = res$penalty
  )
  .ml_cls_emit_common_outputs(
    report = report, data = data, opts = opts, fit_res = res, prep = prep,
    algorithm = "decisionTree", model_type_label = "Decision tree",
    meta = list(penalty = res$penalty, n_splits = res$n_splits),
    boundary_hyper = b_hyper,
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
        sp_fns <- c(sp_fns, "For each level of the tree, only the split with the highest improvement in Gini index is shown.")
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
        footnotes = if (length(sp_fns) > 0L) sp_fns else NULL
      )
    }
  }

  # Optimization Plot
  if (isTRUE(opts$optim_plot) && is_opt && length(res$cp_grid) > 0L) {
    opt_idx <- which.max(res$valid_store)
    p_opt <- .ml_plot_optim_curve(
      x_vals      = res$cp_grid,
      series_list = list("Validation set" = res$valid_store, "Training set" = res$train_store),
      x_label     = "Complexity Penalty",
      y_label     = "Classification Accuracy",
      opt_x       = res$penalty,
      opt_y       = res$valid_store[opt_idx],
      opt_label   = "Optimal cp"
    )
    report$plot(id = "optim_plot", title = "Classification Accuracy Plot", spec_or_chart = p_opt)
  }

  # Decision Tree Plot
  if (isTRUE(opts$decision_tree_plot)) {
    if (is.null(res$model$splits) || nrow(res$model$splits) == 0L) {
      report$callout(id = "tree_plot_empty", content = "Plotting not possible: No splits were made in the tree.",
                     level = "info", title = "Decision Tree Plot")
    } else {
      p_tree <- .ml_plot_decision_tree(res$model, prep$safe_to_display, purpose = "classification")
      if (!is.null(p_tree)) {
        report$plot(id = "decision_tree_plot", title = "Decision Tree Plot", spec_or_chart = p_tree, width = 600L, height = 420L)
      }
    }
  }

  report
}

# ══════════════════════════════════════════════════════════════════════════════
# 3. mlClassificationKnn (`kknn`)
# ══════════════════════════════════════════════════════════════════════════════

#' Options schema for K-Nearest Neighbors Classification.
#' @export
mlClassificationKnnOptions <- do.call(jaspNg::jasp_options, c(
  .ml_classification_common_opt_fields(),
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

.ml_cls_knn_step <- jaspNg::jasp_step(cache = "auto") %jasp%
  function(data_view, target_col, predictor_cols, indicator_col, holdout_data,
           test_data_manual, model_optimization, model_valid, validation_data_manual,
           no_of_folds, scale_variables, set_seed, seed,
           kernel, distance_p, k_manual, k_max) {
    .ml_with_single_process({
      prep <- .ml_prepare_supervised_data(
        data = data_view, target_col = target_col, predictor_cols = predictor_cols,
        indicator_col = indicator_col, holdout_mode = holdout_data,
        scale_vars = scale_variables, allow_nominal_predictors = TRUE, purpose = "classification"
      )
      if (!isTRUE(prep$ready)) return(list(error = prep$error))
      df <- prep$df
      n <- nrow(df)
      tlvls <- prep$target_levels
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
        valid_acc <- NA_real_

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
          } else if (identical(model_valid, "validationManual")) {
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
              valid_store[k_i] <- .ml_cls_accuracy(valid_df$y, vf$fitted.values)
              tf <- kknn::kknn(formula = form, train = train_df, test = train_df, k = k_i,
                               distance = dist_num, kernel = kernel, scale = FALSE)
              train_store[k_i] <- .ml_cls_accuracy(train_df$y, tf$fitted.values)
            }
            nn <- nn_range[which.max(valid_store)]
            valid_acc <- valid_store[nn]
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
              valid_store[k_i] <- .ml_cls_accuracy(cvf[[1L]][, 1L], cvf[[1L]][, 2L])
            }
            nn <- nn_range[which.max(valid_store)]
            valid_acc <- valid_store[nn]
          } else {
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
            valid_store <- as.numeric(1 - loo_fit$MISCLASS)
            nn <- nn_range[which.max(valid_store)]
            valid_acc <- valid_store[nn]
          }

          pred_model <- kknn::train.kknn(formula = form, data = train_df, ks = nn,
                                         distance = dist_num, kernel = kernel, scale = FALSE)
          all_probs <- .ml_align_prob_matrix(stats::predict(pred_model, newdata = df, type = "prob"), nrow(df), tlvls)
          all_pred <- factor(as.character(stats::predict(pred_model, newdata = df, type = "raw")), levels = tlvls)
          test_probs <- all_probs[sp$test_idx, , drop = FALSE]
          test_pred <- all_pred[sp$test_idx]
          clean_model <- .ml_clean_model_for_export(pred_model)

          list(
            error          = NULL,
            model          = clean_model,
            nn             = as.integer(nn),
            kernel         = kernel,
            distance       = dist_num,
            test_acc       = .ml_cls_accuracy(test_df$y, test_pred),
            valid_acc      = valid_acc,
            n_train        = nrow(train_df),
            n_valid        = if (!is.null(valid_df)) nrow(valid_df) else 0L,
            n_test         = nrow(test_df),
            test_idx       = sp$test_idx,
            test_real      = test_df$y,
            test_pred      = test_pred,
            test_probs     = test_probs,
            all_pred       = all_pred,
            all_probs      = all_probs,
            test_indicator = sp$test_indicator,
            train_df       = train_df,
            valid_df       = valid_df,
            test_df        = test_df,
            valid_store    = valid_store,
            train_store    = train_store
          )
        })
      })
    })
  }

#' K-Nearest Neighbors Classification analysis.
#' @export
mlClassificationKnn <- jaspNg::jasp_analysis(
  "mlClassificationKnn",
  options = mlClassificationKnnOptions,
  input_mode = "single"
) %jasp% function(data, opts) {
  report <- jaspNg::jasp_report()
  preds <- unique(.ml_nonempty_str(opts$predictors))
  tgt <- .ml_nonempty_str(opts$target)
  if (length(tgt) == 0L || length(preds) < 1L) {
    return(.ml_cls_empty_summary(report, "K-Nearest Neighbors Classification", min_preds = 1L))
  }

  ind_col <- if (identical(opts$holdout_data, "testSetIndicator")) opts$test_set_indicator_variable else NULL
  sel_cols <- unique(c(tgt[1L], preds, .ml_nonempty_str(ind_col)))
  sub_view <- data$select(sel_cols)

  prep <- .ml_prepare_supervised_data(
    data = sub_view, target_col = tgt[1L], predictor_cols = preds,
    indicator_col = ind_col, holdout_mode = opts$holdout_data,
    scale_vars = opts$scale_variables, allow_nominal_predictors = TRUE, purpose = "classification"
  )
  if (!isTRUE(prep$ready)) {
    report$callout(id = "validation_error", content = prep$error, level = "error", title = "K-Nearest Neighbors Classification")
    return(report)
  }

  res <- .ml_cls_knn_step(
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
    report$callout(id = "analysis_error", content = res$error, level = "error", title = "K-Nearest Neighbors Classification")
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
    sum_cols[[length(sum_cols) + 1L]] <- jaspNg::jasp_col("valid_acc", "Validation Accuracy", "number")
    sum_row$valid_acc <- res$valid_acc
  }
  sum_cols[[length(sum_cols) + 1L]] <- jaspNg::jasp_col("test_acc", "Test Accuracy", "number")
  sum_row$test_acc <- res$test_acc

  fns <- character(0)
  if (is_opt) {
    fns <- c(fns, "The model is optimized with respect to the validation set accuracy.")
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
  report$table(id = "model_summary", title = "Model Summary: K-Nearest Neighbors Classification",
               columns = sum_cols, rows = list(sum_row), footnotes = if (length(fns) > 0L) fns else NULL)

  meta <- list(k = res$nn, kernel = res$kernel, distance = res$distance)
  .ml_cls_emit_common_outputs(
    report = report, data = data, opts = opts, fit_res = res, prep = prep,
    algorithm = "knn", model_type_label = "K-nearest neighbors",
    meta = meta, boundary_hyper = meta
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
      y_label     = "Classification Accuracy",
      opt_x       = res$nn,
      opt_y       = res$valid_store[res$nn],
      opt_label   = "Optimal k"
    )
    report$plot(id = "error_vs_k_plot", title = "Classification Accuracy Plot", spec_or_chart = p_k)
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
# 4. mlClassificationLda (`MASS::lda`)
# ══════════════════════════════════════════════════════════════════════════════

#' Options schema for Linear Discriminant Classification.
#' @export
mlClassificationLdaOptions <- do.call(jaspNg::jasp_options, c(
  .ml_classification_common_opt_fields(),
  list(
    coefficients_table = jaspNg::opt_bool(default = FALSE, alias = "coefficientsTable"),
    prior_table        = jaspNg::opt_bool(default = FALSE, alias = "priorTable"),
    mean_table         = jaspNg::opt_bool(default = FALSE, alias = "meanTable"),
    matrix_plot        = jaspNg::opt_bool(default = FALSE, alias = "matrixPlot"),
    plot_densities     = jaspNg::opt_bool(default = TRUE, alias = "plotDensities"),
    plot_statistics    = jaspNg::opt_bool(default = TRUE, alias = "plotStatistics"),
    manova_table       = jaspNg::opt_bool(default = FALSE, alias = "manovaTable"),
    box_test           = jaspNg::opt_bool(default = FALSE, alias = "boxTest"),
    multicol_table     = jaspNg::opt_bool(default = FALSE, alias = "multicolTable"),
    multinormal_table  = jaspNg::opt_bool(default = FALSE, alias = "multinormalTable"),
    estimation_method  = jaspNg::opt_enum(c("moment", "mle", "covMve", "t"), default = "moment", alias = "estimationMethod"),
    model_optimization = jaspNg::opt_enum(c("manual", "optimized"), default = "manual", alias = "modelOptimization"),
    manual             = jaspNg::opt_bool(default = TRUE)
  )
))

.ml_box_m_test <- function(x_mat, grouping) {
  x_mat <- as.matrix(x_mat)
  g <- factor(as.character(grouping))
  lev <- levels(g)
  nlev <- length(lev)
  p <- ncol(x_mat)
  counts <- as.integer(table(g))
  if (nlev < 2L || any(counts < 2L)) {
    return(list(error = "There are one or more levels in the target variable with fewer than two observations."))
  }
  dfs <- counts - 1
  mats <- vector("list", nlev)
  aux <- vector("list", nlev)
  logdet <- numeric(nlev)
  for (i in seq_len(nlev)) {
    m_i <- stats::cov(x_mat[g == lev[i], , drop = FALSE])
    d_i <- det(m_i)
    mats[[i]] <- m_i
    aux[[i]] <- m_i * dfs[i]
    logdet[i] <- if (is.finite(d_i) && d_i > 0) log(d_i) else NA_real_
  }
  pooled <- Reduce("+", aux) / sum(dfs)
  det_p <- det(pooled)
  if (!is.finite(det_p) || det_p <= 0 || any(!is.finite(logdet))) {
    return(list(
      error = "Box's M test cannot be computed because a class covariance matrix is singular.",
      pooled = pooled
    ))
  }
  minus2logM <- sum(dfs) * log(det_p) - sum(logdet * dfs)
  Co <- (((2 * p^2) + (3 * p) - 1) / (6 * (p + 1) * (nlev - 1))) * (sum(1 / dfs) - (1 / sum(dfs)))
  chi2 <- minus2logM * (1 - Co)
  dfchi <- (choose(p, 2) + p) * (nlev - 1)
  pval <- stats::pchisq(chi2, dfchi, lower.tail = FALSE)
  list(error = NULL, chi2 = as.numeric(chi2), df = as.integer(dfchi), pval = as.numeric(pval), pooled = pooled)
}

.ml_cls_lda_step <- jaspNg::jasp_step(cache = "auto") %jasp%
  function(data_view, target_col, predictor_cols, indicator_col, holdout_data,
           test_data_manual, scale_variables, estimation_method, set_seed, seed) {
    .ml_with_single_process({
      prep <- .ml_prepare_supervised_data(
        data = data_view, target_col = target_col, predictor_cols = predictor_cols,
        indicator_col = indicator_col, holdout_mode = holdout_data,
        scale_vars = scale_variables, allow_nominal_predictors = FALSE, purpose = "classification"
      )
      if (!isTRUE(prep$ready)) return(list(error = prep$error))
      df <- prep$df
      n <- nrow(df)
      tlvls <- prep$target_levels
      if (n < 5L) {
        return(list(error = "At least 5 complete observations are required for Linear Discriminant Analysis."))
      }

      lda_method <- switch(estimation_method,
        "moment" = "moment", "mle" = "mle", "covMve" = "mve", "t" = "t", "moment"
      )

      jaspNg::jasp_with_optional_seed(set_seed, seed, {
        sp <- .ml_split_indices(
          n = n, holdout_data = holdout_data, test_data_manual = test_data_manual,
          indicator = prep$indicator, model_optimization = "manual"
        )
        train_df <- df[sp$train_idx, , drop = FALSE]
        test_df <- df[sp$test_idx, , drop = FALSE]
        if (length(unique(as.character(train_df$y))) < 2L) {
          return(list(error = "Training set contains fewer than 2 target classes; adjust the split or seed."))
        }

        form <- .ml_reg_make_formula(prep$predictor_safes, intercept = TRUE)
        fit <- tryCatch(
          .ml_quiet(MASS::lda(formula = form, data = train_df, method = lda_method, CV = FALSE)),
          error = function(e) e
        )
        if (inherits(fit, "error")) {
          return(list(error = sprintf("LDA fit failed: %s", conditionMessage(fit))))
        }

        all_p <- stats::predict(fit, newdata = df)
        test_p <- stats::predict(fit, newdata = test_df)
        train_p <- stats::predict(fit, newdata = train_df)

        all_probs <- .ml_align_prob_matrix(all_p$posterior, nrow(df), tlvls)
        all_pred <- factor(as.character(all_p$class), levels = tlvls)
        test_probs <- .ml_align_prob_matrix(test_p$posterior, nrow(test_df), tlvls)
        test_pred <- factor(as.character(test_p$class), levels = tlvls)

        # Constants: (prior %*% means) %*% scaling
        gmean <- as.numeric(fit$prior %*% fit$means)
        constants <- as.numeric(gmean %*% fit$scaling)
        names(constants) <- colnames(fit$scaling)

        clean_fit <- .ml_clean_model_for_export(fit)

        list(
          error          = NULL,
          model          = clean_fit,
          method         = lda_method,
          scaling        = fit$scaling,
          constants      = constants,
          prior          = fit$prior,
          postprob       = colMeans(test_probs, na.rm = TRUE),
          class_means    = fit$means,
          train_ld       = as.matrix(train_p$x),
          test_acc       = .ml_cls_accuracy(test_df$y, test_pred),
          n_train        = nrow(train_df),
          n_valid        = 0L,
          n_test         = nrow(test_df),
          test_idx       = sp$test_idx,
          test_real      = test_df$y,
          test_pred      = test_pred,
          test_probs     = test_probs,
          all_pred       = all_pred,
          all_probs      = all_probs,
          test_indicator = sp$test_indicator,
          train_df       = train_df,
          valid_df       = NULL,
          test_df        = test_df
        )
      })
    })
  }

#' Linear Discriminant Classification analysis.
#' @export
mlClassificationLda <- jaspNg::jasp_analysis(
  "mlClassificationLda",
  options = mlClassificationLdaOptions,
  input_mode = "single"
) %jasp% function(data, opts) {
  report <- jaspNg::jasp_report()
  preds <- unique(.ml_nonempty_str(opts$predictors))
  tgt <- .ml_nonempty_str(opts$target)
  if (length(tgt) == 0L || length(preds) < 2L) {
    return(.ml_cls_empty_summary(report, "Linear Discriminant Classification", min_preds = 2L))
  }

  ind_col <- if (identical(opts$holdout_data, "testSetIndicator")) opts$test_set_indicator_variable else NULL
  sel_cols <- unique(c(tgt[1L], preds, .ml_nonempty_str(ind_col)))
  sub_view <- data$select(sel_cols)

  prep <- .ml_prepare_supervised_data(
    data = sub_view, target_col = tgt[1L], predictor_cols = preds,
    indicator_col = ind_col, holdout_mode = opts$holdout_data,
    scale_vars = opts$scale_variables, allow_nominal_predictors = FALSE, purpose = "classification"
  )
  if (!isTRUE(prep$ready)) {
    report$callout(id = "validation_error", content = prep$error, level = "error", title = "Linear Discriminant Classification")
    return(report)
  }

  res <- .ml_cls_lda_step(
    data_view         = sub_view,
    target_col        = tgt[1L],
    predictor_cols    = preds,
    indicator_col     = ind_col,
    holdout_data      = opts$holdout_data,
    test_data_manual  = opts$test_data_manual,
    scale_variables   = opts$scale_variables,
    estimation_method = opts$estimation_method,
    set_seed          = opts$set_seed,
    seed              = opts$seed
  )
  if (!is.null(res$error)) {
    report$callout(id = "analysis_error", content = res$error, level = "error", title = "Linear Discriminant Classification")
    return(report)
  }

  method_lbl <- switch(opts$estimation_method,
    "moment" = "Moment", "mle" = "MLE", "covMve" = "MVE", "t" = "t", "Moment"
  )
  fns <- character(0)
  if (isTRUE(opts$save_model)) {
    fns <- c(fns, sprintf(
      "The trained model is exported as dataset '%s'.",
      if (nzchar(trimws(opts$saved_model_title))) opts$saved_model_title else "Trained ML Model"
    ))
  }
  report$table(
    id = "model_summary",
    title = "Model Summary: Linear Discriminant Classification",
    columns = list(
      jaspNg::jasp_col("lda",      "Linear Discriminants", "int"),
      jaspNg::jasp_col("method",   "Method",               "string"),
      jaspNg::jasp_col("n_train",  "n(Train)",             "int"),
      jaspNg::jasp_col("n_test",   "n(Test)",              "int"),
      jaspNg::jasp_col("test_acc", "Test Accuracy",        "number")
    ),
    rows = list(list(
      lda      = as.integer(ncol(res$scaling)),
      method   = method_lbl,
      n_train  = res$n_train,
      n_test   = res$n_test,
      test_acc = res$test_acc
    )),
    footnotes = if (length(fns) > 0L) fns else NULL
  )

  meta <- list(n_ld = as.integer(ncol(res$scaling)), method = res$method)
  .ml_cls_emit_common_outputs(
    report = report, data = data, opts = opts, fit_res = res, prep = prep,
    algorithm = "lda", model_type_label = "Linear discriminant",
    meta = meta, boundary_hyper = list(method = res$method)
  )

  # LDA Coefficients Table
  if (isTRUE(opts$coefficients_table)) {
    sc <- res$scaling
    ld_cols <- colnames(sc)
    c_cols <- list(jaspNg::jasp_col("pred_level", "", "string"))
    for (lc in ld_cols) c_cols[[length(c_cols) + 1L]] <- jaspNg::jasp_col(lc, lc, "number")

    c_rows <- list()
    const_row <- list(pred_level = "(Constant)")
    for (j in seq_along(ld_cols)) const_row[[ld_cols[j]]] <- as.numeric(res$constants[j])
    c_rows[[1L]] <- const_row

    rnames <- rownames(sc)
    for (i in seq_len(nrow(sc))) {
      r <- list(pred_level = unname(prep$safe_to_display[rnames[i]] %||% rnames[i]))
      for (j in seq_along(ld_cols)) r[[ld_cols[j]]] <- as.numeric(sc[i, j])
      c_rows[[length(c_rows) + 1L]] <- r
    }
    report$table(id = "coefficients_table", title = "Linear Discriminant Coefficients", columns = c_cols, rows = c_rows)
  }

  # Prior and Posterior Probabilities Table
  if (isTRUE(opts$prior_table)) {
    lv <- names(res$prior)
    p_rows <- lapply(lv, function(cl) {
      list(
        typeprob  = cl,
        prior     = as.numeric(res$prior[[cl]]),
        posterior = if (cl %in% names(res$postprob)) as.numeric(res$postprob[[cl]]) else NA_real_
      )
    })
    report$table(
      id = "prior_table", title = "Prior and Posterior Class Probabilities",
      columns = list(
        jaspNg::jasp_col("typeprob",  "",          "string"),
        jaspNg::jasp_col("prior",     "Prior",     "number"),
        jaspNg::jasp_col("posterior", "Posterior", "number")
      ),
      rows = p_rows
    )
  }

  # Class Means in Training Data
  if (isTRUE(opts$mean_table)) {
    gm <- res$class_means
    m_cols <- list(jaspNg::jasp_col("target_level", "", "string"))
    for (sv in prep$predictor_safes) {
      m_cols[[length(m_cols) + 1L]] <- jaspNg::jasp_col(sv, unname(prep$safe_to_display[sv]), "number")
    }
    m_rows <- lapply(seq_len(nrow(gm)), function(i) {
      r <- list(target_level = rownames(gm)[i])
      for (sv in prep$predictor_safes) r[[sv]] <- as.numeric(gm[i, sv])
      r
    })
    report$table(id = "mean_table", title = "Class Means in Training Data", columns = m_cols, rows = m_rows)
  }

  # Assumption checks on full prepared dataset
  x_full <- as.matrix(prep$df[, prep$predictor_safes, drop = FALSE])
  y_full <- prep$df[[prep$target_safe]]

  if (isTRUE(opts$manova_table)) {
    m_res <- tryCatch({
      man <- stats::manova(x_full ~ y_full)
      summary.aov(man)
    }, error = function(e) e)
    if (inherits(m_res, "error")) {
      report$callout(id = "manova_err", content = conditionMessage(m_res),
                     level = "warning", title = "Tests of Equality of Class Means")
    } else {
      m_rows <- lapply(seq_along(m_res), function(i) {
        sm <- as.matrix(m_res[[i]])
        list(
          model = prep$predictor_displays[i],
          f     = as.numeric(sm[1L, 4L]),
          df1   = as.integer(sm[1L, 1L]),
          df2   = as.integer(sm[2L, 1L]),
          p     = as.numeric(sm[1L, 5L])
        )
      })
      report$table(
        id = "manova_table", title = "Tests of Equality of Class Means",
        columns = list(
          jaspNg::jasp_col("model", "", "string"),
          jaspNg::jasp_col("f",     "F", "number"),
          jaspNg::jasp_col("df1",   "df1", "int"),
          jaspNg::jasp_col("df2",   "df2", "int"),
          jaspNg::jasp_col("p",     "p", "pvalue")
        ),
        rows = m_rows,
        footnotes = c("The null hypothesis specifies equal class means.")
      )
    }
  }

  box_res <- NULL
  if (isTRUE(opts$box_test) || isTRUE(opts$multicol_table)) {
    box_res <- .ml_box_m_test(x_full, y_full)
  }

  if (isTRUE(opts$box_test)) {
    if (!is.null(box_res$error)) {
      report$callout(id = "box_err", content = box_res$error,
                     level = "warning", title = "Tests of Equality of Covariance Matrices")
    } else {
      report$table(
        id = "box_test", title = "Tests of Equality of Covariance Matrices",
        columns = list(
          jaspNg::jasp_col("test", "", "string"),
          jaspNg::jasp_col("x",    "\u03C7\u00B2", "number"),
          jaspNg::jasp_col("df",   "df", "int"),
          jaspNg::jasp_col("p",    "p", "pvalue")
        ),
        rows = list(list(test = "Box's M", x = box_res$chi2, df = box_res$df, p = box_res$pval)),
        footnotes = c("The null hypothesis specifies equal covariance matrices.")
      )
    }
  }

  if (isTRUE(opts$multicol_table)) {
    if (is.null(box_res$pooled)) {
      report$callout(id = "multicol_err", content = box_res$error %||% "Cannot compute pooled within-class correlations.",
                     level = "warning", title = "Pooled Within-Class Matrices Correlations")
    } else {
      cor_p <- tryCatch(stats::cov2cor(box_res$pooled), error = function(e) matrix(NA_real_, ncol(x_full), ncol(x_full)))
      mc_cols <- list(jaspNg::jasp_col("empty", "", "string"))
      for (i in seq_along(prep$predictor_displays)) {
        mc_cols[[length(mc_cols) + 1L]] <- jaspNg::jasp_col(sprintf("v_%d", i), prep$predictor_displays[i], "number")
      }
      mc_rows <- lapply(seq_along(prep$predictor_displays), function(i) {
        r <- list(empty = prep$predictor_displays[i])
        for (j in seq_along(prep$predictor_displays)) {
          r[[sprintf("v_%d", j)]] <- if (j <= i && is.finite(cor_p[j, i])) as.numeric(cor_p[j, i]) else NA_real_
        }
        r
      })
      report$table(id = "multicol_table", title = "Pooled Within-Class Matrices Correlations",
                   columns = mc_cols, rows = mc_rows)
    }
  }

  if (isTRUE(opts$multinormal_table)) {
    mn_res <- tryCatch(.ml_quiet(mvnormalTest::mardia(as.data.frame(x_full))), error = function(e) e)
    if (inherits(mn_res, "error")) {
      report$callout(id = "multinormal_err", content = conditionMessage(mn_res),
                     level = "warning", title = "Tests for Multivariate Normality")
    } else {
      mv_t <- mn_res$mv.test
      report$table(
        id = "multinormal_table", title = "Tests for Multivariate Normality",
        columns = list(
          jaspNg::jasp_col("type",      "",          "string"),
          jaspNg::jasp_col("statistic", "Statistic", "number"),
          jaspNg::jasp_col("p",         "p",         "pvalue")
        ),
        rows = list(
          list(type = "Skewness", statistic = suppressWarnings(as.numeric(as.character(mv_t[1L, "Statistic"]))),
               p = suppressWarnings(as.numeric(as.character(mv_t[1L, "p-value"])))),
          list(type = "Kurtosis", statistic = suppressWarnings(as.numeric(as.character(mv_t[2L, "Statistic"]))),
               p = suppressWarnings(as.numeric(as.character(mv_t[2L, "p-value"]))))
        ),
        footnotes = c("Both p-values of the skewness and kurtosis statistics should be > 0.05 to conclude multivariate normality.")
      )
    }
  }

  # Linear Discriminant Matrix Plot
  if (isTRUE(opts$matrix_plot)) {
    p_ld <- .ml_plot_lda_matrix(
      ld_scores       = res$train_ld,
      classes         = res$train_df[[prep$target_safe]],
      target_label    = prep$target_display,
      plot_densities  = opts$plot_densities,
      plot_statistics = opts$plot_statistics
    )
    if (!is.null(p_ld)) {
      report$plot(id = "lda_matrix_plot", title = "Linear Discriminant Matrix", spec_or_chart = p_ld)
    }
  }

  report
}

# ══════════════════════════════════════════════════════════════════════════════
# 5. mlClassificationLogisticMultinomial (`stats::glm` / `VGAM::vglm`)
# ══════════════════════════════════════════════════════════════════════════════

#' Options schema for Logistic / Multinomial Regression Classification.
#' @export
mlClassificationLogisticMultinomialOptions <- do.call(jaspNg::jasp_options, c(
  .ml_classification_common_opt_fields(),
  list(
    coef_table                = jaspNg::opt_bool(default = FALSE, alias = "coefTable"),
    coef_table_conf_int       = jaspNg::opt_bool(default = FALSE, alias = "coefTableConfInt"),
    coef_table_conf_int_level = jaspNg::opt_ci(default = 0.95, alias = "coefTableConfIntLevel"),
    formula                   = jaspNg::opt_bool(default = FALSE),
    link                      = jaspNg::opt_enum(c("logit", "probit", "cauchit", "cloglog", "log"), default = "logit"),
    intercept                 = jaspNg::opt_bool(default = TRUE),
    model_optimization        = jaspNg::opt_enum(c("manual", "optimized"), default = "manual", alias = "modelOptimization"),
    manual                    = jaspNg::opt_bool(default = TRUE)
  )
))

.ml_decode_term_label <- function(rn, safe_to_display, factor_levels) {
  if (identical(rn, "(Intercept)")) return("(Intercept)")
  if (rn %in% names(safe_to_display)) return(unname(safe_to_display[[rn]]))
  for (fn in names(factor_levels)) {
    if (startsWith(rn, fn)) {
      lvl <- substr(rn, nchar(fn) + 1L, nchar(rn))
      if (lvl %in% factor_levels[[fn]]) {
        return(sprintf("%s (%s)", unname(safe_to_display[[fn]] %||% fn), lvl))
      }
    }
  }
  rn
}

.ml_cls_logistic_step <- jaspNg::jasp_step(cache = "auto") %jasp%
  function(data_view, target_col, predictor_cols, indicator_col, holdout_data,
           test_data_manual, scale_variables, link_fn, intercept, set_seed, seed) {
    .ml_with_single_process({
      prep <- .ml_prepare_supervised_data(
        data = data_view, target_col = target_col, predictor_cols = predictor_cols,
        indicator_col = indicator_col, holdout_mode = holdout_data,
        scale_vars = scale_variables, allow_nominal_predictors = TRUE, purpose = "classification"
      )
      if (!isTRUE(prep$ready)) return(list(error = prep$error))
      df <- prep$df
      n <- nrow(df)
      tlvls <- prep$target_levels

      jaspNg::jasp_with_optional_seed(set_seed, seed, {
        sp <- .ml_split_indices(
          n = n, holdout_data = holdout_data, test_data_manual = test_data_manual,
          indicator = prep$indicator, model_optimization = "manual"
        )
        train_df <- df[sp$train_idx, , drop = FALSE]
        test_df <- df[sp$test_idx, , drop = FALSE]
        if (length(unique(as.character(train_df$y))) < 2L) {
          return(list(error = "Training set contains fewer than 2 target classes; adjust the split or seed."))
        }
        err_t <- .ml_check_new_factor_levels(train_df, test_df, "test", prep$safe_to_display, prep$predictor_safes)
        if (!is.null(err_t)) return(list(error = err_t))

        form <- .ml_reg_make_formula(prep$predictor_safes, intercept = intercept)

        if (length(tlvls) == 2L) {
          family_name <- "binomial"
          link_used <- link_fn
          fit <- tryCatch(
            .ml_quiet(stats::glm(form, data = train_df, family = stats::binomial(link = link_used))),
            error = function(e) e
          )
          if (inherits(fit, "error")) {
            return(list(error = sprintf("Logistic regression fit failed: %s", conditionMessage(fit))))
          }
          sm <- summary(fit)$coefficients
          raw_names <- rownames(sm)
          disp_terms <- vapply(raw_names, .ml_decode_term_label, character(1L),
                               safe_to_display = prep$safe_to_display,
                               factor_levels = prep$factor_levels, USE.NAMES = FALSE)
          coef_df <- data.frame(
            term = disp_terms,
            base_term = disp_terms,
            class_idx = NA_integer_,
            est  = as.numeric(sm[, 1L]),
            se   = as.numeric(sm[, 2L]),
            z    = as.numeric(sm[, 3L]),
            p    = as.numeric(sm[, 4L]),
            stringsAsFactors = FALSE
          )
          p1_all <- pmin(1, pmax(0, suppressWarnings(as.numeric(stats::predict(fit, newdata = df, type = "response")))))
          all_probs <- cbind(1 - p1_all, p1_all)
          colnames(all_probs) <- tlvls
          all_pred <- factor(tlvls[ifelse(is.finite(p1_all) & p1_all >= 0.5, 2L, 1L)], levels = tlvls)
          clean_fit <- .ml_clean_model_for_export(fit)
        } else {
          family_name <- "multinomial"
          link_used <- "logit"
          fit <- tryCatch(
            .ml_quiet(VGAM::vglm(form, data = train_df, family = VGAM::multinomial())),
            error = function(e) e
          )
          if (inherits(fit, "error")) {
            return(list(error = sprintf("Multinomial regression fit failed: %s", conditionMessage(fit))))
          }
          sm <- VGAM::coef(VGAM::summaryvglm(fit))
          raw_names <- rownames(sm)
          base_part <- sub(":[^:]+$", "", raw_names)
          cls_idx <- suppressWarnings(as.integer(sub("^.*:([^:]+)$", "\\1", raw_names)))
          base_disp <- vapply(base_part, .ml_decode_term_label, character(1L),
                              safe_to_display = prep$safe_to_display,
                              factor_levels = prep$factor_levels, USE.NAMES = FALSE)
          cls_lbl <- ifelse(!is.na(cls_idx) & cls_idx >= 1L & cls_idx <= length(tlvls), tlvls[cls_idx], as.character(cls_idx))
          disp_terms <- sprintf("%s : %s", base_disp, cls_lbl)

          coef_df <- data.frame(
            term      = disp_terms,
            base_term = base_disp,
            class_idx = cls_idx,
            est       = as.numeric(sm[, 1L]),
            se        = as.numeric(sm[, 2L]),
            z         = as.numeric(sm[, 3L]),
            p         = as.numeric(sm[, 4L]),
            stringsAsFactors = FALSE
          )
          all_probs <- .ml_align_prob_matrix(
            .ml_quiet(VGAM::predictvglm(fit, newdata = df, type = "response")),
            nrow(df), tlvls
          )
          all_pred <- factor(tlvls[max.col(all_probs, ties.method = "first")], levels = tlvls)
          clean_fit <- jaspNg::jasp_strip_model_env(fit)
        }

        test_probs <- all_probs[sp$test_idx, , drop = FALSE]
        test_pred <- all_pred[sp$test_idx]

        list(
          error          = NULL,
          model          = clean_fit,
          family         = family_name,
          link           = link_used,
          coef_df        = coef_df,
          test_acc       = .ml_cls_accuracy(test_df$y, test_pred),
          n_train        = nrow(train_df),
          n_valid        = 0L,
          n_test         = nrow(test_df),
          test_idx       = sp$test_idx,
          test_real      = test_df$y,
          test_pred      = test_pred,
          test_probs     = test_probs,
          all_pred       = all_pred,
          all_probs      = all_probs,
          test_indicator = sp$test_indicator,
          train_df       = train_df,
          valid_df       = NULL,
          test_df        = test_df
        )
      })
    })
  }

#' Logistic / Multinomial Regression Classification analysis.
#' @export
mlClassificationLogisticMultinomial <- jaspNg::jasp_analysis(
  "mlClassificationLogisticMultinomial",
  options = mlClassificationLogisticMultinomialOptions,
  input_mode = "single"
) %jasp% function(data, opts) {
  report <- jaspNg::jasp_report()
  preds <- unique(.ml_nonempty_str(opts$predictors))
  tgt <- .ml_nonempty_str(opts$target)
  if (length(tgt) == 0L || length(preds) < 1L) {
    return(.ml_cls_empty_summary(report, "Logistic / Multinomial Regression Classification", min_preds = 1L))
  }

  ind_col <- if (identical(opts$holdout_data, "testSetIndicator")) opts$test_set_indicator_variable else NULL
  sel_cols <- unique(c(tgt[1L], preds, .ml_nonempty_str(ind_col)))
  sub_view <- data$select(sel_cols)

  prep <- .ml_prepare_supervised_data(
    data = sub_view, target_col = tgt[1L], predictor_cols = preds,
    indicator_col = ind_col, holdout_mode = opts$holdout_data,
    scale_vars = opts$scale_variables, allow_nominal_predictors = TRUE, purpose = "classification"
  )
  if (!isTRUE(prep$ready)) {
    report$callout(id = "validation_error", content = prep$error, level = "error",
                   title = "Logistic / Multinomial Regression Classification")
    return(report)
  }

  res <- .ml_cls_logistic_step(
    data_view        = sub_view,
    target_col       = tgt[1L],
    predictor_cols   = preds,
    indicator_col    = ind_col,
    holdout_data     = opts$holdout_data,
    test_data_manual = opts$test_data_manual,
    scale_variables  = opts$scale_variables,
    link_fn          = opts$link,
    intercept        = opts$intercept,
    set_seed         = opts$set_seed,
    seed             = opts$seed
  )
  if (!is.null(res$error)) {
    report$callout(id = "analysis_error", content = res$error, level = "error",
                   title = "Logistic / Multinomial Regression Classification")
    return(report)
  }

  is_bin <- identical(res$family, "binomial")
  sum_title <- if (is_bin) "Model Summary: Logistic Regression Classification" else "Model Summary: Multinomial Regression Classification"
  mdl_lbl <- if (is_bin) "Logistic regression" else "Multinomial regression"
  cap1 <- function(s) paste0(toupper(substr(s, 1L, 1L)), substr(s, 2L, nchar(s)))

  fns <- character(0)
  if (isTRUE(opts$save_model)) {
    fns <- c(fns, sprintf(
      "The trained model is exported as dataset '%s'.",
      if (nzchar(trimws(opts$saved_model_title))) opts$saved_model_title else "Trained ML Model"
    ))
  }
  report$table(
    id = "model_summary", title = sum_title,
    columns = list(
      jaspNg::jasp_col("family",   "Family",        "string"),
      jaspNg::jasp_col("link",     "Link",          "string"),
      jaspNg::jasp_col("n_train",  "n(Train)",      "int"),
      jaspNg::jasp_col("n_test",   "n(Test)",       "int"),
      jaspNg::jasp_col("test_acc", "Test Accuracy", "number")
    ),
    rows = list(list(
      family   = cap1(res$family),
      link     = cap1(res$link),
      n_train  = res$n_train,
      n_test   = res$n_test,
      test_acc = res$test_acc
    )),
    footnotes = if (length(fns) > 0L) fns else NULL
  )

  # Regression Coefficients Table
  if (isTRUE(opts$coef_table)) {
    cdf <- res$coef_df
    ci_lvl <- .ml_ci_level(opts$coef_table_conf_int_level, 0.95)
    z_crit <- stats::qnorm(1 - (1 - ci_lvl) / 2)

    ci_mat <- NULL
    if (isTRUE(opts$coef_table_conf_int)) {
      ci_mat <- tryCatch(
        .ml_quiet(stats::confint(res$model, level = ci_lvl)),
        error = function(e) NULL
      )
      if (!is.null(ci_mat) && !is.matrix(ci_mat) && length(ci_mat) == 2L && nrow(cdf) == 1L) {
        ci_mat <- matrix(ci_mat, nrow = 1L)
      }
      if (is.null(ci_mat) || !is.matrix(ci_mat) || nrow(ci_mat) != nrow(cdf)) {
        ci_mat <- cbind(cdf$est - z_crit * cdf$se, cdf$est + z_crit * cdf$se)
      }
    }

    c_cols <- list(
      jaspNg::jasp_col("var",  "",                    "string"),
      jaspNg::jasp_col("coef", "Coefficient (\u03B2)", "number"),
      jaspNg::jasp_col("se",   "Standard Error",      "number"),
      jaspNg::jasp_col("z",    "z",                   "number"),
      jaspNg::jasp_col("p",    "p",                   "pvalue")
    )
    if (isTRUE(opts$coef_table_conf_int)) {
      ot <- sprintf("%g%% Confidence interval", round(ci_lvl * 100, 3L))
      c_cols[[length(c_cols) + 1L]] <- jaspNg::jasp_col("lower", "Lower", "number", overtitle = ot)
      c_cols[[length(c_cols) + 1L]] <- jaspNg::jasp_col("upper", "Upper", "number", overtitle = ot)
    }
    c_rows <- lapply(seq_len(nrow(cdf)), function(i) {
      r <- list(var = cdf$term[i], coef = cdf$est[i], se = cdf$se[i], z = cdf$z[i], p = cdf$p[i])
      if (isTRUE(opts$coef_table_conf_int)) {
        r$lower <- as.numeric(ci_mat[i, 1L])
        r$upper <- as.numeric(ci_mat[i, 2L])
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
      tlvls <- prep$target_levels
      if (is_bin) {
        lhs <- sprintf("%s(P(%s = %s))", res$link, prep$target_display, tlvls[2L])
        eq_txt <- .ml_format_regression_equation(lhs, cdf$term, cdf$est, opts$intercept)
      } else {
        base_cls <- tlvls[length(tlvls)]
        eq_lines <- vapply(seq_len(length(tlvls) - 1L), function(ci) {
          sub_c <- cdf[!is.na(cdf$class_idx) & cdf$class_idx == ci, , drop = FALSE]
          lhs <- sprintf("log(P(%s = %s) / P(%s = %s))", prep$target_display, tlvls[ci], prep$target_display, base_cls)
          .ml_format_regression_equation(lhs, sub_c$base_term, sub_c$est, opts$intercept)
        }, character(1L))
        eq_txt <- paste(eq_lines, collapse = "\n")
      }
      report$text(id = "regression_equation", title = "Regression Equation", content = eq_txt, format = "plain")
    }
  }

  meta <- list(family = res$family, link = res$link, intercept = opts$intercept)
  .ml_cls_emit_common_outputs(
    report = report, data = data, opts = opts, fit_res = res, prep = prep,
    algorithm = "logistic", model_type_label = mdl_lbl,
    meta = meta, boundary_hyper = meta
  )

  report
}

# ══════════════════════════════════════════════════════════════════════════════
# 6. mlClassificationNaiveBayes (`e1071::naiveBayes`)
# ══════════════════════════════════════════════════════════════════════════════

#' Options schema for Naive Bayes Classification.
#' @export
mlClassificationNaiveBayesOptions <- do.call(jaspNg::jasp_options, c(
  .ml_classification_common_opt_fields(),
  list(
    table_posterior     = jaspNg::opt_bool(default = FALSE, alias = "tablePosterior"),
    smoothing_parameter = jaspNg::opt_number(default = 0, min = 0, alias = "smoothingParameter"),
    model_optimization  = jaspNg::opt_enum(c("manual", "optimized"), default = "manual", alias = "modelOptimization"),
    manual              = jaspNg::opt_bool(default = TRUE)
  )
))

.ml_cls_nb_step <- jaspNg::jasp_step(cache = "auto") %jasp%
  function(data_view, target_col, predictor_cols, indicator_col, holdout_data,
           test_data_manual, scale_variables, smoothing_parameter, set_seed, seed) {
    .ml_with_single_process({
      prep <- .ml_prepare_supervised_data(
        data = data_view, target_col = target_col, predictor_cols = predictor_cols,
        indicator_col = indicator_col, holdout_mode = holdout_data,
        scale_vars = scale_variables, allow_nominal_predictors = TRUE, purpose = "classification"
      )
      if (!isTRUE(prep$ready)) return(list(error = prep$error))
      df <- prep$df
      n <- nrow(df)
      tlvls <- prep$target_levels

      jaspNg::jasp_with_optional_seed(set_seed, seed, {
        sp <- .ml_split_indices(
          n = n, holdout_data = holdout_data, test_data_manual = test_data_manual,
          indicator = prep$indicator, model_optimization = "manual"
        )
        train_df <- df[sp$train_idx, , drop = FALSE]
        test_df <- df[sp$test_idx, , drop = FALSE]
        err_t <- .ml_check_new_factor_levels(train_df, test_df, "test", prep$safe_to_display, prep$predictor_safes)
        if (!is.null(err_t)) return(list(error = err_t))

        form <- .ml_reg_make_formula(prep$predictor_safes, intercept = TRUE)
        fit <- e1071::naiveBayes(form, data = train_df, laplace = as.numeric(smoothing_parameter))

        all_probs <- .ml_predict_classification_probs("naiveBayes", fit, df[, prep$predictor_safes, drop = FALSE], tlvls)
        all_pred <- factor(as.character(stats::predict(fit, newdata = df, type = "class")), levels = tlvls)
        test_probs <- all_probs[sp$test_idx, , drop = FALSE]
        test_pred <- all_pred[sp$test_idx]
        clean_fit <- .ml_clean_model_for_export(fit)

        list(
          error          = NULL,
          model          = clean_fit,
          smoothing      = as.numeric(smoothing_parameter),
          test_acc       = .ml_cls_accuracy(test_df$y, test_pred),
          n_train        = nrow(train_df),
          n_valid        = 0L,
          n_test         = nrow(test_df),
          test_idx       = sp$test_idx,
          test_real      = test_df$y,
          test_pred      = test_pred,
          test_probs     = test_probs,
          all_pred       = all_pred,
          all_probs      = all_probs,
          test_indicator = sp$test_indicator,
          train_df       = train_df,
          valid_df       = NULL,
          test_df        = test_df
        )
      })
    })
  }

#' Naive Bayes Classification analysis.
#' @export
mlClassificationNaiveBayes <- jaspNg::jasp_analysis(
  "mlClassificationNaiveBayes",
  options = mlClassificationNaiveBayesOptions,
  input_mode = "single"
) %jasp% function(data, opts) {
  report <- jaspNg::jasp_report()
  preds <- unique(.ml_nonempty_str(opts$predictors))
  tgt <- .ml_nonempty_str(opts$target)
  if (length(tgt) == 0L || length(preds) < 1L) {
    return(.ml_cls_empty_summary(report, "Naive Bayes Classification", min_preds = 1L))
  }

  ind_col <- if (identical(opts$holdout_data, "testSetIndicator")) opts$test_set_indicator_variable else NULL
  sel_cols <- unique(c(tgt[1L], preds, .ml_nonempty_str(ind_col)))
  sub_view <- data$select(sel_cols)

  prep <- .ml_prepare_supervised_data(
    data = sub_view, target_col = tgt[1L], predictor_cols = preds,
    indicator_col = ind_col, holdout_mode = opts$holdout_data,
    scale_vars = opts$scale_variables, allow_nominal_predictors = TRUE, purpose = "classification"
  )
  if (!isTRUE(prep$ready)) {
    report$callout(id = "validation_error", content = prep$error, level = "error", title = "Naive Bayes Classification")
    return(report)
  }

  res <- .ml_cls_nb_step(
    data_view           = sub_view,
    target_col          = tgt[1L],
    predictor_cols      = preds,
    indicator_col       = ind_col,
    holdout_data        = opts$holdout_data,
    test_data_manual    = opts$test_data_manual,
    scale_variables     = opts$scale_variables,
    smoothing_parameter = opts$smoothing_parameter,
    set_seed            = opts$set_seed,
    seed                = opts$seed
  )
  if (!is.null(res$error)) {
    report$callout(id = "analysis_error", content = res$error, level = "error", title = "Naive Bayes Classification")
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
    id = "model_summary", title = "Model Summary: Naive Bayes Classification",
    columns = list(
      jaspNg::jasp_col("smoothing", "Smoothing",     "number"),
      jaspNg::jasp_col("n_train",   "n(Train)",      "int"),
      jaspNg::jasp_col("n_test",    "n(Test)",       "int"),
      jaspNg::jasp_col("test_acc",  "Test Accuracy", "number")
    ),
    rows = list(list(
      smoothing = res$smoothing,
      n_train   = res$n_train,
      n_test    = res$n_test,
      test_acc  = res$test_acc
    )),
    footnotes = if (length(fns) > 0L) fns else NULL
  )

  # Posterior Statistics tables per feature
  if (isTRUE(opts$table_posterior)) {
    sub_rep <- jaspNg::jasp_report()
    mdl <- res$model
    for (i in seq_along(prep$predictor_safes)) {
      sv <- prep$predictor_safes[i]
      disp <- prep$predictor_displays[i]
      tab_mat <- mdl$tables[[sv]]
      if (is.null(tab_mat)) next
      is_num <- isTRUE(mdl$isnumeric[[sv]])
      tbl_id <- sprintf("posterior_feature_%d", i)
      if (is_num) {
        p_rows <- lapply(seq_len(nrow(tab_mat)), function(r_i) {
          list(
            level = rownames(tab_mat)[r_i],
            mean  = as.numeric(tab_mat[r_i, 1L]),
            sd    = as.numeric(tab_mat[r_i, 2L])
          )
        })
        sub_rep$table(
          id = tbl_id, title = sprintf("Feature: %s", disp),
          columns = list(
            jaspNg::jasp_col("level", "",               "string"),
            jaspNg::jasp_col("mean",  "Mean",           "number"),
            jaspNg::jasp_col("sd",    "Std. deviation", "number")
          ),
          rows = p_rows,
          footnotes = c("The table displays the mean and standard deviation of the feature given the target class.")
        )
      } else {
        cnames <- colnames(tab_mat)
        p_cols <- list(jaspNg::jasp_col("level", "", "string"))
        for (j in seq_along(cnames)) {
          p_cols[[length(p_cols) + 1L]] <- jaspNg::jasp_col(sprintf("lv_%d", j), cnames[j], "number")
        }
        p_rows <- lapply(seq_len(nrow(tab_mat)), function(r_i) {
          r <- list(level = rownames(tab_mat)[r_i])
          for (j in seq_along(cnames)) r[[sprintf("lv_%d", j)]] <- as.numeric(tab_mat[r_i, j])
          r
        })
        sub_rep$table(
          id = tbl_id, title = sprintf("Feature: %s", disp),
          columns = p_cols, rows = p_rows,
          footnotes = c("The table displays the conditional probabilities given the target class.")
        )
      }
    }
    sec_nodes <- unclass(sub_rep$to_document()$nodes)
    if (length(sec_nodes) > 0L) {
      report$section(id = "posterior_statistics", title = "Posterior Statistics", children = sec_nodes)
    }
  }

  meta <- list(laplace = res$smoothing)
  .ml_cls_emit_common_outputs(
    report = report, data = data, opts = opts, fit_res = res, prep = prep,
    algorithm = "naiveBayes", model_type_label = "Naive Bayes",
    meta = meta, boundary_hyper = meta
  )

  report
}

# ══════════════════════════════════════════════════════════════════════════════
# 7. mlClassificationNeuralNetwork (`neuralnet::neuralnet` + GA topology opt)
# ══════════════════════════════════════════════════════════════════════════════

#' Options schema for Neural Network Classification.
#' @export
mlClassificationNeuralNetworkOptions <- do.call(jaspNg::jasp_options, c(
  .ml_classification_common_opt_fields(),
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

.ml_parse_nn_weights_cls <- function(fit, structure, safe_to_display, output_labels) {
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
  raw_to   <- vapply(parts, function(p) if (length(p) >= 2L) paste(p[-1L], collapse = ".to.") else "", character(1L))

  n_w <- length(w_rows)
  from_node <- character(n_w); from_layer <- character(n_w)
  to_node   <- character(n_w); to_layer   <- character(n_w)
  from_key  <- character(n_w); to_key     <- character(n_w)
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
      to_node[i]  <- rt
      to_key[i]   <- if (rt %in% names(output_labels)) unname(output_labels[[rt]]) else rt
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

.ml_cls_nn_step <- jaspNg::jasp_step(cache = "auto") %jasp%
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
        scale_vars = scale_variables, allow_nominal_predictors = FALSE, purpose = "classification"
      )
      if (!isTRUE(prep$ready)) return(list(error = prep$error))
      df <- prep$df
      n <- nrow(df)
      tlvls <- prep$target_levels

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
            linear.output = FALSE
          ))
        }

        gen_rows <- list()
        valid_acc <- NA_real_

        if (identical(model_optimization, "manual")) {
          structure <- as.integer(manual_structure)
          fit <- tryCatch(fit_one(structure), error = function(e) e)
          if (inherits(fit, "error") || is.null(fit$result.matrix)) {
            return(list(error = sprintf(
              "The neural network did not converge within %d training repetitions.", as.integer(max_rep)
            )))
          }
        } else {
          population <- lapply(seq_len(as.integer(pop_size)), function(i) {
            list(
              structure = sample.int(as.integer(max_nodes), size = sample.int(as.integer(max_layers), 1L), replace = TRUE),
              age       = 0L,
              fitness   = NA_real_
            )
          })
          best_overall_acc <- -1
          best_structure <- population[[1L]]$structure

          for (gen in seq_len(as.integer(max_gen))) {
            jaspNg::jasp_check_cancelled()
            v_accs <- rep(NA_real_, length(population))
            t_accs <- rep(NA_real_, length(population))
            for (i in seq_along(population)) {
              f_i <- tryCatch(fit_one(population[[i]]$structure), error = function(e) NULL)
              if (!is.null(f_i) && !is.null(f_i$result.matrix)) {
                vp_mat <- tryCatch(stats::predict(f_i, newdata = valid_df), error = function(e) NULL)
                tp_mat <- tryCatch(stats::predict(f_i, newdata = train_df), error = function(e) NULL)
                if (!is.null(vp_mat) && all(is.finite(vp_mat))) {
                  vp <- tlvls[max.col(vp_mat, ties.method = "first")]
                  v_accs[i] <- .ml_cls_accuracy(valid_df$y, vp)
                  if (!is.null(tp_mat) && all(is.finite(tp_mat))) {
                    tp <- tlvls[max.col(tp_mat, ties.method = "first")]
                    t_accs[i] <- .ml_cls_accuracy(train_df$y, tp)
                  }
                  population[[i]]$fitness <- max(v_accs[i], 1e-6)
                } else {
                  population[[i]]$fitness <- 1e-6
                }
              } else {
                population[[i]]$fitness <- 1e-6
              }
              population[[i]]$age <- population[[i]]$age + 1L
            }
            if (all(!is.finite(v_accs))) {
              return(list(error = sprintf(
                "No candidate neural network converged within %d training repetitions.", as.integer(max_rep)
              )))
            }
            b_idx <- which.max(v_accs)
            if (v_accs[b_idx] > best_overall_acc) {
              best_overall_acc <- v_accs[b_idx]
              best_structure <- population[[b_idx]]$structure
            }
            ok_v <- is.finite(v_accs)
            ok_t <- is.finite(t_accs)
            gen_rows[[gen]] <- data.frame(
              gen        = gen,
              valid_mean = mean(v_accs[ok_v]),
              valid_sd   = if (sum(ok_v) > 1L) stats::sd(v_accs[ok_v]) else 0,
              train_mean = if (any(ok_t)) mean(t_accs[ok_t]) else NA_real_,
              train_sd   = if (sum(ok_t) > 1L) stats::sd(t_accs[ok_t]) else 0,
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
          vp_mat <- stats::predict(fit, newdata = valid_df)
          valid_acc <- .ml_cls_accuracy(valid_df$y, tlvls[max.col(vp_mat, ties.method = "first")])
        }

        all_probs <- .ml_align_prob_matrix(stats::predict(fit, newdata = df), nrow(df), tlvls)
        all_pred <- factor(tlvls[max.col(all_probs, ties.method = "first")], levels = tlvls)
        test_probs <- all_probs[sp$test_idx, , drop = FALSE]
        test_pred <- all_pred[sp$test_idx]

        # Disambiguate output node keys if any class name matches a predictor display name
        out_labels <- if (any(tlvls %in% prep$predictor_displays)) {
          stats::setNames(sprintf("%s: %s", prep$target_display, tlvls), tlvls)
        } else {
          stats::setNames(tlvls, tlvls)
        }
        w_df <- .ml_parse_nn_weights_cls(fit, structure, prep$safe_to_display, out_labels)
        clean_fit <- .ml_clean_model_for_export(fit)

        list(
          error          = NULL,
          model          = clean_fit,
          structure      = structure,
          n_layers       = length(structure),
          n_nodes        = sum(structure),
          output_labels  = unname(out_labels),
          test_acc       = .ml_cls_accuracy(test_df$y, test_pred),
          valid_acc      = valid_acc,
          n_train        = nrow(train_df),
          n_valid        = if (!is.null(valid_df)) nrow(valid_df) else 0L,
          n_test         = nrow(test_df),
          test_idx       = sp$test_idx,
          test_real      = test_df$y,
          test_pred      = test_pred,
          test_probs     = test_probs,
          all_pred       = all_pred,
          all_probs      = all_probs,
          test_indicator = sp$test_indicator,
          train_df       = train_df,
          valid_df       = valid_df,
          test_df        = test_df,
          weights_df     = w_df,
          gen_df         = if (length(gen_rows) > 0L) do.call(rbind, gen_rows) else data.frame()
        )
      })
    })
  }

#' Neural Network Classification analysis.
#' @export
mlClassificationNeuralNetwork <- jaspNg::jasp_analysis(
  "mlClassificationNeuralNetwork",
  options = mlClassificationNeuralNetworkOptions,
  input_mode = "single"
) %jasp% function(data, opts) {
  report <- jaspNg::jasp_report()
  preds <- unique(.ml_nonempty_str(opts$predictors))
  tgt <- .ml_nonempty_str(opts$target)
  if (length(tgt) == 0L || length(preds) < 1L) {
    return(.ml_cls_empty_summary(report, "Neural Network Classification", min_preds = 1L))
  }

  ind_col <- if (identical(opts$holdout_data, "testSetIndicator")) opts$test_set_indicator_variable else NULL
  sel_cols <- unique(c(tgt[1L], preds, .ml_nonempty_str(ind_col)))
  sub_view <- data$select(sel_cols)

  prep <- .ml_prepare_supervised_data(
    data = sub_view, target_col = tgt[1L], predictor_cols = preds,
    indicator_col = ind_col, holdout_mode = opts$holdout_data,
    scale_vars = opts$scale_variables, allow_nominal_predictors = FALSE, purpose = "classification"
  )
  if (!isTRUE(prep$ready)) {
    report$callout(id = "validation_error", content = prep$error, level = "error", title = "Neural Network Classification")
    return(report)
  }

  manual_structure <- .ml_parse_nn_layers(opts$layers)
  res <- .ml_cls_nn_step(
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
    report$callout(id = "analysis_error", content = res$error, level = "error", title = "Neural Network Classification")
    return(report)
  }

  is_opt <- !identical(opts$model_optimization, "manual")
  sum_cols <- list(
    jaspNg::jasp_col("layers", "Hidden Layers", "int"),
    jaspNg::jasp_col("nodes",  "Nodes",         "int"),
    jaspNg::jasp_col("n_train", "n(Train)",     "int")
  )
  sum_row <- list(layers = res$n_layers, nodes = res$n_nodes, n_train = res$n_train)
  if (is_opt) {
    sum_cols[[length(sum_cols) + 1L]] <- jaspNg::jasp_col("n_valid", "n(Validation)", "int")
    sum_row$n_valid <- res$n_valid
  }
  sum_cols[[length(sum_cols) + 1L]] <- jaspNg::jasp_col("n_test", "n(Test)", "int")
  sum_row$n_test <- res$n_test
  if (is_opt) {
    sum_cols[[length(sum_cols) + 1L]] <- jaspNg::jasp_col("valid_acc", "Validation Accuracy", "number")
    sum_row$valid_acc <- res$valid_acc
  }
  sum_cols[[length(sum_cols) + 1L]] <- jaspNg::jasp_col("test_acc", "Test Accuracy", "number")
  sum_row$test_acc <- res$test_acc

  fns <- c(
    if (is_opt) "The model is optimized with respect to the validation set accuracy."
    else "The model is optimized with respect to the sum of squares."
  )
  if (isTRUE(opts$save_model)) {
    fns <- c(fns, sprintf(
      "The trained model is exported as dataset '%s'.",
      if (nzchar(trimws(opts$saved_model_title))) opts$saved_model_title else "Trained ML Model"
    ))
  }
  report$table(id = "model_summary", title = "Model Summary: Neural Network Classification",
               columns = sum_cols, rows = list(sum_row), footnotes = fns)

  b_hyper <- list(
    structure = res$structure, actfct = opts$actfct, algorithm = opts$algorithm,
    learning_rate = opts$learning_rate, threshold = opts$threshold,
    max_rep = opts$max_training_repetitions
  )
  .ml_cls_emit_common_outputs(
    report = report, data = data, opts = opts, fit_res = res, prep = prep,
    algorithm = "neuralNetwork", model_type_label = "Neural network",
    meta = list(structure = res$structure, actfct = opts$actfct),
    boundary_hyper = b_hyper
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

  # Genetic optimization accuracy plot
  if (isTRUE(opts$mean_squared_error_plot) && is_opt && nrow(res$gen_df) > 0L) {
    gdf <- res$gen_df
    rib <- rbind(
      data.frame(x = gdf$gen, ymin = pmax(0, gdf$valid_mean - gdf$valid_sd), ymax = pmin(1, gdf$valid_mean + gdf$valid_sd),
                 series = "Validation set", stringsAsFactors = FALSE),
      data.frame(x = gdf$gen, ymin = pmax(0, gdf$train_mean - gdf$train_sd), ymax = pmin(1, gdf$train_mean + gdf$train_sd),
                 series = "Training set", stringsAsFactors = FALSE)
    )
    p_gen <- .ml_plot_optim_curve(
      x_vals      = gdf$gen,
      series_list = list("Validation set" = gdf$valid_mean, "Training set" = gdf$train_mean),
      x_label     = "Generation",
      y_label     = "Classification Accuracy",
      ribbon_df   = rib
    )
    report$plot(id = "accuracy_generation_plot", title = "Classification Accuracy Plot", spec_or_chart = p_gen)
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
      output_labels = res$output_labels
    )
    report$plot(id = "network_structure_plot", title = "Network Structure Plot",
                spec_or_chart = p_net, width = 600L, height = 440L)
  }

  report
}

# ══════════════════════════════════════════════════════════════════════════════
# 8. mlClassificationRandomForest (`randomForest::randomForest`)
# ══════════════════════════════════════════════════════════════════════════════

#' Options schema for Random Forest Classification.
#' @export
mlClassificationRandomForestOptions <- do.call(jaspNg::jasp_options, c(
  .ml_classification_common_opt_fields(),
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

.ml_cls_rf_step <- jaspNg::jasp_step(cache = "auto") %jasp%
  function(data_view, target_col, predictor_cols, indicator_col, holdout_data,
           test_data_manual, model_optimization, validation_data_manual,
           scale_variables, set_seed, seed,
           bagging_fraction, no_of_predictors, number_of_predictors,
           no_of_trees, max_trees) {
    .ml_with_single_process({
      prep <- .ml_prepare_supervised_data(
        data = data_view, target_col = target_col, predictor_cols = predictor_cols,
        indicator_col = indicator_col, holdout_mode = holdout_data,
        scale_vars = scale_variables, allow_nominal_predictors = TRUE, purpose = "classification"
      )
      if (!isTRUE(prep$ready)) return(list(error = prep$error))
      df <- prep$df
      n <- nrow(df)
      tlvls <- prep$target_levels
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

        if (length(unique(as.character(train_df$y))) < 2L) {
          return(list(error = "Training set contains fewer than 2 target classes; adjust the split or seed."))
        }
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

        valid_acc <- NA_real_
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
          oob_acc_vec <- 1 - as.numeric(valid_fit$err.rate[, 1L])
          nt_final <- as.integer(which.max(oob_acc_vec))
          valid_acc <- .ml_cls_accuracy(y_va, valid_fit$test$predicted)
          valid_oob_curve <- oob_acc_vec[seq_len(nt_final)]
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

        all_probs <- .ml_align_prob_matrix(
          stats::predict(test_fit, newdata = df[, prep$predictor_safes, drop = FALSE], type = "prob"),
          nrow(df), tlvls
        )
        all_pred <- factor(as.character(stats::predict(test_fit, newdata = df[, prep$predictor_safes, drop = FALSE], type = "response")),
                           levels = tlvls)
        test_probs <- all_probs[sp$test_idx, , drop = FALSE]
        test_pred <- factor(as.character(test_fit$test$predicted), levels = tlvls)

        imp_mat <- test_fit$importance
        mda_col <- if ("MeanDecreaseAccuracy" %in% colnames(imp_mat)) "MeanDecreaseAccuracy" else colnames(imp_mat)[ncol(imp_mat) - 1L]
        mdg_col <- if ("MeanDecreaseGini" %in% colnames(imp_mat)) "MeanDecreaseGini" else colnames(imp_mat)[ncol(imp_mat)]
        vi_df <- data.frame(
          safe_var      = rownames(imp_mat),
          mean_decr_acc = as.numeric(imp_mat[, mda_col]),
          inc_purity    = as.numeric(imp_mat[, mdg_col]),
          stringsAsFactors = FALSE
        )
        vi_df <- vi_df[order(vi_df$inc_purity, decreasing = TRUE), , drop = FALSE]
        rownames(vi_df) <- NULL

        save_mdl <- test_fit
        save_mdl$test <- NULL
        clean_fit <- .ml_clean_model_for_export(save_mdl)

        oob_err_last <- as.numeric(test_fit$err.rate[nrow(test_fit$err.rate), 1L])

        list(
          error           = NULL,
          model           = clean_fit,
          n_trees         = as.integer(nt_final),
          mtry            = as.integer(mtry_val),
          oob_acc         = 1 - oob_err_last,
          test_acc        = .ml_cls_accuracy(y_te, test_pred),
          valid_acc       = valid_acc,
          n_train         = nrow(train_df),
          n_valid         = if (!is.null(valid_df)) nrow(valid_df) else 0L,
          n_test          = nrow(test_df),
          test_idx        = sp$test_idx,
          test_real       = y_te,
          test_pred       = test_pred,
          test_probs      = test_probs,
          all_pred        = all_pred,
          all_probs       = all_probs,
          test_indicator  = sp$test_indicator,
          train_df        = train_df,
          valid_df        = valid_df,
          test_df         = test_df,
          var_imp         = vi_df,
          train_oob_curve = 1 - as.numeric(train_fit$err.rate[, 1L]),
          valid_oob_curve = valid_oob_curve
        )
      })
    })
  }

#' Random Forest Classification analysis.
#' @export
mlClassificationRandomForest <- jaspNg::jasp_analysis(
  "mlClassificationRandomForest",
  options = mlClassificationRandomForestOptions,
  input_mode = "single"
) %jasp% function(data, opts) {
  report <- jaspNg::jasp_report()
  preds <- unique(.ml_nonempty_str(opts$predictors))
  tgt <- .ml_nonempty_str(opts$target)
  if (length(tgt) == 0L || length(preds) < 2L) {
    return(.ml_cls_empty_summary(report, "Random Forest Classification", min_preds = 2L))
  }

  ind_col <- if (identical(opts$holdout_data, "testSetIndicator")) opts$test_set_indicator_variable else NULL
  sel_cols <- unique(c(tgt[1L], preds, .ml_nonempty_str(ind_col)))
  sub_view <- data$select(sel_cols)

  prep <- .ml_prepare_supervised_data(
    data = sub_view, target_col = tgt[1L], predictor_cols = preds,
    indicator_col = ind_col, holdout_mode = opts$holdout_data,
    scale_vars = opts$scale_variables, allow_nominal_predictors = TRUE, purpose = "classification"
  )
  if (!isTRUE(prep$ready)) {
    report$callout(id = "validation_error", content = prep$error, level = "error", title = "Random Forest Classification")
    return(report)
  }

  res <- .ml_cls_rf_step(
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
    report$callout(id = "analysis_error", content = res$error, level = "error", title = "Random Forest Classification")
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
    sum_cols[[length(sum_cols) + 1L]] <- jaspNg::jasp_col("valid_acc", "Validation Accuracy", "number")
    sum_row$valid_acc <- res$valid_acc
  }
  sum_cols[[length(sum_cols) + 1L]] <- jaspNg::jasp_col("test_acc", "Test Accuracy", "number")
  sum_cols[[length(sum_cols) + 1L]] <- jaspNg::jasp_col("oob", "OOB Accuracy", "number")
  sum_row$test_acc <- res$test_acc
  sum_row$oob <- res$oob_acc

  fns <- character(0)
  if (is_opt) fns <- c(fns, "The model is optimized with respect to the out-of-bag accuracy.")
  if (isTRUE(opts$save_model)) {
    fns <- c(fns, sprintf(
      "The trained model is exported as dataset '%s'.",
      if (nzchar(trimws(opts$saved_model_title))) opts$saved_model_title else "Trained ML Model"
    ))
  }
  report$table(id = "model_summary", title = "Model Summary: Random Forest Classification",
               columns = sum_cols, rows = list(sum_row), footnotes = if (length(fns) > 0L) fns else NULL)

  fi_cols <- list(
    jaspNg::jasp_col("mean_decr_acc", "Mean decrease in accuracy", "number"),
    jaspNg::jasp_col("inc_purity",    "Total increase in node purity", "number")
  )
  .ml_cls_emit_common_outputs(
    report = report, data = data, opts = opts, fit_res = res, prep = prep,
    algorithm = "randomForest", model_type_label = "Random forest",
    meta = list(n_trees = res$n_trees, mtry = res$mtry),
    boundary_hyper = list(n_trees = res$n_trees, mtry = res$mtry, bagging_fraction = opts$bagging_fraction),
    fi_extra_cols = fi_cols, fi_extra_df = res$var_imp
  )

  # Out-of-bag classification accuracy plot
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
      y_label     = "Out-of-bag Classification Accuracy",
      show_legend = length(s_list) > 1L
    )
    report$plot(id = "oob_accuracy_plot", title = "Out-of-bag Classification Accuracy Plot", spec_or_chart = p_oob)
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
# 9. mlClassificationSvm (`e1071::svm`, C-classification)
# ══════════════════════════════════════════════════════════════════════════════

#' Options schema for Support Vector Machine Classification.
#' @export
mlClassificationSvmOptions <- do.call(jaspNg::jasp_options, c(
  .ml_classification_common_opt_fields(),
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

.ml_cls_svm_step <- jaspNg::jasp_step(cache = "auto") %jasp%
  function(data_view, target_col, predictor_cols, indicator_col, holdout_data,
           test_data_manual, model_optimization, validation_data_manual,
           scale_variables, set_seed, seed,
           kernel, degree, gamma_val, coef0_val, tolerance, epsilon,
           cost_manual, max_cost) {
    .ml_with_single_process({
      prep <- .ml_prepare_supervised_data(
        data = data_view, target_col = target_col, predictor_cols = predictor_cols,
        indicator_col = indicator_col, holdout_mode = holdout_data,
        scale_vars = scale_variables, allow_nominal_predictors = TRUE, purpose = "classification"
      )
      if (!isTRUE(prep$ready)) return(list(error = prep$error))
      df <- prep$df
      n <- nrow(df)
      tlvls <- prep$target_levels

      jaspNg::jasp_with_optional_seed(set_seed, seed, {
        sp <- .ml_split_indices(
          n = n, holdout_data = holdout_data, test_data_manual = test_data_manual,
          indicator = prep$indicator, model_optimization = model_optimization,
          validation_data_manual = validation_data_manual
        )
        train_df <- df[sp$train_idx, , drop = FALSE]
        test_df <- df[sp$test_idx, , drop = FALSE]
        valid_df <- if (identical(model_optimization, "optimized")) df[sp$valid_idx, , drop = FALSE] else NULL

        if (length(unique(as.character(train_df$y))) < 2L) {
          return(list(error = "Training set contains fewer than 2 target classes; adjust the split or seed."))
        }
        err_t <- .ml_check_new_factor_levels(train_df, test_df, "test", prep$safe_to_display, prep$predictor_safes)
        if (!is.null(err_t)) return(list(error = err_t))
        if (!is.null(valid_df)) {
          err_v <- .ml_check_new_factor_levels(train_df, valid_df, "validation", prep$safe_to_display, prep$predictor_safes)
          if (!is.null(err_v)) return(list(error = err_v))
        }

        form <- .ml_reg_make_formula(prep$predictor_safes, intercept = TRUE)
        fit_svm <- function(c_val, prob = FALSE) {
          .ml_quiet(e1071::svm(
            formula     = form,
            data        = train_df,
            type        = "C-classification",
            kernel      = kernel,
            cost        = c_val,
            tolerance   = tolerance,
            epsilon     = epsilon,
            scale       = FALSE,
            degree      = as.integer(degree),
            gamma       = gamma_val,
            coef0       = coef0_val,
            probability = prob
          ))
        }

        cost_grid <- numeric(0)
        valid_store <- numeric(0)
        train_store <- numeric(0)
        valid_acc <- NA_real_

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
            f_i <- fit_svm(cost_grid[i], prob = FALSE)
            valid_store[i] <- .ml_cls_accuracy(valid_df$y, stats::predict(f_i, newdata = valid_df))
            train_store[i] <- .ml_cls_accuracy(train_df$y, stats::predict(f_i, newdata = train_df))
          }
          best_cost <- cost_grid[which.max(valid_store)]
        }

        fit <- fit_svm(best_cost, prob = TRUE)
        if (!is.null(valid_df)) {
          valid_acc <- .ml_cls_accuracy(valid_df$y, stats::predict(fit, newdata = valid_df))
        }

        all_probs <- .ml_predict_classification_probs("svm", fit, df[, prep$predictor_safes, drop = FALSE], tlvls)
        all_pred <- factor(as.character(stats::predict(fit, newdata = df)), levels = tlvls)
        test_probs <- all_probs[sp$test_idx, , drop = FALSE]
        test_pred <- all_pred[sp$test_idx]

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
          test_acc       = .ml_cls_accuracy(test_df$y, test_pred),
          valid_acc      = valid_acc,
          n_train        = nrow(train_df),
          n_valid        = if (!is.null(valid_df)) nrow(valid_df) else 0L,
          n_test         = nrow(test_df),
          test_idx       = sp$test_idx,
          test_real      = test_df$y,
          test_pred      = test_pred,
          test_probs     = test_probs,
          all_pred       = all_pred,
          all_probs      = all_probs,
          test_indicator = sp$test_indicator,
          train_df       = train_df,
          valid_df       = valid_df,
          test_df        = test_df,
          cost_grid      = cost_grid,
          valid_store    = valid_store,
          train_store    = train_store
        )
      })
    })
  }

#' Support Vector Machine Classification analysis.
#' @export
mlClassificationSvm <- jaspNg::jasp_analysis(
  "mlClassificationSvm",
  options = mlClassificationSvmOptions,
  input_mode = "single"
) %jasp% function(data, opts) {
  report <- jaspNg::jasp_report()
  preds <- unique(.ml_nonempty_str(opts$predictors))
  tgt <- .ml_nonempty_str(opts$target)
  if (length(tgt) == 0L || length(preds) < 1L) {
    return(.ml_cls_empty_summary(report, "Support Vector Machine Classification", min_preds = 1L))
  }

  ind_col <- if (identical(opts$holdout_data, "testSetIndicator")) opts$test_set_indicator_variable else NULL
  sel_cols <- unique(c(tgt[1L], preds, .ml_nonempty_str(ind_col)))
  sub_view <- data$select(sel_cols)

  prep <- .ml_prepare_supervised_data(
    data = sub_view, target_col = tgt[1L], predictor_cols = preds,
    indicator_col = ind_col, holdout_mode = opts$holdout_data,
    scale_vars = opts$scale_variables, allow_nominal_predictors = TRUE, purpose = "classification"
  )
  if (!isTRUE(prep$ready)) {
    report$callout(id = "validation_error", content = prep$error, level = "error",
                   title = "Support Vector Machine Classification")
    return(report)
  }

  res <- .ml_cls_svm_step(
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
    report$callout(id = "analysis_error", content = res$error, level = "error",
                   title = "Support Vector Machine Classification")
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
    sum_cols[[length(sum_cols) + 1L]] <- jaspNg::jasp_col("valid_acc", "Validation Accuracy", "number")
    sum_row$valid_acc <- res$valid_acc
  }
  sum_cols[[length(sum_cols) + 1L]] <- jaspNg::jasp_col("test_acc", "Test Accuracy", "number")
  sum_row$test_acc <- res$test_acc

  fns <- character(0)
  if (isTRUE(opts$save_model)) {
    fns <- c(fns, sprintf(
      "The trained model is exported as dataset '%s'.",
      if (nzchar(trimws(opts$saved_model_title))) opts$saved_model_title else "Trained ML Model"
    ))
  }
  report$table(id = "model_summary", title = "Model Summary: Support Vector Machine Classification",
               columns = sum_cols, rows = list(sum_row), footnotes = if (length(fns) > 0L) fns else NULL)

  b_hyper <- list(
    kernel = opts$weights, cost = res$cost, degree = opts$degree,
    gamma = opts$gamma, coef0 = opts$complexity_parameter,
    tolerance = opts$tolerance, epsilon = opts$epsilon
  )
  .ml_cls_emit_common_outputs(
    report = report, data = data, opts = opts, fit_res = res, prep = prep,
    algorithm = "svm", model_type_label = "Support vector machine",
    meta = list(cost = res$cost, kernel = opts$weights),
    boundary_hyper = b_hyper
  )

  # Support Vectors Table
  if (isTRUE(opts$support_vectors_table) && nrow(res$sv_mat) > 0L) {
    sv_cnames <- colnames(res$sv_mat)
    sv_disp <- vapply(sv_cnames, .ml_decode_term_label, character(1L),
                      safe_to_display = prep$safe_to_display,
                      factor_levels = prep$factor_levels, USE.NAMES = FALSE)
    sv_cols <- list(jaspNg::jasp_col("row", "Row", "int"))
    for (j in seq_along(sv_cnames)) {
      sv_cols[[length(sv_cols) + 1L]] <- jaspNg::jasp_col(sprintf("c_%d", j), sv_disp[j], "number")
    }
    sv_rows <- lapply(seq_len(nrow(res$sv_mat)), function(i) {
      r <- list(row = as.integer(res$sv_index[i]))
      for (j in seq_along(sv_cnames)) r[[sprintf("c_%d", j)]] <- as.numeric(res$sv_mat[i, j])
      r
    })
    report$table(id = "support_vectors_table", title = "Support Vectors", columns = sv_cols, rows = sv_rows)
  }

  # Optimization Plot
  if (isTRUE(opts$optim_plot) && is_opt && length(res$cost_grid) > 0L) {
    opt_idx <- which.max(res$valid_store)
    p_opt <- .ml_plot_optim_curve(
      x_vals      = res$cost_grid,
      series_list = list("Validation set" = res$valid_store, "Training set" = res$train_store),
      x_label     = "Cost of Constraints Violation",
      y_label     = "Classification Accuracy",
      opt_x       = res$cost,
      opt_y       = res$valid_store[opt_idx],
      opt_label   = "Optimal cost"
    )
    report$plot(id = "optim_plot", title = "Classification Accuracy Plot", spec_or_chart = p_opt)
  }

  report
}
