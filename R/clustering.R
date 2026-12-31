# All 6 Unsupervised Clustering analyses for `jaspMachineLearningNg` (Part 1):
#   1. mlClusteringDensityBased   (dbscan::dbscan + dbscan::kNNdist + signal::sgolayfilt)
#   2. mlClusteringFuzzyCMeans    (e1071::cmeans)
#   3. mlClusteringHierarchical   (stats::hclust + stats::cutree + native VL6 dendrogram)
#   4. mlClusteringModelBased     (mclust::Mclust + parameter tables + ellipses)
#   5. mlClusteringKMeans         (stats::kmeans / Gmedian::kGmedian / cluster::pam / cluster::clara)
#   6. mlClusteringRandomForest   (randomForest unsupervised proximity + Ward.D2)

# ── Shared Clustering Report Helpers ──────────────────────────────────────────

.ml_clust_empty_summary <- function(report, title) {
  report$table(
    id = "model_summary",
    title = sprintf("Model Summary: %s", title),
    columns = list(
      jaspNg::jasp_col("clusters", "Clusters", "int"),
      jaspNg::jasp_col("n",        "N",        "int"),
      jaspNg::jasp_col("r2",       "R\u00B2",  "number"),
      jaspNg::jasp_col("aic",      "AIC",      "number"),
      jaspNg::jasp_col("bic",      "BIC",      "number"),
      jaspNg::jasp_col("silh",     "Silhouette", "number")
    ),
    rows = list(),
    footnotes = c("Please provide at least 2 features.")
  )
  report
}

.ml_clust_check_k <- function(n, model_optimization, manual_k, max_k) {
  k_req <- if (identical(model_optimization, "manual")) as.integer(manual_k) else as.integer(max_k)
  if (k_req > (n - 1L)) {
    return(sprintf(
      "You have specified more clusters (%d) than distinct data points (%d). Please choose a number lower than %d.",
      k_req, n, n
    ))
  }
  NULL
}

.ml_clust_cluster_labels <- function(pred_values, is_density = FALSE) {
  lbls <- as.character(pred_values)
  if (isTRUE(is_density)) {
    lbls[pred_values == 0L] <- "Noisepoint"
  }
  lbls
}

.ml_clust_emit_common_outputs <- function(report, data, opts, res, prep,
                                          title, type,
                                          has_centroids = FALSE,
                                          has_soft_memberships = FALSE,
                                          extra_summary_footnotes = character(0),
                                          ellipses_params = NULL) {
  # 1. Model Summary Table
  fns <- as.character(extra_summary_footnotes)
  is_opt <- !identical(type, "densitybased") && !identical(opts$model_optimization, "manual")
  if (is_opt) {
    crit_lbl <- switch(opts$model_optimization_method,
      "aic" = "AIC", "bic" = "BIC", "silhouette" = "silhouette"
    )
    fns <- c(fns, sprintf("The model is optimized with respect to the %s value.", crit_lbl))
    if (res$clusters == opts$max_number_of_clusters) {
      fns <- c(fns, "The optimum number of clusters is the maximum number of clusters. You might want to adjust the range of optimization.")
    }
  }
  if (!isTRUE(opts$scale_variables)) {
    fns <- c(fns, "The features in the model are unstandardized.")
  }

  r2_val <- if (is.finite(res$tss) && res$tss > 0) res$bss / res$tss else NA_real_
  report$table(
    id = "model_summary",
    title = sprintf("Model Summary: %s", title),
    columns = list(
      jaspNg::jasp_col("clusters", "Clusters",   "int"),
      jaspNg::jasp_col("n",        "N",          "int"),
      jaspNg::jasp_col("r2",       "R\u00B2",    "number"),
      jaspNg::jasp_col("aic",      "AIC",        "number"),
      jaspNg::jasp_col("bic",      "BIC",        "number"),
      jaspNg::jasp_col("silh",     "Silhouette", "number")
    ),
    rows = list(list(
      clusters = as.integer(res$clusters),
      n        = as.integer(res$n),
      r2       = r2_val,
      aic      = round(as.numeric(res$aic), 2L),
      bic      = round(as.numeric(res$bic), 2L),
      silh     = round(as.numeric(res$silh_score), 2L)
    )),
    footnotes = fns
  )

  # 2. Cluster Information Table
  if (isTRUE(opts$table_cluster_information)) {
    ci_cols <- list(
      jaspNg::jasp_col("cluster",    "Cluster", "string"),
      jaspNg::jasp_col("size",       "Size",    "int"),
      jaspNg::jasp_col("percentage", "Explained proportion within-cluster heterogeneity", "number")
    )
    if (isTRUE(opts$table_cluster_information_within_sum_of_squares)) {
      ci_cols[[length(ci_cols) + 1L]] <- jaspNg::jasp_col("withinss", "Within sum of squares", "number")
    }
    if (isTRUE(opts$table_cluster_information_silhouette_score)) {
      ci_cols[[length(ci_cols) + 1L]] <- jaspNg::jasp_col("silh", "Silhouette score", "number")
    }
    show_cent <- isTRUE(has_centroids) && isTRUE(opts$table_cluster_information_centroids) && !is.null(res$centroids)
    if (show_cent) {
      for (j in seq_along(prep$predictor_displays)) {
        ci_cols[[length(ci_cols) + 1L]] <- jaspNg::jasp_col(
          sprintf("cent_%d", j),
          sprintf("Center %s", prep$predictor_displays[j]),
          "number"
        )
      }
    }

    size_vec <- as.integer(res$size)
    wss_vec  <- as.numeric(res$wss)
    silh_vec <- as.numeric(res$silh_scores)

    if (identical(type, "densitybased")) {
      if (res$clusters == 0L) {
        cl_labels <- "Noisepoints"
        wss_vec   <- 0
        silh_vec  <- 0
      } else if (res$noise_points > 0L) {
        cl_labels <- c("Noisepoints", as.character(seq_len(res$clusters)))
        wss_vec   <- c(0, wss_vec)
        if (length(silh_vec) == length(cl_labels)) silh_vec[1L] <- 0
        else silh_vec <- c(0, silh_vec)
      } else {
        cl_labels <- as.character(seq_len(res$clusters))
      }
    } else {
      cl_labels <- as.character(seq_len(res$clusters))
    }

    tot_wss <- sum(wss_vec, na.rm = TRUE)
    pct_vec <- if (is.finite(tot_wss) && tot_wss > 0) wss_vec / tot_wss else rep(NA_real_, length(wss_vec))

    ci_rows <- lapply(seq_along(cl_labels), function(i) {
      r <- list(
        cluster    = cl_labels[i],
        size       = if (i <= length(size_vec)) size_vec[i] else NA_integer_,
        percentage = if (i <= length(pct_vec)) pct_vec[i] else NA_real_
      )
      if (isTRUE(opts$table_cluster_information_within_sum_of_squares)) {
        r$withinss <- if (i <= length(wss_vec)) wss_vec[i] else NA_real_
      }
      if (isTRUE(opts$table_cluster_information_silhouette_score)) {
        r$silh <- if (i <= length(silh_vec)) silh_vec[i] else NA_real_
      }
      if (show_cent && i <= nrow(res$centroids)) {
        for (j in seq_along(prep$predictor_displays)) {
          r[[sprintf("cent_%d", j)]] <- as.numeric(res$centroids[i, j])
        }
      }
      r
    })

    ci_fns <- character(0)
    if (isTRUE(opts$table_cluster_information_between_sum_of_squares)) {
      ci_fns <- c(ci_fns, sprintf("The Between Sum of Squares of the %d cluster model is %.2f.", as.integer(res$clusters), res$bss))
    }
    if (isTRUE(opts$table_cluster_information_total_sum_of_squares)) {
      ci_fns <- c(ci_fns, sprintf("The Total Sum of Squares of the %d cluster model is %.2f.", as.integer(res$clusters), res$tss))
    }
    report$table(id = "cluster_information", title = "Cluster Information",
                 columns = ci_cols, rows = ci_rows, footnotes = if (length(ci_fns) > 0L) ci_fns else NULL)
  }

  # 3. Model Performance Metrics Table (`fpc::cluster.stats`)
  if (isTRUE(opts$validation_measures)) {
    cl_vals <- as.integer(res$pred_values)
    u_cl <- unique(cl_vals)
    m_names <- c("Maximum diameter", "Minimum separation", "Pearson's \u03B3",
                 "Dunn index", "Entropy", "Calinski-Harabasz index")
    if (length(u_cl) >= 2L) {
      d_euc <- stats::dist(prep$mat)
      # fpc::cluster.stats expects positive integer cluster IDs when sepwithnoise = FALSE;
      # shift density-based 0 noise points to max+1 only if needed so fpc computes cleanly
      cl_for_fpc <- if (any(cl_vals == 0L)) cl_vals + 1L else cl_vals
      cs <- .ml_quiet(fpc::cluster.stats(d_euc, cl_for_fpc, silhouette = FALSE, sepindex = FALSE, sepwithnoise = FALSE))
      m_vals <- c(
        .ml_scalar_num(cs[["max.diameter"]]),
        .ml_scalar_num(cs[["min.separation"]]),
        .ml_scalar_num(cs[["pearsongamma"]]),
        .ml_scalar_num(cs[["dunn"]]),
        .ml_scalar_num(cs[["entropy"]]),
        .ml_scalar_num(cs[["ch"]])
      )
      m_fn <- c("All metrics are based on the Euclidean distance.")
    } else {
      m_vals <- rep(NA_real_, length(m_names))
      m_fn <- c("Evaluation metrics cannot be computed when there is only 1 cluster.")
    }
    m_rows <- lapply(seq_along(m_names), function(i) list(metric = m_names[i], value = m_vals[i]))
    report$table(
      id = "validation_measures", title = "Model Performance Metrics",
      columns = list(
        jaspNg::jasp_col("metric", "", "string"),
        jaspNg::jasp_col("value", "Value", "number")
      ),
      rows = m_rows, footnotes = m_fn
    )
  }

  # 4. Cluster Means Table
  if (isTRUE(opts$table_cluster_means)) {
    cl_vals <- as.integer(res$pred_values)
    u_cl <- sort(unique(cl_vals))
    cm_cols <- list(jaspNg::jasp_col("cluster", "", "string"))
    for (j in seq_along(prep$predictor_displays)) {
      cm_cols[[length(cm_cols) + 1L]] <- jaspNg::jasp_col(sprintf("f_%d", j), prep$predictor_displays[j], "number")
    }
    cm_rows <- lapply(u_cl, function(cl) {
      sub <- prep$mat[cl_vals == cl, , drop = FALSE]
      mu <- colMeans(sub, na.rm = TRUE)
      r <- list(cluster = if (identical(type, "densitybased") && cl == 0L) "Noisepoints" else sprintf("Cluster %d", cl))
      for (j in seq_along(prep$predictor_displays)) {
        r[[sprintf("f_%d", j)]] <- as.numeric(mu[j])
      }
      r
    })
    report$table(id = "cluster_means", title = "Cluster Means", columns = cm_cols, rows = cm_rows)
  }

  # 5. Elbow Method Plot (when optimized)
  if (isTRUE(opts$elbow_method_plot) && is_opt && !is.null(res$k_range) && length(res$k_range) > 0L) {
    p_elb <- .ml_plot_elbow(
      k_range    = res$k_range,
      wss_store  = res$wss_store,
      aic_store  = res$aic_store,
      bic_store  = res$bic_store,
      opt_k      = res$clusters,
      opt_method = opts$model_optimization_method
    )
    report$plot(id = "elbow_method_plot", title = "Elbow Method Plot", spec_or_chart = p_elb)
  }

  # 6. t-SNE Cluster Plot & Export Coordinates (CAS-cached, num_threads = 1L)
  need_tsne <- isTRUE(opts$tsne_cluster_plot) ||
    (isTRUE(opts$add_tsne_coordinates) && nzchar(trimws(opts$tsne_coordinates_column)))
  tsne_res <- NULL
  if (need_tsne) {
    tsne_res <- .ml_tsne_step(
      data_view      = prep$sub_view,
      predictor_cols = prep$predictor_cols,
      scale_vars     = opts$scale_variables,
      set_seed       = opts$set_seed,
      seed           = opts$seed
    )
  }

  cl_labels_obs <- .ml_clust_cluster_labels(res$pred_values, is_density = identical(type, "densitybased"))

  if (isTRUE(opts$tsne_cluster_plot)) {
    if (!is.null(tsne_res$error)) {
      report$callout(id = "tsne_error", content = tsne_res$error, level = "warning", title = "t-SNE Cluster Plot")
    } else {
      ur <- tsne_res$unique_rows
      p_tsne <- .ml_plot_tsne(
        coords      = tsne_res$coordinates[ur, , drop = FALSE],
        clusters    = cl_labels_obs[ur],
        row_ids     = prep$complete_row_ids[ur],
        show_legend = opts$tsne_cluster_plot_legend,
        show_labels = opts$tsne_cluster_plot_labels
      )
      report$plot(id = "tsne_cluster_plot", title = "t-SNE Cluster Plot", spec_or_chart = p_tsne, width = 460L, height = 340L)
    }
  }

  # 7. Cluster Matrix Plot
  if (isTRUE(opts$matrix_plot) && ncol(prep$mat) >= 2L) {
    ell_use <- if (isTRUE(opts$add_ellips) && !is.null(ellipses_params)) ellipses_params else NULL
    p_mat <- .ml_plot_cluster_matrix(
      mat             = prep$mat,
      feature_labels  = prep$predictor_displays,
      clusters        = cl_labels_obs,
      ellipses_params = ell_use
    )
    if (!is.null(p_mat)) {
      report$plot(id = "cluster_matrix_plot", title = "Cluster Matrix Plot", spec_or_chart = p_mat)
    }
  }

  # 8. Cluster Mean Plots
  if (isTRUE(opts$cluster_mean_plot)) {
    if (isTRUE(opts$cluster_mean_plot_single_figure)) {
      p_cm <- .ml_plot_cluster_means_single(
        mat            = prep$mat,
        feature_labels = prep$predictor_displays,
        clusters       = cl_labels_obs,
        bar_plot       = opts$cluster_mean_plot_bar_plot
      )
      report$plot(id = "cluster_mean_plot", title = "Cluster Mean Plots", spec_or_chart = p_cm)
    } else {
      children <- lapply(seq_along(prep$predictor_displays), function(j) {
        p_j <- .ml_plot_cluster_means_feature(
          values        = prep$mat[, j],
          feature_label = prep$predictor_displays[j],
          clusters      = cl_labels_obs,
          bar_plot      = opts$cluster_mean_plot_bar_plot
        )
        list(
          id    = paste0("cluster_mean_", j, "_", jaspNg::jasp_slug_id(prep$predictor_displays[j])),
          title = prep$predictor_displays[j],
          spec  = p_j
        )
      })
      sec_rep <- jaspNg::jasp_report()
      for (ch in children) sec_rep$plot(id = ch$id, title = ch$title, spec_or_chart = ch$spec)
      report$section(id = "cluster_mean_plots", title = "Cluster Mean Plots",
                     children = unclass(sec_rep$to_document()$nodes))
    }
  }

  # 9. Cluster Density Plots
  if (isTRUE(opts$cluster_density_plot)) {
    if (isTRUE(opts$cluster_density_plot_single_figure)) {
      p_cd <- .ml_plot_cluster_densities_single(
        mat            = prep$mat,
        feature_labels = prep$predictor_displays,
        clusters       = cl_labels_obs
      )
      report$plot(id = "cluster_density_plot", title = "Cluster Density Plots", spec_or_chart = p_cd)
    } else {
      sec_rep <- jaspNg::jasp_report()
      for (j in seq_along(prep$predictor_displays)) {
        p_j <- .ml_plot_cluster_density_feature(
          values        = prep$mat[, j],
          feature_label = prep$predictor_displays[j],
          clusters      = cl_labels_obs
        )
        sec_rep$plot(
          id            = paste0("cluster_density_", j, "_", jaspNg::jasp_slug_id(prep$predictor_displays[j])),
          title         = prep$predictor_displays[j],
          spec_or_chart = p_j
        )
      }
      report$section(id = "cluster_density_plots", title = "Cluster Density Plots",
                     children = unclass(sec_rep$to_document()$nodes))
    }
  }

  # 10. Declarative output columns
  if (isTRUE(opts$add_predictions) && nzchar(trimws(opts$predictions_column))) {
    u_lvls <- as.character(sort(unique(as.integer(res$pred_values))))
    .ml_emit_output_column(
      report      = report,
      target_ds   = data,
      key         = "predictions",
      name        = opts$predictions_column,
      values      = factor(as.character(res$pred_values), levels = u_lvls),
      row_ids     = prep$complete_row_ids,
      column_type = "nominal",
      levels      = u_lvls,
      description = sprintf("Cluster membership (%s)", title)
    )
  }

  if (isTRUE(has_soft_memberships) && isTRUE(opts$add_soft_memberships) &&
      nzchar(trimws(opts$soft_memberships_column)) && !is.null(res$soft_memberships)) {
    .ml_emit_soft_memberships(
      report    = report,
      target_ds = data,
      mat       = res$soft_memberships,
      prefix    = opts$soft_memberships_column,
      row_ids   = prep$complete_row_ids
    )
  }

  if (isTRUE(opts$add_tsne_coordinates) && nzchar(trimws(opts$tsne_coordinates_column)) &&
      !is.null(tsne_res) && is.null(tsne_res$error)) {
    .ml_emit_tsne_columns(
      report    = report,
      target_ds = data,
      coords    = tsne_res$coordinates,
      prefix    = opts$tsne_coordinates_column,
      row_ids   = prep$complete_row_ids
    )
  }
}

# ══════════════════════════════════════════════════════════════════════════════
# 1. mlClusteringDensityBased (`dbscan`)
# ══════════════════════════════════════════════════════════════════════════════

#' Options schema for Density-Based Clustering.
#' @export
mlClusteringDensityBasedOptions <- do.call(jaspNg::jasp_options, c(
  .ml_clustering_common_opt_fields(),
  list(
    k_distance_plot           = jaspNg::opt_bool(default = FALSE, alias = "kDistancePlot"),
    epsilon_neighborhood_size = jaspNg::opt_number(default = 2, min = 0.0001, alias = "epsilonNeighborhoodSize"),
    min_core_points           = jaspNg::opt_int(default = 5L, min = 2L, alias = "minCorePoints"),
    distance                  = jaspNg::opt_enum(c("normalDensities", "correlatedDensities"), default = "normalDensities"),
    model_optimization        = jaspNg::opt_enum(c("manual", "optimized"), default = "manual", alias = "modelOptimization"),
    manual                    = jaspNg::opt_bool(default = TRUE)
  )
))

# Bounded-depth curvature cutoff using Savitzky-Golay filter (`signal::sgolayfilt`)
.ml_dbscan_find_cutoff <- function(x, y, depth = 0L) {
  if (depth > 4L) return(NA_real_)
  if (length(x) < 7L || any(!is.finite(x)) || any(!is.finite(y)) || length(unique(y)) < 3L) {
    return(NA_real_)
  }
  new_x <- seq(min(x), max(x), length.out = length(x))
  sp <- tryCatch(stats::smooth.spline(x, y), error = function(e) NULL)
  if (is.null(sp)) return(NA_real_)
  new_y <- as.numeric(stats::predict(sp, new_x)$y)
  n_pts <- length(new_x)
  ts <- (max(new_x) - min(new_x)) / n_pts
  if (!is.finite(ts) || ts <= 0) return(NA_real_)
  fl <- min(if (n_pts %% 2L == 0L) n_pts - 1L else n_pts, 7L)
  if (fl <= 3L) return(NA_real_)
  d1 <- signal::sgolayfilt(new_y, p = 3L, n = fl, ts = ts, m = 1L)
  d2 <- signal::sgolayfilt(new_y, p = 3L, n = fl, ts = ts, m = 2L)
  pick_sign <- function(v) {
    idx <- which.max(abs(v))
    sign(v[idx])
  }
  s1 <- pick_sign(d1); s2 <- pick_sign(d2)
  xs <- 1; ys <- 1
  if (s1 == -1 && s2 == -1) xs <- -1
  else if (s1 == -1 && s2 == 1) ys <- -1
  else if (s1 == 1 && s2 == 1) { xs <- -1; ys <- -1 }
  if (xs == -1 || ys == -1) {
    res <- .ml_dbscan_find_cutoff(xs * x, ys * y, depth = depth + 1L)
    return(if (is.finite(res)) ys * res else NA_real_)
  }
  curv <- abs(d2) / (1 + d1^2)^1.5
  idx_max <- which.max(curv)
  if (length(idx_max) == 0L || !is.finite(new_y[idx_max])) return(NA_real_)
  as.numeric(new_y[idx_max])
}

.ml_clust_dbscan_step <- jaspNg::jasp_step(cache = "auto") %jasp%
  function(data_view, predictor_cols, scale_vars, eps, min_pts, distance_type) {
    .ml_with_single_process({
      prep <- .ml_prepare_clustering_data(data_view, predictor_cols, scale_vars = scale_vars)
      if (!isTRUE(prep$ready)) return(list(error = prep$error))
      mat <- prep$mat
      n <- nrow(mat)
      m <- ncol(mat)

      if (identical(distance_type, "correlatedDensities")) {
        d_mat <- stats::as.dist(1 - stats::cor(t(mat), method = "pearson"))
        d_mat[is.na(d_mat)] <- 1
        fit <- dbscan::dbscan(d_mat, eps = eps, minPts = as.integer(min_pts))
      } else {
        d_mat <- stats::dist(mat)
        fit <- dbscan::dbscan(mat, eps = eps, minPts = as.integer(min_pts))
      }

      preds <- as.integer(fit$cluster)
      noise_pts <- sum(preds == 0L)
      pos_clusters <- sort(unique(preds[preds > 0L]))
      k <- length(pos_clusters)

      wss <- if (k > 0L) {
        vapply(pos_clusters, function(ci) .ml_ss(mat[preds == ci, , drop = FALSE]), numeric(1L))
      } else {
        numeric(0)
      }

      zero_mark <- (noise_pts == n)
      one_mark  <- (sum(preds == 1L) == n)
      silh <- if (!zero_mark && !one_mark) {
        .ml_safe_silhouette(preds, d_mat)
      } else {
        list(avg.width = 0, clus.avg.widths = rep(0, max(1L, k)))
      }

      tss <- if (noise_pts > 0L && sum(preds != 0L) >= 2L) {
        .ml_tss(stats::dist(mat[preds != 0L, , drop = FALSE]))
      } else {
        .ml_tss(stats::dist(mat))
      }
      bss <- if (k > 0L) tss - sum(wss) else 0
      aic <- sum(wss) + 2 * m * k
      bic <- sum(wss) + log(n) * m * k
      sizes <- as.integer(table(preds))

      # k-NN distances on unique rows for kDistancePlot
      row_keys <- apply(mat, 1L, paste, collapse = "\x1f")
      u_rows <- which(!duplicated(row_keys))
      u_mat <- mat[u_rows, , drop = FALSE]
      knn_sorted <- numeric(0)
      y_knee <- NA_real_
      if (nrow(u_mat) > min_pts) {
        kd <- if (identical(distance_type, "correlatedDensities")) {
          du <- stats::as.dist(1 - stats::cor(t(u_mat), method = "pearson"))
          du[is.na(du)] <- 1
          dbscan::kNNdist(du, k = as.integer(min_pts))
        } else {
          dbscan::kNNdist(u_mat, k = as.integer(min_pts))
        }
        knn_sorted <- sort(as.numeric(kd))
        y_knee <- tryCatch(.ml_dbscan_find_cutoff(seq_along(knn_sorted), knn_sorted), error = function(e) NA_real_)
      }

      list(
        error        = NULL,
        pred_values  = preds,
        clusters     = as.integer(k),
        n            = as.integer(n),
        size         = sizes,
        wss          = wss,
        tss          = tss,
        bss          = bss,
        aic          = aic,
        bic          = bic,
        silh_score   = silh$avg.width,
        silh_scores  = silh$clus.avg.widths,
        zero_mark    = zero_mark,
        one_mark     = one_mark,
        noise_points = as.integer(noise_pts),
        knn_sorted   = knn_sorted,
        y_knee       = y_knee
      )
    })
  }

#' Density-Based Clustering analysis.
#' @export
mlClusteringDensityBased <- jaspNg::jasp_analysis(
  "mlClusteringDensityBased",
  options = mlClusteringDensityBasedOptions,
  input_mode = "single"
) %jasp% function(data, opts) {
  report <- jaspNg::jasp_report()
  preds <- unique(.ml_nonempty_str(opts$predictors))
  if (length(preds) < 2L) {
    return(.ml_clust_empty_summary(report, "Density-Based Clustering"))
  }
  sub_view <- data$select(preds)
  prep <- .ml_prepare_clustering_data(sub_view, preds, scale_vars = opts$scale_variables)
  if (!isTRUE(prep$ready)) {
    report$callout(id = "validation_error", content = prep$error, level = "error", title = "Density-Based Clustering")
    return(report)
  }

  res <- .ml_clust_dbscan_step(
    data_view      = sub_view,
    predictor_cols = preds,
    scale_vars     = opts$scale_variables,
    eps            = opts$epsilon_neighborhood_size,
    min_pts        = opts$min_core_points,
    distance_type  = opts$distance
  )
  if (!is.null(res$error)) {
    report$callout(id = "analysis_error", content = res$error, level = "error", title = "Density-Based Clustering")
    return(report)
  }

  extra_fns <- character(0)
  if (isTRUE(res$zero_mark)) {
    extra_fns <- c(extra_fns, "The model contains 0 clusters and only noise points; consider adjusting 'Epsilon neighborhood size' and 'Min. core points'.")
  }
  if (isTRUE(res$one_mark)) {
    extra_fns <- c(extra_fns, "The model contains 1 cluster and no noise points; consider adjusting 'Epsilon neighborhood size' and 'Min. core points'.")
  }

  .ml_clust_emit_common_outputs(
    report = report, data = data, opts = opts, res = res, prep = prep,
    title = "Density-Based Clustering", type = "densitybased",
    has_centroids = FALSE, has_soft_memberships = FALSE,
    extra_summary_footnotes = extra_fns
  )

  if (isTRUE(opts$k_distance_plot) && length(res$knn_sorted) > 0L) {
    p_kd <- .ml_plot_k_distance(
      knn_dist_sorted = res$knn_sorted,
      min_core_points = opts$min_core_points,
      eps_val         = opts$epsilon_neighborhood_size,
      y_knee          = res$y_knee
    )
    report$plot(id = "k_distance_plot", title = "K-Distance Plot", spec_or_chart = p_kd)
  }

  report
}

# ══════════════════════════════════════════════════════════════════════════════
# 2. mlClusteringFuzzyCMeans (`e1071::cmeans`)
# ══════════════════════════════════════════════════════════════════════════════

#' Options schema for Fuzzy C-Means Clustering.
#' @export
mlClusteringFuzzyCMeansOptions <- do.call(jaspNg::jasp_options, c(
  .ml_clustering_common_opt_fields(),
  list(
    max_number_iterations = jaspNg::opt_int(default = 25L, min = 1L, alias = "maxNumberIterations"),
    fuzziness_parameter   = jaspNg::opt_number(default = 2, min = 1.01, alias = "fuzzinessParameter")
  )
))

.ml_clust_cmeans_step <- jaspNg::jasp_step(cache = "auto") %jasp%
  function(data_view, predictor_cols, scale_vars, set_seed, seed,
           model_optimization, manual_k, opt_method, max_k, max_iter, fuzziness) {
    .ml_with_single_process({
      prep <- .ml_prepare_clustering_data(data_view, predictor_cols, scale_vars = scale_vars)
      if (!isTRUE(prep$ready)) return(list(error = prep$error))
      mat <- prep$mat
      n <- nrow(mat)
      k_err <- .ml_clust_check_k(n, model_optimization, manual_k, max_k)
      if (!is.null(k_err)) return(list(error = k_err))
      d_euc <- stats::dist(mat)
      m_fuzz <- max(1.01, as.numeric(fuzziness))

      jaspNg::jasp_with_optional_seed(set_seed, seed, {
        k_range <- integer(0); silh_store <- numeric(0); wss_store <- numeric(0); aic_store <- numeric(0); bic_store <- numeric(0)
        if (identical(model_optimization, "manual")) {
          k_best <- as.integer(manual_k)
          fit <- e1071::cmeans(mat, centers = k_best, iter.max = as.integer(max_iter), m = m_fuzz, method = "ufcl")
        } else {
          k_range <- 2L:as.integer(max_k)
          silh_store <- wss_store <- aic_store <- bic_store <- numeric(length(k_range))
          for (idx in seq_along(k_range)) {
            jaspNg::jasp_check_cancelled()
            ki <- k_range[idx]
            fi <- e1071::cmeans(mat, centers = ki, iter.max = as.integer(max_iter), m = m_fuzz, method = "ufcl")
            silh_store[idx] <- .ml_safe_silhouette(fi$cluster, d_euc)$avg.width
            ss <- .ml_sumsqr(mat, fi$centers, fi$cluster)
            wss_store[idx] <- ss$tot.within.ss
            aic_store[idx] <- ss$tot.within.ss + 2 * ncol(fi$centers) * nrow(fi$centers)
            bic_store[idx] <- ss$tot.within.ss + log(n) * ncol(fi$centers) * nrow(fi$centers)
          }
          k_best <- switch(opt_method,
            "silhouette" = k_range[which.max(silh_store)],
            "aic"        = k_range[which.min(aic_store)],
            "bic"        = k_range[which.min(bic_store)]
          )
          fit <- e1071::cmeans(mat, centers = k_best, iter.max = as.integer(max_iter), m = m_fuzz, method = "ufcl")
        }

        ss <- .ml_sumsqr(mat, fit$centers, fit$cluster)
        silh <- .ml_safe_silhouette(fit$cluster, d_euc)
        list(
          error            = NULL,
          pred_values      = as.integer(fit$cluster),
          clusters         = as.integer(k_best),
          n                = as.integer(n),
          size             = as.integer(fit$size),
          centroids        = as.matrix(fit$centers),
          wss              = ss$wss,
          tss              = ss$tss,
          bss              = ss$bss,
          aic              = ss$tot.within.ss + 2 * ncol(fit$centers) * nrow(fit$centers),
          bic              = ss$tot.within.ss + log(n) * ncol(fit$centers) * nrow(fit$centers),
          silh_score       = silh$avg.width,
          silh_scores      = silh$clus.avg.widths,
          soft_memberships = as.matrix(fit$membership),
          k_range          = k_range,
          silh_store       = silh_store,
          wss_store        = wss_store,
          aic_store        = aic_store,
          bic_store        = bic_store
        )
      })
    })
  }

#' Fuzzy C-Means Clustering analysis.
#' @export
mlClusteringFuzzyCMeans <- jaspNg::jasp_analysis(
  "mlClusteringFuzzyCMeans",
  options = mlClusteringFuzzyCMeansOptions,
  input_mode = "single"
) %jasp% function(data, opts) {
  report <- jaspNg::jasp_report()
  preds <- unique(.ml_nonempty_str(opts$predictors))
  if (length(preds) < 2L) {
    return(.ml_clust_empty_summary(report, "Fuzzy C-Means Clustering"))
  }
  sub_view <- data$select(preds)
  prep <- .ml_prepare_clustering_data(sub_view, preds, scale_vars = opts$scale_variables)
  if (!isTRUE(prep$ready)) {
    report$callout(id = "validation_error", content = prep$error, level = "error", title = "Fuzzy C-Means Clustering")
    return(report)
  }

  res <- .ml_clust_cmeans_step(
    data_view          = sub_view,
    predictor_cols     = preds,
    scale_vars         = opts$scale_variables,
    set_seed           = opts$set_seed,
    seed               = opts$seed,
    model_optimization = opts$model_optimization,
    manual_k           = opts$manual_number_of_clusters,
    opt_method         = opts$model_optimization_method,
    max_k              = opts$max_number_of_clusters,
    max_iter           = opts$max_number_iterations,
    fuzziness          = opts$fuzziness_parameter
  )
  if (!is.null(res$error)) {
    report$callout(id = "analysis_error", content = res$error, level = "error", title = "Fuzzy C-Means Clustering")
    return(report)
  }

  .ml_clust_emit_common_outputs(
    report = report, data = data, opts = opts, res = res, prep = prep,
    title = "Fuzzy C-Means Clustering", type = "cmeans",
    has_centroids = TRUE, has_soft_memberships = TRUE
  )
  report
}

# ══════════════════════════════════════════════════════════════════════════════
# 3. mlClusteringHierarchical (`stats::hclust`)
# ══════════════════════════════════════════════════════════════════════════════

#' Options schema for Hierarchical Clustering.
#' @export
mlClusteringHierarchicalOptions <- do.call(jaspNg::jasp_options, c(
  .ml_clustering_common_opt_fields(),
  list(
    dendrogram = jaspNg::opt_bool(default = FALSE),
    distance   = jaspNg::opt_enum(c("euclidean", "pearsonCorrelation"), default = "euclidean"),
    linkage    = jaspNg::opt_enum(
      c("average", "single", "complete", "centroid", "median", "wardD", "wardD2", "mcquitty"),
      default = "average"
    )
  )
))

.ml_clust_hclust_step <- jaspNg::jasp_step(cache = "auto") %jasp%
  function(data_view, predictor_cols, scale_vars, distance_type, linkage_opt,
           model_optimization, manual_k, opt_method, max_k) {
    .ml_with_single_process({
      prep <- .ml_prepare_clustering_data(data_view, predictor_cols, scale_vars = scale_vars)
      if (!isTRUE(prep$ready)) return(list(error = prep$error))
      mat <- prep$mat
      n <- nrow(mat)
      m <- ncol(mat)
      if (n >= 65536L) {
        return(list(error = "Hierarchical clustering (stats::hclust) supports fewer than 65,536 observations."))
      }
      k_err <- .ml_clust_check_k(n, model_optimization, manual_k, max_k)
      if (!is.null(k_err)) return(list(error = k_err))

      linkage <- switch(linkage_opt, "wardD" = "ward.D", "wardD2" = "ward.D2", linkage_opt)
      if (identical(distance_type, "pearsonCorrelation")) {
        d_mat <- stats::as.dist(1 - stats::cor(t(mat), method = "pearson"))
        d_mat[is.na(d_mat)] <- 1
      } else {
        d_mat <- stats::dist(mat)
      }
      hc <- stats::hclust(d_mat, method = linkage)

      k_range <- integer(0); silh_store <- numeric(0); wss_store <- numeric(0); aic_store <- numeric(0); bic_store <- numeric(0)
      if (identical(model_optimization, "manual")) {
        k_best <- as.integer(manual_k)
      } else {
        k_range <- 2L:as.integer(max_k)
        silh_store <- wss_store <- aic_store <- bic_store <- numeric(length(k_range))
        for (idx in seq_along(k_range)) {
          jaspNg::jasp_check_cancelled()
          ki <- k_range[idx]
          cl_i <- stats::cutree(hc, k = ki)
          silh_store[idx] <- .ml_safe_silhouette(cl_i, d_mat)$avg.width
          wss_i <- vapply(seq_len(ki), function(c_id) .ml_ss(mat[cl_i == c_id, , drop = FALSE]), numeric(1L))
          wss_store[idx] <- sum(wss_i)
          aic_store[idx] <- sum(wss_i) + 2 * m * ki
          bic_store[idx] <- sum(wss_i) + log(n) * m * ki
        }
        k_best <- switch(opt_method,
          "silhouette" = k_range[which.max(silh_store)],
          "aic"        = k_range[which.min(aic_store)],
          "bic"        = k_range[which.min(bic_store)]
        )
      }

      preds <- as.integer(stats::cutree(hc, k = k_best))
      wss <- vapply(seq_len(k_best), function(c_id) .ml_ss(mat[preds == c_id, , drop = FALSE]), numeric(1L))
      silh <- .ml_safe_silhouette(preds, d_mat)
      tss <- .ml_tss(stats::dist(mat))
      bss <- tss - sum(wss)

      # Compact dendrogram tree on unique rows
      row_keys <- apply(mat, 1L, paste, collapse = "\x1f")
      u_rows <- which(!duplicated(row_keys))
      u_mat <- mat[u_rows, , drop = FALSE]
      hc_dendro <- if (nrow(u_mat) == n) {
        hc
      } else if (nrow(u_mat) >= 2L) {
        du <- if (identical(distance_type, "pearsonCorrelation")) {
          dd <- stats::as.dist(1 - stats::cor(t(u_mat), method = "pearson"))
          dd[is.na(dd)] <- 1
          dd
        } else {
          stats::dist(u_mat)
        }
        stats::hclust(du, method = linkage)
      } else {
        NULL
      }
      if (!is.null(hc_dendro)) {
        hc_dendro$labels <- as.character(prep$complete_row_ids[u_rows])
        hc_dendro$call <- NULL
      }

      list(
        error       = NULL,
        pred_values = preds,
        clusters    = as.integer(k_best),
        n           = as.integer(n),
        size        = as.integer(table(preds)),
        wss         = wss,
        tss         = tss,
        bss         = bss,
        aic         = sum(wss) + 2 * m * k_best,
        bic         = sum(wss) + log(n) * m * k_best,
        silh_score  = silh$avg.width,
        silh_scores = silh$clus.avg.widths,
        hc_dendro   = hc_dendro,
        k_range     = k_range,
        silh_store  = silh_store,
        wss_store   = wss_store,
        aic_store   = aic_store,
        bic_store   = bic_store
      )
    })
  }

#' Hierarchical Clustering analysis.
#' @export
mlClusteringHierarchical <- jaspNg::jasp_analysis(
  "mlClusteringHierarchical",
  options = mlClusteringHierarchicalOptions,
  input_mode = "single"
) %jasp% function(data, opts) {
  report <- jaspNg::jasp_report()
  preds <- unique(.ml_nonempty_str(opts$predictors))
  if (length(preds) < 2L) {
    return(.ml_clust_empty_summary(report, "Hierarchical Clustering"))
  }
  sub_view <- data$select(preds)
  prep <- .ml_prepare_clustering_data(sub_view, preds, scale_vars = opts$scale_variables)
  if (!isTRUE(prep$ready)) {
    report$callout(id = "validation_error", content = prep$error, level = "error", title = "Hierarchical Clustering")
    return(report)
  }

  res <- .ml_clust_hclust_step(
    data_view          = sub_view,
    predictor_cols     = preds,
    scale_vars         = opts$scale_variables,
    distance_type      = opts$distance,
    linkage_opt        = opts$linkage,
    model_optimization = opts$model_optimization,
    manual_k           = opts$manual_number_of_clusters,
    opt_method         = opts$model_optimization_method,
    max_k              = opts$max_number_of_clusters
  )
  if (!is.null(res$error)) {
    report$callout(id = "analysis_error", content = res$error, level = "error", title = "Hierarchical Clustering")
    return(report)
  }

  .ml_clust_emit_common_outputs(
    report = report, data = data, opts = opts, res = res, prep = prep,
    title = "Hierarchical Clustering", type = "hierarchical",
    has_centroids = FALSE, has_soft_memberships = FALSE
  )

  if (isTRUE(opts$dendrogram) && !is.null(res$hc_dendro)) {
    p_den <- .ml_plot_dendrogram(res$hc_dendro)
    if (!is.null(p_den)) {
      report$plot(id = "dendrogram_plot", title = "Dendrogram", spec_or_chart = p_den, width = 520L, height = 340L)
    }
  }

  report
}

# ══════════════════════════════════════════════════════════════════════════════
# 4. mlClusteringModelBased (`mclust::Mclust`)
# ══════════════════════════════════════════════════════════════════════════════

#' Options schema for Model-Based Clustering.
#' @export
mlClusteringModelBasedOptions <- do.call(jaspNg::jasp_options, c(
  .ml_clustering_common_opt_fields(),
  list(
    table_model_parameters = jaspNg::opt_bool(default = FALSE, alias = "tableModelParameters"),
    model_name             = jaspNg::opt_enum(
      c("auto", "EII", "VII", "EEI", "VEI", "EVI", "VVI", "EEE", "VEE", "EVE", "VVE", "EEV", "VEV", "EVV", "VVV"),
      default = "auto",
      alias = "modelName"
    ),
    max_number_iterations  = jaspNg::opt_int(default = 25L, min = 1L, alias = "maxNumberIterations")
  )
))

.ml_mclust_fit <- function(mat, G, model_name, max_iter) {
  # mclust::Mclust evaluates mclustBIC() in parent.frame(); bind locally without polluting .GlobalEnv
  mclustBIC <- mclust::mclustBIC
  emControl <- mclust::emControl
  mclust.options <- mclust::mclust.options
  m_arg <- if (identical(model_name, "auto")) NULL else model_name
  .ml_quiet(mclust::Mclust(
    data       = mat,
    G          = as.integer(G),
    modelNames = m_arg,
    control    = emControl(itmax = as.integer(max_iter)),
    verbose    = FALSE
  ))
}

.ml_clust_mclust_step <- jaspNg::jasp_step(cache = "auto") %jasp%
  function(data_view, predictor_cols, scale_vars, set_seed, seed,
           model_name, max_iter, model_optimization, manual_k, opt_method, max_k) {
    .ml_with_single_process({
      prep <- .ml_prepare_clustering_data(data_view, predictor_cols, scale_vars = scale_vars)
      if (!isTRUE(prep$ready)) return(list(error = prep$error))
      mat <- prep$mat
      n <- nrow(mat)
      k_err <- .ml_clust_check_k(n, model_optimization, manual_k, max_k)
      if (!is.null(k_err)) return(list(error = k_err))
      d_euc <- stats::dist(mat)

      jaspNg::jasp_with_optional_seed(set_seed, seed, {
        k_range <- integer(0); silh_store <- numeric(0); wss_store <- numeric(0); aic_store <- numeric(0); bic_store <- numeric(0)
        if (identical(model_optimization, "manual")) {
          k_best <- as.integer(manual_k)
          fit <- .ml_mclust_fit(mat, G = k_best, model_name = model_name, max_iter = max_iter)
          if (is.null(fit)) {
            return(list(error = sprintf(
              "The %d-component %s model could not be fitted; try a different model or number of clusters.",
              k_best, model_name
            )))
          }
        } else {
          k_range <- 2L:as.integer(max_k)
          silh_store <- wss_store <- aic_store <- bic_store <- rep(NA_real_, length(k_range))
          for (idx in seq_along(k_range)) {
            jaspNg::jasp_check_cancelled()
            ki <- k_range[idx]
            fi <- .ml_mclust_fit(mat, G = ki, model_name = model_name, max_iter = max_iter)
            if (!is.null(fi) && length(unique(fi$classification)) >= 2L) {
              mu_t <- t(as.matrix(fi$parameters$mean))
              silh_store[idx] <- .ml_safe_silhouette(fi$classification, d_euc)$avg.width
              ss <- .ml_sumsqr(mat, mu_t, fi$classification)
              wss_store[idx] <- ss$tot.within.ss
              aic_store[idx] <- ss$tot.within.ss + 2 * ncol(mu_t) * nrow(mu_t)
              bic_store[idx] <- ss$tot.within.ss + log(n) * ncol(mu_t) * nrow(mu_t)
            }
          }
          cand_idx <- switch(opt_method,
            "silhouette" = if (any(is.finite(silh_store))) which.max(silh_store) else NA_integer_,
            "aic"        = if (any(is.finite(aic_store))) which.min(aic_store) else NA_integer_,
            "bic"        = if (any(is.finite(bic_store))) which.min(bic_store) else NA_integer_
          )
          if (is.na(cand_idx)) {
            return(list(error = sprintf("No %s mixture model could be fitted across 2..%d clusters.", model_name, max_k)))
          }
          k_best <- k_range[cand_idx]
          fit <- .ml_mclust_fit(mat, G = k_best, model_name = model_name, max_iter = max_iter)
          if (is.null(fit)) {
            return(list(error = sprintf("The %d-component %s model could not be fitted.", k_best, model_name)))
          }
        }

        preds <- as.integer(fit$classification)
        mu_t <- t(as.matrix(fit$parameters$mean))
        ss <- .ml_sumsqr(mat, mu_t, preds)
        silh <- .ml_safe_silhouette(preds, d_euc)
        # Re-index cluster sizes across 1..k_best cleanly
        sz <- as.integer(tabulate(preds, nbins = k_best))

        list(
          error            = NULL,
          pred_values      = preds,
          clusters         = as.integer(k_best),
          n                = as.integer(n),
          size             = sz,
          wss              = ss$wss,
          tss              = ss$tss,
          bss              = ss$bss,
          aic              = ss$tot.within.ss + 2 * ncol(mu_t) * nrow(mu_t),
          bic              = ss$tot.within.ss + log(n) * ncol(mu_t) * nrow(mu_t),
          silh_score       = silh$avg.width,
          silh_scores      = silh$clus.avg.widths,
          model_name       = as.character(fit$modelName),
          parameters       = fit$parameters,
          soft_memberships = as.matrix(fit$z),
          k_range          = k_range,
          silh_store       = silh_store,
          wss_store        = wss_store,
          aic_store        = aic_store,
          bic_store        = bic_store
        )
      })
    })
  }

.ml_mclust_model_description <- function(mname) {
  switch(mname,
    "EII" = "spherical with equal volume",
    "VII" = "spherical with unequal volume",
    "EEI" = "diagonal with equal volume and shape",
    "VEI" = "diagonal with varying volume and equal shape",
    "EVI" = "diagonal with equal volume and varying shape",
    "VVI" = "diagonal with varying volume and shape",
    "EEE" = "ellipsoidal with equal volume, shape, and orientation",
    "VEE" = "ellipsoidal with equal shape and orientation",
    "EVE" = "ellipsoidal with equal volume and orientation",
    "VVE" = "ellipsoidal with equal orientation",
    "EEV" = "ellipsoidal with equal volume and equal shape",
    "VEV" = "ellipsoidal with equal shape",
    "EVV" = "ellipsoidal with equal volume",
    "VVV" = "ellipsoidal with varying volume, shape, and orientation",
    mname
  )
}

#' Model-Based Clustering analysis.
#' @export
mlClusteringModelBased <- jaspNg::jasp_analysis(
  "mlClusteringModelBased",
  options = mlClusteringModelBasedOptions,
  input_mode = "single"
) %jasp% function(data, opts) {
  report <- jaspNg::jasp_report()
  preds <- unique(.ml_nonempty_str(opts$predictors))
  if (length(preds) < 2L) {
    return(.ml_clust_empty_summary(report, "Model-Based Clustering"))
  }
  sub_view <- data$select(preds)
  prep <- .ml_prepare_clustering_data(sub_view, preds, scale_vars = opts$scale_variables)
  if (!isTRUE(prep$ready)) {
    report$callout(id = "validation_error", content = prep$error, level = "error", title = "Model-Based Clustering")
    return(report)
  }

  res <- .ml_clust_mclust_step(
    data_view          = sub_view,
    predictor_cols     = preds,
    scale_vars         = opts$scale_variables,
    set_seed           = opts$set_seed,
    seed               = opts$seed,
    model_name         = opts$model_name,
    max_iter           = opts$max_number_iterations,
    model_optimization = opts$model_optimization,
    manual_k           = opts$manual_number_of_clusters,
    opt_method         = opts$model_optimization_method,
    max_k              = opts$max_number_of_clusters
  )
  if (!is.null(res$error)) {
    report$callout(id = "analysis_error", content = res$error, level = "error", title = "Model-Based Clustering")
    return(report)
  }

  ell_params <- if (!is.null(res$parameters$mean) && !is.null(res$parameters$variance$sigma)) {
    list(mean = res$parameters$mean, sigma = res$parameters$variance$sigma)
  } else {
    NULL
  }

  extra_fns <- c(
    sprintf("The model (%s) is %s.", res$model_name, .ml_mclust_model_description(res$model_name))
  )

  .ml_clust_emit_common_outputs(
    report = report, data = data, opts = opts, res = res, prep = prep,
    title = "Model-Based Clustering", type = "modelbased",
    has_centroids = FALSE, has_soft_memberships = TRUE,
    extra_summary_footnotes = extra_fns,
    ellipses_params = ell_params
  )

  # Estimated Model Parameters section
  if (isTRUE(opts$table_model_parameters) && !is.null(res$parameters)) {
    params <- res$parameters
    p_rep <- jaspNg::jasp_report()
    k_cl <- res$clusters
    f_disp <- prep$predictor_displays

    if (!is.null(params$pro)) {
      p_rep$table(
        id = "params_mixing", title = "Mixing Probabilities",
        columns = list(
          jaspNg::jasp_col("component", "", "string"),
          jaspNg::jasp_col("prob", "Mixing probability", "number")
        ),
        rows = lapply(seq_len(k_cl), function(i) list(component = sprintf("Component %d", i), prob = as.numeric(params$pro[i])))
      )
    }

    if (!is.null(params$mean)) {
      m_cols <- c(
        list(jaspNg::jasp_col("component", "", "string")),
        lapply(seq_along(f_disp), function(j) jaspNg::jasp_col(sprintf("f_%d", j), f_disp[j], "number"))
      )
      m_rows <- lapply(seq_len(k_cl), function(i) {
        r <- list(component = sprintf("Component %d", i))
        for (j in seq_along(f_disp)) r[[sprintf("f_%d", j)]] <- as.numeric(params$mean[j, i])
        r
      })
      p_rep$table(id = "params_means", title = "Means", columns = m_cols, rows = m_rows)
    }

    if (!is.null(params$variance$sigma)) {
      sig <- params$variance$sigma
      for (i in seq_len(dim(sig)[3L])) {
        s_cols <- c(
          list(jaspNg::jasp_col("predictor", "", "string")),
          lapply(seq_along(f_disp), function(j) jaspNg::jasp_col(sprintf("f_%d", j), f_disp[j], "number"))
        )
        s_rows <- lapply(seq_along(f_disp), function(r_i) {
          r <- list(predictor = f_disp[r_i])
          for (c_i in seq_along(f_disp)) r[[sprintf("f_%d", c_i)]] <- as.numeric(sig[r_i, c_i, i])
          r
        })
        p_rep$table(
          id = sprintf("params_cov_%d", i),
          title = sprintf("Covariance Matrix for Component %d", i),
          columns = s_cols, rows = s_rows
        )
      }
    }

    if (!is.null(params$variance$scale)) {
      sc <- as.numeric(params$variance$scale)
      if (length(sc) == 1L) sc <- rep(sc, k_cl)
      p_rep$table(
        id = "params_scale", title = "Scale of the Covariance",
        columns = list(
          jaspNg::jasp_col("component", "", "string"),
          jaspNg::jasp_col("scale", "Scale", "number")
        ),
        rows = lapply(seq_len(k_cl), function(i) list(component = sprintf("Component %d", i), scale = sc[i]))
      )
    }

    if (!is.null(params$variance$shape)) {
      sh <- params$variance$shape
      sh_cols <- c(
        list(jaspNg::jasp_col("component", "", "string")),
        lapply(seq_along(f_disp), function(j) jaspNg::jasp_col(sprintf("f_%d", j), f_disp[j], "number"))
      )
      sh_rows <- lapply(seq_len(k_cl), function(i) {
        r <- list(component = sprintf("Component %d", i))
        for (j in seq_along(f_disp)) {
          r[[sprintf("f_%d", j)]] <- if (is.matrix(sh)) as.numeric(sh[j, i]) else as.numeric(sh[j])
        }
        r
      })
      p_rep$table(id = "params_shape", title = "Shape of the Covariance Matrix", columns = sh_cols, rows = sh_rows)
    }

    report$section(id = "estimated_model_parameters", title = "Estimated Model Parameters",
                   children = unclass(p_rep$to_document()$nodes))
  }

  report
}

# ══════════════════════════════════════════════════════════════════════════════
# 5. mlClusteringKMeans (`stats::kmeans`, `Gmedian::kGmedian`, `cluster::pam/clara`)
# ══════════════════════════════════════════════════════════════════════════════

#' Options schema for Neighborhood-Based (K-Means / K-Medians / K-Medoids) Clustering.
#' @export
mlClusteringKMeansOptions <- do.call(jaspNg::jasp_options, c(
  .ml_clustering_common_opt_fields(),
  list(
    centers               = jaspNg::opt_enum(c("means", "medians", "medoids"), default = "means"),
    algorithm             = jaspNg::opt_enum(c("Hartigan-Wong", "Lloyd", "MacQueen", "pam", "clara"), default = "Hartigan-Wong"),
    distance              = jaspNg::opt_enum(c("euclidean", "manhattan"), default = "euclidean"),
    max_number_iterations = jaspNg::opt_int(default = 25L, min = 1L, alias = "maxNumberIterations"),
    no_of_random_sets     = jaspNg::opt_int(default = 25L, min = 1L, alias = "noOfRandomSets")
  )
))

.ml_clust_kmeans_fit_one <- function(mat, k, centers_type, algorithm, distance, max_iter, n_start) {
  if (identical(centers_type, "means")) {
    alg <- if (algorithm %in% c("Hartigan-Wong", "Lloyd", "MacQueen")) algorithm else "Hartigan-Wong"
    fit <- stats::kmeans(mat, centers = k, iter.max = as.integer(max_iter), nstart = as.integer(n_start), algorithm = alg)
    list(preds = as.integer(fit$cluster), centers = as.matrix(fit$centers), size = as.integer(fit$size))
  } else if (identical(centers_type, "medians")) {
    fit <- Gmedian::kGmedian(mat, ncenters = k, nstart = as.integer(max_iter), nstartkmeans = as.integer(n_start))
    sz <- if (is.matrix(fit$size)) as.integer(fit$size[, 1L]) else as.integer(fit$size)
    list(preds = as.integer(fit$cluster), centers = as.matrix(fit$centers), size = sz)
  } else {
    # Medoids: PAM or CLARA
    alg <- if (algorithm %in% c("pam", "clara")) algorithm else "pam"
    if (identical(alg, "pam")) {
      fit <- cluster::pam(mat, k = k, metric = distance, nstart = as.integer(n_start))
    } else {
      fit <- cluster::clara(mat, k = k, metric = distance, samples = as.integer(max_iter))
    }
    list(preds = as.integer(fit$clustering), centers = as.matrix(fit$medoids), size = as.integer(fit$clusinfo[, 1L]))
  }
}

.ml_clust_kmeans_step <- jaspNg::jasp_step(cache = "auto") %jasp%
  function(data_view, predictor_cols, scale_vars, set_seed, seed,
           centers_type, algorithm, distance, max_iter, n_start,
           model_optimization, manual_k, opt_method, max_k) {
    .ml_with_single_process({
      prep <- .ml_prepare_clustering_data(data_view, predictor_cols, scale_vars = scale_vars)
      if (!isTRUE(prep$ready)) return(list(error = prep$error))
      mat <- prep$mat
      n <- nrow(mat)
      k_err <- .ml_clust_check_k(n, model_optimization, manual_k, max_k)
      if (!is.null(k_err)) return(list(error = k_err))
      d_euc <- stats::dist(mat)

      jaspNg::jasp_with_optional_seed(set_seed, seed, {
        k_range <- integer(0); silh_store <- numeric(0); wss_store <- numeric(0); aic_store <- numeric(0); bic_store <- numeric(0)
        if (identical(model_optimization, "manual")) {
          k_best <- as.integer(manual_k)
          fit <- .ml_clust_kmeans_fit_one(mat, k_best, centers_type, algorithm, distance, max_iter, n_start)
        } else {
          k_range <- 2L:as.integer(max_k)
          silh_store <- wss_store <- aic_store <- bic_store <- numeric(length(k_range))
          for (idx in seq_along(k_range)) {
            jaspNg::jasp_check_cancelled()
            ki <- k_range[idx]
            fi <- .ml_clust_kmeans_fit_one(mat, ki, centers_type, algorithm, distance, max_iter, n_start)
            silh_store[idx] <- .ml_safe_silhouette(fi$preds, d_euc)$avg.width
            ss <- .ml_sumsqr(mat, fi$centers, fi$preds)
            wss_store[idx] <- ss$tot.within.ss
            aic_store[idx] <- ss$tot.within.ss + 2 * ncol(fi$centers) * nrow(fi$centers)
            bic_store[idx] <- ss$tot.within.ss + log(n) * ncol(fi$centers) * nrow(fi$centers)
          }
          k_best <- switch(opt_method,
            "silhouette" = k_range[which.max(silh_store)],
            "aic"        = k_range[which.min(aic_store)],
            "bic"        = k_range[which.min(bic_store)]
          )
          fit <- .ml_clust_kmeans_fit_one(mat, k_best, centers_type, algorithm, distance, max_iter, n_start)
        }

        ss <- .ml_sumsqr(mat, fit$centers, fit$preds)
        silh <- .ml_safe_silhouette(fit$preds, d_euc)
        list(
          error       = NULL,
          pred_values = fit$preds,
          clusters    = as.integer(k_best),
          n           = as.integer(n),
          size        = fit$size,
          centroids   = fit$centers,
          wss         = ss$wss,
          tss         = ss$tss,
          bss         = ss$bss,
          aic         = ss$tot.within.ss + 2 * ncol(fit$centers) * nrow(fit$centers),
          bic         = ss$tot.within.ss + log(n) * ncol(fit$centers) * nrow(fit$centers),
          silh_score  = silh$avg.width,
          silh_scores = silh$clus.avg.widths,
          k_range     = k_range,
          silh_store  = silh_store,
          wss_store   = wss_store,
          aic_store   = aic_store,
          bic_store   = bic_store
        )
      })
    })
  }

#' Neighborhood-Based (K-Means / K-Medians / K-Medoids) Clustering analysis.
#' @export
mlClusteringKMeans <- jaspNg::jasp_analysis(
  "mlClusteringKMeans",
  options = mlClusteringKMeansOptions,
  input_mode = "single"
) %jasp% function(data, opts) {
  report <- jaspNg::jasp_report()
  title <- switch(opts$centers,
    "means"   = "K-Means Clustering",
    "medians" = "K-Medians Clustering",
    "medoids" = "K-Medoids Clustering"
  )
  preds <- unique(.ml_nonempty_str(opts$predictors))
  if (length(preds) < 2L) {
    return(.ml_clust_empty_summary(report, title))
  }
  sub_view <- data$select(preds)
  prep <- .ml_prepare_clustering_data(sub_view, preds, scale_vars = opts$scale_variables)
  if (!isTRUE(prep$ready)) {
    report$callout(id = "validation_error", content = prep$error, level = "error", title = title)
    return(report)
  }

  res <- .ml_clust_kmeans_step(
    data_view          = sub_view,
    predictor_cols     = preds,
    scale_vars         = opts$scale_variables,
    set_seed           = opts$set_seed,
    seed               = opts$seed,
    centers_type       = opts$centers,
    algorithm          = opts$algorithm,
    distance           = opts$distance,
    max_iter           = opts$max_number_iterations,
    n_start            = opts$no_of_random_sets,
    model_optimization = opts$model_optimization,
    manual_k           = opts$manual_number_of_clusters,
    opt_method         = opts$model_optimization_method,
    max_k              = opts$max_number_of_clusters
  )
  if (!is.null(res$error)) {
    report$callout(id = "analysis_error", content = res$error, level = "error", title = title)
    return(report)
  }

  .ml_clust_emit_common_outputs(
    report = report, data = data, opts = opts, res = res, prep = prep,
    title = title, type = "kmeans",
    has_centroids = TRUE, has_soft_memberships = FALSE
  )
  report
}

# ══════════════════════════════════════════════════════════════════════════════
# 6. mlClusteringRandomForest (`randomForest` unsupervised proximity + Ward.D2)
# ══════════════════════════════════════════════════════════════════════════════

#' Options schema for Random Forest Clustering.
#' @export
mlClusteringRandomForestOptions <- do.call(jaspNg::jasp_options, c(
  .ml_clustering_common_opt_fields(),
  list(
    feature_importance_table        = jaspNg::opt_bool(default = FALSE, alias = "featureImportanceTable"),
    feature_importance_permutations = jaspNg::opt_int(default = 50L, min = 1L, alias = "featureImportancePermutations"),
    number_of_trees                 = jaspNg::opt_int(default = 1000L, min = 1L, alias = "numberOfTrees")
  )
))

.ml_clust_rf_step <- jaspNg::jasp_step(cache = "auto") %jasp%
  function(data_view, predictor_cols, scale_vars, set_seed, seed,
           n_trees, model_optimization, manual_k, opt_method, max_k) {
    .ml_with_single_process({
      prep <- .ml_prepare_clustering_data(data_view, predictor_cols, scale_vars = scale_vars)
      if (!isTRUE(prep$ready)) return(list(error = prep$error))
      mat <- prep$mat
      n <- nrow(mat)
      m <- ncol(mat)
      k_err <- .ml_clust_check_k(n, model_optimization, manual_k, max_k)
      if (!is.null(k_err)) return(list(error = k_err))
      d_euc <- stats::dist(mat)

      jaspNg::jasp_with_optional_seed(set_seed, seed, {
        fit <- randomForest::randomForest(
          x = mat, y = NULL,
          ntree = as.integer(n_trees),
          proximity = TRUE, oob.prox = TRUE
        )
        prox <- as.matrix(fit$proximity)
        hfit <- stats::hclust(stats::as.dist(1 - prox), method = "ward.D2")

        k_range <- integer(0); silh_store <- numeric(0); wss_store <- numeric(0); aic_store <- numeric(0); bic_store <- numeric(0)
        if (identical(model_optimization, "manual")) {
          k_best <- as.integer(manual_k)
        } else {
          k_range <- 2L:as.integer(max_k)
          silh_store <- wss_store <- aic_store <- bic_store <- numeric(length(k_range))
          for (idx in seq_along(k_range)) {
            jaspNg::jasp_check_cancelled()
            ki <- k_range[idx]
            cl_i <- stats::cutree(hfit, k = ki)
            silh_store[idx] <- .ml_safe_silhouette(cl_i, d_euc)$avg.width
            wss_i <- vapply(seq_len(ki), function(c_id) .ml_ss(mat[cl_i == c_id, , drop = FALSE]), numeric(1L))
            wss_store[idx] <- sum(wss_i)
            aic_store[idx] <- sum(wss_i) + 2 * m * ki
            bic_store[idx] <- sum(wss_i) + log(n) * m * ki
          }
          k_best <- switch(opt_method,
            "silhouette" = k_range[which.max(silh_store)],
            "aic"        = k_range[which.min(aic_store)],
            "bic"        = k_range[which.min(bic_store)]
          )
        }

        preds <- as.integer(stats::cutree(hfit, k = k_best))
        wss <- vapply(seq_len(k_best), function(c_id) .ml_ss(mat[preds == c_id, , drop = FALSE]), numeric(1L))
        silh <- .ml_safe_silhouette(preds, d_euc)
        tss <- .ml_tss(d_euc)
        bss <- tss - sum(wss)

        # Soft memberships from normalized average proximity to cluster members
        soft_m <- matrix(0, nrow = n, ncol = k_best)
        for (c_id in seq_len(k_best)) {
          members <- which(preds == c_id)
          if (length(members) > 0L) {
            soft_m[, c_id] <- rowMeans(prox[, members, drop = FALSE])
          }
        }
        r_tot <- rowSums(soft_m)
        r_tot[r_tot == 0] <- 1
        soft_m <- soft_m / r_tot

        imp <- fit$importance
        imp_vals <- as.numeric(imp[, 1L])
        imp_names <- rownames(imp)
        ord <- order(imp_vals, decreasing = TRUE)
        vi_df <- data.frame(
          safe_var = imp_names[ord],
          gini     = imp_vals[ord],
          stringsAsFactors = FALSE
        )

        list(
          error            = NULL,
          pred_values      = preds,
          clusters         = as.integer(k_best),
          n                = as.integer(n),
          size             = as.integer(tabulate(preds, nbins = k_best)),
          wss              = wss,
          tss              = tss,
          bss              = bss,
          aic              = sum(wss) + 2 * m * k_best,
          bic              = sum(wss) + log(n) * m * k_best,
          silh_score       = silh$avg.width,
          silh_scores      = silh$clus.avg.widths,
          soft_memberships = soft_m,
          var_imp          = vi_df,
          k_range          = k_range,
          silh_store       = silh_store,
          wss_store        = wss_store,
          aic_store        = aic_store,
          bic_store        = bic_store
        )
      })
    })
  }

#' Random Forest Clustering analysis.
#' @export
mlClusteringRandomForest <- jaspNg::jasp_analysis(
  "mlClusteringRandomForest",
  options = mlClusteringRandomForestOptions,
  input_mode = "single"
) %jasp% function(data, opts) {
  report <- jaspNg::jasp_report()
  preds <- unique(.ml_nonempty_str(opts$predictors))
  if (length(preds) < 2L) {
    return(.ml_clust_empty_summary(report, "Random Forest Clustering"))
  }
  sub_view <- data$select(preds)
  prep <- .ml_prepare_clustering_data(sub_view, preds, scale_vars = opts$scale_variables)
  if (!isTRUE(prep$ready)) {
    report$callout(id = "validation_error", content = prep$error, level = "error", title = "Random Forest Clustering")
    return(report)
  }

  res <- .ml_clust_rf_step(
    data_view          = sub_view,
    predictor_cols     = preds,
    scale_vars         = opts$scale_variables,
    set_seed           = opts$set_seed,
    seed               = opts$seed,
    n_trees            = opts$number_of_trees,
    model_optimization = opts$model_optimization,
    manual_k           = opts$manual_number_of_clusters,
    opt_method         = opts$model_optimization_method,
    max_k              = opts$max_number_of_clusters
  )
  if (!is.null(res$error)) {
    report$callout(id = "analysis_error", content = res$error, level = "error", title = "Random Forest Clustering")
    return(report)
  }

  .ml_clust_emit_common_outputs(
    report = report, data = data, opts = opts, res = res, prep = prep,
    title = "Random Forest Clustering", type = "randomForest",
    has_centroids = FALSE, has_soft_memberships = TRUE
  )

  # Feature Importance (Mean decrease in Gini Index)
  if (isTRUE(opts$feature_importance_table) && !is.null(res$var_imp) && nrow(res$var_imp) > 0L) {
    vi <- res$var_imp
    vi_rows <- lapply(seq_len(nrow(vi)), function(i) {
      list(
        variable = unname(prep$safe_to_display[[vi$safe_var[i]]] %||% vi$safe_var[i]),
        measure  = as.numeric(vi$gini[i])
      )
    })
    report$table(
      id = "feature_importance",
      title = "Feature Importance",
      columns = list(
        jaspNg::jasp_col("variable", "", "string"),
        jaspNg::jasp_col("measure", "Mean decrease in Gini Index", "number")
      ),
      rows = vi_rows
    )
  }

  report
}
