# Theme-free Vega-Lite v6 plot builders for `jaspMachineLearningNg`
# powered by upgraded Phase 1 `jaspGraphsNg` primitives:
#   jg_curve_with_bands(), jg_node_edge_graph(), jg_roc_curve(),
#   jg_heatmap(), jg_discrete_color_scale(), vl_scale().
# Zero ggplot2/ggparty/ggdendro/ggnetwork/ggrepel/ggridges, zero jasp_zoom.

# ── 1. Data Split Horizontal Bar Plot ─────────────────────────────────────────

.ml_plot_data_split <- function(n_train, n_valid = NULL, n_test,
                                is_cv = FALSE,
                                width = 560L, height = 110L) {
  if (!is.null(n_valid) && n_valid > 0L && !isTRUE(is_cv)) {
    counts <- c(as.integer(n_train), as.integer(n_valid), as.integer(n_test))
    splits <- c("Train", "Validation", "Test")
  } else if (isTRUE(is_cv)) {
    counts <- c(as.integer(n_train), as.integer(n_test))
    splits <- c("Train & Validation (CV)", "Test")
  } else {
    counts <- c(as.integer(n_train), as.integer(n_test))
    splits <- c("Train", "Test")
  }
  total <- sum(counts)
  x2 <- cumsum(counts)
  x1 <- c(0, x2[-length(x2)])
  df <- data.frame(
    row   = rep("Split", length(counts)),
    split = splits,
    x1    = as.numeric(x1),
    x2    = as.numeric(x2),
    xm    = as.numeric((x1 + x2) / 2),
    count = as.integer(counts),
    label = sprintf("%s: %d", splits, counts),
    stringsAsFactors = FALSE
  )
  c_scale <- jaspGraphsNg::jg_discrete_color_scale(splits)
  x_enc <- jaspGraphsNg::vl_q("x1", title = sprintf("Observations (Total = %d)", total),
                              scale = jaspGraphsNg::vl_scale(domain = c(0, total)))
  y_enc <- jaspGraphsNg::vl_n("row", title = NULL, axis = NULL)
  c_enc <- jaspGraphsNg::vl_n("split", title = "Data Split", scale = c_scale,
                              legend = jaspGraphsNg::vl_legend(title = "Data Split", orient = "top"))

  bar_layer <- jaspGraphsNg::vl_chart(df) |>
    jaspGraphsNg::vl_mark_bar(height = 36L, clip = TRUE) |>
    jaspGraphsNg::vl_encode(
      x = x_enc, x2 = jaspGraphsNg::vl_field("x2"), y = y_enc, color = c_enc,
      tooltip = list(
        jaspGraphsNg::vl_tooltip("split:N", title = "Partition"),
        jaspGraphsNg::vl_tooltip("count:Q", title = "Observations")
      )
    )
  txt_layer <- jaspGraphsNg::vl_chart(df) |>
    jaspGraphsNg::vl_mark_text(dy = -26L, fontSize = 11L, clip = TRUE) |>
    jaspGraphsNg::vl_encode(
      x    = jaspGraphsNg::vl_q("xm", title = sprintf("Observations (Total = %d)", total)),
      y    = y_enc,
      text = jaspGraphsNg::vl_text("label")
    )

  jaspGraphsNg::vl_layer(list(bar_layer, txt_layer)) |>
    jaspGraphsNg::vl_resolve_scale(color = "shared") |>
    jaspGraphsNg::vl_resolve_legend(color = "shared") |>
    jaspGraphsNg::vl_properties(width = as.integer(width), height = as.integer(height))
}

# ── 2. Observed vs Predicted Test Values Scatter Plot ─────────────────────────

.ml_plot_predicted_performance <- function(obs, pred, row_ids = NULL,
                                           width = 420L, height = 320L) {
  obs <- as.numeric(obs); pred <- as.numeric(pred)
  ok <- is.finite(obs) & is.finite(pred)
  obs <- obs[ok]; pred <- pred[ok]
  df <- data.frame(obs = obs, pred = pred, stringsAsFactors = FALSE)
  if (!is.null(row_ids) && length(row_ids) == length(ok)) {
    df$`_row_id` <- as.integer(row_ids[ok])
  }
  rng <- range(c(obs, pred), finite = TRUE)
  if (!all(is.finite(rng)) || rng[1L] == rng[2L]) rng <- c(rng[1L] - 1, rng[2L] + 1)
  dom <- range(jaspGraphsNg::jg_pretty_breaks(rng[1L], rng[2L], n = 5L))

  x_enc <- jaspGraphsNg::vl_q("obs", title = "Observed Test Values", scale = jaspGraphsNg::vl_scale(domain = dom))
  y_enc <- jaspGraphsNg::vl_q("pred", title = "Predicted Test Values", scale = jaspGraphsNg::vl_scale(domain = dom))

  line_layer <- jaspGraphsNg::vl_chart(data.frame(obs = dom, pred = dom)) |>
    jaspGraphsNg::vl_mark_line(strokeDash = c(5, 4), strokeWidth = 1.6, opacity = 0.75, clip = TRUE) |>
    jaspGraphsNg::vl_encode(x = x_enc, y = y_enc)
  pts_layer <- jaspGraphsNg::vl_chart(df) |>
    jaspGraphsNg::vl_mark_point(filled = TRUE, size = 48L, opacity = 0.78, clip = TRUE) |>
    jaspGraphsNg::vl_encode(
      x = x_enc, y = y_enc,
      tooltip = list(
        jaspGraphsNg::vl_tooltip("obs:Q",  title = "Observed",  format = ".3f"),
        jaspGraphsNg::vl_tooltip("pred:Q", title = "Predicted", format = ".3f")
      )
    )

  jaspGraphsNg::vl_layer(list(line_layer, pts_layer)) |>
    jaspGraphsNg::vl_properties(width = as.integer(width), height = as.integer(height))
}

# ── 3. Multi-Series Optimization / Curve Plot (via jg_curve_with_bands) ───────

.ml_plot_optim_curve <- function(x_vals, series_list,
                                 x_label, y_label,
                                 opt_x = NULL, opt_y = NULL,
                                 opt_label = "Optimal",
                                 series_title = "Set",
                                 show_legend = TRUE,
                                 zero_rule = FALSE,
                                 ribbon_df = NULL,
                                 width = 440L, height = 320L) {
  s_names <- names(series_list)
  parts <- lapply(seq_along(series_list), function(i) {
    yv <- as.numeric(series_list[[i]])
    xv <- if (length(x_vals) == length(yv)) as.numeric(x_vals) else seq_along(yv)
    ok <- is.finite(xv) & is.finite(yv)
    if (!any(ok)) return(NULL)
    data.frame(x = xv[ok], y = yv[ok], series = rep(s_names[i], sum(ok)), stringsAsFactors = FALSE)
  })
  df <- do.call(rbind, Filter(Negate(is.null), parts))
  dom_series <- unique(df$series)
  multi <- length(dom_series) > 1L

  ci_lo <- NULL; ci_hi <- NULL
  if (!is.null(ribbon_df) && nrow(ribbon_df) > 0L) {
    key_df <- paste(df$series, df$x, sep = "\x1f")
    key_rb <- paste(ribbon_df$series, ribbon_df$x, sep = "\x1f")
    mi <- match(key_df, key_rb)
    df$ymin <- ifelse(!is.na(mi), as.numeric(ribbon_df$ymin[mi]), NA_real_)
    df$ymax <- ifelse(!is.na(mi), as.numeric(ribbon_df$ymax[mi]), NA_real_)
    if (any(is.finite(df$ymin) & is.finite(df$ymax))) {
      ci_lo <- "ymin"; ci_hi <- "ymax"
    }
  }

  pts_df <- NULL
  if (!is.null(opt_x) && !is.null(opt_y) && is.finite(opt_x) && is.finite(opt_y)) {
    pts_df <- data.frame(x = as.numeric(opt_x), y = as.numeric(opt_y), label = as.character(opt_label), stringsAsFactors = FALSE)
  } else if (length(unique(df$x)) <= 5L) {
    pts_df <- df[, intersect(c("x", "y", if (multi) "series"), names(df)), drop = FALSE]
  }

  jaspGraphsNg::jg_curve_with_bands(
    df          = df,
    x           = "x",
    y           = "y",
    group       = if (multi) "series" else NULL,
    ci_lower    = ci_lo,
    ci_upper    = ci_hi,
    hlines      = if (isTRUE(zero_rule)) 0 else NULL,
    points_df   = pts_df,
    x_label     = x_label,
    y_label     = y_label,
    group_label = series_title,
    group_order = if (multi) dom_series else NULL,
    width       = width,
    height      = height
  )
}

# ── 4. Boosting OOB Improvement Plot (with LOESS smooth) ──────────────────────

.ml_plot_boosting_oob <- function(trees, oob_improve, y_label, width = 440L, height = 320L) {
  trees <- as.numeric(trees)
  oob <- as.numeric(oob_improve)
  series_list <- list("Training OOB" = oob)
  if (length(trees) >= 5L) {
    sm <- tryCatch({
      fit <- stats::loess(y ~ x, data = data.frame(x = trees, y = oob))
      as.numeric(stats::predict(fit, newdata = data.frame(x = trees)))
    }, error = function(e) NULL)
    if (!is.null(sm) && all(is.finite(sm))) series_list[["Smoothed trend"]] <- sm
  }
  .ml_plot_optim_curve(
    x_vals = trees, series_list = series_list,
    x_label = "Number of Trees", y_label = y_label,
    series_title = "Series", show_legend = TRUE, zero_rule = TRUE,
    width = width, height = height
  )
}

# ── 5. Horizontal Variable Importance / Relative Influence Bar Plot ───────────

.ml_plot_importance_bars <- function(variables, scores, x_label,
                                     width = 450L, height = NULL) {
  variables <- as.character(variables); scores <- as.numeric(scores)
  ok <- is.finite(scores)
  ord <- order(scores[ok], decreasing = TRUE)
  variables <- variables[ok][ord]
  scores <- scores[ok][ord]
  df <- data.frame(variable = variables, score = scores, stringsAsFactors = FALSE)
  h <- height %||% max(220L, min(560L, 42L * length(variables) + 60L))

  jaspGraphsNg::vl_chart(df) |>
    jaspGraphsNg::vl_mark_bar(clip = TRUE) |>
    jaspGraphsNg::vl_encode(
      y = jaspGraphsNg::vl_n("variable", title = NULL, sort = I(variables)),
      x = jaspGraphsNg::vl_q("score", title = x_label),
      tooltip = list(
        jaspGraphsNg::vl_tooltip("variable:N", title = "Feature"),
        jaspGraphsNg::vl_tooltip("score:Q", title = x_label, format = ".3f")
      )
    ) |>
    jaspGraphsNg::vl_properties(width = as.integer(width), height = as.integer(h))
}

# ── 6. Single-Curve Function Plot (via jg_curve_with_bands) ───────────────────

.ml_plot_function_curve <- function(x_vals, y_vals, x_label, y_label,
                                    x_domain = NULL, y_domain = NULL,
                                    width = 420L, height = 300L) {
  df <- data.frame(x = as.numeric(x_vals), y = as.numeric(y_vals))
  jaspGraphsNg::jg_curve_with_bands(
    df      = df, x = "x", y = "y",
    x_label = x_label, y_label = y_label,
    x_scale = if (!is.null(x_domain)) jaspGraphsNg::vl_scale(domain = as.numeric(x_domain)) else NULL,
    y_scale = if (!is.null(y_domain)) jaspGraphsNg::vl_scale(domain = as.numeric(y_domain)) else NULL,
    width   = width, height = height
  )
}

# ── 7. Regularized Variable Trace & Lambda Evaluation (via jg_curve_with_bands)

.ml_plot_regularized_trace <- function(lambda_vec, beta_mat, feature_labels,
                                       show_legend = TRUE,
                                       width = 500L, height = 320L) {
  df <- data.frame(
    lambda   = rep(as.numeric(lambda_vec), each = nrow(beta_mat)),
    coef     = as.numeric(beta_mat),
    variable = rep(as.character(feature_labels), times = ncol(beta_mat)),
    stringsAsFactors = FALSE
  )
  chart <- jaspGraphsNg::jg_curve_with_bands(
    df          = df,
    x           = "lambda",
    y           = "coef",
    group       = "variable",
    x_label     = "\u03BB",
    y_label     = "Coefficients",
    group_label = "Feature",
    group_order = as.character(feature_labels),
    width       = width,
    height      = height
  )
  if (!isTRUE(show_legend)) {
    s <- unclass(chart)
    if (is.list(s$encoding$color)) s$encoding$color["legend"] <- list(NULL)
    chart <- structure(s, class = "jasp_vl_spec")
  }
  chart
}

.ml_plot_regularized_lambda <- function(cv_df, lambda_min, lambda_1se,
                                        show_legend = TRUE,
                                        width = 500L, height = 320L) {
  df <- data.frame(
    lambda = as.numeric(cv_df$lambda),
    mse    = as.numeric(cv_df$MSE),
    ymin   = as.numeric(cv_df$MSE - cv_df$sd),
    ymax   = as.numeric(cv_df$MSE + cv_df$sd),
    stringsAsFactors = FALSE
  )
  vlines_df <- data.frame(
    x     = c(as.numeric(lambda_min), as.numeric(lambda_1se)),
    label = if (isTRUE(show_legend)) c("Min. CV MSE", "\u03BB 1 SE") else c("", ""),
    stringsAsFactors = FALSE
  )
  jaspGraphsNg::jg_curve_with_bands(
    df       = df,
    x        = "lambda",
    y        = "mse",
    ci_lower = "ymin",
    ci_upper = "ymax",
    vlines   = vlines_df,
    x_label  = "\u03BB",
    y_label  = "Cross-Validated MSE",
    width    = width,
    height   = height
  )
}

# ── 8. Decision Tree Node-Edge Diagram (via jg_node_edge_graph) ──────────────

.ml_extract_rpart_layout <- function(fit, safe_to_display, purpose = "regression") {
  fr <- fit$frame
  if (is.null(fr) || nrow(fr) < 2L) return(NULL)
  node_ids <- as.integer(rownames(fr))
  depth <- floor(log2(node_ids))
  max_depth <- max(depth)

  is_leaf <- as.character(fr$var) == "<leaf>"
  leaf_counter <- 0L
  x_pos <- stats::setNames(rep(NA_real_, length(node_ids)), as.character(node_ids))

  compute_x <- function(nid) {
    key <- as.character(nid)
    idx <- match(nid, node_ids)
    if (is.na(idx)) return(NA_real_)
    if (is_leaf[idx]) {
      leaf_counter <<- leaf_counter + 1L
      x_pos[[key]] <<- as.numeric(leaf_counter)
      return(x_pos[[key]])
    }
    x_pos[[key]] <<- mean(c(compute_x(2L * nid), compute_x(2L * nid + 1L)), na.rm = TRUE)
    x_pos[[key]]
  }
  compute_x(1L)

  raw_labs <- tryCatch(stats::labels(fit, minlength = 0L), error = function(e) rep("", nrow(fr)))
  decoded_labs <- jaspNg::jasp_decode_aliases(as.character(raw_labs), alias_map = safe_to_display)
  trim_rule <- function(txt) {
    if (is.na(txt) || !nzchar(txt)) return("")
    if (nchar(txt) > 26L) paste0(substr(txt, 1L, 23L), "...") else txt
  }

  ylevels <- attr(fit, "ylevels")
  node_labels <- vapply(seq_len(nrow(fr)), function(i) {
    if (is_leaf[i]) {
      pred_lbl <- if (identical(purpose, "classification") && !is.null(ylevels)) {
        as.character(ylevels[as.integer(fr$yval[i])])
      } else {
        format(signif(as.numeric(fr$yval[i]), 3L))
      }
      sprintf("%s (n=%d)", pred_lbl, as.integer(fr$n[i]))
    } else {
      sv <- as.character(fr$var[i])
      sprintf("%s (n=%d)", unname(safe_to_display[[sv]] %||% sv), as.integer(fr$n[i]))
    }
  }, character(1L), USE.NAMES = FALSE)

  nodes_df <- data.frame(
    id     = as.character(node_ids),
    x      = unname(x_pos[as.character(node_ids)]),
    y      = as.numeric(max_depth - depth),
    label  = node_labels,
    type   = factor(ifelse(is_leaf, "Leaf", "Split"), levels = c("Split", "Leaf")),
    n      = as.integer(fr$n),
    stringsAsFactors = FALSE
  )

  child_idx <- which(node_ids != 1L)
  parent_ids <- node_ids[child_idx] %/% 2L
  keep <- parent_ids %in% node_ids
  child_idx <- child_idx[keep]
  parent_ids <- parent_ids[keep]
  edges_df <- if (length(child_idx) > 0L) {
    data.frame(
      from = as.character(parent_ids),
      to   = as.character(node_ids[child_idx]),
      rule = vapply(decoded_labs[child_idx], trim_rule, character(1L), USE.NAMES = FALSE),
      stringsAsFactors = FALSE
    )
  } else {
    data.frame(from = character(0), to = character(0), rule = character(0), stringsAsFactors = FALSE)
  }
  list(nodes = nodes_df, edges = edges_df, max_depth = max_depth, n_leaves = leaf_counter)
}

.ml_plot_decision_tree <- function(fit, safe_to_display, purpose = "regression",
                                   width = 600L, height = 420L) {
  lay <- .ml_extract_rpart_layout(fit, safe_to_display, purpose = purpose)
  if (is.null(lay) || nrow(lay$nodes) < 2L) return(NULL)
  x_pad <- max(0.6, 0.12 * lay$n_leaves)
  jaspGraphsNg::jg_node_edge_graph(
    nodes_df   = lay$nodes,
    edges_df   = lay$edges,
    directed   = FALSE,
    node_label = "label",
    node_group = "type",
    edge_label = if (nrow(lay$edges) <= 30L) "rule" else NULL,
    x_domain   = c(min(lay$nodes$x) - x_pad, max(lay$nodes$x) + x_pad),
    y_domain   = c(-0.5, lay$max_depth + 0.5),
    width      = width,
    height     = height
  )
}

# ── 9. Neural Network Structure Diagram (via jg_node_edge_graph) ──────────────

.ml_plot_neural_network <- function(weights_df, input_labels, structure, output_labels,
                                    width = 600L, height = 440L) {
  L <- length(structure)
  add_layer <- function(ids, labels, layer_idx, layer_type) {
    k <- length(ids)
    data.frame(
      id    = as.character(ids),
      label = as.character(labels),
      x     = rep(as.numeric(layer_idx), k),
      y     = as.numeric(if (k == 1L) 0.5 else seq(0.85, 0.15, length.out = k)),
      Layer = rep(layer_type, k),
      stringsAsFactors = FALSE
    )
  }

  node_rows <- c(
    list(add_layer(input_labels, input_labels, 0, "Input")),
    lapply(seq_len(L), function(li) {
      add_layer(sprintf("H%d_%d", li, seq_len(structure[li])),
                sprintf("L%d.%d", li, seq_len(structure[li])), li, "Hidden")
    }),
    list(
      add_layer(output_labels, output_labels, L + 1, "Output"),
      data.frame(
        id    = sprintf("Bias_%d", seq_len(L + 1L)),
        label = rep("Bias", L + 1L),
        x     = seq(0.5, L + 0.5, by = 1),
        y     = rep(1.02, L + 1L),
        Layer = rep("Bias", L + 1L),
        stringsAsFactors = FALSE
      )
    )
  )
  nodes_df <- do.call(rbind, node_rows)
  nodes_df$Layer <- factor(nodes_df$Layer, levels = c("Input", "Hidden", "Output", "Bias"))

  edges_df <- if (!is.null(weights_df) && nrow(weights_df) > 0L) {
    ok <- is.finite(weights_df$weight)
    data.frame(
      from   = as.character(weights_df$from_key[ok]),
      to     = as.character(weights_df$to_key[ok]),
      weight = as.numeric(weights_df$weight[ok]),
      stringsAsFactors = FALSE
    )
  } else {
    data.frame(from = character(0), to = character(0), weight = numeric(0), stringsAsFactors = FALSE)
  }

  jaspGraphsNg::jg_node_edge_graph(
    nodes_df    = nodes_df,
    edges_df    = edges_df,
    directed    = TRUE,
    node_label  = "label",
    node_group  = "Layer",
    edge_weight = if (nrow(edges_df) > 0L) "weight" else NULL,
    edge_sign   = nrow(edges_df) > 0L,
    x_domain    = c(-0.4, L + 1.45),
    y_domain    = c(0.0, 1.15),
    width       = width,
    height      = height
  )
}

# ── 10. Clustering Elbow Plot (WSS, AIC, BIC + optimal K) ─────────────────────

.ml_plot_elbow <- function(k_range, wss_store, aic_store, bic_store,
                           opt_k, opt_method = "bic",
                           width = 440L, height = 320L) {
  opt_y <- switch(opt_method,
    "aic" = aic_store[match(opt_k, k_range)],
    "bic" = bic_store[match(opt_k, k_range)],
    NULL
  )
  opt_lbl <- switch(opt_method, "aic" = "Lowest AIC", "bic" = "Lowest BIC", "Optimal K")
  .ml_plot_optim_curve(
    x_vals       = k_range,
    series_list  = list(WSS = wss_store, AIC = aic_store, BIC = bic_store),
    x_label      = "Number of Clusters",
    y_label      = "Criterion Value",
    opt_x        = if (!is.null(opt_y) && is.finite(opt_y)) opt_k else NULL,
    opt_y        = opt_y,
    opt_label    = opt_lbl,
    series_title = "Criterion",
    show_legend  = TRUE,
    width        = width,
    height       = height
  )
}

# ── 11. Density-Based Clustering k-Distance Plot ──────────────────────────────

.ml_plot_k_distance <- function(knn_dist_sorted, min_core_points, eps_val,
                                y_knee = NULL, width = 440L, height = 300L) {
  dists <- as.numeric(knn_dist_sorted)
  df <- data.frame(
    pt_order = seq_along(dists),
    x        = as.numeric(seq_along(dists)),
    y        = dists,
    stringsAsFactors = FALSE
  )
  y_title <- sprintf("%d-Nearest Neighbors Distance", as.integer(min_core_points))

  ref_labels <- sprintf("Selected epsilon (%.2f)", as.numeric(eps_val))
  ref_vals   <- as.numeric(eps_val)
  if (!is.null(y_knee) && is.finite(y_knee)) {
    ref_labels <- c(sprintf("Maximum curvature (%.2f)", as.numeric(y_knee)), ref_labels)
    ref_vals   <- c(as.numeric(y_knee), ref_vals)
  }
  ref_df <- data.frame(
    value     = ref_vals,
    reference = ref_labels,
    stringsAsFactors = FALSE
  )

  y_max <- max(c(dists, ref_vals), na.rm = TRUE)
  if (!is.finite(y_max) || y_max <= 0) y_max <- 1
  y_brks <- jaspGraphsNg::jg_pretty_breaks(0, y_max, n = 5L)
  y_dom <- c(min(0, min(y_brks)), max(y_max, max(y_brks)))
  y_scale <- jaspGraphsNg::vl_scale(domain = y_dom)

  curve_layer <- jaspGraphsNg::vl_chart(df) |>
    jaspGraphsNg::vl_mark_line(strokeWidth = 2.0, clip = TRUE) |>
    jaspGraphsNg::vl_encode(
      x     = jaspGraphsNg::vl_q("x", title = "Points Sorted by Distance"),
      y     = jaspGraphsNg::vl_q("y", title = y_title, scale = y_scale),
      order = jaspGraphsNg::vl_q("pt_order"),
      tooltip = list(
        jaspGraphsNg::vl_tooltip("x:Q", title = "Sorted Point", format = "d"),
        jaspGraphsNg::vl_tooltip("y:Q", title = "k-NN Distance", format = ".4f")
      )
    )

  c_scale <- jaspGraphsNg::jg_discrete_color_scale(ref_labels)
  rules_layer <- jaspGraphsNg::vl_chart(ref_df) |>
    jaspGraphsNg::vl_mark_rule(strokeDash = c(5, 4), strokeWidth = 1.5, clip = TRUE) |>
    jaspGraphsNg::vl_encode(
      y     = jaspGraphsNg::vl_q("value", title = y_title, scale = y_scale),
      color = jaspGraphsNg::vl_n(
        "reference",
        title  = "Reference",
        sort   = I(ref_labels),
        scale  = c_scale,
        legend = jaspGraphsNg::vl_legend(title = "Reference", labelLimit = 240L)
      ),
      tooltip = list(
        jaspGraphsNg::vl_tooltip("reference:N", title = "Reference"),
        jaspGraphsNg::vl_tooltip("value:Q", title = "Value", format = ".4f")
      )
    )

  jaspGraphsNg::vl_layer(list(curve_layer, rules_layer)) |>
    jaspGraphsNg::vl_resolve_scale(color = "shared") |>
    jaspGraphsNg::vl_resolve_legend(color = "shared") |>
    jaspGraphsNg::vl_properties(width = as.integer(width), height = as.integer(height))
}

# ── 12. t-SNE 2D Cluster Scatter Plot ─────────────────────────────────────────

.ml_plot_tsne <- function(coords, clusters, row_ids = NULL,
                          show_legend = TRUE, show_labels = FALSE,
                          width = 460L, height = 340L) {
  cl_chr <- as.character(clusters)
  cl_dom <- unique(cl_chr)
  df <- data.frame(
    x       = as.numeric(coords[, 1L]),
    y       = as.numeric(coords[, 2L]),
    cluster = cl_chr,
    label   = if (!is.null(row_ids)) as.character(row_ids) else as.character(seq_len(nrow(coords))),
    stringsAsFactors = FALSE
  )
  if (!is.null(row_ids) && length(row_ids) == nrow(df)) df$`_row_id` <- as.integer(row_ids)

  c_scale <- jaspGraphsNg::jg_discrete_color_scale(cl_dom)
  leg <- if (isTRUE(show_legend)) jaspGraphsNg::vl_legend(title = "Cluster") else NULL
  x_enc <- jaspGraphsNg::vl_q("x", title = "t-SNE Dimension 1", scale = jaspGraphsNg::vl_scale(zero = FALSE))
  y_enc <- jaspGraphsNg::vl_q("y", title = "t-SNE Dimension 2", scale = jaspGraphsNg::vl_scale(zero = FALSE))
  c_enc <- jaspGraphsNg::vl_n("cluster", title = "Cluster", scale = c_scale, legend = leg)

  pts_layer <- jaspGraphsNg::vl_chart(df) |>
    jaspGraphsNg::vl_mark_point(filled = TRUE, size = 56L, opacity = 0.82, clip = TRUE) |>
    jaspGraphsNg::vl_encode(
      x = x_enc, y = y_enc, color = c_enc,
      tooltip = list(
        jaspGraphsNg::vl_tooltip("cluster:N", title = "Cluster"),
        jaspGraphsNg::vl_tooltip("label:N", title = "Case"),
        jaspGraphsNg::vl_tooltip("x:Q", title = "Dim 1", format = ".3f"),
        jaspGraphsNg::vl_tooltip("y:Q", title = "Dim 2", format = ".3f")
      )
    )

  if (!isTRUE(show_labels)) {
    return(jaspGraphsNg::vl_properties(pts_layer, width = as.integer(width), height = as.integer(height)))
  }
  txt_layer <- jaspGraphsNg::vl_chart(df) |>
    jaspGraphsNg::vl_mark_text(dx = 7L, dy = -5L, fontSize = 9L, clip = TRUE) |>
    jaspGraphsNg::vl_encode(x = x_enc, y = y_enc, text = jaspGraphsNg::vl_text("label"))
  chart <- jaspGraphsNg::vl_layer(list(pts_layer, txt_layer))
  if (isTRUE(show_legend)) {
    chart <- chart |> jaspGraphsNg::vl_resolve_scale(color = "shared") |> jaspGraphsNg::vl_resolve_legend(color = "shared")
  }
  jaspGraphsNg::vl_properties(chart, width = as.integer(width), height = as.integer(height))
}

# ── 13. Cluster Matrix Plot (Pairwise Scatter + Optional Gaussian Ellipses) ───

.ml_build_ellipse_df <- function(mu_pair, sigma_2x2, cluster_lbl, n_pts = 80L) {
  eig <- tryCatch(eigen(sigma_2x2, symmetric = TRUE), error = function(e) NULL)
  if (is.null(eig) || any(!is.finite(eig$values))) return(NULL)
  theta <- seq(0, 2 * pi, length.out = n_pts)
  pts <- eig$vectors %*% (sqrt(pmax(eig$values, 1e-8)) * rbind(cos(theta), sin(theta)))
  data.frame(
    x       = as.numeric(pts[1L, ] + mu_pair[1L]),
    y       = as.numeric(pts[2L, ] + mu_pair[2L]),
    cluster = rep(as.character(cluster_lbl), n_pts),
    ord     = seq_len(n_pts),
    stringsAsFactors = FALSE
  )
}

.ml_plot_cluster_matrix <- function(mat, feature_labels, clusters,
                                    ellipses_params = NULL, max_vars = 6L) {
  p <- min(ncol(mat), as.integer(max_vars))
  if (p < 2L) return(NULL)
  cl_chr <- as.character(clusters)
  c_enc <- jaspGraphsNg::vl_n(
    "cluster", title = "Cluster",
    scale = jaspGraphsNg::jg_discrete_color_scale(unique(cl_chr)),
    legend = jaspGraphsNg::vl_legend(title = "Cluster")
  )
  cell_size <- if (p == 2L) 320L else max(150L, min(220L, as.integer(580L / (p - 1L))))
  row_charts <- list()

  for (r in 2:p) {
    col_charts <- list()
    for (c_idx in 1:(r - 1L)) {
      df <- data.frame(x = as.numeric(mat[, c_idx]), y = as.numeric(mat[, r]), cluster = cl_chr, stringsAsFactors = FALSE)
      x_enc <- jaspGraphsNg::vl_q("x", title = if (r == p) feature_labels[c_idx] else NULL, scale = jaspGraphsNg::vl_scale(zero = FALSE))
      y_enc <- jaspGraphsNg::vl_q("y", title = if (c_idx == 1L) feature_labels[r] else NULL, scale = jaspGraphsNg::vl_scale(zero = FALSE))
      pts <- jaspGraphsNg::vl_chart(df) |>
        jaspGraphsNg::vl_mark_point(filled = TRUE, size = 34L, opacity = 0.78, clip = TRUE) |>
        jaspGraphsNg::vl_encode(
          x = x_enc, y = y_enc, color = c_enc,
          tooltip = list(
            jaspGraphsNg::vl_tooltip("cluster:N", title = "Cluster"),
            jaspGraphsNg::vl_tooltip("x:Q", title = feature_labels[c_idx], format = ".3f"),
            jaspGraphsNg::vl_tooltip("y:Q", title = feature_labels[r], format = ".3f")
          )
        )
      if (!is.null(ellipses_params) && !is.null(ellipses_params$mean) && !is.null(ellipses_params$sigma)) {
        ell_parts <- Filter(Negate(is.null), lapply(seq_len(ncol(ellipses_params$mean)), function(ci) {
          .ml_build_ellipse_df(
            ellipses_params$mean[c(c_idx, r), ci],
            ellipses_params$sigma[c(c_idx, r), c(c_idx, r), ci, drop = FALSE][, , 1L],
            as.character(ci)
          )
        }))
        if (length(ell_parts) > 0L) {
          ell_layer <- jaspGraphsNg::vl_chart(do.call(rbind, ell_parts)) |>
            jaspGraphsNg::vl_mark_line(strokeWidth = 1.6, clip = TRUE) |>
            jaspGraphsNg::vl_encode(x = x_enc, y = y_enc, color = c_enc, order = jaspGraphsNg::vl_q("ord"))
          pts <- jaspGraphsNg::vl_layer(list(pts, ell_layer)) |>
            jaspGraphsNg::vl_resolve_scale(color = "shared") |>
            jaspGraphsNg::vl_resolve_legend(color = "shared")
        }
      }
      col_charts[[length(col_charts) + 1L]] <- jaspGraphsNg::vl_properties(pts, width = cell_size, height = cell_size)
    }
    row_charts[[length(row_charts) + 1L]] <- if (length(col_charts) == 1L) col_charts[[1L]] else jaspGraphsNg::vl_hconcat(col_charts, spacing = 12L)
  }
  if (length(row_charts) == 1L) return(row_charts[[1L]])
  jaspGraphsNg::vl_vconcat(row_charts, spacing = 12L) |>
    jaspGraphsNg::vl_resolve_scale(color = "shared") |>
    jaspGraphsNg::vl_resolve_legend(color = "shared")
}

# ── 14. Cluster Means Plots (Single-figure faceted or per-feature) ────────────

.ml_cluster_means_summary_df <- function(mat, feature_labels, clusters) {
  cl_chr <- as.character(clusters)
  cl_dom <- unique(cl_chr)
  rows <- list()
  z90 <- stats::qnorm(0.95)
  for (j in seq_len(ncol(mat))) {
    vals <- as.numeric(mat[, j])
    for (cl in cl_dom) {
      sub <- vals[cl_chr == cl]
      sub <- sub[is.finite(sub)]
      n <- length(sub)
      if (n == 0L) next
      mu <- mean(sub)
      se <- if (n > 1L) stats::sd(sub) / sqrt(n) else 0
      if (!is.finite(se)) se <- 0
      rows[[length(rows) + 1L]] <- data.frame(
        feature = feature_labels[j], cluster = cl,
        mean = mu, lower = mu - z90 * se, upper = mu + z90 * se,
        stringsAsFactors = FALSE
      )
    }
  }
  do.call(rbind, rows)
}

.ml_cluster_means_layers <- function(df, y_title, bar_plot = TRUE, include_feature_tt = FALSE, attach_data = TRUE) {
  cl_dom <- unique(df$cluster)
  x_enc <- jaspGraphsNg::vl_n("cluster", title = "Cluster", sort = I(cl_dom))
  c_enc <- jaspGraphsNg::vl_n(
    "cluster", title = "Cluster",
    scale = jaspGraphsNg::jg_discrete_color_scale(cl_dom),
    legend = jaspGraphsNg::vl_legend(title = "Cluster")
  )
  tt <- c(
    if (isTRUE(include_feature_tt)) list(jaspGraphsNg::vl_tooltip("feature:N", title = "Feature")),
    list(
      jaspGraphsNg::vl_tooltip("cluster:N", title = "Cluster"),
      jaspGraphsNg::vl_tooltip("mean:Q", title = "Mean", format = ".3f"),
      jaspGraphsNg::vl_tooltip("lower:Q", title = "Lower", format = ".3f"),
      jaspGraphsNg::vl_tooltip("upper:Q", title = "Upper", format = ".3f")
    )
  )
  base_ch <- if (isTRUE(attach_data)) jaspGraphsNg::vl_chart(df) else jaspGraphsNg::vl_chart()
  main_mark <- if (isTRUE(bar_plot)) jaspGraphsNg::vl_mark_bar(base_ch, clip = TRUE) else jaspGraphsNg::vl_mark_point(base_ch, filled = TRUE, size = 72L, clip = TRUE)
  main_layer <- main_mark |>
    jaspGraphsNg::vl_encode(x = x_enc, y = jaspGraphsNg::vl_q("mean", title = y_title), color = c_enc, tooltip = tt)
  err_layer <- base_ch |>
    jaspGraphsNg::vl_mark_rule(strokeWidth = 1.6, clip = TRUE) |>
    jaspGraphsNg::vl_encode(x = x_enc, y = jaspGraphsNg::vl_q("lower", title = y_title), y2 = jaspGraphsNg::vl_field("upper"))
  list(main_layer, err_layer)
}

.ml_plot_cluster_means_single <- function(mat, feature_labels, clusters, bar_plot = TRUE) {
  df <- .ml_cluster_means_summary_df(mat, feature_labels, clusters)
  layers <- .ml_cluster_means_layers(df, "Cluster Mean", bar_plot = bar_plot, include_feature_tt = TRUE, attach_data = FALSE)
  panel <- jaspGraphsNg::vl_layer(layers, data = df) |> jaspGraphsNg::vl_properties(width = 180L, height = 220L)
  jaspGraphsNg::vl_facet(
    panel,
    facet   = jaspGraphsNg::vl_n("feature", title = "Feature", sort = I(feature_labels)),
    columns = min(3L, length(unique(df$feature)))
  ) |>
    jaspGraphsNg::vl_resolve_scale(y = "independent", color = "shared") |>
    jaspGraphsNg::vl_resolve_legend(color = "shared")
}

.ml_plot_cluster_means_feature <- function(values, feature_label, clusters,
                                           bar_plot = TRUE, width = 380L, height = 280L) {
  df <- .ml_cluster_means_summary_df(matrix(values, ncol = 1L), feature_label, clusters)
  layers <- .ml_cluster_means_layers(df, feature_label, bar_plot = bar_plot, include_feature_tt = FALSE, attach_data = TRUE)
  jaspGraphsNg::vl_layer(layers) |>
    jaspGraphsNg::vl_resolve_scale(color = "shared") |>
    jaspGraphsNg::vl_resolve_legend(color = "shared") |>
    jaspGraphsNg::vl_properties(width = as.integer(width), height = as.integer(height))
}

# ── 15. Shared Pre-Computed KDE + Cluster Density Plots ───────────────────────

.ml_kde_by_group_df <- function(vals, groups, group_levels = NULL, n_grid = 96L) {
  vals <- as.numeric(vals)
  grp_chr <- as.character(groups)
  grp_dom <- group_levels %||% unique(grp_chr)
  rng <- range(vals, finite = TRUE)
  span <- diff(rng)
  if (!is.finite(span) || span <= 0) span <- 1
  from_x <- rng[1L] - 0.15 * span
  to_x <- rng[2L] + 0.15 * span

  do.call(rbind, lapply(grp_dom, function(g) {
    sub <- vals[grp_chr == g]
    sub <- sub[is.finite(sub)]
    if (length(sub) < 2L || stats::sd(sub) <= 0) {
      mu <- if (length(sub) >= 1L) mean(sub) else mean(vals, na.rm = TRUE)
      xs <- seq(from_x, to_x, length.out = n_grid)
      ys <- stats::dnorm(xs, mean = mu, sd = max(span * 0.05, 1e-3))
    } else {
      d <- stats::density(sub, from = from_x, to = to_x, n = n_grid)
      xs <- d$x; ys <- d$y
    }
    data.frame(group = rep(g, length(xs)), x = as.numeric(xs), density = as.numeric(ys), stringsAsFactors = FALSE)
  }))
}

.ml_cluster_density_df <- function(mat, feature_labels, clusters, n_grid = 96L) {
  cl_dom <- unique(as.character(clusters))
  do.call(rbind, lapply(seq_len(ncol(mat)), function(j) {
    kdf <- .ml_kde_by_group_df(mat[, j], clusters, group_levels = cl_dom, n_grid = n_grid)
    data.frame(feature = rep(feature_labels[j], nrow(kdf)), cluster = kdf$group,
               x = kdf$x, density = kdf$density, stringsAsFactors = FALSE)
  }))
}

.ml_plot_cluster_densities_single <- function(mat, feature_labels, clusters) {
  df <- .ml_cluster_density_df(mat, feature_labels, clusters)
  c_enc <- jaspGraphsNg::vl_n(
    "cluster", title = "Cluster",
    scale = jaspGraphsNg::jg_discrete_color_scale(unique(df$cluster)),
    legend = jaspGraphsNg::vl_legend(title = "Cluster")
  )
  x_enc <- jaspGraphsNg::vl_q("x", title = "Value", scale = jaspGraphsNg::vl_scale(zero = FALSE))
  y_area_enc <- jaspGraphsNg::vl_q("density", title = "Density", stack = FALSE)
  y_enc <- jaspGraphsNg::vl_q("density", title = "Density")

  area_layer <- jaspGraphsNg::vl_chart() |>
    jaspGraphsNg::vl_mark_area(opacity = 0.38, clip = TRUE) |>
    jaspGraphsNg::vl_encode(x = x_enc, y = y_area_enc, color = c_enc)
  line_layer <- jaspGraphsNg::vl_chart() |>
    jaspGraphsNg::vl_mark_line(strokeWidth = 1.5, clip = TRUE) |>
    jaspGraphsNg::vl_encode(
      x = x_enc, y = y_enc, color = c_enc,
      tooltip = list(
        jaspGraphsNg::vl_tooltip("feature:N", title = "Feature"),
        jaspGraphsNg::vl_tooltip("cluster:N", title = "Cluster"),
        jaspGraphsNg::vl_tooltip("x:Q", title = "Value", format = ".3f"),
        jaspGraphsNg::vl_tooltip("density:Q", title = "Density", format = ".3f")
      )
    )

  panel <- jaspGraphsNg::vl_layer(list(area_layer, line_layer), data = df) |>
    jaspGraphsNg::vl_properties(width = 420L, height = 135L)
  jaspGraphsNg::vl_facet(panel, row = jaspGraphsNg::vl_n("feature", title = "Feature", sort = I(feature_labels))) |>
    jaspGraphsNg::vl_resolve_scale(x = "independent", y = "independent", color = "shared") |>
    jaspGraphsNg::vl_resolve_legend(color = "shared")
}

.ml_plot_cluster_density_feature <- function(values, feature_label, clusters,
                                             width = 420L, height = 280L) {
  df <- .ml_cluster_density_df(matrix(values, ncol = 1L), feature_label, clusters)
  c_enc <- jaspGraphsNg::vl_n(
    "cluster", title = "Cluster",
    scale = jaspGraphsNg::jg_discrete_color_scale(unique(df$cluster)),
    legend = jaspGraphsNg::vl_legend(title = "Cluster")
  )
  x_enc <- jaspGraphsNg::vl_q("x", title = feature_label, scale = jaspGraphsNg::vl_scale(zero = FALSE))
  y_area_enc <- jaspGraphsNg::vl_q("density", title = "Density", stack = FALSE)
  y_enc <- jaspGraphsNg::vl_q("density", title = "Density")

  area_layer <- jaspGraphsNg::vl_chart(df) |>
    jaspGraphsNg::vl_mark_area(opacity = 0.4, clip = TRUE) |>
    jaspGraphsNg::vl_encode(x = x_enc, y = y_area_enc, color = c_enc)
  line_layer <- jaspGraphsNg::vl_chart(df) |>
    jaspGraphsNg::vl_mark_line(strokeWidth = 1.6, clip = TRUE) |>
    jaspGraphsNg::vl_encode(
      x = x_enc, y = y_enc, color = c_enc,
      tooltip = list(
        jaspGraphsNg::vl_tooltip("cluster:N", title = "Cluster"),
        jaspGraphsNg::vl_tooltip("x:Q", title = feature_label, format = ".3f"),
        jaspGraphsNg::vl_tooltip("density:Q", title = "Density", format = ".3f")
      )
    )
  jaspGraphsNg::vl_layer(list(area_layer, line_layer)) |>
    jaspGraphsNg::vl_resolve_scale(color = "shared") |>
    jaspGraphsNg::vl_resolve_legend(color = "shared") |>
    jaspGraphsNg::vl_properties(width = as.integer(width), height = as.integer(height))
}

# ── 16. Hierarchical Dendrogram Plot (Orthogonal U-brackets + Height axis) ────

.ml_hclust_segments <- function(hc) {
  n <- length(hc$order)
  if (n < 2L) return(list(segments = data.frame(), leaves = data.frame()))
  leaf_x <- integer(n); leaf_x[hc$order] <- seq_len(n)
  merge_mat <- hc$merge; heights <- as.numeric(hc$height); m <- nrow(merge_mat)
  node_x <- node_h <- numeric(m)
  seg_x1 <- seg_y1 <- seg_x2 <- seg_y2 <- numeric(3L * m)
  k <- 0L
  for (i in seq_len(m)) {
    left <- merge_mat[i, 1L]; right <- merge_mat[i, 2L]
    xl <- if (left < 0L) leaf_x[-left] else node_x[left]
    yl <- if (left < 0L) 0 else node_h[left]
    xr <- if (right < 0L) leaf_x[-right] else node_x[right]
    yr <- if (right < 0L) 0 else node_h[right]
    h <- heights[i]
    k <- k + 1L; seg_x1[k] <- xl; seg_y1[k] <- yl; seg_x2[k] <- xl; seg_y2[k] <- h
    k <- k + 1L; seg_x1[k] <- xr; seg_y1[k] <- yr; seg_x2[k] <- xr; seg_y2[k] <- h
    k <- k + 1L; seg_x1[k] <- xl; seg_y1[k] <- h;  seg_x2[k] <- xr; seg_y2[k] <- h
    node_x[i] <- (xl + xr) / 2; node_h[i] <- h
  }
  leaf_labels <- if (!is.null(hc$labels)) as.character(hc$labels[hc$order]) else as.character(hc$order)
  list(
    segments = data.frame(x1 = seg_x1, y1 = seg_y1, x2 = seg_x2, y2 = seg_y2, stringsAsFactors = FALSE),
    leaves   = data.frame(x = seq_len(n), y = rep(0, n), label = leaf_labels, stringsAsFactors = FALSE)
  )
}

.ml_plot_dendrogram <- function(hc, width = 520L, height = 340L) {
  d <- .ml_hclust_segments(hc)
  if (nrow(d$segments) == 0L) return(NULL)
  n <- nrow(d$leaves)
  x_ax <- jaspGraphsNg::vl_axis(labels = FALSE, ticks = FALSE, grid = FALSE)
  x_sc <- jaspGraphsNg::vl_scale(domain = c(0.5, n + 0.5))

  seg_layer <- jaspGraphsNg::vl_chart(d$segments) |>
    jaspGraphsNg::vl_mark_rule(strokeWidth = 1.4, clip = TRUE) |>
    jaspGraphsNg::vl_encode(
      x  = jaspGraphsNg::vl_q("x1", title = "Observations", axis = x_ax, scale = x_sc),
      y  = jaspGraphsNg::vl_q("y1", title = "Height"),
      x2 = jaspGraphsNg::vl_field("x2"),
      y2 = jaspGraphsNg::vl_field("y2")
    )
  if (n <= 40L) {
    txt_layer <- jaspGraphsNg::vl_chart(d$leaves) |>
      jaspGraphsNg::vl_mark_text(angle = 270L, align = "right", baseline = "middle", dx = -4L, fontSize = 9L, clip = TRUE) |>
      jaspGraphsNg::vl_encode(
        x    = jaspGraphsNg::vl_q("x", title = "Observations", axis = x_ax, scale = x_sc),
        y    = jaspGraphsNg::vl_q("y", title = "Height"),
        text = jaspGraphsNg::vl_text("label")
      )
    return(jaspGraphsNg::vl_layer(list(seg_layer, txt_layer)) |>
      jaspGraphsNg::vl_properties(width = as.integer(width), height = as.integer(height)))
  }
  jaspGraphsNg::vl_properties(seg_layer, width = as.integer(width), height = as.integer(height))
}

# ── 17. Classification ROC Curves (via upgraded jg_roc_curve) ─────────────────

.ml_plot_roc_curves <- function(roc_df, target_label = "Class", auc = NULL,
                                width = 460L, height = 340L) {
  cls_dom <- unique(as.character(roc_df$class_label))
  curves <- stats::setNames(lapply(cls_dom, function(cl) {
    sub <- roc_df[as.character(roc_df$class_label) == cl, , drop = FALSE]
    if ("order" %in% names(sub)) sub <- sub[order(sub$order), , drop = FALSE]
    list(x = as.numeric(sub$fpr), y = as.numeric(sub$tpr))
  }), cls_dom)
  jaspGraphsNg::jg_roc_curve(
    curves   = curves,
    auc      = auc,
    x_label  = "False Positive Rate",
    y_label  = "True Positive Rate",
    diagonal = TRUE,
    width    = width,
    height   = height,
    mode     = "roc"
  )
}

# ── 18. Andrews Curves Plot (Fourier expansion across [-pi, pi]) ──────────────

.ml_plot_andrews_curves <- function(andrews_df, target_label = "Class",
                                    class_levels = NULL,
                                    width = 480L, height = 320L) {
  obs_dom <- unique(as.character(andrews_df$class_label))
  cls_dom <- if (!is.null(class_levels) && length(class_levels) > 0L) {
    unique(c(as.character(class_levels), obs_dom))
  } else {
    obs_dom
  }
  jaspGraphsNg::vl_chart(andrews_df) |>
    jaspGraphsNg::vl_mark_line(strokeWidth = 1.1, opacity = 0.45, clip = TRUE) |>
    jaspGraphsNg::vl_encode(
      x      = jaspGraphsNg::vl_q("t", title = "t", scale = jaspGraphsNg::vl_scale(domain = c(-pi, pi))),
      y      = jaspGraphsNg::vl_q("value", title = "f(t)"),
      color  = jaspGraphsNg::vl_n("class_label", title = target_label,
                                  sort = I(cls_dom),
                                  scale = jaspGraphsNg::jg_discrete_color_scale(cls_dom),
                                  legend = jaspGraphsNg::vl_legend(title = target_label, symbolOpacity = 1)),
      detail = jaspGraphsNg::vl_n("obs_id"),
      order  = jaspGraphsNg::vl_q("t"),
      tooltip = list(
        jaspGraphsNg::vl_tooltip("class_label:N", title = target_label),
        jaspGraphsNg::vl_tooltip("t:Q", format = ".2f"),
        jaspGraphsNg::vl_tooltip("value:Q", format = ".3f")
      )
    ) |>
    jaspGraphsNg::vl_properties(width = as.integer(width), height = as.integer(height))
}

# ── 19. 2D Decision Boundary Grid + Points Plot ───────────────────────────────

.ml_plot_decision_boundary <- function(grid_df, points_df = NULL,
                                       x_label, y_label,
                                       target_label = "Class",
                                       class_levels = NULL,
                                       show_points = TRUE, show_legend = TRUE,
                                       width = 440L, height = 340L) {
  obs_dom <- unique(c(as.character(grid_df$pred_class),
                      if (!is.null(points_df)) as.character(points_df$obs_class) else character(0)))
  cls_dom <- if (!is.null(class_levels) && length(class_levels) > 0L) unique(c(as.character(class_levels), obs_dom)) else obs_dom
  c_scale <- jaspGraphsNg::jg_discrete_color_scale(cls_dom)
  leg <- if (isTRUE(show_legend)) jaspGraphsNg::vl_legend(title = target_label) else NULL

  ux <- sort(unique(as.numeric(grid_df$x)))
  uy <- sort(unique(as.numeric(grid_df$y)))
  dx <- if (length(ux) > 1L) stats::median(diff(ux)) / 2 else 0.5
  dy <- if (length(uy) > 1L) stats::median(diff(uy)) / 2 else 0.5
  rect_df <- data.frame(
    x1 = as.numeric(grid_df$x) - dx, x2 = as.numeric(grid_df$x) + dx,
    y1 = as.numeric(grid_df$y) - dy, y2 = as.numeric(grid_df$y) + dy,
    pred_class = as.character(grid_df$pred_class),
    stringsAsFactors = FALSE
  )
  x_sc <- jaspGraphsNg::vl_scale(domain = range(c(rect_df$x1, rect_df$x2)))
  y_sc <- jaspGraphsNg::vl_scale(domain = range(c(rect_df$y1, rect_df$y2)))

  layers <- list(
    jaspGraphsNg::vl_chart(rect_df) |>
      jaspGraphsNg::vl_mark_rect(opacity = 0.28, clip = TRUE) |>
      jaspGraphsNg::vl_encode(
        x = jaspGraphsNg::vl_q("x1", title = x_label, scale = x_sc), x2 = jaspGraphsNg::vl_field("x2"),
        y = jaspGraphsNg::vl_q("y1", title = y_label, scale = y_sc), y2 = jaspGraphsNg::vl_field("y2"),
        color = jaspGraphsNg::vl_n("pred_class", title = target_label, scale = c_scale, legend = leg)
      )
  )
  if (isTRUE(show_points) && !is.null(points_df) && nrow(points_df) > 0L) {
    layers[[2L]] <- jaspGraphsNg::vl_chart(points_df) |>
      jaspGraphsNg::vl_mark_point(filled = TRUE, size = 54L, opacity = 0.9, clip = TRUE) |>
      jaspGraphsNg::vl_encode(
        x = jaspGraphsNg::vl_q("x", title = x_label, scale = x_sc),
        y = jaspGraphsNg::vl_q("y", title = y_label, scale = y_sc),
        color = jaspGraphsNg::vl_n("obs_class", title = target_label, scale = c_scale, legend = leg),
        tooltip = list(
          jaspGraphsNg::vl_tooltip("obs_class:N", title = target_label),
          jaspGraphsNg::vl_tooltip("x:Q", title = x_label, format = ".3f"),
          jaspGraphsNg::vl_tooltip("y:Q", title = y_label, format = ".3f")
        )
      )
  }
  chart <- jaspGraphsNg::vl_layer(layers)
  if (isTRUE(show_legend)) {
    chart <- chart |> jaspGraphsNg::vl_resolve_scale(color = "shared") |> jaspGraphsNg::vl_resolve_legend(color = "shared")
  }
  jaspGraphsNg::vl_properties(chart, width = as.integer(width), height = as.integer(height))
}

# ── 20. Confusion Matrix Heatmap (via jg_heatmap) ─────────────────────────────

.ml_plot_confusion_heatmap <- function(row_labels, col_labels, counts_matrix,
                                       value_label = "Count", value_format = ".0f",
                                       x_label = "Predicted", y_label = "Observed",
                                       width = 400L, height = 340L) {
  mat <- if (is.matrix(counts_matrix) || is.table(counts_matrix)) {
    matrix(as.numeric(counts_matrix), nrow = nrow(counts_matrix), ncol = ncol(counts_matrix))
  } else {
    as.numeric(counts_matrix)
  }
  max_v <- max(as.numeric(mat), na.rm = TRUE)
  if (!is.finite(max_v) || max_v <= 0) max_v <- 1
  jaspGraphsNg::jg_heatmap(
    row_labels = as.character(row_labels), col_labels = as.character(col_labels),
    values = mat, value_label = value_label, x_label = x_label, y_label = y_label,
    annotate = TRUE, value_format = value_format, color_scheme = "blues",
    domain = c(0, max_v), width = as.integer(width), height = as.integer(height)
  )
}

# ── 21. Linear Discriminant Matrix Plot ───────────────────────────────────────

.ml_plot_lda_matrix <- function(ld_scores, classes, target_label = "Class",
                                plot_densities = TRUE, plot_statistics = TRUE, max_dims = 5L) {
  ld_mat <- as.matrix(ld_scores)
  if (ncol(ld_mat) < 1L) return(NULL)
  d_use <- min(ncol(ld_mat), as.integer(max_dims))
  ld_names <- colnames(ld_mat)[seq_len(d_use)] %||% sprintf("LD%d", seq_len(d_use))
  cl_chr <- as.character(classes)
  cl_dom <- if (is.factor(classes)) levels(classes) else unique(cl_chr)
  c_enc <- jaspGraphsNg::vl_n(
    "class_label", title = target_label,
    scale = jaspGraphsNg::jg_discrete_color_scale(cl_dom),
    legend = jaspGraphsNg::vl_legend(title = target_label)
  )

  make_kde_panel <- function(col_idx, panel_w, panel_h) {
    kdf <- .ml_kde_by_group_df(ld_mat[, col_idx], cl_chr, group_levels = cl_dom, n_grid = 80L)
    names(kdf)[names(kdf) == "group"] <- "class_label"
    x_enc <- jaspGraphsNg::vl_q("x", title = ld_names[col_idx], scale = jaspGraphsNg::vl_scale(zero = FALSE))
    y_area_enc <- jaspGraphsNg::vl_q("density", title = "Density", stack = FALSE)
    y_enc <- jaspGraphsNg::vl_q("density", title = "Density")
    a_layer <- jaspGraphsNg::vl_chart(kdf) |>
      jaspGraphsNg::vl_mark_area(opacity = 0.35, clip = TRUE) |>
      jaspGraphsNg::vl_encode(x = x_enc, y = y_area_enc, color = c_enc)
    l_layer <- jaspGraphsNg::vl_chart(kdf) |>
      jaspGraphsNg::vl_mark_line(strokeWidth = 1.6, clip = TRUE) |>
      jaspGraphsNg::vl_encode(
        x = x_enc, y = y_enc, color = c_enc,
        tooltip = list(
          jaspGraphsNg::vl_tooltip("class_label:N", title = target_label),
          jaspGraphsNg::vl_tooltip("x:Q", title = ld_names[col_idx], format = ".3f"),
          jaspGraphsNg::vl_tooltip("density:Q", title = "Density", format = ".3f")
        )
      )
    jaspGraphsNg::vl_layer(list(a_layer, l_layer)) |>
      jaspGraphsNg::vl_resolve_scale(color = "shared") |>
      jaspGraphsNg::vl_resolve_legend(color = "shared") |>
      jaspGraphsNg::vl_properties(width = as.integer(panel_w), height = as.integer(panel_h))
  }

  make_scatter_panel <- function(c_i, r_i, panel_sz, pt_sz = 42L) {
    df_s <- data.frame(x = as.numeric(ld_mat[, c_i]), y = as.numeric(ld_mat[, r_i]), class_label = cl_chr, stringsAsFactors = FALSE)
    jaspGraphsNg::vl_chart(df_s) |>
      jaspGraphsNg::vl_mark_point(filled = TRUE, size = pt_sz, opacity = 0.8, clip = TRUE) |>
      jaspGraphsNg::vl_encode(
        x = jaspGraphsNg::vl_q("x", title = ld_names[c_i], scale = jaspGraphsNg::vl_scale(zero = FALSE)),
        y = jaspGraphsNg::vl_q("y", title = ld_names[r_i], scale = jaspGraphsNg::vl_scale(zero = FALSE)),
        color = c_enc,
        tooltip = list(
          jaspGraphsNg::vl_tooltip("class_label:N", title = target_label),
          jaspGraphsNg::vl_tooltip("x:Q", title = ld_names[c_i], format = ".3f"),
          jaspGraphsNg::vl_tooltip("y:Q", title = ld_names[r_i], format = ".3f")
        )
      ) |>
      jaspGraphsNg::vl_properties(width = as.integer(panel_sz), height = as.integer(panel_sz))
  }

  if (d_use == 1L) return(if (isTRUE(plot_densities)) make_kde_panel(1L, 460L, 320L) else NULL)
  if (!isTRUE(plot_densities) && !isTRUE(plot_statistics)) return(NULL)

  cell_sz <- max(160L, min(240L, as.integer(560L / d_use)))
  if (!isTRUE(plot_densities) && isTRUE(plot_statistics)) {
    row_charts <- lapply(2:d_use, function(r) {
      cols <- lapply(1:(r - 1L), function(c_i) make_scatter_panel(c_i, r, cell_sz, 44L))
      if (length(cols) == 1L) cols[[1L]] else jaspGraphsNg::vl_hconcat(cols, spacing = 12L)
    })
    if (length(row_charts) == 1L) return(row_charts[[1L]])
    return(jaspGraphsNg::vl_vconcat(row_charts, spacing = 12L) |>
      jaspGraphsNg::vl_resolve_scale(color = "shared") |> jaspGraphsNg::vl_resolve_legend(color = "shared"))
  }
  if (isTRUE(plot_densities) && !isTRUE(plot_statistics)) {
    return(jaspGraphsNg::vl_hconcat(lapply(seq_len(d_use), function(j) make_kde_panel(j, cell_sz, cell_sz)), spacing = 14L) |>
      jaspGraphsNg::vl_resolve_scale(color = "shared") |> jaspGraphsNg::vl_resolve_legend(color = "shared"))
  }

  row_charts <- lapply(seq_len(d_use), function(r) {
    cols <- lapply(seq_len(d_use), function(c_i) {
      if (r == c_i) make_kde_panel(r, cell_sz, cell_sz) else make_scatter_panel(c_i, r, cell_sz, 40L)
    })
    jaspGraphsNg::vl_hconcat(cols, spacing = 12L)
  })
  jaspGraphsNg::vl_vconcat(row_charts, spacing = 12L) |>
    jaspGraphsNg::vl_resolve_scale(color = "shared") |>
    jaspGraphsNg::vl_resolve_legend(color = "shared")
}
