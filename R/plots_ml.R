# Theme-free Vega-Lite v6 plot builders for `jaspMachineLearningNg`
# via `jaspGraphsNg`.
# Covers all Part 1 (Regression & Clustering) plots AND reusable Part 2
# (Classification: ROC curves, Andrews curves, decision boundary, confusion matrix)
# helpers. Zero ggplot2/ggparty/ggdendro/ggnetwork/ggrepel/ggridges, zero jasp_zoom.

# Helper: safe discrete color scale with as.list() guard for 1-element domains
.ml_color_scale <- function(domain, palette = "colorblind") {
  dom <- as.character(unique(domain))
  n <- max(1L, length(dom))
  pal <- jaspGraphsNg::jg_resolve_discrete_palette(palette, n)
  jaspGraphsNg::vl_scale(
    domain = as.list(dom),
    range  = as.list(pal[seq_len(n)])
  )
}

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
  xm <- (x1 + x2) / 2
  df <- data.frame(
    row   = rep("Split", length(counts)),
    split = splits,
    x1    = as.numeric(x1),
    x2    = as.numeric(x2),
    xm    = as.numeric(xm),
    count = as.integer(counts),
    label = sprintf("%s: %d", splits, counts),
    stringsAsFactors = FALSE
  )
  c_scale <- .ml_color_scale(splits)
  leg <- jaspGraphsNg::vl_legend(title = "Data Split", orient = "top")

  x_enc <- jaspGraphsNg::vl_q("x1", title = sprintf("Observations (Total = %d)", total),
                              scale = jaspGraphsNg::vl_scale(domain = c(0, total)))
  y_enc <- jaspGraphsNg::vl_n("row", title = NULL, axis = NULL)
  c_enc <- jaspGraphsNg::vl_n("split", title = "Data Split", scale = c_scale, legend = leg)

  bar_layer <- jaspGraphsNg::vl_chart(df) |>
    jaspGraphsNg::vl_mark_bar(height = 36L, clip = TRUE) |>
    jaspGraphsNg::vl_encode(
      x       = x_enc,
      x2      = jaspGraphsNg::vl_field("x2"),
      y       = y_enc,
      color   = c_enc,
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
  obs <- as.numeric(obs)
  pred <- as.numeric(pred)
  ok <- is.finite(obs) & is.finite(pred)
  obs <- obs[ok]
  pred <- pred[ok]
  df <- data.frame(obs = obs, pred = pred, stringsAsFactors = FALSE)
  if (!is.null(row_ids) && length(row_ids) == length(ok)) {
    df$`_row_id` <- as.integer(row_ids[ok])
  }
  rng <- range(c(obs, pred), finite = TRUE)
  if (!all(is.finite(rng)) || rng[1L] == rng[2L]) {
    rng <- c(rng[1L] - 1, rng[2L] + 1)
  }
  brks <- jaspGraphsNg::jg_pretty_breaks(rng[1L], rng[2L], n = 5L)
  dom <- range(brks)
  diag_df <- data.frame(obs = dom, pred = dom, stringsAsFactors = FALSE)

  x_enc <- jaspGraphsNg::vl_q("obs", title = "Observed Test Values",
                              scale = jaspGraphsNg::vl_scale(domain = dom))
  y_enc <- jaspGraphsNg::vl_q("pred", title = "Predicted Test Values",
                              scale = jaspGraphsNg::vl_scale(domain = dom))

  line_layer <- jaspGraphsNg::vl_chart(diag_df) |>
    jaspGraphsNg::vl_mark_line(strokeDash = c(5, 4), strokeWidth = 1.6, opacity = 0.75, clip = TRUE) |>
    jaspGraphsNg::vl_encode(x = x_enc, y = y_enc)

  pts_layer <- jaspGraphsNg::vl_chart(df) |>
    jaspGraphsNg::vl_mark_point(filled = TRUE, size = 48L, opacity = 0.78, clip = TRUE) |>
    jaspGraphsNg::vl_encode(
      x = x_enc,
      y = y_enc,
      tooltip = list(
        jaspGraphsNg::vl_tooltip("obs:Q",  title = "Observed",  format = ".3f"),
        jaspGraphsNg::vl_tooltip("pred:Q", title = "Predicted", format = ".3f")
      )
    )

  jaspGraphsNg::vl_layer(list(line_layer, pts_layer)) |>
    jaspGraphsNg::vl_properties(width = as.integer(width), height = as.integer(height))
}

# ── 3. Multi-Series Optimization / Curve Plot (with optional optimal marker) ─

.ml_plot_optim_curve <- function(x_vals, series_list,
                                 x_label, y_label,
                                 opt_x = NULL, opt_y = NULL,
                                 opt_label = "Optimal",
                                 series_title = "Set",
                                 show_legend = TRUE,
                                 zero_rule = FALSE,
                                 ribbon_df = NULL,
                                 width = 440L, height = 320L) {
  parts <- list()
  s_names <- names(series_list)
  for (i in seq_along(series_list)) {
    yv <- as.numeric(series_list[[i]])
    xv <- if (length(x_vals) == length(yv)) as.numeric(x_vals) else seq_along(yv)
    ok <- is.finite(xv) & is.finite(yv)
    if (any(ok)) {
      parts[[length(parts) + 1L]] <- data.frame(
        x      = xv[ok],
        y      = yv[ok],
        series = rep(s_names[i], sum(ok)),
        stringsAsFactors = FALSE
      )
    }
  }
  df <- do.call(rbind, parts)
  dom_series <- unique(df$series)
  if (!is.null(opt_x) && !is.null(opt_y) && is.finite(opt_x) && is.finite(opt_y)) {
    dom_series <- unique(c(dom_series, opt_label))
  }
  multi <- length(dom_series) > 1L
  c_scale <- .ml_color_scale(dom_series)
  leg <- if (isTRUE(show_legend) && multi) jaspGraphsNg::vl_legend(title = series_title, orient = "top") else NULL

  x_enc <- jaspGraphsNg::vl_q("x", title = x_label, scale = jaspGraphsNg::vl_scale(zero = FALSE))
  y_enc <- jaspGraphsNg::vl_q("y", title = y_label, scale = jaspGraphsNg::vl_scale(zero = FALSE))
  c_enc <- jaspGraphsNg::vl_n("series", title = series_title, scale = c_scale, legend = leg)

  layers <- list()
  if (isTRUE(zero_rule)) {
    layers[[length(layers) + 1L]] <- jaspGraphsNg::vl_chart(data.frame(y = 0)) |>
      jaspGraphsNg::vl_mark_rule(strokeDash = c(4, 4), opacity = 0.55, clip = TRUE) |>
      jaspGraphsNg::vl_encode(y = jaspGraphsNg::vl_q("y", title = y_label))
  }
  if (!is.null(ribbon_df) && nrow(ribbon_df) > 0L) {
    layers[[length(layers) + 1L]] <- jaspGraphsNg::vl_chart(ribbon_df) |>
      jaspGraphsNg::vl_mark_area(opacity = 0.22, clip = TRUE) |>
      jaspGraphsNg::vl_encode(
        x     = x_enc,
        y     = jaspGraphsNg::vl_q("ymin", title = y_label),
        y2    = jaspGraphsNg::vl_field("ymax"),
        color = c_enc
      )
  }

  # Use points if <= 5 distinct x points, otherwise lines
  n_pts <- length(unique(df$x))
  if (n_pts <= 5L) {
    layers[[length(layers) + 1L]] <- jaspGraphsNg::vl_chart(df) |>
      jaspGraphsNg::vl_mark_line(strokeWidth = 1.8, clip = TRUE) |>
      jaspGraphsNg::vl_encode(x = x_enc, y = y_enc, color = c_enc)
    layers[[length(layers) + 1L]] <- jaspGraphsNg::vl_chart(df) |>
      jaspGraphsNg::vl_mark_point(filled = TRUE, size = 55L, clip = TRUE) |>
      jaspGraphsNg::vl_encode(
        x = x_enc, y = y_enc, color = c_enc,
        tooltip = list(
          jaspGraphsNg::vl_tooltip("series:N", title = series_title),
          jaspGraphsNg::vl_tooltip("x:Q", title = x_label, format = ".3g"),
          jaspGraphsNg::vl_tooltip("y:Q", title = y_label, format = ".4g")
        )
      )
  } else {
    layers[[length(layers) + 1L]] <- jaspGraphsNg::vl_chart(df) |>
      jaspGraphsNg::vl_mark_line(strokeWidth = 2, clip = TRUE) |>
      jaspGraphsNg::vl_encode(
        x = x_enc, y = y_enc, color = c_enc,
        tooltip = list(
          jaspGraphsNg::vl_tooltip("series:N", title = series_title),
          jaspGraphsNg::vl_tooltip("x:Q", title = x_label, format = ".3g"),
          jaspGraphsNg::vl_tooltip("y:Q", title = y_label, format = ".4g")
        )
      )
  }

  if (!is.null(opt_x) && !is.null(opt_y) && is.finite(opt_x) && is.finite(opt_y)) {
    opt_df <- data.frame(x = as.numeric(opt_x), y = as.numeric(opt_y), series = opt_label, stringsAsFactors = FALSE)
    layers[[length(layers) + 1L]] <- jaspGraphsNg::vl_chart(opt_df) |>
      jaspGraphsNg::vl_mark_point(filled = TRUE, size = 95L, clip = TRUE) |>
      jaspGraphsNg::vl_encode(
        x = x_enc, y = y_enc, color = c_enc,
        tooltip = list(
          jaspGraphsNg::vl_tooltip("series:N", title = series_title),
          jaspGraphsNg::vl_tooltip("x:Q", title = x_label, format = ".3g"),
          jaspGraphsNg::vl_tooltip("y:Q", title = y_label, format = ".4g")
        )
      )
  }

  chart <- jaspGraphsNg::vl_layer(layers)
  if (multi && isTRUE(show_legend)) {
    chart <- chart |>
      jaspGraphsNg::vl_resolve_scale(color = "shared") |>
      jaspGraphsNg::vl_resolve_legend(color = "shared")
  }
  jaspGraphsNg::vl_properties(chart, width = as.integer(width), height = as.integer(height))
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
    if (!is.null(sm) && all(is.finite(sm))) {
      series_list[["Smoothed trend"]] <- sm
    }
  }
  .ml_plot_optim_curve(
    x_vals       = trees,
    series_list  = series_list,
    x_label      = "Number of Trees",
    y_label      = y_label,
    series_title = "Series",
    show_legend  = TRUE,
    zero_rule    = TRUE,
    width        = width,
    height       = height
  )
}

# ── 5. Horizontal Variable Importance / Relative Influence Bar Plot ───────────

.ml_plot_importance_bars <- function(variables, scores, x_label,
                                     width = 450L, height = NULL) {
  variables <- as.character(variables)
  scores <- as.numeric(scores)
  ok <- is.finite(scores)
  variables <- variables[ok]
  scores <- scores[ok]
  ord <- order(scores, decreasing = TRUE)
  variables <- variables[ord]
  scores <- scores[ord]
  df <- data.frame(variable = variables, score = scores, stringsAsFactors = FALSE)
  h <- height %||% max(220L, min(560L, 42L * length(variables) + 60L))

  jaspGraphsNg::vl_chart(df) |>
    jaspGraphsNg::vl_mark_bar(clip = TRUE) |>
    jaspGraphsNg::vl_encode(
      y = jaspGraphsNg::vl_n("variable", title = NULL,
                             sort = as.list(variables)),
      x = jaspGraphsNg::vl_q("score", title = x_label),
      tooltip = list(
        jaspGraphsNg::vl_tooltip("variable:N", title = "Feature"),
        jaspGraphsNg::vl_tooltip("score:Q", title = x_label, format = ".3f")
      )
    ) |>
    jaspGraphsNg::vl_properties(width = as.integer(width), height = as.integer(h))
}

# ── 6. Single-Curve Function Plot (KNN Weights & NN Activation Function) ─────

.ml_plot_function_curve <- function(x_vals, y_vals, x_label, y_label,
                                    x_domain = NULL, y_domain = NULL,
                                    width = 420L, height = 300L) {
  ok <- is.finite(x_vals) & is.finite(y_vals)
  df <- data.frame(x = as.numeric(x_vals[ok]), y = as.numeric(y_vals[ok]), stringsAsFactors = FALSE)
  x_scale <- if (!is.null(x_domain)) jaspGraphsNg::vl_scale(domain = as.numeric(x_domain)) else jaspGraphsNg::vl_scale(zero = FALSE)
  y_scale <- if (!is.null(y_domain)) jaspGraphsNg::vl_scale(domain = as.numeric(y_domain)) else jaspGraphsNg::vl_scale(zero = FALSE)

  jaspGraphsNg::vl_chart(df) |>
    jaspGraphsNg::vl_mark_line(strokeWidth = 2, clip = TRUE) |>
    jaspGraphsNg::vl_encode(
      x = jaspGraphsNg::vl_q("x", title = x_label, scale = x_scale),
      y = jaspGraphsNg::vl_q("y", title = y_label, scale = y_scale),
      tooltip = list(
        jaspGraphsNg::vl_tooltip("x:Q", title = x_label, format = ".3f"),
        jaspGraphsNg::vl_tooltip("y:Q", title = y_label, format = ".3f")
      )
    ) |>
    jaspGraphsNg::vl_properties(width = as.integer(width), height = as.integer(height))
}

# ── 7. Regularized Variable Trace & Lambda Evaluation Plots ───────────────────

.ml_plot_regularized_trace <- function(lambda_vec, beta_mat, feature_labels,
                                       show_legend = TRUE,
                                       width = 500L, height = 320L) {
  p <- nrow(beta_mat)
  m <- ncol(beta_mat)
  df <- data.frame(
    lambda   = rep(as.numeric(lambda_vec), each = p),
    coef     = as.numeric(beta_mat),
    variable = rep(as.character(feature_labels), times = m),
    stringsAsFactors = FALSE
  )
  c_scale <- .ml_color_scale(feature_labels)
  leg <- if (isTRUE(show_legend)) jaspGraphsNg::vl_legend(title = "Feature") else NULL

  jaspGraphsNg::vl_chart(df) |>
    jaspGraphsNg::vl_mark_line(strokeWidth = 1.8, clip = TRUE) |>
    jaspGraphsNg::vl_encode(
      x     = jaspGraphsNg::vl_q("lambda", title = "\u03BB", scale = jaspGraphsNg::vl_scale(zero = FALSE)),
      y     = jaspGraphsNg::vl_q("coef", title = "Coefficients"),
      color = jaspGraphsNg::vl_n("variable", title = "Feature", scale = c_scale, legend = leg),
      tooltip = list(
        jaspGraphsNg::vl_tooltip("variable:N", title = "Feature"),
        jaspGraphsNg::vl_tooltip("lambda:Q", title = "\u03BB", format = ".4g"),
        jaspGraphsNg::vl_tooltip("coef:Q", title = "Coefficient", format = ".4f")
      )
    ) |>
    jaspGraphsNg::vl_properties(width = as.integer(width), height = as.integer(height))
}

.ml_plot_regularized_lambda <- function(cv_df, lambda_min, lambda_1se,
                                        show_legend = TRUE,
                                        width = 500L, height = 320L) {
  df <- data.frame(
    lambda = as.numeric(cv_df$lambda),
    mse    = as.numeric(cv_df$MSE),
    ymin   = as.numeric(cv_df$MSE - cv_df$sd),
    ymax   = as.numeric(cv_df$MSE + cv_df$sd),
    series = rep("CV MSE", nrow(cv_df)),
    stringsAsFactors = FALSE
  )
  rules_df <- data.frame(
    lambda = c(as.numeric(lambda_min), as.numeric(lambda_1se)),
    series = c("Min. CV MSE", "\u03BB 1 SE"),
    stringsAsFactors = FALSE
  )
  dom <- c("CV MSE", "Min. CV MSE", "\u03BB 1 SE")
  c_scale <- .ml_color_scale(dom)
  leg <- if (isTRUE(show_legend)) jaspGraphsNg::vl_legend(title = "Reference", orient = "top") else NULL

  x_enc <- jaspGraphsNg::vl_q("lambda", title = "\u03BB", scale = jaspGraphsNg::vl_scale(zero = FALSE))
  y_enc <- jaspGraphsNg::vl_q("mse", title = "Cross-Validated MSE", scale = jaspGraphsNg::vl_scale(zero = FALSE))
  c_enc <- jaspGraphsNg::vl_n("series", title = "Reference", scale = c_scale, legend = leg)

  ribbon_layer <- jaspGraphsNg::vl_chart(df) |>
    jaspGraphsNg::vl_mark_area(opacity = 0.22, clip = TRUE) |>
    jaspGraphsNg::vl_encode(
      x  = x_enc,
      y  = jaspGraphsNg::vl_q("ymin", title = "Cross-Validated MSE"),
      y2 = jaspGraphsNg::vl_field("ymax")
    )

  line_layer <- jaspGraphsNg::vl_chart(df) |>
    jaspGraphsNg::vl_mark_line(strokeWidth = 2, clip = TRUE) |>
    jaspGraphsNg::vl_encode(
      x = x_enc, y = y_enc, color = c_enc,
      tooltip = list(
        jaspGraphsNg::vl_tooltip("lambda:Q", title = "\u03BB", format = ".4g"),
        jaspGraphsNg::vl_tooltip("mse:Q", title = "CV MSE", format = ".4g")
      )
    )

  rules_layer <- jaspGraphsNg::vl_chart(rules_df) |>
    jaspGraphsNg::vl_mark_rule(strokeDash = c(5, 4), strokeWidth = 1.8, clip = TRUE) |>
    jaspGraphsNg::vl_encode(
      x = x_enc,
      color = c_enc,
      tooltip = list(
        jaspGraphsNg::vl_tooltip("series:N", title = "Threshold"),
        jaspGraphsNg::vl_tooltip("lambda:Q", title = "\u03BB", format = ".4g")
      )
    )

  chart <- jaspGraphsNg::vl_layer(list(ribbon_layer, line_layer, rules_layer))
  if (isTRUE(show_legend)) {
    chart <- chart |>
      jaspGraphsNg::vl_resolve_scale(color = "shared") |>
      jaspGraphsNg::vl_resolve_legend(color = "shared")
  }
  jaspGraphsNg::vl_properties(chart, width = as.integer(width), height = as.integer(height))
}

# ── 8. Decision Tree Node-Edge Diagram (Native Vega-Lite v6, zero ggparty) ───

.ml_extract_rpart_layout <- function(fit, safe_to_display, purpose = "regression") {
  fr <- fit$frame
  if (is.null(fr) || nrow(fr) < 2L) return(NULL)
  node_ids <- as.integer(rownames(fr))
  depth <- floor(log2(node_ids))
  max_depth <- max(depth)

  # Assign leaf x-positions sequentially left-to-right via inorder traversal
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
    lx <- compute_x(2L * nid)
    rx <- compute_x(2L * nid + 1L)
    x_pos[[key]] <<- mean(c(lx, rx), na.rm = TRUE)
    x_pos[[key]]
  }
  compute_x(1L)

  # Decode split labels cleanly via labels(fit)
  raw_labs <- tryCatch(stats::labels(fit, minlength = 0L), error = function(e) rep("", nrow(fr)))
  decode_rule <- function(txt) {
    if (is.null(txt) || is.na(txt) || !nzchar(txt)) return("")
    out <- as.character(txt)
    for (sv in names(safe_to_display)) {
      out <- gsub(paste0("\\b", sv, "\\b"), safe_to_display[[sv]], out)
    }
    if (nchar(out) > 26L) paste0(substr(out, 1L, 23L), "...") else out
  }

  ylevels <- attr(fit, "ylevels")
  node_labels <- character(nrow(fr))
  node_type <- ifelse(is_leaf, "Leaf", "Split")
  for (i in seq_len(nrow(fr))) {
    if (is_leaf[i]) {
      if (identical(purpose, "classification") && !is.null(ylevels)) {
        pred_lbl <- as.character(ylevels[as.integer(fr$yval[i])])
      } else {
        pred_lbl <- format(signif(as.numeric(fr$yval[i]), 3L))
      }
      node_labels[i] <- sprintf("%s (n=%d)", pred_lbl, as.integer(fr$n[i]))
    } else {
      sv <- as.character(fr$var[i])
      disp <- if (sv %in% names(safe_to_display)) safe_to_display[[sv]] else sv
      node_labels[i] <- sprintf("%s (n=%d)", disp, as.integer(fr$n[i]))
    }
  }

  nodes_df <- data.frame(
    id     = node_ids,
    x      = unname(x_pos[as.character(node_ids)]),
    y      = as.numeric(max_depth - depth),
    label  = node_labels,
    type   = node_type,
    n      = as.integer(fr$n),
    stringsAsFactors = FALSE
  )

  # Build edges from parent -> child
  edge_rows <- list()
  for (i in seq_len(nrow(fr))) {
    nid <- node_ids[i]
    if (nid == 1L) next
    pid <- nid %/% 2L
    p_idx <- match(pid, node_ids)
    if (is.na(p_idx)) next
    x1 <- nodes_df$x[p_idx]; y1 <- nodes_df$y[p_idx]
    x2 <- nodes_df$x[i];     y2 <- nodes_df$y[i]
    edge_rows[[length(edge_rows) + 1L]] <- data.frame(
      x1    = x1, y1 = y1, x2 = x2, y2 = y2,
      xm    = (x1 + x2) / 2, ym = (y1 + y2) / 2,
      rule  = decode_rule(raw_labs[i]),
      stringsAsFactors = FALSE
    )
  }
  edges_df <- if (length(edge_rows) > 0L) do.call(rbind, edge_rows) else data.frame()
  list(nodes = nodes_df, edges = edges_df, max_depth = max_depth, n_leaves = leaf_counter)
}

.ml_plot_decision_tree <- function(fit, safe_to_display, purpose = "regression",
                                   width = 600L, height = 420L) {
  lay <- .ml_extract_rpart_layout(fit, safe_to_display, purpose = purpose)
  if (is.null(lay) || nrow(lay$nodes) < 2L) return(NULL)
  nodes_df <- lay$nodes
  edges_df <- lay$edges
  x_pad <- max(0.6, 0.12 * lay$n_leaves)
  x_dom <- c(min(nodes_df$x) - x_pad, max(nodes_df$x) + x_pad)
  y_dom <- c(-0.5, lay$max_depth + 0.5)

  c_scale <- .ml_color_scale(c("Split", "Leaf"))
  leg <- jaspGraphsNg::vl_legend(title = "Node Type", orient = "top")

  x_enc <- jaspGraphsNg::vl_q("x", title = NULL, axis = NULL, scale = jaspGraphsNg::vl_scale(domain = x_dom))
  y_enc <- jaspGraphsNg::vl_q("y", title = NULL, axis = NULL, scale = jaspGraphsNg::vl_scale(domain = y_dom))
  c_enc <- jaspGraphsNg::vl_n("type", title = "Node Type", scale = c_scale, legend = leg)

  layers <- list()
  if (nrow(edges_df) > 0L) {
    layers[[length(layers) + 1L]] <- jaspGraphsNg::vl_chart(edges_df) |>
      jaspGraphsNg::vl_mark_rule(strokeWidth = 1.6, opacity = 0.65, clip = TRUE) |>
      jaspGraphsNg::vl_encode(
        x  = jaspGraphsNg::vl_q("x1", title = NULL, axis = NULL, scale = jaspGraphsNg::vl_scale(domain = x_dom)),
        y  = jaspGraphsNg::vl_q("y1", title = NULL, axis = NULL, scale = jaspGraphsNg::vl_scale(domain = y_dom)),
        x2 = jaspGraphsNg::vl_field("x2"),
        y2 = jaspGraphsNg::vl_field("y2")
      )
    if (nrow(edges_df) <= 30L) {
      layers[[length(layers) + 1L]] <- jaspGraphsNg::vl_chart(edges_df) |>
        jaspGraphsNg::vl_mark_text(fontSize = 9L, dy = -4L, clip = TRUE) |>
        jaspGraphsNg::vl_encode(
          x    = jaspGraphsNg::vl_q("xm", title = NULL, axis = NULL, scale = jaspGraphsNg::vl_scale(domain = x_dom)),
          y    = jaspGraphsNg::vl_q("ym", title = NULL, axis = NULL, scale = jaspGraphsNg::vl_scale(domain = y_dom)),
          text = jaspGraphsNg::vl_text("rule")
        )
    }
  }

  layers[[length(layers) + 1L]] <- jaspGraphsNg::vl_chart(nodes_df) |>
    jaspGraphsNg::vl_mark_point(filled = TRUE, size = 220L, clip = TRUE) |>
    jaspGraphsNg::vl_encode(
      x = x_enc, y = y_enc, color = c_enc,
      tooltip = list(
        jaspGraphsNg::vl_tooltip("type:N", title = "Node Type"),
        jaspGraphsNg::vl_tooltip("label:N", title = "Node"),
        jaspGraphsNg::vl_tooltip("n:Q", title = "Observations")
      )
    )

  layers[[length(layers) + 1L]] <- jaspGraphsNg::vl_chart(nodes_df) |>
    jaspGraphsNg::vl_mark_text(dy = -14L, fontSize = 10L, clip = TRUE) |>
    jaspGraphsNg::vl_encode(x = x_enc, y = y_enc, text = jaspGraphsNg::vl_text("label"))

  jaspGraphsNg::vl_layer(layers) |>
    jaspGraphsNg::vl_resolve_scale(color = "shared") |>
    jaspGraphsNg::vl_resolve_legend(color = "shared") |>
    jaspGraphsNg::vl_properties(width = as.integer(width), height = as.integer(height))
}

# ── 9. Neural Network Structure Node-Edge Diagram (Native Vega-Lite v6) ──────

.ml_plot_neural_network <- function(weights_df, input_labels, structure, output_labels,
                                    width = 600L, height = 440L) {
  # Build deterministic layered layout: x = layer index (0 = Input, 1..L = Hidden, L+1 = Output)
  # Intercept nodes sit slightly above each target layer
  L <- length(structure)
  node_rows <- list()
  add_layer_nodes <- function(labels, layer_idx, layer_type) {
    k <- length(labels)
    ys <- if (k == 1L) 0.5 else seq(0.85, 0.15, length.out = k)
    data.frame(
      node_key   = labels,
      label      = labels,
      x          = rep(as.numeric(layer_idx), k),
      y          = as.numeric(ys),
      layer_type = rep(layer_type, k),
      stringsAsFactors = FALSE
    )
  }

  node_rows[[1L]] <- add_layer_nodes(input_labels, 0, "Input")
  for (li in seq_len(L)) {
    hid_keys <- sprintf("H%d_%d", li, seq_len(structure[li]))
    hid_lbls <- sprintf("L%d.%d", li, seq_len(structure[li]))
    df_h <- add_layer_nodes(hid_keys, li, "Hidden")
    df_h$label <- hid_lbls
    node_rows[[length(node_rows) + 1L]] <- df_h
  }
  node_rows[[length(node_rows) + 1L]] <- add_layer_nodes(output_labels, L + 1, "Output")

  # Add one intercept node per receiving layer (hidden 1..L + output)
  int_keys <- sprintf("Bias_%d", seq_len(L + 1L))
  int_df <- data.frame(
    node_key   = int_keys,
    label      = rep("Bias", L + 1L),
    x          = seq(0.5, L + 0.5, by = 1),
    y          = rep(1.02, L + 1L),
    layer_type = rep("Bias", L + 1L),
    stringsAsFactors = FALSE
  )
  node_rows[[length(node_rows) + 1L]] <- int_df
  nodes_df <- do.call(rbind, node_rows)

  # Map edges from weights_df (columns: from_key, to_key, weight)
  edges_df <- data.frame()
  if (!is.null(weights_df) && nrow(weights_df) > 0L) {
    fi <- match(weights_df$from_key, nodes_df$node_key)
    ti <- match(weights_df$to_key, nodes_df$node_key)
    ok <- !is.na(fi) & !is.na(ti) & is.finite(weights_df$weight)
    if (any(ok)) {
      w <- as.numeric(weights_df$weight[ok])
      edges_df <- data.frame(
        x1        = nodes_df$x[fi[ok]],
        y1        = nodes_df$y[fi[ok]],
        x2        = nodes_df$x[ti[ok]],
        y2        = nodes_df$y[ti[ok]],
        weight    = w,
        abs_w     = pmin(3.5, 0.5 + 2.5 * abs(w) / max(1e-6, max(abs(w)))),
        sign_lbl  = ifelse(w >= 0, "Positive weight", "Negative weight"),
        from_lbl  = nodes_df$label[fi[ok]],
        to_lbl    = nodes_df$label[ti[ok]],
        stringsAsFactors = FALSE
      )
    }
  }

  x_dom <- c(-0.4, L + 1.45)
  y_dom <- c(0.0, 1.15)
  c_dom <- c("Input", "Hidden", "Output", "Bias")
  c_scale <- .ml_color_scale(c_dom)
  leg <- jaspGraphsNg::vl_legend(title = "Layer", orient = "top")

  x_enc <- jaspGraphsNg::vl_q("x", title = NULL, axis = NULL, scale = jaspGraphsNg::vl_scale(domain = x_dom))
  y_enc <- jaspGraphsNg::vl_q("y", title = NULL, axis = NULL, scale = jaspGraphsNg::vl_scale(domain = y_dom))
  c_enc <- jaspGraphsNg::vl_n("layer_type", title = "Layer", scale = c_scale, legend = leg)

  layers <- list()
  if (nrow(edges_df) > 0L) {
    layers[[length(layers) + 1L]] <- jaspGraphsNg::vl_chart(edges_df) |>
      jaspGraphsNg::vl_mark_rule(opacity = 0.5, clip = TRUE) |>
      jaspGraphsNg::vl_encode(
        x  = jaspGraphsNg::vl_q("x1", title = NULL, axis = NULL, scale = jaspGraphsNg::vl_scale(domain = x_dom)),
        y  = jaspGraphsNg::vl_q("y1", title = NULL, axis = NULL, scale = jaspGraphsNg::vl_scale(domain = y_dom)),
        x2 = jaspGraphsNg::vl_field("x2"),
        y2 = jaspGraphsNg::vl_field("y2"),
        strokeWidth = jaspGraphsNg::vl_q("abs_w", legend = NULL),
        tooltip = list(
          jaspGraphsNg::vl_tooltip("from_lbl:N", title = "From"),
          jaspGraphsNg::vl_tooltip("to_lbl:N", title = "To"),
          jaspGraphsNg::vl_tooltip("weight:Q", title = "Weight", format = ".3f")
        )
      )
  }

  layers[[length(layers) + 1L]] <- jaspGraphsNg::vl_chart(nodes_df) |>
    jaspGraphsNg::vl_mark_point(filled = TRUE, size = 260L, clip = TRUE) |>
    jaspGraphsNg::vl_encode(
      x = x_enc, y = y_enc, color = c_enc,
      tooltip = list(
        jaspGraphsNg::vl_tooltip("layer_type:N", title = "Layer"),
        jaspGraphsNg::vl_tooltip("label:N", title = "Node")
      )
    )

  layers[[length(layers) + 1L]] <- jaspGraphsNg::vl_chart(nodes_df) |>
    jaspGraphsNg::vl_mark_text(dy = -14L, fontSize = 10L, clip = TRUE) |>
    jaspGraphsNg::vl_encode(x = x_enc, y = y_enc, text = jaspGraphsNg::vl_text("label"))

  jaspGraphsNg::vl_layer(layers) |>
    jaspGraphsNg::vl_resolve_scale(color = "shared") |>
    jaspGraphsNg::vl_resolve_legend(color = "shared") |>
    jaspGraphsNg::vl_properties(width = as.integer(width), height = as.integer(height))
}

# ── 10. Clustering Elbow Plot (WSS, AIC, BIC + optimal K) ─────────────────────

.ml_plot_elbow <- function(k_range, wss_store, aic_store, bic_store,
                           opt_k, opt_method = "bic",
                           width = 440L, height = 320L) {
  series_list <- list(WSS = wss_store, AIC = aic_store, BIC = bic_store)
  opt_y <- switch(opt_method,
    "aic" = aic_store[match(opt_k, k_range)],
    "bic" = bic_store[match(opt_k, k_range)],
    NULL
  )
  opt_lbl <- switch(opt_method,
    "aic" = "Lowest AIC",
    "bic" = "Lowest BIC",
    "Optimal K"
  )
  .ml_plot_optim_curve(
    x_vals       = k_range,
    series_list  = series_list,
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
                                y_knee = NULL, width = 440L, height = 320L) {
  n <- length(knn_dist_sorted)
  df <- data.frame(
    idx    = seq_len(n),
    dist   = as.numeric(knn_dist_sorted),
    series = rep("k-NN Distance", n),
    stringsAsFactors = FALSE
  )
  rules <- data.frame(
    y      = as.numeric(eps_val),
    series = sprintf("Epsilon = %.2f", eps_val),
    stringsAsFactors = FALSE
  )
  if (!is.null(y_knee) && is.finite(y_knee)) {
    rules <- rbind(rules, data.frame(
      y      = as.numeric(y_knee),
      series = sprintf("Max curvature = %.2f", y_knee),
      stringsAsFactors = FALSE
    ))
  }
  dom <- c("k-NN Distance", rules$series)
  c_scale <- .ml_color_scale(dom)
  leg <- jaspGraphsNg::vl_legend(title = "Series", orient = "top")

  y_lbl <- sprintf("%d-Nearest Neighbors Distance", as.integer(min_core_points))
  x_enc <- jaspGraphsNg::vl_q("idx", title = "Points Sorted by Distance")
  y_enc <- jaspGraphsNg::vl_q("dist", title = y_lbl)
  c_enc <- jaspGraphsNg::vl_n("series", title = "Series", scale = c_scale, legend = leg)

  line_layer <- jaspGraphsNg::vl_chart(df) |>
    jaspGraphsNg::vl_mark_line(strokeWidth = 2, clip = TRUE) |>
    jaspGraphsNg::vl_encode(
      x = x_enc, y = y_enc, color = c_enc,
      tooltip = list(
        jaspGraphsNg::vl_tooltip("idx:Q", title = "Point Rank"),
        jaspGraphsNg::vl_tooltip("dist:Q", title = "Distance", format = ".3f")
      )
    )

  rules_layer <- jaspGraphsNg::vl_chart(rules) |>
    jaspGraphsNg::vl_mark_rule(strokeDash = c(5, 4), strokeWidth = 1.6, clip = TRUE) |>
    jaspGraphsNg::vl_encode(
      y     = jaspGraphsNg::vl_q("y", title = y_lbl),
      color = c_enc,
      tooltip = list(
        jaspGraphsNg::vl_tooltip("series:N", title = "Threshold"),
        jaspGraphsNg::vl_tooltip("y:Q", title = "Distance", format = ".3f")
      )
    )

  jaspGraphsNg::vl_layer(list(line_layer, rules_layer)) |>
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
  if (!is.null(row_ids) && length(row_ids) == nrow(df)) {
    df$`_row_id` <- as.integer(row_ids)
  }

  c_scale <- .ml_color_scale(cl_dom)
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
    chart <- chart |>
      jaspGraphsNg::vl_resolve_scale(color = "shared") |>
      jaspGraphsNg::vl_resolve_legend(color = "shared")
  }
  jaspGraphsNg::vl_properties(chart, width = as.integer(width), height = as.integer(height))
}

# ── 13. Cluster Matrix Plot (Pairwise Scatter + Optional Gaussian Ellipses) ───

.ml_build_ellipse_df <- function(mu_pair, sigma_2x2, cluster_lbl, n_pts = 80L) {
  eig <- tryCatch(eigen(sigma_2x2, symmetric = TRUE), error = function(e) NULL)
  if (is.null(eig) || any(!is.finite(eig$values))) return(NULL)
  vals <- pmax(eig$values, 1e-8)
  vecs <- eig$vectors
  theta <- seq(0, 2 * pi, length.out = n_pts)
  circle <- rbind(cos(theta), sin(theta))
  # 1-SD contour matching Classic JASP ellipse scale
  pts <- vecs %*% (sqrt(vals) * circle)
  data.frame(
    x       = as.numeric(pts[1L, ] + mu_pair[1L]),
    y       = as.numeric(pts[2L, ] + mu_pair[2L]),
    cluster = rep(as.character(cluster_lbl), n_pts),
    ord     = seq_len(n_pts),
    stringsAsFactors = FALSE
  )
}

.ml_plot_cluster_matrix <- function(mat, feature_labels, clusters,
                                    ellipses_params = NULL,
                                    max_vars = 6L) {
  p <- min(ncol(mat), as.integer(max_vars))
  if (p < 2L) return(NULL)
  cl_chr <- as.character(clusters)
  cl_dom <- unique(cl_chr)
  c_scale <- .ml_color_scale(cl_dom)
  leg <- jaspGraphsNg::vl_legend(title = "Cluster")
  c_enc <- jaspGraphsNg::vl_n("cluster", title = "Cluster", scale = c_scale, legend = leg)

  cell_size <- if (p == 2L) 320L else max(150L, min(220L, as.integer(580L / (p - 1L))))
  row_charts <- list()

  for (r in 2:p) {
    col_charts <- list()
    for (c_idx in 1:(p - 1L)) {
      if (c_idx < r) {
        df <- data.frame(
          x       = as.numeric(mat[, c_idx]),
          y       = as.numeric(mat[, r]),
          cluster = cl_chr,
          stringsAsFactors = FALSE
        )
        x_lbl <- if (r == p) feature_labels[c_idx] else NULL
        y_lbl <- if (c_idx == 1L) feature_labels[r] else NULL
        x_enc <- jaspGraphsNg::vl_q("x", title = x_lbl, scale = jaspGraphsNg::vl_scale(zero = FALSE))
        y_enc <- jaspGraphsNg::vl_q("y", title = y_lbl, scale = jaspGraphsNg::vl_scale(zero = FALSE))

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
          k_cl <- ncol(ellipses_params$mean)
          ell_parts <- list()
          for (ci in seq_len(k_cl)) {
            sig_full <- ellipses_params$sigma[, , ci]
            sig2 <- sig_full[c(c_idx, r), c(c_idx, r), drop = FALSE]
            mu2 <- ellipses_params$mean[c(c_idx, r), ci]
            edf <- .ml_build_ellipse_df(mu2, sig2, as.character(ci))
            if (!is.null(edf)) ell_parts[[length(ell_parts) + 1L]] <- edf
          }
          if (length(ell_parts) > 0L) {
            ell_all <- do.call(rbind, ell_parts)
            ell_layer <- jaspGraphsNg::vl_chart(ell_all) |>
              jaspGraphsNg::vl_mark_line(strokeWidth = 1.6, clip = TRUE) |>
              jaspGraphsNg::vl_encode(
                x     = x_enc,
                y     = y_enc,
                color = c_enc,
                order = jaspGraphsNg::vl_q("ord")
              )
            panel <- jaspGraphsNg::vl_layer(list(pts, ell_layer)) |>
              jaspGraphsNg::vl_resolve_scale(color = "shared") |>
              jaspGraphsNg::vl_resolve_legend(color = "shared") |>
              jaspGraphsNg::vl_properties(width = cell_size, height = cell_size)
          } else {
            panel <- jaspGraphsNg::vl_properties(pts, width = cell_size, height = cell_size)
          }
        } else {
          panel <- jaspGraphsNg::vl_properties(pts, width = cell_size, height = cell_size)
        }
        col_charts[[length(col_charts) + 1L]] <- panel
      }
    }
    row_charts[[length(row_charts) + 1L]] <- if (length(col_charts) == 1L) {
      col_charts[[1L]]
    } else {
      jaspGraphsNg::vl_hconcat(col_charts, spacing = 12L)
    }
  }

  if (length(row_charts) == 1L) {
    return(row_charts[[1L]])
  }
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
        feature = feature_labels[j],
        cluster = cl,
        mean    = mu,
        lower   = mu - z90 * se,
        upper   = mu + z90 * se,
        stringsAsFactors = FALSE
      )
    }
  }
  do.call(rbind, rows)
}

.ml_plot_cluster_means_single <- function(mat, feature_labels, clusters,
                                          bar_plot = TRUE) {
  df <- .ml_cluster_means_summary_df(mat, feature_labels, clusters)
  cl_dom <- unique(df$cluster)
  c_scale <- .ml_color_scale(cl_dom)
  leg <- jaspGraphsNg::vl_legend(title = "Cluster")
  x_enc <- jaspGraphsNg::vl_n("cluster", title = "Cluster", sort = as.list(cl_dom))
  c_enc <- jaspGraphsNg::vl_n("cluster", title = "Cluster", scale = c_scale, legend = leg)

  tt <- list(
    jaspGraphsNg::vl_tooltip("feature:N", title = "Feature"),
    jaspGraphsNg::vl_tooltip("cluster:N", title = "Cluster"),
    jaspGraphsNg::vl_tooltip("mean:Q", title = "Mean", format = ".3f"),
    jaspGraphsNg::vl_tooltip("lower:Q", title = "Lower", format = ".3f"),
    jaspGraphsNg::vl_tooltip("upper:Q", title = "Upper", format = ".3f")
  )

  # Keep data at the vl_layer() parent level so vl_facet() lifts it cleanly
  if (isTRUE(bar_plot)) {
    main_layer <- jaspGraphsNg::vl_chart() |>
      jaspGraphsNg::vl_mark_bar(clip = TRUE) |>
      jaspGraphsNg::vl_encode(
        x = x_enc,
        y = jaspGraphsNg::vl_q("mean", title = "Cluster Mean"),
        color = c_enc,
        tooltip = tt
      )
  } else {
    main_layer <- jaspGraphsNg::vl_chart() |>
      jaspGraphsNg::vl_mark_point(filled = TRUE, size = 70L, clip = TRUE) |>
      jaspGraphsNg::vl_encode(
        x = x_enc,
        y = jaspGraphsNg::vl_q("mean", title = "Cluster Mean"),
        color = c_enc,
        tooltip = tt
      )
  }

  err_layer <- jaspGraphsNg::vl_chart() |>
    jaspGraphsNg::vl_mark_rule(strokeWidth = 1.6, clip = TRUE) |>
    jaspGraphsNg::vl_encode(
      x  = x_enc,
      y  = jaspGraphsNg::vl_q("lower", title = "Cluster Mean"),
      y2 = jaspGraphsNg::vl_field("upper")
    )

  panel <- jaspGraphsNg::vl_layer(list(main_layer, err_layer), data = df) |>
    jaspGraphsNg::vl_properties(width = 180L, height = 220L)

  n_cols <- min(3L, length(unique(df$feature)))
  jaspGraphsNg::vl_facet(
    panel,
    facet   = jaspGraphsNg::vl_n("feature", title = "Feature", sort = as.list(feature_labels)),
    columns = n_cols
  ) |>
    jaspGraphsNg::vl_resolve_scale(y = "independent", color = "shared") |>
    jaspGraphsNg::vl_resolve_legend(color = "shared")
}

.ml_plot_cluster_means_feature <- function(values, feature_label, clusters,
                                           bar_plot = TRUE,
                                           width = 380L, height = 280L) {
  df <- .ml_cluster_means_summary_df(matrix(values, ncol = 1L), feature_label, clusters)
  cl_dom <- unique(df$cluster)
  c_scale <- .ml_color_scale(cl_dom)
  leg <- jaspGraphsNg::vl_legend(title = "Cluster")
  x_enc <- jaspGraphsNg::vl_n("cluster", title = "Cluster", sort = as.list(cl_dom))
  c_enc <- jaspGraphsNg::vl_n("cluster", title = "Cluster", scale = c_scale, legend = leg)

  tt <- list(
    jaspGraphsNg::vl_tooltip("cluster:N", title = "Cluster"),
    jaspGraphsNg::vl_tooltip("mean:Q", title = "Mean", format = ".3f"),
    jaspGraphsNg::vl_tooltip("lower:Q", title = "Lower", format = ".3f"),
    jaspGraphsNg::vl_tooltip("upper:Q", title = "Upper", format = ".3f")
  )

  if (isTRUE(bar_plot)) {
    main_layer <- jaspGraphsNg::vl_chart(df) |>
      jaspGraphsNg::vl_mark_bar(clip = TRUE) |>
      jaspGraphsNg::vl_encode(x = x_enc, y = jaspGraphsNg::vl_q("mean", title = feature_label), color = c_enc, tooltip = tt)
  } else {
    main_layer <- jaspGraphsNg::vl_chart(df) |>
      jaspGraphsNg::vl_mark_point(filled = TRUE, size = 75L, clip = TRUE) |>
      jaspGraphsNg::vl_encode(x = x_enc, y = jaspGraphsNg::vl_q("mean", title = feature_label), color = c_enc, tooltip = tt)
  }
  err_layer <- jaspGraphsNg::vl_chart(df) |>
    jaspGraphsNg::vl_mark_rule(strokeWidth = 1.6, clip = TRUE) |>
    jaspGraphsNg::vl_encode(
      x  = x_enc,
      y  = jaspGraphsNg::vl_q("lower", title = feature_label),
      y2 = jaspGraphsNg::vl_field("upper")
    )

  jaspGraphsNg::vl_layer(list(main_layer, err_layer)) |>
    jaspGraphsNg::vl_resolve_scale(color = "shared") |>
    jaspGraphsNg::vl_resolve_legend(color = "shared") |>
    jaspGraphsNg::vl_properties(width = as.integer(width), height = as.integer(height))
}

# ── 15. Cluster Density Plots (Pre-computed KDE; single-figure or per-feature) ─

.ml_cluster_density_df <- function(mat, feature_labels, clusters, n_grid = 96L) {
  cl_chr <- as.character(clusters)
  cl_dom <- unique(cl_chr)
  parts <- list()
  for (j in seq_len(ncol(mat))) {
    vals_all <- as.numeric(mat[, j])
    rng <- range(vals_all, finite = TRUE)
    span <- diff(rng)
    if (!is.finite(span) || span <= 0) span <- 1
    from_x <- rng[1L] - 0.15 * span
    to_x <- rng[2L] + 0.15 * span

    for (cl in cl_dom) {
      sub <- vals_all[cl_chr == cl]
      sub <- sub[is.finite(sub)]
      if (length(sub) < 2L || stats::sd(sub) <= 0) {
        # Graceful narrow Gaussian spike for singleton / constant cluster
        mu <- if (length(sub) >= 1L) mean(sub) else mean(vals_all, na.rm = TRUE)
        bw <- max(span * 0.05, 1e-3)
        xs <- seq(from_x, to_x, length.out = n_grid)
        ys <- stats::dnorm(xs, mean = mu, sd = bw)
      } else {
        d <- stats::density(sub, from = from_x, to = to_x, n = n_grid)
        xs <- d$x
        ys <- d$y
      }
      parts[[length(parts) + 1L]] <- data.frame(
        feature = rep(feature_labels[j], length(xs)),
        cluster = rep(cl, length(xs)),
        x       = as.numeric(xs),
        density = as.numeric(ys),
        stringsAsFactors = FALSE
      )
    }
  }
  do.call(rbind, parts)
}

.ml_plot_cluster_densities_single <- function(mat, feature_labels, clusters) {
  df <- .ml_cluster_density_df(mat, feature_labels, clusters)
  cl_dom <- unique(df$cluster)
  c_scale <- .ml_color_scale(cl_dom)
  leg <- jaspGraphsNg::vl_legend(title = "Cluster")
  c_enc <- jaspGraphsNg::vl_n("cluster", title = "Cluster", scale = c_scale, legend = leg)

  area_layer <- jaspGraphsNg::vl_chart() |>
    jaspGraphsNg::vl_mark_area(opacity = 0.38, clip = TRUE) |>
    jaspGraphsNg::vl_encode(
      x     = jaspGraphsNg::vl_q("x", title = "Value", scale = jaspGraphsNg::vl_scale(zero = FALSE)),
      y     = jaspGraphsNg::vl_q("density", title = "Density"),
      color = c_enc
    )
  line_layer <- jaspGraphsNg::vl_chart() |>
    jaspGraphsNg::vl_mark_line(strokeWidth = 1.5, clip = TRUE) |>
    jaspGraphsNg::vl_encode(
      x     = jaspGraphsNg::vl_q("x", title = "Value", scale = jaspGraphsNg::vl_scale(zero = FALSE)),
      y     = jaspGraphsNg::vl_q("density", title = "Density"),
      color = c_enc,
      tooltip = list(
        jaspGraphsNg::vl_tooltip("feature:N", title = "Feature"),
        jaspGraphsNg::vl_tooltip("cluster:N", title = "Cluster"),
        jaspGraphsNg::vl_tooltip("x:Q", title = "Value", format = ".3f"),
        jaspGraphsNg::vl_tooltip("density:Q", title = "Density", format = ".3f")
      )
    )

  panel <- jaspGraphsNg::vl_layer(list(area_layer, line_layer), data = df) |>
    jaspGraphsNg::vl_properties(width = 420L, height = 135L)

  jaspGraphsNg::vl_facet(
    panel,
    row = jaspGraphsNg::vl_n("feature", title = "Feature", sort = as.list(feature_labels))
  ) |>
    jaspGraphsNg::vl_resolve_scale(x = "independent", y = "independent", color = "shared") |>
    jaspGraphsNg::vl_resolve_legend(color = "shared")
}

.ml_plot_cluster_density_feature <- function(values, feature_label, clusters,
                                             width = 420L, height = 280L) {
  df <- .ml_cluster_density_df(matrix(values, ncol = 1L), feature_label, clusters)
  cl_dom <- unique(df$cluster)
  c_scale <- .ml_color_scale(cl_dom)
  leg <- jaspGraphsNg::vl_legend(title = "Cluster")
  c_enc <- jaspGraphsNg::vl_n("cluster", title = "Cluster", scale = c_scale, legend = leg)

  area_layer <- jaspGraphsNg::vl_chart(df) |>
    jaspGraphsNg::vl_mark_area(opacity = 0.4, clip = TRUE) |>
    jaspGraphsNg::vl_encode(
      x     = jaspGraphsNg::vl_q("x", title = feature_label, scale = jaspGraphsNg::vl_scale(zero = FALSE)),
      y     = jaspGraphsNg::vl_q("density", title = "Density"),
      color = c_enc
    )
  line_layer <- jaspGraphsNg::vl_chart(df) |>
    jaspGraphsNg::vl_mark_line(strokeWidth = 1.6, clip = TRUE) |>
    jaspGraphsNg::vl_encode(
      x     = jaspGraphsNg::vl_q("x", title = feature_label, scale = jaspGraphsNg::vl_scale(zero = FALSE)),
      y     = jaspGraphsNg::vl_q("density", title = "Density"),
      color = c_enc,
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

# ── 16. Hierarchical Dendrogram Plot (Pure-R segment extraction, zero ggdendro) ─

.ml_hclust_segments <- function(hc) {
  n <- length(hc$order)
  if (n < 2L) return(list(segments = data.frame(), leaves = data.frame()))
  leaf_x <- integer(n)
  leaf_x[hc$order] <- seq_len(n)

  merge_mat <- hc$merge
  heights <- as.numeric(hc$height)
  m <- nrow(merge_mat)
  node_x <- numeric(m)
  node_h <- numeric(m)
  seg_x1 <- numeric(3L * m)
  seg_y1 <- numeric(3L * m)
  seg_x2 <- numeric(3L * m)
  seg_y2 <- numeric(3L * m)
  k <- 0L

  for (i in seq_len(m)) {
    left <- merge_mat[i, 1L]
    right <- merge_mat[i, 2L]
    xl <- if (left < 0L) leaf_x[-left] else node_x[left]
    yl <- if (left < 0L) 0 else node_h[left]
    xr <- if (right < 0L) leaf_x[-right] else node_x[right]
    yr <- if (right < 0L) 0 else node_h[right]
    h <- heights[i]

    # Left vertical segment
    k <- k + 1L; seg_x1[k] <- xl; seg_y1[k] <- yl; seg_x2[k] <- xl; seg_y2[k] <- h
    # Right vertical segment
    k <- k + 1L; seg_x1[k] <- xr; seg_y1[k] <- yr; seg_x2[k] <- xr; seg_y2[k] <- h
    # Horizontal bridge
    k <- k + 1L; seg_x1[k] <- xl; seg_y1[k] <- h;  seg_x2[k] <- xr; seg_y2[k] <- h

    node_x[i] <- (xl + xr) / 2
    node_h[i] <- h
  }

  leaf_labels <- if (!is.null(hc$labels)) as.character(hc$labels[hc$order]) else as.character(hc$order)
  list(
    segments = data.frame(x1 = seg_x1, y1 = seg_y1, x2 = seg_x2, y2 = seg_y2, stringsAsFactors = FALSE),
    leaves   = data.frame(x = seq_len(n), y = rep(0, n), label = leaf_labels, stringsAsFactors = FALSE)
  )
}

.ml_plot_dendrogram <- function(hc, width = 520L, height = 340L) {
  d <- .ml_hclust_segments(hc)
  segs <- d$segments
  leaves <- d$leaves
  if (nrow(segs) == 0L) return(NULL)
  n <- nrow(leaves)
  x_dom <- c(0.5, n + 0.5)

  seg_layer <- jaspGraphsNg::vl_chart(segs) |>
    jaspGraphsNg::vl_mark_rule(strokeWidth = 1.4, clip = TRUE) |>
    jaspGraphsNg::vl_encode(
      x  = jaspGraphsNg::vl_q("x1", title = "Observations", axis = jaspGraphsNg::vl_axis(labels = FALSE, ticks = FALSE, grid = FALSE),
                              scale = jaspGraphsNg::vl_scale(domain = x_dom)),
      y  = jaspGraphsNg::vl_q("y1", title = "Height"),
      x2 = jaspGraphsNg::vl_field("x2"),
      y2 = jaspGraphsNg::vl_field("y2")
    )

  if (n <= 40L) {
    txt_layer <- jaspGraphsNg::vl_chart(leaves) |>
      jaspGraphsNg::vl_mark_text(angle = 270L, align = "right", baseline = "middle", dx = -4L, fontSize = 9L, clip = TRUE) |>
      jaspGraphsNg::vl_encode(
        x    = jaspGraphsNg::vl_q("x", title = "Observations", axis = jaspGraphsNg::vl_axis(labels = FALSE, ticks = FALSE, grid = FALSE),
                                 scale = jaspGraphsNg::vl_scale(domain = x_dom)),
        y    = jaspGraphsNg::vl_q("y", title = "Height"),
        text = jaspGraphsNg::vl_text("label")
      )
    return(jaspGraphsNg::vl_layer(list(seg_layer, txt_layer)) |>
      jaspGraphsNg::vl_properties(width = as.integer(width), height = as.integer(height)))
  }

  jaspGraphsNg::vl_properties(seg_layer, width = as.integer(width), height = as.integer(height))
}

# ══════════════════════════════════════════════════════════════════════════════
# Reusable Classification Plot Helpers (Ready for Part 2 / B8-3b)
# ══════════════════════════════════════════════════════════════════════════════

# A. Multi-Class / Binary ROC Curves Plot
.ml_plot_roc_curves <- function(roc_df, target_label = "Class",
                                width = 460L, height = 340L) {
  # roc_df: data.frame(fpr, tpr, class_label, order)
  cls_dom <- unique(as.character(roc_df$class_label))
  c_scale <- .ml_color_scale(cls_dom)
  leg <- jaspGraphsNg::vl_legend(title = target_label)
  x_enc <- jaspGraphsNg::vl_q("fpr", title = "False Positive Rate", scale = jaspGraphsNg::vl_scale(domain = c(0, 1)))
  y_enc <- jaspGraphsNg::vl_q("tpr", title = "True Positive Rate", scale = jaspGraphsNg::vl_scale(domain = c(0, 1)))
  c_enc <- jaspGraphsNg::vl_n("class_label", title = target_label, scale = c_scale, legend = leg)

  diag_layer <- jaspGraphsNg::vl_chart(data.frame(fpr = c(0, 1), tpr = c(0, 1))) |>
    jaspGraphsNg::vl_mark_line(strokeDash = c(5, 4), opacity = 0.6, strokeWidth = 1.3, clip = TRUE) |>
    jaspGraphsNg::vl_encode(x = x_enc, y = y_enc)

  curve_layer <- jaspGraphsNg::vl_chart(roc_df) |>
    jaspGraphsNg::vl_mark_line(strokeWidth = 2, clip = TRUE) |>
    jaspGraphsNg::vl_encode(
      x     = x_enc,
      y     = y_enc,
      color = c_enc,
      order = jaspGraphsNg::vl_q("order"),
      tooltip = list(
        jaspGraphsNg::vl_tooltip("class_label:N", title = target_label),
        jaspGraphsNg::vl_tooltip("fpr:Q", title = "FPR", format = ".3f"),
        jaspGraphsNg::vl_tooltip("tpr:Q", title = "TPR", format = ".3f")
      )
    )

  perf_pt <- jaspGraphsNg::vl_chart(data.frame(fpr = 0, tpr = 1, lbl = "Perfect")) |>
    jaspGraphsNg::vl_mark_point(filled = TRUE, size = 65L, clip = TRUE) |>
    jaspGraphsNg::vl_encode(x = x_enc, y = y_enc)

  jaspGraphsNg::vl_layer(list(diag_layer, curve_layer, perf_pt)) |>
    jaspGraphsNg::vl_resolve_scale(color = "shared") |>
    jaspGraphsNg::vl_resolve_legend(color = "shared") |>
    jaspGraphsNg::vl_properties(width = as.integer(width), height = as.integer(height))
}

# B. Andrews Curves Plot (Fourier expansion across [-pi, pi])
.ml_plot_andrews_curves <- function(andrews_df, target_label = "Class",
                                    width = 480L, height = 320L) {
  # andrews_df: data.frame(t, value, obs_id, class_label)
  cls_dom <- unique(as.character(andrews_df$class_label))
  c_scale <- .ml_color_scale(cls_dom)
  leg <- jaspGraphsNg::vl_legend(title = target_label)

  jaspGraphsNg::vl_chart(andrews_df) |>
    jaspGraphsNg::vl_mark_line(strokeWidth = 1.1, opacity = 0.45, clip = TRUE) |>
    jaspGraphsNg::vl_encode(
      x      = jaspGraphsNg::vl_q("t", title = "t", scale = jaspGraphsNg::vl_scale(domain = c(-pi, pi))),
      y      = jaspGraphsNg::vl_q("value", title = "f(t)"),
      color  = jaspGraphsNg::vl_n("class_label", title = target_label, scale = c_scale, legend = leg),
      detail = jaspGraphsNg::vl_n("obs_id"),
      tooltip = list(
        jaspGraphsNg::vl_tooltip("class_label:N", title = target_label),
        jaspGraphsNg::vl_tooltip("t:Q", format = ".2f"),
        jaspGraphsNg::vl_tooltip("value:Q", format = ".3f")
      )
    ) |>
    jaspGraphsNg::vl_properties(width = as.integer(width), height = as.integer(height))
}

# C. 2D Decision Boundary Grid + Points Plot
.ml_plot_decision_boundary <- function(grid_df, points_df = NULL,
                                       x_label, y_label,
                                       target_label = "Class",
                                       class_levels = NULL,
                                       show_points = TRUE,
                                       show_legend = TRUE,
                                       width = 440L, height = 340L) {
  # grid_df: data.frame(x, y, pred_class); points_df: data.frame(x, y, obs_class, [_row_id])
  obs_dom <- unique(c(as.character(grid_df$pred_class),
                      if (!is.null(points_df)) as.character(points_df$obs_class) else character(0)))
  cls_dom <- if (!is.null(class_levels) && length(class_levels) > 0L) {
    unique(c(as.character(class_levels), obs_dom))
  } else {
    obs_dom
  }
  c_scale <- .ml_color_scale(cls_dom)
  leg <- if (isTRUE(show_legend)) jaspGraphsNg::vl_legend(title = target_label) else NULL

  # Use quantitative rect (x1/x2, y1/y2) so tile and point layers share quantitative axes cleanly
  ux <- sort(unique(as.numeric(grid_df$x)))
  uy <- sort(unique(as.numeric(grid_df$y)))
  dx <- if (length(ux) > 1L) stats::median(diff(ux)) / 2 else 0.5
  dy <- if (length(uy) > 1L) stats::median(diff(uy)) / 2 else 0.5
  rect_df <- data.frame(
    x1         = as.numeric(grid_df$x) - dx,
    x2         = as.numeric(grid_df$x) + dx,
    y1         = as.numeric(grid_df$y) - dy,
    y2         = as.numeric(grid_df$y) + dy,
    pred_class = as.character(grid_df$pred_class),
    stringsAsFactors = FALSE
  )
  x_dom <- range(c(rect_df$x1, rect_df$x2))
  y_dom <- range(c(rect_df$y1, rect_df$y2))

  tile_layer <- jaspGraphsNg::vl_chart(rect_df) |>
    jaspGraphsNg::vl_mark_rect(opacity = 0.28, clip = TRUE) |>
    jaspGraphsNg::vl_encode(
      x     = jaspGraphsNg::vl_q("x1", title = x_label, scale = jaspGraphsNg::vl_scale(domain = x_dom)),
      x2    = jaspGraphsNg::vl_field("x2"),
      y     = jaspGraphsNg::vl_q("y1", title = y_label, scale = jaspGraphsNg::vl_scale(domain = y_dom)),
      y2    = jaspGraphsNg::vl_field("y2"),
      color = jaspGraphsNg::vl_n("pred_class", title = target_label, scale = c_scale, legend = leg)
    )

  layers <- list(tile_layer)
  if (isTRUE(show_points) && !is.null(points_df) && nrow(points_df) > 0L) {
    pts_layer <- jaspGraphsNg::vl_chart(points_df) |>
      jaspGraphsNg::vl_mark_point(filled = TRUE, size = 54L, opacity = 0.9, clip = TRUE) |>
      jaspGraphsNg::vl_encode(
        x     = jaspGraphsNg::vl_q("x", title = x_label, scale = jaspGraphsNg::vl_scale(domain = x_dom)),
        y     = jaspGraphsNg::vl_q("y", title = y_label, scale = jaspGraphsNg::vl_scale(domain = y_dom)),
        color = jaspGraphsNg::vl_n("obs_class", title = target_label, scale = c_scale, legend = leg),
        tooltip = list(
          jaspGraphsNg::vl_tooltip("obs_class:N", title = target_label),
          jaspGraphsNg::vl_tooltip("x:Q", title = x_label, format = ".3f"),
          jaspGraphsNg::vl_tooltip("y:Q", title = y_label, format = ".3f")
        )
      )
    layers[[length(layers) + 1L]] <- pts_layer
  }

  chart <- jaspGraphsNg::vl_layer(layers)
  if (isTRUE(show_legend)) {
    chart <- chart |>
      jaspGraphsNg::vl_resolve_scale(color = "shared") |>
      jaspGraphsNg::vl_resolve_legend(color = "shared")
  }
  jaspGraphsNg::vl_properties(chart, width = as.integer(width), height = as.integer(height))
}

# D. Confusion Matrix Heatmap
.ml_plot_confusion_heatmap <- function(row_labels, col_labels, counts_matrix,
                                       value_label = "Count",
                                       value_format = ".0f",
                                       x_label = "Predicted",
                                       y_label = "Observed",
                                       width = 400L, height = 340L) {
  mat <- if (is.matrix(counts_matrix) || is.table(counts_matrix)) {
    matrix(as.numeric(counts_matrix), nrow = nrow(counts_matrix), ncol = ncol(counts_matrix))
  } else {
    as.numeric(counts_matrix)
  }
  max_v <- max(as.numeric(mat), na.rm = TRUE)
  if (!is.finite(max_v) || max_v <= 0) max_v <- 1
  jaspGraphsNg::jg_heatmap(
    row_labels   = as.character(row_labels),
    col_labels   = as.character(col_labels),
    values       = mat,
    value_label  = value_label,
    x_label      = x_label,
    y_label      = y_label,
    annotate     = TRUE,
    value_format = value_format,
    color_scheme = "blues",
    domain       = c(0, max_v),
    width        = as.integer(width),
    height       = as.integer(height)
  )
}

# E. Linear Discriminant Matrix Plot (1D density for binary, K-1 matrix for multiclass)
.ml_plot_lda_matrix <- function(ld_scores, classes, target_label = "Class",
                                plot_densities = TRUE, plot_statistics = TRUE,
                                max_dims = 5L) {
  ld_mat <- as.matrix(ld_scores)
  if (ncol(ld_mat) < 1L) return(NULL)
  d_use <- min(ncol(ld_mat), as.integer(max_dims))
  ld_names <- colnames(ld_mat)[seq_len(d_use)]
  if (is.null(ld_names)) ld_names <- sprintf("LD%d", seq_len(d_use))

  cl_chr <- as.character(classes)
  cl_dom <- if (is.factor(classes)) levels(classes) else unique(cl_chr)
  c_scale <- .ml_color_scale(cl_dom)
  leg <- jaspGraphsNg::vl_legend(title = target_label)
  c_enc <- jaspGraphsNg::vl_n("class_label", title = target_label, scale = c_scale, legend = leg)

  make_kde_panel <- function(col_idx, panel_w, panel_h) {
    vals <- as.numeric(ld_mat[, col_idx])
    rng <- range(vals, finite = TRUE)
    span <- diff(rng)
    if (!is.finite(span) || span <= 0) span <- 1
    from_x <- rng[1L] - 0.15 * span
    to_x <- rng[2L] + 0.15 * span
    parts <- list()
    for (cl in cl_dom) {
      sub <- vals[cl_chr == cl]
      sub <- sub[is.finite(sub)]
      if (length(sub) < 2L || stats::sd(sub) <= 0) {
        mu <- if (length(sub) >= 1L) mean(sub) else mean(vals, na.rm = TRUE)
        bw <- max(span * 0.05, 1e-3)
        xs <- seq(from_x, to_x, length.out = 80L)
        ys <- stats::dnorm(xs, mean = mu, sd = bw)
      } else {
        d <- stats::density(sub, from = from_x, to = to_x, n = 80L)
        xs <- d$x; ys <- d$y
      }
      parts[[length(parts) + 1L]] <- data.frame(
        x = as.numeric(xs), density = as.numeric(ys),
        class_label = rep(cl, length(xs)), stringsAsFactors = FALSE
      )
    }
    df_k <- do.call(rbind, parts)
    x_enc <- jaspGraphsNg::vl_q("x", title = ld_names[col_idx], scale = jaspGraphsNg::vl_scale(zero = FALSE))
    y_enc <- jaspGraphsNg::vl_q("density", title = "Density")

    a_layer <- jaspGraphsNg::vl_chart(df_k) |>
      jaspGraphsNg::vl_mark_area(opacity = 0.35, clip = TRUE) |>
      jaspGraphsNg::vl_encode(x = x_enc, y = y_enc, color = c_enc)
    l_layer <- jaspGraphsNg::vl_chart(df_k) |>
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

  # Binary target: 1 Linear Discriminant -> single density panel
  if (d_use == 1L) {
    if (!isTRUE(plot_densities)) return(NULL)
    return(make_kde_panel(1L, 460L, 320L))
  }

  if (!isTRUE(plot_densities) && !isTRUE(plot_statistics)) return(NULL)

  cell_sz <- max(160L, min(240L, as.integer(560L / d_use)))
  # If only scatter plots requested (no densities), build lower-triangular scatter matrix
  if (!isTRUE(plot_densities) && isTRUE(plot_statistics)) {
    row_charts <- list()
    for (r in 2:d_use) {
      col_charts <- list()
      for (c_i in 1:(r - 1L)) {
        df_s <- data.frame(
          x = as.numeric(ld_mat[, c_i]),
          y = as.numeric(ld_mat[, r]),
          class_label = cl_chr,
          stringsAsFactors = FALSE
        )
        p_s <- jaspGraphsNg::vl_chart(df_s) |>
          jaspGraphsNg::vl_mark_point(filled = TRUE, size = 44L, opacity = 0.82, clip = TRUE) |>
          jaspGraphsNg::vl_encode(
            x     = jaspGraphsNg::vl_q("x", title = ld_names[c_i], scale = jaspGraphsNg::vl_scale(zero = FALSE)),
            y     = jaspGraphsNg::vl_q("y", title = ld_names[r], scale = jaspGraphsNg::vl_scale(zero = FALSE)),
            color = c_enc,
            tooltip = list(
              jaspGraphsNg::vl_tooltip("class_label:N", title = target_label),
              jaspGraphsNg::vl_tooltip("x:Q", title = ld_names[c_i], format = ".3f"),
              jaspGraphsNg::vl_tooltip("y:Q", title = ld_names[r], format = ".3f")
            )
          ) |>
          jaspGraphsNg::vl_properties(width = cell_sz, height = cell_sz)
        col_charts[[length(col_charts) + 1L]] <- p_s
      }
      row_charts[[length(row_charts) + 1L]] <- if (length(col_charts) == 1L) col_charts[[1L]] else jaspGraphsNg::vl_hconcat(col_charts, spacing = 12L)
    }
    if (length(row_charts) == 1L) return(row_charts[[1L]])
    return(jaspGraphsNg::vl_vconcat(row_charts, spacing = 12L) |>
      jaspGraphsNg::vl_resolve_scale(color = "shared") |>
      jaspGraphsNg::vl_resolve_legend(color = "shared"))
  }

  # If only densities requested: horizontal row of LD densities
  if (isTRUE(plot_densities) && !isTRUE(plot_statistics)) {
    dens_list <- lapply(seq_len(d_use), function(j) make_kde_panel(j, cell_sz, cell_sz))
    return(jaspGraphsNg::vl_hconcat(dens_list, spacing = 14L) |>
      jaspGraphsNg::vl_resolve_scale(color = "shared") |>
      jaspGraphsNg::vl_resolve_legend(color = "shared"))
  }

  # Full matrix: diagonal = KDE densities, off-diagonal = pairwise LD scatter plots
  row_charts <- list()
  for (r in seq_len(d_use)) {
    col_charts <- list()
    for (c_i in seq_len(d_use)) {
      if (r == c_i) {
        col_charts[[c_i]] <- make_kde_panel(r, cell_sz, cell_sz)
      } else {
        df_s <- data.frame(
          x = as.numeric(ld_mat[, c_i]),
          y = as.numeric(ld_mat[, r]),
          class_label = cl_chr,
          stringsAsFactors = FALSE
        )
        col_charts[[c_i]] <- jaspGraphsNg::vl_chart(df_s) |>
          jaspGraphsNg::vl_mark_point(filled = TRUE, size = 40L, opacity = 0.8, clip = TRUE) |>
          jaspGraphsNg::vl_encode(
            x     = jaspGraphsNg::vl_q("x", title = ld_names[c_i], scale = jaspGraphsNg::vl_scale(zero = FALSE)),
            y     = jaspGraphsNg::vl_q("y", title = ld_names[r], scale = jaspGraphsNg::vl_scale(zero = FALSE)),
            color = c_enc,
            tooltip = list(
              jaspGraphsNg::vl_tooltip("class_label:N", title = target_label),
              jaspGraphsNg::vl_tooltip("x:Q", title = ld_names[c_i], format = ".3f"),
              jaspGraphsNg::vl_tooltip("y:Q", title = ld_names[r], format = ".3f")
            )
          ) |>
          jaspGraphsNg::vl_properties(width = cell_sz, height = cell_sz)
      }
    }
    row_charts[[r]] <- jaspGraphsNg::vl_hconcat(col_charts, spacing = 12L)
  }
  jaspGraphsNg::vl_vconcat(row_charts, spacing = 12L) |>
    jaspGraphsNg::vl_resolve_scale(color = "shared") |>
    jaspGraphsNg::vl_resolve_legend(color = "shared")
}
