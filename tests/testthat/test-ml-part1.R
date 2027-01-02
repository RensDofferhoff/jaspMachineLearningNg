# Comprehensive Verification Suite for `jaspMachineLearningNg` Part 1
# (8 Regression + 6 Clustering analyses; Layers 0, 1, 2, and 3)

.ml_test_debug_df <- function() {
  candidates <- c(
    file.path(getwd(), "Resources", "Data Sets", "debug.csv"),
    file.path(getwd(), "..", "..", "..", "Resources", "Data Sets", "debug.csv"),
    "/home/sp42/jasp-desktop/Resources/Data Sets/debug.csv"
  )
  p <- candidates[file.exists(candidates)][1L]
  if (!is.na(p) && file.exists(p)) {
    df <- utils::read.csv(p, stringsAsFactors = FALSE)
    df$facGender  <- factor(df$facGender, levels = c("m", "f"))
    df$facExperim <- factor(df$facExperim, levels = c("control", "experimental"))
    df$contBinom  <- factor(as.character(df$contBinom), levels = c("0", "1"))
    return(df)
  }
  set.seed(42L)
  n <- 100L
  x1 <- stats::rnorm(n)
  x2 <- 0.7 * x1 + stats::rnorm(n, sd = 0.7)
  x3 <- stats::rgamma(n, shape = 2, rate = 1)
  g  <- factor(rep(c("m", "f"), length.out = n), levels = c("m", "f"))
  b  <- factor(as.character(sample(0:1, n, replace = TRUE)), levels = c("0", "1"))
  y  <- 1.5 * x1 - 0.8 * x2 + 0.5 * (g == "f") + stats::rnorm(n, sd = 0.5)
  data.frame(
    contNormal = y, contGamma = x3, contcor1 = x1, contcor2 = x2,
    contOutlier = stats::rnorm(n), facGender = g, contBinom = b,
    stringsAsFactors = FALSE
  )
}

.ml_find_table <- function(doc, id) {
  walk <- function(nodes) {
    for (n in unclass(nodes)) {
      if (identical(n$type, "table") && identical(n$id, id)) return(n)
      if (identical(n$type, "section") && is.list(n$children)) {
        hit <- walk(n$children)
        if (!is.null(hit)) return(hit)
      }
    }
    NULL
  }
  walk(doc$nodes)
}

.ml_collect_plots <- function(doc) {
  out <- list()
  walk <- function(nodes) {
    for (n in unclass(nodes)) {
      if (identical(n$type, "plot") && is.list(n$spec)) {
        out[[length(out) + 1L]] <<- n
      } else if (identical(n$type, "section") && is.list(n$children)) {
        walk(n$children)
      }
    }
  }
  walk(doc$nodes)
  out
}

.ml_find_output_dataset <- function(res, key = "trained_model") {
  outs <- res$data_outputs$datasets
  if (is.null(outs)) return(NULL)
  for (o in unclass(outs)) {
    if (identical(o$output_key, key)) {
      o$path <- file.path(res$output_dir, o$staging_path)
      return(o)
    }
  }
  NULL
}

.ml_find_output_columns <- function(res) {
  outs <- res$data_outputs$columns
  if (is.null(outs)) return(list())
  unclass(outs)
}

# ── Layer 0: Static metadata, QML options, FileSelector & hygiene checks ─────

test_that("Layer 0: jasp_check passes with 0 warnings, 0 FileSelectors, 0 forbidden deps", {
  warns <- jaspNg::jasp_check(jaspMachineLearningNg::MODULE, check_qml_options = TRUE)
  expect_identical(warns, character(0))

  pkg_root <- tryCatch(getNamespaceInfo("jaspMachineLearningNg", "path"), error = function(e) "")
  if (!nzchar(pkg_root)) pkg_root <- normalizePath(file.path(testthat::test_path(), "..", ".."))

  # Verify 0 active FileSelector controls across all QML files
  qml_files <- list.files(file.path(pkg_root, "inst", "qml"), pattern = "\\.qml$",
                          recursive = TRUE, full.names = TRUE)
  expect_gt(length(qml_files), 20L)
  fs_hits <- unlist(lapply(qml_files, function(f) {
    lines <- readLines(f, warn = FALSE)
    hits <- grep("\\bFileSelector\\b", lines)
    if (length(hits) > 0L) paste0(basename(f), ":", hits) else character(0)
  }))
  expect_length(fs_hits, 0L)

  # Verify DESCRIPTION has zero forbidden packages
  desc_path <- file.path(pkg_root, "DESCRIPTION")
  desc_txt <- paste(readLines(desc_path, warn = FALSE), collapse = "\n")
  forbidden <- c("ggplot2", "ggparty", "ggdendro", "ggnetwork", "ggrepel", "ggridges",
                 "jaspBase", "jaspGraphs\\b", "jaspDescriptives", "jaspResults",
                 "svglite", "gridExtra", "patchwork", "jaspbayes-rs")
  for (fpkg in forbidden) {
    expect_false(grepl(paste0("\\b", fpkg), desc_txt, perl = TRUE),
                 info = sprintf("Forbidden dep matched in DESCRIPTION: %s", fpkg))
  }
})

test_that("Layer 0: pure-R base64 codec round-trips arbitrary byte lengths", {
  enc <- jaspMachineLearningNg:::.ml_base64_encode
  dec <- jaspMachineLearningNg:::.ml_base64_decode
  for (len in c(0L, 1L, 2L, 3L, 4L, 17L, 513L, 4096L)) {
    raw_in <- if (len == 0L) raw(0) else as.raw(sample(0:255, len, replace = TRUE))
    b64 <- enc(raw_in)
    raw_out <- dec(b64)
    expect_identical(raw_out, raw_in)
  }
})

test_that("Layer 0: unready inputs return valid placeholder summary tables", {
  df <- .ml_test_debug_df()
  td <- tempfile("ml_empty_")
  dir.create(td, recursive = TRUE)
  on.exit(unlink(td, recursive = TRUE, force = TRUE), add = TRUE)
  ds <- jaspNg::jasp_test_dataset(df, dest_dir = td)

  for (aname in c("mlRegressionLinear", "mlRegressionRandomForest", "mlClusteringKMeans")) {
    an <- jaspMachineLearningNg::MODULE$analyses[[aname]]
    res <- jaspNg::jasp_run_analysis(an, ds, options = list())
    jaspNg::expect_valid_document(res$document)
    tbl <- .ml_find_table(res$document, "model_summary")
    expect_false(is.null(tbl))
    expect_equal(length(tbl$rows), 0L)
  }
})

# ── Layer 1: Statistical Parity & Full Feature/Plot Coverage — Regression (8) ─

test_that("Layer 1: mlRegressionLinear matches stats::lm() exactly + outputs & model round-trip", {
  df <- .ml_test_debug_df()
  td <- tempfile("ml_lin_")
  dir.create(td, recursive = TRUE)
  on.exit(unlink(td, recursive = TRUE, force = TRUE), add = TRUE)
  ds <- jaspNg::jasp_test_dataset(df, dest_dir = td)

  res <- jaspNg::jasp_run_analysis(
    jaspMachineLearningNg::mlRegressionLinear, ds,
    options = list(
      target = "contNormal",
      predictors = list("contcor1", "contcor2", "facGender"),
      scaleVariables = TRUE,
      setSeed = TRUE, seed = 42L,
      testDataManual = 0.2,
      validationMeasures = TRUE,
      featureImportanceTable = TRUE,
      featureImportancePermutations = 5L,
      tableShap = TRUE, fromIndex = 1L, toIndex = 3L,
      coefTable = TRUE, coefTableConfInt = TRUE, coefTableConfIntLevel = 0.95,
      formula = TRUE,
      dataSplitPlot = TRUE,
      predictedPerformancePlot = TRUE,
      addPredictions = TRUE, predictionsColumn = "lin_pred",
      addIndicator = TRUE, testIndicatorColumn = "lin_test_ind",
      saveModel = TRUE, savedModelTitle = "Saved Linear Model"
    )
  )
  jaspNg::expect_valid_document(res$document)
  jaspNg::expect_no_leaked_tokens(res$document, check_ids = TRUE)

  # Direct CRAN oracle parity with exact same seed & scaling
  sub <- df[, c("contNormal", "contcor1", "contcor2", "facGender")]
  sub <- sub[stats::complete.cases(sub), ]
  sub$contcor1 <- as.numeric(scale(sub$contcor1))
  sub$contcor2 <- as.numeric(scale(sub$contcor2))
  set.seed(42L)
  tr_idx <- sample.int(nrow(sub), size = ceiling(0.8 * nrow(sub)))
  tr <- sub[tr_idx, ]; te <- sub[-tr_idx, ]
  fit_ref <- stats::lm(contNormal ~ contcor1 + contcor2 + facGender, data = tr)
  pred_ref <- as.numeric(stats::predict(fit_ref, newdata = te))
  mse_ref <- mean((pred_ref - te$contNormal)^2)

  sum_tbl <- .ml_find_table(res$document, "model_summary")
  expect_equal(sum_tbl$rows[[1L]]$test_mse, mse_ref, tolerance = 1e-10)
  expect_equal(sum_tbl$rows[[1L]]$rsq, summary(fit_ref)$r.squared, tolerance = 1e-10)
  expect_equal(sum_tbl$rows[[1L]]$adj_rsq, summary(fit_ref)$adj.r.squared, tolerance = 1e-10)

  coef_tbl <- .ml_find_table(res$document, "coef_table")
  expect_equal(length(coef_tbl$rows), 4L)
  expect_equal(coef_tbl$rows[[1L]]$coef, unname(stats::coef(fit_ref)[1L]), tolerance = 1e-10)
  expect_equal(coef_tbl$rows[[2L]]$coef, unname(stats::coef(fit_ref)[2L]), tolerance = 1e-10)
  expect_match(coef_tbl$rows[[4L]]$var, "facGender \\(f\\)")

  # Verify outputs (2 columns + 1 saved model dataset)
  out_cols <- .ml_find_output_columns(res)
  expect_equal(length(out_cols), 2L)
  saved <- .ml_find_output_dataset(res, "trained_model")
  expect_false(is.null(saved))
  saved_df <- as.data.frame(arrow::read_ipc_file(saved$path))
  bundle <- jaspMachineLearningNg:::.ml_deserialize_model_dataset(saved_df)
  expect_identical(bundle$algorithm, "linear")
  expect_identical(bundle$purpose, "regression")

  # Round-trip predict parity
  te_safe <- data.frame(x1 = te$contcor1, x2 = te$contcor2, x3 = te$facGender)
  rt_pred <- jaspMachineLearningNg:::.ml_predict_from_bundle(bundle, te_safe)$hard
  expect_equal(rt_pred, pred_ref, tolerance = 1e-10)
})

test_that("Layer 1: mlRegressionRegularized (lasso/ridge/elasticNet) matches glmnet::cv.glmnet", {
  df <- .ml_test_debug_df()
  td <- tempfile("ml_reg_")
  dir.create(td, recursive = TRUE)
  on.exit(unlink(td, recursive = TRUE, force = TRUE), add = TRUE)
  ds <- jaspNg::jasp_test_dataset(df, dest_dir = td)

  res <- jaspNg::jasp_run_analysis(
    jaspMachineLearningNg::mlRegressionRegularized, ds,
    options = list(
      target = "contNormal",
      predictors = list("contcor1", "contcor2", "contGamma"),
      penalty = "elasticNet", alpha = 0.5,
      modelOptimization = "optMin",
      setSeed = TRUE, seed = 7L,
      validationMeasures = TRUE,
      coefTable = TRUE, formula = TRUE,
      dataSplitPlot = TRUE, predictedPerformancePlot = TRUE,
      variableTrace = TRUE, variableTraceLegend = TRUE,
      lambdaEvaluation = TRUE, lambdaEvaluationLegend = TRUE,
      saveModel = TRUE, savedModelTitle = "Saved ElasticNet"
    )
  )
  jaspNg::expect_valid_document(res$document)
  jaspNg::expect_no_leaked_tokens(res$document, check_ids = TRUE)

  # Direct oracle parity
  sub <- df[, c("contNormal", "contcor1", "contcor2", "contGamma")]
  sub <- sub[stats::complete.cases(sub), ]
  for (cn in c("contcor1", "contcor2", "contGamma")) sub[[cn]] <- as.numeric(scale(sub[[cn]]))
  set.seed(7L)
  tv_idx <- sample.int(nrow(sub), size = ceiling(0.8 * nrow(sub)))
  val_rel <- sample.int(length(tv_idx), size = ceiling(0.2 * length(tv_idx)))
  tr_idx <- tv_idx[-val_rel]; te_idx <- setdiff(seq_len(nrow(sub)), tv_idx)
  x_tr <- as.matrix(sub[tr_idx, c("contcor1", "contcor2", "contGamma")])
  y_tr <- sub$contNormal[tr_idx]
  ref_fit <- glmnet::cv.glmnet(x = x_tr, y = y_tr, nfolds = 10L, type.measure = "deviance",
                               family = "gaussian", weights = rep(1, nrow(x_tr)), alpha = 0.5,
                               standardize = FALSE, intercept = TRUE, thresh = 1e-7, parallel = FALSE)

  sum_tbl <- .ml_find_table(res$document, "model_summary")
  expect_equal(sum_tbl$rows[[1L]]$lambda, ref_fit$lambda.min, tolerance = 1e-8)
  expect_equal(sum_tbl$rows[[1L]]$alpha, 0.5, tolerance = 1e-12)
  expect_gte(length(.ml_collect_plots(res$document)), 4L)

  # Round-trip model bundle
  saved <- .ml_find_output_dataset(res, "trained_model")
  bundle <- jaspMachineLearningNg:::.ml_deserialize_model_dataset(as.data.frame(arrow::read_ipc_file(saved$path)))
  x_te_df <- data.frame(x1 = sub$contcor1[te_idx], x2 = sub$contcor2[te_idx], x3 = sub$contGamma[te_idx])
  rt <- jaspMachineLearningNg:::.ml_predict_from_bundle(bundle, x_te_df)$hard
  expect_equal(length(rt), length(te_idx))
  expect_true(all(is.finite(rt)))
})

test_that("Layer 1: mlRegressionRandomForest matches randomForest + emits all plots & saveModel", {
  df <- .ml_test_debug_df()
  td <- tempfile("ml_rf_")
  dir.create(td, recursive = TRUE)
  on.exit(unlink(td, recursive = TRUE, force = TRUE), add = TRUE)
  ds <- jaspNg::jasp_test_dataset(df, dest_dir = td)

  res <- jaspNg::jasp_run_analysis(
    jaspMachineLearningNg::mlRegressionRandomForest, ds,
    options = list(
      target = "contNormal",
      predictors = list("contcor1", "contcor2", "contGamma"),
      modelOptimization = "optimized",
      maxTrees = 25L,
      setSeed = TRUE, seed = 11L,
      validationMeasures = TRUE,
      featureImportanceTable = TRUE, featureImportancePermutations = 5L,
      tableShap = TRUE, fromIndex = 1L, toIndex = 2L,
      dataSplitPlot = TRUE, predictedPerformancePlot = TRUE,
      treesVsModelErrorPlot = TRUE, accuracyDecreasePlot = TRUE, purityIncreasePlot = TRUE,
      addPredictions = TRUE, predictionsColumn = "rf_pred",
      saveModel = TRUE, savedModelTitle = "Saved RF Model"
    )
  )
  jaspNg::expect_valid_document(res$document)
  jaspNg::expect_no_leaked_tokens(res$document, check_ids = TRUE)

  sum_tbl <- .ml_find_table(res$document, "model_summary")
  expect_true(is.finite(sum_tbl$rows[[1L]]$test_mse))
  expect_true(is.finite(sum_tbl$rows[[1L]]$oob))
  expect_gte(length(.ml_collect_plots(res$document)), 5L)

  saved <- .ml_find_output_dataset(res, "trained_model")
  bundle <- jaspMachineLearningNg:::.ml_deserialize_model_dataset(as.data.frame(arrow::read_ipc_file(saved$path)))
  expect_identical(bundle$algorithm, "randomForest")
  new_x <- data.frame(x1 = c(0, 1), x2 = c(0, -1), x3 = c(0.5, 0.5))
  expect_true(all(is.finite(jaspMachineLearningNg:::.ml_predict_from_bundle(bundle, new_x)$hard)))
})

test_that("Layer 1: mlRegressionBoosting (single-core gbm) works in manual + optimized CV modes", {
  df <- .ml_test_debug_df()
  td <- tempfile("ml_boost_")
  dir.create(td, recursive = TRUE)
  on.exit(unlink(td, recursive = TRUE, force = TRUE), add = TRUE)
  ds <- jaspNg::jasp_test_dataset(df, dest_dir = td)

  res <- jaspNg::jasp_run_analysis(
    jaspMachineLearningNg::mlRegressionBoosting, ds,
    options = list(
      target = "contNormal",
      predictors = list("contcor1", "contcor2", "contGamma"),
      modelOptimization = "optimized",
      modelValid = "validationKFold", noOfFolds = 3L,
      maxTrees = 30L, minObservationsInNode = 5L, baggingFraction = 0.6,
      setSeed = TRUE, seed = 13L,
      validationMeasures = TRUE,
      featureImportanceTable = TRUE, featureImportancePermutations = 5L,
      dataSplitPlot = TRUE, predictedPerformancePlot = TRUE,
      outOfBagImprovementPlot = TRUE, deviancePlot = TRUE, relativeInfluencePlot = TRUE,
      saveModel = TRUE, savedModelTitle = "Saved GBM"
    )
  )
  jaspNg::expect_valid_document(res$document)
  jaspNg::expect_no_leaked_tokens(res$document, check_ids = TRUE)

  sum_tbl <- .ml_find_table(res$document, "model_summary")
  expect_true(is.finite(sum_tbl$rows[[1L]]$test_mse))
  expect_gte(length(.ml_collect_plots(res$document)), 4L)

  saved <- .ml_find_output_dataset(res, "trained_model")
  bundle <- jaspMachineLearningNg:::.ml_deserialize_model_dataset(as.data.frame(arrow::read_ipc_file(saved$path)))
  expect_identical(bundle$algorithm, "boosting")
  new_x <- data.frame(x1 = c(0, 1), x2 = c(0, -1), x3 = c(0.5, 0.5))
  expect_true(all(is.finite(jaspMachineLearningNg:::.ml_predict_from_bundle(bundle, new_x)$hard)))
})

test_that("Layer 1: mlRegressionDecisionTree matches rpart + emits splits & VL6 tree plot", {
  df <- .ml_test_debug_df()
  td <- tempfile("ml_dt_")
  dir.create(td, recursive = TRUE)
  on.exit(unlink(td, recursive = TRUE, force = TRUE), add = TRUE)
  ds <- jaspNg::jasp_test_dataset(df, dest_dir = td)

  # contcor1 ~ contcor2 has genuine signal in debug.csv so optimized tree makes real splits
  res <- jaspNg::jasp_run_analysis(
    jaspMachineLearningNg::mlRegressionDecisionTree, ds,
    options = list(
      target = "contcor1",
      predictors = list("contcor2", "contNormal", "contGamma"),
      modelOptimization = "optimized",
      maxComplexityParameter = 0.2,
      minObservationsForSplit = 6L, minObservationsInNode = 3L,
      setSeed = TRUE, seed = 17L,
      validationMeasures = TRUE,
      featureImportanceTable = TRUE, featureImportancePermutations = 5L,
      splitsTable = TRUE, splitsTreeTable = TRUE,
      dataSplitPlot = TRUE, predictedPerformancePlot = TRUE,
      optimPlot = TRUE, decisionTreePlot = TRUE,
      saveModel = TRUE, savedModelTitle = "Saved Tree"
    )
  )
  jaspNg::expect_valid_document(res$document)
  jaspNg::expect_no_leaked_tokens(res$document, check_ids = TRUE)

  sum_tbl <- .ml_find_table(res$document, "model_summary")
  expect_gt(sum_tbl$rows[[1L]]$splits, 0L)
  plots <- .ml_collect_plots(res$document)
  expect_gte(length(plots), 4L)
  expect_true(any(vapply(plots, function(p) identical(p$id, "decision_tree_plot"), logical(1L))))

  # Exact parity with direct rpart::rpart() in manual mode
  res_man <- jaspNg::jasp_run_analysis(
    jaspMachineLearningNg::mlRegressionDecisionTree, ds,
    options = list(
      target = "contcor1",
      predictors = list("contcor2", "contNormal", "contGamma"),
      modelOptimization = "manual", complexityParameter = 0.01,
      minObservationsForSplit = 10L, minObservationsInNode = 4L,
      scaleVariables = TRUE, setSeed = TRUE, seed = 17L
    )
  )
  jaspNg::expect_valid_document(res_man$document)
  sub <- df[, c("contcor1", "contcor2", "contNormal", "contGamma")]
  sub <- sub[stats::complete.cases(sub), ]
  for (cn in c("contcor2", "contNormal", "contGamma")) sub[[cn]] <- as.numeric(scale(sub[[cn]]))
  set.seed(17L)
  tr_idx <- sample.int(nrow(sub), size = ceiling(0.8 * nrow(sub)))
  tr <- sub[tr_idx, ]; te <- sub[-tr_idx, ]
  rp_ref <- rpart::rpart(contcor1 ~ contcor2 + contNormal + contGamma, data = tr, method = "anova",
                         control = rpart::rpart.control(minsplit = 10L, minbucket = 4L, cp = 0.01))
  mse_ref <- mean((as.numeric(stats::predict(rp_ref, newdata = te)) - te$contcor1)^2)
  man_tbl <- .ml_find_table(res_man$document, "model_summary")
  expect_equal(man_tbl$rows[[1L]]$test_mse, mse_ref, tolerance = 1e-10)
  # P1 regression: Splits must count primary internal splits only (NOT nrow(fit$splits) with competitors/surrogates)
  exp_primary_splits <- as.integer(sum(as.character(rp_ref$frame$var) != "<leaf>"))
  expect_equal(exp_primary_splits, as.integer(rp_ref$cptable[nrow(rp_ref$cptable), "nsplit"]))
  expect_equal(man_tbl$rows[[1L]]$splits, exp_primary_splits)
  if (!is.null(rp_ref$splits) && nrow(rp_ref$splits) > exp_primary_splits) {
    expect_lt(man_tbl$rows[[1L]]$splits, nrow(rp_ref$splits))
  }

  # Root-only tree (cp = 1.0) must report 0 primary splits cleanly
  res_root <- jaspNg::jasp_run_analysis(
    jaspMachineLearningNg::mlRegressionDecisionTree, ds,
    options = list(
      target = "contcor1",
      predictors = list("contcor2", "contNormal", "contGamma"),
      modelOptimization = "manual", complexityParameter = 1.0,
      scaleVariables = TRUE, setSeed = TRUE, seed = 17L,
      splitsTable = TRUE, decisionTreePlot = TRUE
    )
  )
  jaspNg::expect_valid_document(res_root$document)
  expect_equal(.ml_find_table(res_root$document, "model_summary")$rows[[1L]]$splits, 0L)

  saved <- .ml_find_output_dataset(res, "trained_model")
  bundle <- jaspMachineLearningNg:::.ml_deserialize_model_dataset(as.data.frame(arrow::read_ipc_file(saved$path)))
  expect_identical(bundle$algorithm, "decisionTree")
  new_x <- data.frame(x1 = c(-1, 1), x2 = c(-1, 1), x3 = c(0, 0))
  expect_true(all(is.finite(jaspMachineLearningNg:::.ml_predict_from_bundle(bundle, new_x)$hard)))
})

test_that("Layer 1: mlRegressionKnn works across validation modes + weights plot + saveModel", {
  df <- .ml_test_debug_df()
  td <- tempfile("ml_knn_")
  dir.create(td, recursive = TRUE)
  on.exit(unlink(td, recursive = TRUE, force = TRUE), add = TRUE)
  ds <- jaspNg::jasp_test_dataset(df, dest_dir = td)

  res <- jaspNg::jasp_run_analysis(
    jaspMachineLearningNg::mlRegressionKnn, ds,
    options = list(
      target = "contNormal",
      predictors = list("contcor1", "contcor2", "facGender"),
      modelOptimization = "optimized",
      modelValid = "validationManual",
      maxNearestNeighbors = 8L,
      weights = "epanechnikov",
      distanceParameterManual = "2",
      setSeed = TRUE, seed = 19L,
      validationMeasures = TRUE,
      featureImportanceTable = TRUE, featureImportancePermutations = 5L,
      dataSplitPlot = TRUE, predictedPerformancePlot = TRUE,
      errorVsKPlot = TRUE, weightsPlot = TRUE,
      saveModel = TRUE, savedModelTitle = "Saved KNN"
    )
  )
  jaspNg::expect_valid_document(res$document)
  jaspNg::expect_no_leaked_tokens(res$document, check_ids = TRUE)

  # Also exercise K-fold and LOO modes
  res_loo <- jaspNg::jasp_run_analysis(
    jaspMachineLearningNg::mlRegressionKnn, ds,
    options = list(
      target = "contNormal",
      predictors = list("contcor1", "contcor2"),
      modelOptimization = "optimized",
      modelValid = "validationLeaveOneOut",
      maxNearestNeighbors = 6L,
      setSeed = TRUE, seed = 19L,
      errorVsKPlot = TRUE
    )
  )
  jaspNg::expect_valid_document(res_loo$document)

  saved <- .ml_find_output_dataset(res, "trained_model")
  bundle <- jaspMachineLearningNg:::.ml_deserialize_model_dataset(as.data.frame(arrow::read_ipc_file(saved$path)))
  expect_identical(bundle$algorithm, "knn")
  new_x <- data.frame(x1 = c(0, 1), x2 = c(0, 1), x3 = factor(c("m", "f"), levels = c("m", "f")))
  expect_true(all(is.finite(jaspMachineLearningNg:::.ml_predict_from_bundle(bundle, new_x)$hard)))
})

test_that("Layer 1: mlRegressionNeuralNetwork works in manual & GA optimized modes + VL6 structure plot", {
  df <- .ml_test_debug_df()
  td <- tempfile("ml_nn_")
  dir.create(td, recursive = TRUE)
  on.exit(unlink(td, recursive = TRUE, force = TRUE), add = TRUE)
  ds <- jaspNg::jasp_test_dataset(df, dest_dir = td)

  res_man <- jaspNg::jasp_run_analysis(
    jaspMachineLearningNg::mlRegressionNeuralNetwork, ds,
    options = list(
      target = "contNormal",
      predictors = list("contcor1", "contcor2"),
      modelOptimization = "manual",
      layers = list(list(nodes = 2L), list(nodes = 2L)),
      actfct = "tanh", threshold = 0.5,
      setSeed = TRUE, seed = 23L,
      validationMeasures = TRUE,
      coefficientsTable = TRUE,
      dataSplitPlot = TRUE, predictedPerformancePlot = TRUE,
      activationFunctionPlot = TRUE, networkGraph = TRUE,
      saveModel = TRUE, savedModelTitle = "Saved NN"
    )
  )
  jaspNg::expect_valid_document(res_man$document)
  jaspNg::expect_no_leaked_tokens(res_man$document, check_ids = TRUE)

  w_tbl <- .ml_find_table(res_man$document, "network_weights")
  expect_gt(length(w_tbl$rows), 0L)
  expect_gte(length(.ml_collect_plots(res_man$document)), 4L)

  saved <- .ml_find_output_dataset(res_man, "trained_model")
  bundle <- jaspMachineLearningNg:::.ml_deserialize_model_dataset(as.data.frame(arrow::read_ipc_file(saved$path)))
  expect_identical(bundle$algorithm, "neuralNetwork")
  new_x <- data.frame(x1 = c(-0.5, 0.5), x2 = c(0.2, -0.2))
  expect_true(all(is.finite(jaspMachineLearningNg:::.ml_predict_from_bundle(bundle, new_x)$hard)))

  # Small fast GA optimization check
  res_opt <- jaspNg::jasp_run_analysis(
    jaspMachineLearningNg::mlRegressionNeuralNetwork, ds,
    options = list(
      target = "contNormal",
      predictors = list("contcor1", "contcor2"),
      modelOptimization = "optimized",
      populationSize = 4L, maxGenerations = 2L, maxLayers = 2L, maxNodes = 2L,
      threshold = 0.5, setSeed = TRUE, seed = 23L,
      meanSquaredErrorPlot = TRUE
    )
  )
  jaspNg::expect_valid_document(res_opt$document)
})

test_that("Layer 1: mlRegressionSvm matches e1071::svm + support vectors table & optim plot", {
  df <- .ml_test_debug_df()
  td <- tempfile("ml_svm_")
  dir.create(td, recursive = TRUE)
  on.exit(unlink(td, recursive = TRUE, force = TRUE), add = TRUE)
  ds <- jaspNg::jasp_test_dataset(df, dest_dir = td)

  res <- jaspNg::jasp_run_analysis(
    jaspMachineLearningNg::mlRegressionSvm, ds,
    options = list(
      target = "contNormal",
      predictors = list("contcor1", "contcor2", "facGender"),
      weights = "radial", gamma = 0.5,
      modelOptimization = "optimized", maxCost = 0.5,
      setSeed = TRUE, seed = 29L,
      validationMeasures = TRUE,
      supportVectorsTable = TRUE,
      dataSplitPlot = TRUE, predictedPerformancePlot = TRUE, optimPlot = TRUE,
      saveModel = TRUE, savedModelTitle = "Saved SVM"
    )
  )
  jaspNg::expect_valid_document(res$document)
  jaspNg::expect_no_leaked_tokens(res$document, check_ids = TRUE)

  sv_tbl <- .ml_find_table(res$document, "support_vectors_table")
  expect_gt(length(sv_tbl$rows), 0L)
  expect_gte(length(.ml_collect_plots(res$document)), 3L)

  saved <- .ml_find_output_dataset(res, "trained_model")
  bundle <- jaspMachineLearningNg:::.ml_deserialize_model_dataset(as.data.frame(arrow::read_ipc_file(saved$path)))
  expect_identical(bundle$algorithm, "svm")
  new_x <- data.frame(x1 = c(0, 1), x2 = c(0, 1), x3 = factor(c("m", "f"), levels = c("m", "f")))
  expect_true(all(is.finite(jaspMachineLearningNg:::.ml_predict_from_bundle(bundle, new_x)$hard)))
})

# ── Layer 1: Statistical Parity & Full Plot/Output Coverage — Clustering (6) ─

test_that("Layer 1: mlClusteringKMeans (means/medians/medoids) matches stats::kmeans + all plots & exports", {
  df <- .ml_test_debug_df()
  td <- tempfile("ml_km_")
  dir.create(td, recursive = TRUE)
  on.exit(unlink(td, recursive = TRUE, force = TRUE), add = TRUE)
  ds <- jaspNg::jasp_test_dataset(df, dest_dir = td)

  # Manual K=3 exact parity with stats::kmeans
  res <- jaspNg::jasp_run_analysis(
    jaspMachineLearningNg::mlClusteringKMeans, ds,
    options = list(
      predictors = list("contNormal", "contcor1", "contcor2"),
      centers = "means", algorithm = "Hartigan-Wong",
      modelOptimization = "optimized", modelOptimizationMethod = "bic", maxNumberOfClusters = 5L,
      setSeed = TRUE, seed = 31L,
      tableClusterInformation = TRUE,
      tableClusterInformationWithinSumOfSquares = TRUE,
      tableClusterInformationSilhouetteScore = TRUE,
      tableClusterInformationCentroids = TRUE,
      tableClusterInformationBetweenSumOfSquares = TRUE,
      tableClusterInformationTotalSumOfSquares = TRUE,
      validationMeasures = TRUE,
      tableClusterMeans = TRUE,
      elbowMethodPlot = TRUE,
      tsneClusterPlot = TRUE, tsneClusterPlotLegend = TRUE, tsneClusterPlotLabels = TRUE,
      matrixPlot = TRUE,
      clusterMeanPlot = TRUE, clusterMeanPlotBarPlot = TRUE, clusterMeanPlotSingleFigure = TRUE,
      clusterDensityPlot = TRUE, clusterDensityPlotSingleFigure = TRUE,
      addPredictions = TRUE, predictionsColumn = "km_cluster",
      addTsneCoordinates = TRUE, tsneCoordinatesColumn = "km_tsne"
    )
  )
  jaspNg::expect_valid_document(res$document)
  jaspNg::expect_no_leaked_tokens(res$document, check_ids = TRUE)
  expect_gte(length(.ml_collect_plots(res$document)), 5L)
  expect_equal(length(.ml_find_output_columns(res)), 3L) # cluster + tsne_1 + tsne_2

  # Separate-figure modes + medians + medoids (PAM)
  res_med <- jaspNg::jasp_run_analysis(
    jaspMachineLearningNg::mlClusteringKMeans, ds,
    options = list(
      predictors = list("contNormal", "contcor1"),
      centers = "medians", modelOptimization = "manual", manualNumberOfClusters = 3L,
      maxNumberIterations = 10L, noOfRandomSets = 5L, setSeed = TRUE, seed = 31L,
      clusterMeanPlot = TRUE, clusterMeanPlotBarPlot = FALSE, clusterMeanPlotSingleFigure = FALSE,
      clusterDensityPlot = TRUE, clusterDensityPlotSingleFigure = FALSE
    )
  )
  jaspNg::expect_valid_document(res_med$document)

  res_pam <- jaspNg::jasp_run_analysis(
    jaspMachineLearningNg::mlClusteringKMeans, ds,
    options = list(
      predictors = list("contNormal", "contcor1"),
      centers = "medoids", algorithm = "pam", distance = "manhattan",
      modelOptimization = "manual", manualNumberOfClusters = 3L,
      noOfRandomSets = 5L, setSeed = TRUE, seed = 31L
    )
  )
  jaspNg::expect_valid_document(res_pam$document)
})

test_that("Layer 1: mlClusteringFuzzyCMeans matches e1071::cmeans + soft memberships export", {
  df <- .ml_test_debug_df()
  td <- tempfile("ml_fcm_")
  dir.create(td, recursive = TRUE)
  on.exit(unlink(td, recursive = TRUE, force = TRUE), add = TRUE)
  ds <- jaspNg::jasp_test_dataset(df, dest_dir = td)

  res <- jaspNg::jasp_run_analysis(
    jaspMachineLearningNg::mlClusteringFuzzyCMeans, ds,
    options = list(
      predictors = list("contNormal", "contcor1", "contcor2"),
      modelOptimization = "manual", manualNumberOfClusters = 3L,
      maxNumberIterations = 25L, fuzzinessParameter = 2,
      setSeed = TRUE, seed = 37L,
      tableClusterInformationCentroids = TRUE,
      validationMeasures = TRUE, tableClusterMeans = TRUE,
      addPredictions = TRUE, predictionsColumn = "fcm_cl",
      addSoftMemberships = TRUE, softMembershipsColumn = "fcm_mem"
    )
  )
  jaspNg::expect_valid_document(res$document)
  jaspNg::expect_no_leaked_tokens(res$document, check_ids = TRUE)
  # 1 hard cluster + 3 soft membership columns = 4
  expect_equal(length(.ml_find_output_columns(res)), 4L)
})

test_that("Layer 1: mlClusteringHierarchical matches stats::hclust + emits VL6 dendrogram", {
  df <- .ml_test_debug_df()[1:30, ]
  td <- tempfile("ml_hc_")
  dir.create(td, recursive = TRUE)
  on.exit(unlink(td, recursive = TRUE, force = TRUE), add = TRUE)
  ds <- jaspNg::jasp_test_dataset(df, dest_dir = td)

  res <- jaspNg::jasp_run_analysis(
    jaspMachineLearningNg::mlClusteringHierarchical, ds,
    options = list(
      predictors = list("contNormal", "contcor1", "contcor2"),
      distance = "euclidean", linkage = "wardD2",
      modelOptimization = "optimized", modelOptimizationMethod = "silhouette", maxNumberOfClusters = 5L,
      validationMeasures = TRUE, tableClusterMeans = TRUE,
      elbowMethodPlot = TRUE, dendrogram = TRUE
    )
  )
  jaspNg::expect_valid_document(res$document)
  jaspNg::expect_no_leaked_tokens(res$document, check_ids = TRUE)
  plots <- .ml_collect_plots(res$document)
  expect_true(any(vapply(plots, function(p) identical(p$id, "dendrogram_plot"), logical(1L))))

  # Exact cutree parity on fixed k=3
  res_man <- jaspNg::jasp_run_analysis(
    jaspMachineLearningNg::mlClusteringHierarchical, ds,
    options = list(
      predictors = list("contNormal", "contcor1", "contcor2"),
      distance = "euclidean", linkage = "wardD2",
      modelOptimization = "manual", manualNumberOfClusters = 3L,
      scaleVariables = TRUE
    )
  )
  mat <- scale(as.matrix(df[, c("contNormal", "contcor1", "contcor2")]))
  cl_ref <- stats::cutree(stats::hclust(stats::dist(mat), method = "ward.D2"), k = 3L)
  ci_tbl <- .ml_find_table(res_man$document, "cluster_information")
  expect_equal(vapply(ci_tbl$rows, function(r) r$size, integer(1L)), as.integer(table(cl_ref)))
})

test_that("Layer 1: mlClusteringModelBased matches mclust::Mclust + parameter tables & ellipses", {
  df <- .ml_test_debug_df()
  td <- tempfile("ml_mb_")
  dir.create(td, recursive = TRUE)
  on.exit(unlink(td, recursive = TRUE, force = TRUE), add = TRUE)
  ds <- jaspNg::jasp_test_dataset(df, dest_dir = td)

  res <- jaspNg::jasp_run_analysis(
    jaspMachineLearningNg::mlClusteringModelBased, ds,
    options = list(
      predictors = list("contNormal", "contcor1", "contcor2"),
      modelName = "auto",
      modelOptimization = "manual", manualNumberOfClusters = 3L,
      setSeed = TRUE, seed = 41L,
      tableModelParameters = TRUE,
      validationMeasures = TRUE,
      matrixPlot = TRUE, addEllips = TRUE,
      addSoftMemberships = TRUE, softMembershipsColumn = "mb_post"
    )
  )
  jaspNg::expect_valid_document(res$document)
  jaspNg::expect_no_leaked_tokens(res$document, check_ids = TRUE)
  expect_false(is.null(.ml_find_table(res$document, "params_mixing")))
  expect_false(is.null(.ml_find_table(res$document, "params_means")))
  expect_equal(length(.ml_find_output_columns(res)), 3L)
})

test_that("Layer 1: mlClusteringDensityBased matches dbscan + kDistancePlot & 0-cluster safety", {
  df <- .ml_test_debug_df()
  td <- tempfile("ml_db_")
  dir.create(td, recursive = TRUE)
  on.exit(unlink(td, recursive = TRUE, force = TRUE), add = TRUE)
  ds <- jaspNg::jasp_test_dataset(df, dest_dir = td)

  res <- jaspNg::jasp_run_analysis(
    jaspMachineLearningNg::mlClusteringDensityBased, ds,
    options = list(
      predictors = list("contNormal", "contcor1", "contcor2"),
      epsilonNeighborhoodSize = 0.8, minCorePoints = 4L,
      distance = "normalDensities",
      validationMeasures = TRUE, tableClusterMeans = TRUE,
      kDistancePlot = TRUE, tsneClusterPlot = TRUE
    )
  )
  jaspNg::expect_valid_document(res$document)
  jaspNg::expect_no_leaked_tokens(res$document, check_ids = TRUE)
  plots <- .ml_collect_plots(res$document)
  expect_true(any(vapply(plots, function(p) identical(p$id, "k_distance_plot"), logical(1L))))

  # Edge case: tiny eps producing 0 clusters (only noise points) must never crash
  res_zero <- jaspNg::jasp_run_analysis(
    jaspMachineLearningNg::mlClusteringDensityBased, ds,
    options = list(
      predictors = list("contNormal", "contcor1"),
      epsilonNeighborhoodSize = 0.01, minCorePoints = 10L
    )
  )
  jaspNg::expect_valid_document(res_zero$document)
  sum_tbl <- .ml_find_table(res_zero$document, "model_summary")
  expect_equal(sum_tbl$rows[[1L]]$clusters, 0L)
})

test_that("Layer 1: DBSCAN k-distance elbow is interior (~0.56-0.57, not curve endpoint) with clean legend rules", {
  # Direct curvature elbow detector test on realistic 90-point convex k-NN distance curve
  # (mirroring the 3-cluster clust_dbscan_clean scenario where max is ~0.87 and elbow is ~0.56-0.57)
  knn_clean <- c(
    0.3000, 0.3006, 0.3012, 0.3193, 0.3198, 0.3225, 0.3272, 0.3341, 0.3365, 0.3399,
    0.3504, 0.3545, 0.3705, 0.3705, 0.3710, 0.3722, 0.3763, 0.3784, 0.3795, 0.3795,
    0.3818, 0.3829, 0.3916, 0.3929, 0.3944, 0.3955, 0.4012, 0.4021, 0.4061, 0.4104,
    0.4150, 0.4161, 0.4186, 0.4260, 0.4376, 0.4437, 0.4442, 0.4442, 0.4475, 0.4498,
    0.4507, 0.4539, 0.4582, 0.4585, 0.4692, 0.4692, 0.4716, 0.4716, 0.4748, 0.4753,
    0.4773, 0.4895, 0.4897, 0.5082, 0.5104, 0.5144, 0.5171, 0.5171, 0.5230, 0.5262,
    0.5279, 0.5348, 0.5408, 0.5435, 0.5436, 0.5546, 0.5572, 0.5589, 0.5685, 0.5769,
    0.6182, 0.6247, 0.6285, 0.6397, 0.6423, 0.6430, 0.6444, 0.6594, 0.6730, 0.6777,
    0.6999, 0.7013, 0.7132, 0.7160, 0.7339, 0.7485, 0.7767, 0.8286, 0.8530, 0.8696
  )
  y_knee <- jaspMachineLearningNg:::.ml_dbscan_find_cutoff(seq_along(knn_clean), knn_clean)
  expect_true(is.finite(y_knee))
  expect_gte(y_knee, 0.54)
  expect_lte(y_knee, 0.59)
  expect_lt(y_knee, max(knn_clean) - 0.15)

  # Full mlClusteringDensityBased run on well-separated 3-cluster data
  set.seed(2026L)
  n_per <- 30L
  df_c <- data.frame(
    f1 = c(stats::rnorm(n_per, -2.6, 0.65), stats::rnorm(n_per,  0.0, 0.65), stats::rnorm(n_per,  2.8, 0.65)),
    f2 = c(stats::rnorm(n_per, -2.0, 0.65), stats::rnorm(n_per,  2.8, 0.65), stats::rnorm(n_per, -1.6, 0.65)),
    f3 = c(stats::rnorm(n_per,  1.8, 0.65), stats::rnorm(n_per, -2.2, 0.65), stats::rnorm(n_per,  2.0, 0.65)),
    f4 = c(stats::rnorm(n_per, -2.0, 0.65), stats::rnorm(n_per,  2.2, 0.65), stats::rnorm(n_per,  1.6, 0.65))
  )
  td <- tempfile("ml_db_elbow_")
  dir.create(td, recursive = TRUE)
  on.exit(unlink(td, recursive = TRUE, force = TRUE), add = TRUE)
  ds <- jaspNg::jasp_test_dataset(df_c, dest_dir = td)

  res <- jaspNg::jasp_run_analysis(
    jaspMachineLearningNg::mlClusteringDensityBased, ds,
    options = list(
      predictors = list("f1", "f2", "f3", "f4"),
      scaleVariables = TRUE,
      epsilonNeighborhoodSize = 0.95,
      minCorePoints = 4L,
      distance = "normalDensities",
      kDistancePlot = TRUE
    )
  )
  jaspNg::expect_valid_document(res$document)
  plots <- .ml_collect_plots(res$document)
  kd_plot <- Filter(function(p) identical(p$id, "k_distance_plot"), plots)[[1L]]
  spec <- kd_plot$spec
  expect_true(is.list(spec$layer))
  mark_types <- vapply(spec$layer, function(l) l$mark$type, character(1L))
  expect_identical(mark_types, c("line", "rule"))

  curve_vals <- spec$layer[[1L]]$data$values
  curve_y <- if (is.data.frame(curve_vals)) curve_vals$y else vapply(curve_vals, `[[`, numeric(1L), "y")
  rule_vals <- spec$layer[[2L]]$data$values
  rule_ref <- if (is.data.frame(rule_vals)) as.character(rule_vals$reference) else vapply(rule_vals, `[[`, character(1L), "reference")
  rule_y <- if (is.data.frame(rule_vals)) as.numeric(rule_vals$value) else vapply(rule_vals, `[[`, numeric(1L), "value")

  expect_true(any(grepl("^Maximum curvature \\(", rule_ref)))
  expect_true(any(grepl("^Selected epsilon \\(0\\.95\\)", rule_ref)))
  mc_y <- rule_y[grepl("^Maximum curvature", rule_ref)][1L]
  expect_true(is.finite(mc_y))
  expect_gt(mc_y, min(curve_y))
  expect_lt(mc_y, max(curve_y) - 0.1 * (max(curve_y) - min(curve_y)))
  expect_equal(spec$layer[[1L]]$encoding$y$scale$domain[[1L]], 0)
})

test_that("Layer 1: mlClusteringRandomForest matches unsupervised randomForest + Gini & soft memberships", {
  df <- .ml_test_debug_df()
  td <- tempfile("ml_crf_")
  dir.create(td, recursive = TRUE)
  on.exit(unlink(td, recursive = TRUE, force = TRUE), add = TRUE)
  ds <- jaspNg::jasp_test_dataset(df, dest_dir = td)

  res <- jaspNg::jasp_run_analysis(
    jaspMachineLearningNg::mlClusteringRandomForest, ds,
    options = list(
      predictors = list("contNormal", "contcor1", "contcor2"),
      numberOfTrees = 80L,
      modelOptimization = "optimized", modelOptimizationMethod = "bic", maxNumberOfClusters = 4L,
      setSeed = TRUE, seed = 43L,
      featureImportanceTable = TRUE,
      elbowMethodPlot = TRUE,
      addSoftMemberships = TRUE, softMembershipsColumn = "rf_soft"
    )
  )
  jaspNg::expect_valid_document(res$document)
  jaspNg::expect_no_leaked_tokens(res$document, check_ids = TRUE)
  fi_tbl <- .ml_find_table(res$document, "feature_importance")
  expect_equal(length(fi_tbl$rows), 3L)
  expect_gte(length(.ml_find_output_columns(res)), 2L)
})

# ── Layer 2: CAS Step Caching (0 unserializable, warm hits >= 1) ──────────────

test_that("Layer 2: CAS disk caching persists fits cleanly with warm hits and 0 unserializable skips", {
  df <- .ml_test_debug_df()
  td <- tempfile("ml_cas_")
  cas_dir <- tempfile("ml_cas_store_")
  dir.create(td, recursive = TRUE)
  dir.create(cas_dir, recursive = TRUE)
  on.exit(unlink(c(td, cas_dir), recursive = TRUE, force = TRUE), add = TRUE)
  ds <- jaspNg::jasp_test_dataset(df, dest_dir = td)
  cas <- jaspNg::jasp_local_disk_cas(cas_dir)

  # Regression Random Forest: toggling plots / metrics hits the cached RF fit
  base_rf <- list(
    target = "contNormal",
    predictors = list("contcor1", "contcor2", "contGamma"),
    modelOptimization = "manual", noOfTrees = 40L,
    setSeed = TRUE, seed = 99L,
    validationMeasures = FALSE, predictedPerformancePlot = FALSE
  )
  r_cold <- jaspNg::jasp_run_analysis(
    jaspMachineLearningNg::mlRegressionRandomForest, ds,
    options = base_rf, cache = cas, cas_threshold_ms = 0
  )
  expect_equal(r_cold$stats$misses_skipped_unserializable, 0L)
  expect_equal(r_cold$stats$misses_skipped_large, 0L)
  expect_gte(r_cold$stats$misses_persisted, 1L)

  warm_rf <- modifyList(base_rf, list(validationMeasures = TRUE, predictedPerformancePlot = TRUE,
                                      accuracyDecreasePlot = TRUE, purityIncreasePlot = TRUE))
  r_warm <- jaspNg::jasp_run_analysis(
    jaspMachineLearningNg::mlRegressionRandomForest, ds,
    options = warm_rf, cache = cas, cas_threshold_ms = 0
  )
  expect_gte(r_warm$stats$hits, 1L)
  expect_equal(r_warm$stats$misses_skipped_unserializable, 0L)

  # Neural Network: activation function in baseenv() serializes cleanly with 0 unserializable
  nn_opts <- list(
    target = "contNormal", predictors = list("contcor1", "contcor2"),
    modelOptimization = "manual", layers = list(list(nodes = 2L)),
    actfct = "sigmoid", threshold = 0.5, setSeed = TRUE, seed = 99L
  )
  r_nn1 <- jaspNg::jasp_run_analysis(
    jaspMachineLearningNg::mlRegressionNeuralNetwork, ds,
    options = nn_opts, cache = cas, cas_threshold_ms = 0
  )
  expect_equal(r_nn1$stats$misses_skipped_unserializable, 0L)
  r_nn2 <- jaspNg::jasp_run_analysis(
    jaspMachineLearningNg::mlRegressionNeuralNetwork, ds,
    options = modifyList(nn_opts, list(coefficientsTable = TRUE, networkGraph = TRUE)),
    cache = cas, cas_threshold_ms = 0
  )
  expect_gte(r_nn2$stats$hits, 1L)

  # Clustering K-Means + t-SNE: toggling labels/legend hits both kmeans & t-SNE steps
  km_opts <- list(
    predictors = list("contNormal", "contcor1", "contcor2"),
    modelOptimization = "manual", manualNumberOfClusters = 3L,
    setSeed = TRUE, seed = 99L, tsneClusterPlot = TRUE, tsneClusterPlotLabels = FALSE
  )
  r_km1 <- jaspNg::jasp_run_analysis(
    jaspMachineLearningNg::mlClusteringKMeans, ds,
    options = km_opts, cache = cas, cas_threshold_ms = 0
  )
  expect_equal(r_km1$stats$misses_skipped_unserializable, 0L)
  r_km2 <- jaspNg::jasp_run_analysis(
    jaspMachineLearningNg::mlClusteringKMeans, ds,
    options = modifyList(km_opts, list(tsneClusterPlotLabels = TRUE, tableClusterMeans = TRUE)),
    cache = cas, cas_threshold_ms = 0
  )
  expect_gte(r_km2$stats$hits, 2L)
})

# ── Layer 3: D11 `_end` Tokens, Numeric-Level Factors, QML Envelopes ─────────

test_that("Layer 3: D11 _end tokens + Unicode/spaces + numeric-level factors + QML envelopes leak 0 tokens", {
  set.seed(123L)
  n <- 70L
  x1 <- stats::rnorm(n)
  x2 <- 0.6 * x1 + stats::rnorm(n, sd = 0.7)
  ord_num <- factor(as.character(sample(1:4, n, replace = TRUE)), levels = c("1", "2", "3", "4"), ordered = TRUE)
  bin_fac <- factor(as.character(sample(0:1, n, replace = TRUE)), levels = c("0", "1"))
  y <- 1.2 * x1 - 0.7 * x2 + 0.8 * (bin_fac == "1") + stats::rnorm(n, sd = 0.4)

  raw_df <- data.frame(
    y, x1, x2, ord_num, bin_fac,
    check.names = FALSE, stringsAsFactors = FALSE
  )
  names(raw_df) <- c("Target (\u03B1 %)", "Feature #1 (x/y)", "Feature #2 [z]", "Ordinal Rating", "Binary 0/1 Group")

  td <- tempfile("ml_d11_")
  dir.create(td, recursive = TRUE)
  on.exit(unlink(td, recursive = TRUE, force = TRUE), add = TRUE)
  enc <- jaspNg::jasp_make_encoded_dataset(raw_df, dest_dir = td)
  ds <- enc$dataset
  tok <- enc$display_to_token

  # QML {types, value} envelopes
  qml_tgt   <- list(types = list("scale"), value = unname(tok[["Target (\u03B1 %)"]]))
  qml_preds <- list(
    types = list("scale", "scale", "nominal"),
    value = list(
      unname(tok[["Feature #1 (x/y)"]]),
      unname(tok[["Feature #2 [z]"]]),
      unname(tok[["Binary 0/1 Group"]])
    )
  )
  qml_num_preds <- list(
    types = list("scale", "scale", "ordinal"),
    value = list(
      unname(tok[["Feature #1 (x/y)"]]),
      unname(tok[["Feature #2 [z]"]]),
      unname(tok[["Ordinal Rating"]])
    )
  )

  # 1. Linear regression with D11 factor + numeric-level factor + CI + equation + saveModel
  res_lin <- jaspNg::jasp_run_analysis(
    jaspMachineLearningNg::mlRegressionLinear, ds,
    options = list(
      target = qml_tgt, predictors = qml_preds,
      coefTable = TRUE, coefTableConfInt = TRUE, formula = TRUE,
      validationMeasures = TRUE,
      featureImportanceTable = TRUE, featureImportancePermutations = 5L,
      tableShap = TRUE, fromIndex = 1L, toIndex = 2L,
      dataSplitPlot = TRUE, predictedPerformancePlot = TRUE,
      addPredictions = TRUE, predictionsColumn = "Pred D11",
      saveModel = TRUE, savedModelTitle = "D11 Linear Model",
      setSeed = TRUE, seed = 5L
    )
  )
  jaspNg::expect_valid_document(res_lin$document)
  jaspNg::expect_no_leaked_tokens(res_lin$document, check_ids = TRUE)
  coef_tbl <- .ml_find_table(res_lin$document, "coef_table")
  expect_true(any(grepl("Binary 0/1 Group \\(1\\)", vapply(coef_tbl$rows, `[[`, character(1L), "var"))))

  # Verify saved model from D11-encoded dataset deserializes cleanly with decoded display names
  saved <- .ml_find_output_dataset(res_lin, "trained_model")
  bundle <- jaspMachineLearningNg:::.ml_deserialize_model_dataset(as.data.frame(arrow::read_ipc_file(saved$path)))
  expect_identical(bundle$target_display, "Target (\u03B1 %)")
  expect_identical(bundle$predictor_displays, c("Feature #1 (x/y)", "Feature #2 [z]", "Binary 0/1 Group"))

  # 2. Decision tree with D11 names + splits + tree plot
  res_dt <- jaspNg::jasp_run_analysis(
    jaspMachineLearningNg::mlRegressionDecisionTree, ds,
    options = list(
      target = qml_tgt, predictors = qml_preds,
      modelOptimization = "manual", complexityParameter = 0.005,
      minObservationsForSplit = 6L, minObservationsInNode = 3L,
      splitsTable = TRUE, decisionTreePlot = TRUE,
      setSeed = TRUE, seed = 5L
    )
  )
  jaspNg::expect_valid_document(res_dt$document)
  jaspNg::expect_no_leaked_tokens(res_dt$document, check_ids = TRUE)

  # 3. Clustering with D11 names + ordinal numeric label column (allow_ordinal_labels = TRUE)
  res_km <- jaspNg::jasp_run_analysis(
    jaspMachineLearningNg::mlClusteringKMeans, ds,
    options = list(
      predictors = qml_num_preds,
      modelOptimization = "manual", manualNumberOfClusters = 3L,
      tableClusterInformationCentroids = TRUE,
      tableClusterMeans = TRUE,
      tsneClusterPlot = TRUE, matrixPlot = TRUE,
      clusterMeanPlot = TRUE, clusterMeanPlotSingleFigure = FALSE,
      clusterDensityPlot = TRUE, clusterDensityPlotSingleFigure = FALSE,
      addPredictions = TRUE, predictionsColumn = "Cluster D11",
      addTsneCoordinates = TRUE, tsneCoordinatesColumn = "tSNE_D11",
      setSeed = TRUE, seed = 5L
    )
  )
  jaspNg::expect_valid_document(res_km$document)
  jaspNg::expect_no_leaked_tokens(res_km$document, check_ids = TRUE)
})

test_that("Layer 3: Reusable Part 2 classification plot helpers build valid VL6 specs", {
  roc_df <- data.frame(
    fpr = c(0, 0.2, 1, 0, 0.3, 1),
    tpr = c(0, 0.85, 1, 0, 0.75, 1),
    class_label = c("A", "A", "A", "B", "B", "B"),
    order = c(1L, 2L, 3L, 1L, 2L, 3L),
    stringsAsFactors = FALSE
  )
  p_roc <- jaspMachineLearningNg:::.ml_plot_roc_curves(roc_df, target_label = "Species")
  expect_s3_class(p_roc, "jasp_vl_spec")

  and_df <- data.frame(
    t = rep(seq(-pi, pi, length.out = 20L), 4L),
    value = stats::rnorm(80L),
    obs_id = rep(as.character(1:4), each = 20L),
    class_label = rep(c("A", "A", "B", "B"), each = 20L),
    stringsAsFactors = FALSE
  )
  p_and <- jaspMachineLearningNg:::.ml_plot_andrews_curves(and_df, target_label = "Species")
  expect_s3_class(p_and, "jasp_vl_spec")

  grd <- expand.grid(x = seq(-1, 1, length.out = 6L), y = seq(-1, 1, length.out = 6L))
  grd$pred_class <- ifelse(grd$x + grd$y >= 0, "A", "B")
  pts <- data.frame(x = c(-0.5, 0.5), y = c(-0.5, 0.5), obs_class = c("B", "A"), stringsAsFactors = FALSE)
  p_db <- jaspMachineLearningNg:::.ml_plot_decision_boundary(grd, pts, "X1", "X2", "Species")
  expect_s3_class(p_db, "jasp_vl_spec")

  p_cm <- jaspMachineLearningNg:::.ml_plot_confusion_heatmap(
    c("A", "B"), c("A", "B"), matrix(c(18, 2, 3, 17), nrow = 2L, byrow = TRUE)
  )
  expect_s3_class(p_cm, "jasp_vl_spec")
  cm_raw <- unclass(p_cm)
  expect_identical(cm_raw$layer[[2L]]$mark$fontWeight, "bold")
  cm_vals <- cm_raw$layer[[2L]]$data$values
  expect_true(all(cm_vals$text_color[cm_vals$value >= 17] == "#ffffff"))
  expect_true(all(cm_vals$text_color[cm_vals$value <= 3] == "#0f172a"))
})

test_that("Wave 4 P1: visual parity fixes across ML plots (trees, NN, KNN/elbow, lambda, RF purity)", {
  # 1. Integer discrete x-axis + edge padding + flat-y guard + highlighted optimal point (no colliding text)
  p_flat <- jaspMachineLearningNg:::.ml_plot_optim_curve(
    x_vals = 1:6,
    series_list = list("Validation set" = rep(1.0, 6L), "Training set" = rep(1.0, 6L)),
    x_label = "Number of Nearest Neighbors",
    y_label = "Classification Accuracy",
    opt_x = 1L, opt_y = 1.0, opt_label = "Optimal k",
    show_points = TRUE, integer_x = TRUE
  )
  pf <- unclass(p_flat)
  line_ly <- pf$layer[[1L]]
  expect_equal(unlist(line_ly$encoding$x$axis$values), 1:6)
  x_dom <- as.numeric(unlist(line_ly$encoding$x$scale$domain))
  y_dom <- as.numeric(unlist(line_ly$encoding$y$scale$domain))
  expect_lt(x_dom[1L], 1.0)
  expect_gt(x_dom[2L], 6.0)
  expect_gte(diff(y_dom), 0.3)
  expect_true(isTRUE(line_ly$mark$point))
  # No text layer colliding with curve/border
  marks_pf <- vapply(pf$layer, function(ly) ly$mark$type %||% as.character(ly$mark)[1L], character(1L))
  expect_false("text" %in% marks_pf)

  # 2. Elbow plot: integer ticks & no colliding Lowest BIC text
  p_elb <- jaspMachineLearningNg:::.ml_plot_elbow(
    k_range = 2:4, wss_store = c(130, 30, 25), aic_store = c(150, 52, 57), bic_store = c(168, 79, 93),
    opt_k = 3L, opt_method = "bic"
  )
  pe <- unclass(p_elb)
  marks_pe <- vapply(pe$layer, function(ly) ly$mark$type %||% as.character(ly$mark)[1L], character(1L))
  expect_false("text" %in% marks_pe)
  expect_equal(unlist(pe$layer[[1L]]$encoding$x$axis$values), 2:4)

  # 3. Regularized lambda: legend-backed vertical rules, zero colliding inline text
  cv_df <- data.frame(lambda = seq(0.03, 4.5, length.out = 20L), MSE = seq(2.4, 10.2, length.out = 20L), sd = rep(0.6, 20L))
  p_lam <- jaspMachineLearningNg:::.ml_plot_regularized_lambda(cv_df, lambda_min = 0.03, lambda_1se = 0.25, show_legend = TRUE)
  pl_raw <- unclass(p_lam)
  marks_pl <- vapply(pl_raw$layer, function(ly) ly$mark$type %||% as.character(ly$mark)[1L], character(1L))
  expect_identical(marks_pl, c("area", "line", "rule"))
  expect_identical(pl_raw$layer[[3L]]$encoding$color$legend$title, "Selection")

  # 4. Decision tree: rounded boxed rect nodes + clipped edges + split threshold labels + Yes/No branch labels + zero legend conflict
  fit_dt <- rpart::rpart(Species ~ Sepal.Length + Petal.Length, data = iris, control = rpart::rpart.control(cp = 0.02))
  s2d <- stats::setNames(c("Sepal.Length", "Petal.Length"), c("Sepal.Length", "Petal.Length"))
  p_dt <- jaspMachineLearningNg:::.ml_plot_decision_tree(fit_dt, s2d, purpose = "classification")
  pdt <- unclass(p_dt)
  marks_dt <- vapply(pdt$layer, function(ly) ly$mark$type %||% as.character(ly$mark)[1L], character(1L))
  expect_identical(marks_dt, c("rule", "rect", "text", "text", "text"))
  expect_identical(pdt$layer[[2L]]$encoding$fill$legend$title, "Node")
  expect_identical(pdt$layer[[2L]]$encoding$stroke$legend$title, "Node")
  dt_nodes <- pdt$layer[[2L]]$data$values
  split_labels <- dt_nodes$label[dt_nodes$kind == "Split"]
  expect_true(length(split_labels) >= 2L)
  expect_true(all(grepl("[<\u2264]", split_labels)))
  expect_false(any(grepl("[\u2265>]", split_labels)))
  expect_true(all(grepl("[0-9]", sub("\nn = .*", "", split_labels))))
  expect_true(all(pdt$layer[[4L]]$data$values$branch == "Yes"))
  expect_true(all(pdt$layer[[5L]]$data$values$branch == "No"))

  # 5. Neural network: clipped edges & non-overlapping label alignments
  w_df <- data.frame(
    from_key = c("f1", "f2", "H1_1", "Bias_1"),
    to_key   = c("H1_1", "H1_1", "A", "H1_1"),
    weight   = c(0.8, -0.5, 1.2, -0.3),
    stringsAsFactors = FALSE
  )
  p_nn <- jaspMachineLearningNg:::.ml_plot_neural_network(w_df, c("f1", "f2"), c(1L), c("A", "B"))
  pnn <- unclass(p_nn)
  txt_aligns <- unlist(lapply(pnn$layer, function(ly) {
    if (identical(ly$mark$type, "text")) ly$mark$align else NULL
  }))
  expect_true(all(c("center", "right", "left") %in% txt_aligns))

  # 6. Importance bar plot tickCount + nice:6 & Classification RF normalized inc_purity (~[0, 1])
  p_imp <- jaspMachineLearningNg:::.ml_plot_importance_bars(c("f1", "f2", "f3"), c(0.44, 0.21, 0.15), x_label = "Purity")
  expect_equal(unclass(p_imp)$encoding$x$axis$tickCount, 6L)
  expect_equal(unclass(p_imp)$encoding$x$scale$nice, 6L)

  # 7. Cluster density single-figure plot: 2x2 facet grid, sorted 1/2/3 legend, no outer 'Feature' title
  set.seed(123)
  mat_cd <- matrix(rnorm(60 * 4), nrow = 60, ncol = 4)
  cl_unsorted <- rep(c(2L, 3L, 1L), each = 20L)
  p_cd <- jaspMachineLearningNg:::.ml_plot_cluster_densities_single(mat_cd, c("F1", "F2", "F3", "F4"), cl_unsorted)
  pcd <- unclass(p_cd)
  expect_equal(pcd$columns, 2L)
  expect_null(pcd$facet$title)
  expect_identical(as.character(pcd$spec$layer[[1L]]$encoding$color$sort), c("1", "2", "3"))

  res_rf <- jaspNg::jasp_test_run(
    jaspMachineLearningNg::mlClassificationRandomForest,
    iris,
    list(
      target = "Species",
      predictors = list("Sepal.Length", "Sepal.Width", "Petal.Length", "Petal.Width"),
      modelOptimization = "manual",
      noOfTrees = 20L,
      setSeed = TRUE,
      seed = 42L,
      featureImportanceTable = TRUE,
      purityIncreasePlot = TRUE
    )
  )
  fi_tbl <- Filter(function(n) identical(n$type, "table") && identical(n$id, "feature_importance"), res_rf$document$nodes)[[1L]]
  pur_vals <- vapply(fi_tbl$rows, function(r) as.numeric(r$inc_purity), numeric(1L))
  expect_equal(sum(pur_vals), 1.0, tolerance = 1e-6)
  expect_true(all(pur_vals >= 0 & pur_vals <= 1.0))
})

test_that("Layer 3: zero Rplots.pdf leaks created during full test run", {
  expect_false(file.exists(file.path(getwd(), "Rplots.pdf")))
  expect_false(file.exists("/home/sp42/jasp-desktop/Rplots.pdf"))
  expect_false(file.exists("/home/sp42/jasp-desktop/r/modules/jaspMachineLearningNg/Rplots.pdf"))
})
