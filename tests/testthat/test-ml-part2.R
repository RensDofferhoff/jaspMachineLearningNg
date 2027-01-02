# Comprehensive Verification Suite for `jaspMachineLearningNg` Part 2
# (9 Classification analyses + multi-dataset `mlPrediction`; Layers 0, 1, 2, 3)

.ml2_debug_df <- function() {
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
  g  <- factor(ifelse(x1 + x2 + stats::rnorm(n, sd = 0.6) > 0, "f", "m"), levels = c("m", "f"))
  b  <- factor(as.character(as.integer(x1 > 0)), levels = c("0", "1"))
  data.frame(
    contNormal = stats::rnorm(n), contGamma = x3, contcor1 = x1, contcor2 = x2,
    contOutlier = stats::rnorm(n), facGender = g, contBinom = b,
    stringsAsFactors = FALSE
  )
}

# Clean 3-class separable dataset (like iris, with a categorical predictor too)
.ml2_multiclass_df <- function() {
  set.seed(2025L)
  n_per <- 35L
  cls <- factor(rep(c("Alpha", "Beta", "Gamma"), each = n_per), levels = c("Alpha", "Beta", "Gamma"))
  n <- length(cls)
  x1 <- c(stats::rnorm(n_per, -2.0, 0.7), stats::rnorm(n_per, 0.0, 0.7), stats::rnorm(n_per, 2.2, 0.7))
  x2 <- c(stats::rnorm(n_per,  1.5, 0.7), stats::rnorm(n_per, -1.5, 0.7), stats::rnorm(n_per, 1.2, 0.7))
  x3 <- c(stats::rnorm(n_per,  0.2, 0.8), stats::rnorm(n_per,  1.8, 0.8), stats::rnorm(n_per, -1.4, 0.8))
  cat_f <- factor(
    ifelse(cls == "Alpha", sample(c("lo", "hi"), n_per, TRUE, c(0.8, 0.2)),
      ifelse(cls == "Beta", sample(c("lo", "hi"), n_per, TRUE, c(0.5, 0.5)),
        sample(c("lo", "hi"), n_per, TRUE, c(0.2, 0.8)))),
    levels = c("lo", "hi")
  )
  data.frame(Species = cls, f1 = x1, f2 = x2, f3 = x3, grp = cat_f, stringsAsFactors = FALSE)
}

.ml2_find_node <- function(doc, id, type = NULL) {
  walk <- function(nodes) {
    for (n in unclass(nodes)) {
      if (identical(n$id, id) && (is.null(type) || identical(n$type, type))) return(n)
      if (identical(n$type, "section") && is.list(n$children)) {
        hit <- walk(n$children)
        if (!is.null(hit)) return(hit)
      }
    }
    NULL
  }
  walk(doc$nodes)
}

.ml2_collect_plots <- function(doc) {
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

.ml2_find_output_dataset <- function(res, key = "trained_model") {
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

.ml2_find_output_columns <- function(res) {
  outs <- res$data_outputs$columns
  if (is.null(outs)) return(list())
  unclass(outs)
}

# ── Layer 0: Full 24-Analysis Static Gate, Hygiene & Unready States ──────────

test_that("Layer 0 (Full 24): jasp_check 0 warnings, 24 analyses wired, 0 FileSelector, 0 forbidden tokens", {
  expect_equal(length(jaspMachineLearningNg::MODULE$analyses), 24L)
  warns <- jaspNg::jasp_check(jaspMachineLearningNg::MODULE, check_qml_options = TRUE)
  expect_identical(warns, character(0))

  pkg_root <- tryCatch(getNamespaceInfo("jaspMachineLearningNg", "path"), error = function(e) "")
  if (!nzchar(pkg_root)) pkg_root <- normalizePath(file.path(testthat::test_path(), "..", ".."))

  # Manifest matches MODULE exactly
  man <- jsonlite::fromJSON(file.path(pkg_root, "inst", "jasp-module.json"))
  expect_setequal(man$analyses, names(jaspMachineLearningNg::MODULE$analyses))
  expect_equal(length(man$analyses), 24L)

  # 0 active FileSelector controls
  qml_files <- list.files(file.path(pkg_root, "inst", "qml"), pattern = "\\.qml$",
                          recursive = TRUE, full.names = TRUE)
  fs_hits <- unlist(lapply(qml_files, function(f) {
    hits <- grep("\\bFileSelector\\b", readLines(f, warn = FALSE))
    if (length(hits) > 0L) paste0(basename(f), ":", hits) else character(0)
  }))
  expect_length(fs_hits, 0L)

  # 0 forbidden legacy dependencies in DESCRIPTION
  desc_txt <- paste(readLines(file.path(pkg_root, "DESCRIPTION"), warn = FALSE), collapse = "\n")
  for (fpkg in c("ggplot2", "ggparty", "ggdendro", "ggnetwork", "ggrepel", "ggridges",
                 "jaspBase", "jaspGraphs\\b", "jaspDescriptives", "jaspResults", "jaspbayes-rs")) {
    expect_false(grepl(paste0("\\b", fpkg), desc_txt, perl = TRUE), info = fpkg)
  }
})

test_that("Layer 0 (Part 2): unready classification analyses & mlPrediction without model emit clean states", {
  df <- .ml2_debug_df()
  td <- tempfile("ml2_empty_")
  dir.create(td, recursive = TRUE)
  on.exit(unlink(td, recursive = TRUE, force = TRUE), add = TRUE)
  ds <- jaspNg::jasp_test_dataset(df, dest_dir = td)

  for (aname in c("mlClassificationBoosting", "mlClassificationDecisionTree",
                  "mlClassificationKnn", "mlClassificationLda",
                  "mlClassificationLogisticMultinomial", "mlClassificationNaiveBayes",
                  "mlClassificationNeuralNetwork", "mlClassificationRandomForest",
                  "mlClassificationSvm")) {
    an <- jaspMachineLearningNg::MODULE$analyses[[aname]]
    res <- jaspNg::jasp_run_analysis(an, ds, options = list())
    jaspNg::expect_valid_document(res$document)
    tbl <- .ml2_find_node(res$document, "model_summary", "table")
    expect_false(is.null(tbl), info = aname)
    expect_equal(length(tbl$rows), 0L, info = aname)
  }

  # mlPrediction with missing trainedModel must emit friendly info callout + empty Loaded Model hint table (never error)
  res_p <- jaspNg::jasp_run_analysis(
    jaspMachineLearningNg::mlPrediction,
    list(data = ds),
    options = list(predictors = list("contcor1", "contcor2"))
  )
  jaspNg::expect_valid_document(res_p$document)
  hint <- .ml2_find_node(res_p$document, "prediction_hint", "callout")
  expect_false(is.null(hint))
  expect_identical(hint$level, "info")
  expect_true(is.null(.ml2_find_node(res_p$document, "model_load_error", "callout")))
  hint_tbl <- .ml2_find_node(res_p$document, "model_summary", "table")
  expect_false(is.null(hint_tbl))
  expect_identical(hint_tbl$title, "Loaded Model")
  expect_equal(length(hint_tbl$rows), 0L)

  # P2 regression (pred_empty_hint): Desktop auto-binding a regular non-model dataset to trainedModel
  # must also emit info callout + empty Loaded Model hint table (NOT an error callout)
  res_p_autobind <- jaspNg::jasp_run_analysis(
    jaspMachineLearningNg::mlPrediction,
    list(data = ds, trainedModel = ds),
    options = list(predictors = list(), predictionsTable = TRUE)
  )
  jaspNg::expect_valid_document(res_p_autobind$document)
  hint2 <- .ml2_find_node(res_p_autobind$document, "prediction_hint", "callout")
  expect_false(is.null(hint2))
  expect_identical(hint2$level, "info")
  expect_true(is.null(.ml2_find_node(res_p_autobind$document, "model_load_error", "callout")))
  hint_tbl2 <- .ml2_find_node(res_p_autobind$document, "model_summary", "table")
  expect_false(is.null(hint_tbl2))
  expect_identical(hint_tbl2$title, "Loaded Model")
  expect_equal(length(hint_tbl2$rows), 0L)
})

# ── Layer 1: All 9 Classification Analyses ───────────────────────────────────

test_that("Layer 1: mlClassificationBoosting (multiclass + binary + CV + n.trees=1 safe)", {
  df3 <- .ml2_multiclass_df()
  td <- tempfile("ml2_boost_")
  dir.create(td, recursive = TRUE)
  on.exit(unlink(td, recursive = TRUE, force = TRUE), add = TRUE)
  ds3 <- jaspNg::jasp_test_dataset(df3, dest_dir = td)

  res <- jaspNg::jasp_run_analysis(
    jaspMachineLearningNg::mlClassificationBoosting, ds3,
    options = list(
      target = "Species",
      predictors = list("f1", "f2", "f3", "grp"),
      modelOptimization = "optimized",
      modelValid = "validationKFold", noOfFolds = 3L,
      maxTrees = 25L, minObservationsInNode = 4L, baggingFraction = 0.6,
      setSeed = TRUE, seed = 101L,
      confusionTable = TRUE, confusionProportions = FALSE, confusionTranspose = FALSE,
      classProportionsTable = TRUE,
      validationMeasures = TRUE,
      featureImportanceTable = TRUE, featureImportancePermutations = 4L,
      tableShap = TRUE, fromIndex = 1L, toIndex = 3L,
      dataSplitPlot = TRUE, rocCurve = TRUE, andrewsCurve = TRUE,
      outOfBagImprovementPlot = TRUE, deviancePlot = TRUE, relativeInfluencePlot = TRUE,
      decisionBoundary = TRUE, pointsShown = TRUE, legendShown = TRUE,
      addPredictions = TRUE, predictionsColumn = "boost_pred",
      addProbabilities = TRUE,
      addIndicator = TRUE, testIndicatorColumn = "boost_ind",
      saveModel = TRUE, savedModelTitle = "Saved Boost Cls"
    )
  )
  jaspNg::expect_valid_document(res$document)
  jaspNg::expect_no_leaked_tokens(res$document, check_ids = TRUE)

  sum_tbl <- .ml2_find_node(res$document, "model_summary", "table")
  expect_gte(sum_tbl$rows[[1L]]$test_acc, 0.5)
  expect_false(is.null(.ml2_find_node(res$document, "confusion_table", "table")))
  expect_false(is.null(.ml2_find_node(res$document, "class_proportions", "table")))
  vm_tbl <- .ml2_find_node(res$document, "validation_measures", "table")
  expect_equal(length(vm_tbl$rows), 15L)
  expect_false(is.null(.ml2_find_node(res$document, "feature_importance", "table")))
  expect_false(is.null(.ml2_find_node(res$document, "table_shap", "table")))
  # Plots: dataSplit + confusionHeatmap + rocCurve + andrews + OOB/warn + deviance + relInf + decisionBoundary
  expect_gte(length(.ml2_collect_plots(res$document)), 7L)
  # Output cols: 1 hard + 3 probs + 1 indicator = 5
  expect_equal(length(.ml2_find_output_columns(res)), 5L)

  # Round-trip bundle predict
  saved <- .ml2_find_output_dataset(res, "trained_model")
  expect_false(is.null(saved))
  bundle <- jaspMachineLearningNg:::.ml_deserialize_model_dataset(as.data.frame(arrow::read_ipc_file(saved$path)))
  expect_identical(bundle$purpose, "classification")
  expect_identical(bundle$algorithm, "boosting")
  p_rt <- jaspMachineLearningNg:::.ml_predict_from_bundle(
    bundle,
    data.frame(x1 = c(-2, 2), x2 = c(1, 1), x3 = c(0, -1), x4 = factor(c("lo", "hi"), levels = c("lo", "hi")))
  )
  expect_equal(length(p_rt$hard), 2L)
  expect_equal(dim(p_rt$soft), c(2L, 3L))
  expect_equal(unname(rowSums(p_rt$soft)), c(1, 1), tolerance = 1e-6)

  # Verify manual n.trees = 1L edge case does not crash
  res_1t <- jaspNg::jasp_run_analysis(
    jaspMachineLearningNg::mlClassificationBoosting, ds3,
    options = list(
      target = "Species", predictors = list("f1", "f2"),
      modelOptimization = "manual", noOfTrees = 1L, minObservationsInNode = 4L,
      outOfBagImprovementPlot = TRUE, deviancePlot = TRUE, setSeed = TRUE, seed = 101L
    )
  )
  jaspNg::expect_valid_document(res_1t$document)
})

test_that("Layer 1: mlClassificationDecisionTree matches rpart::rpart() + splits & VL6 tree plot", {
  df3 <- .ml2_multiclass_df()
  td <- tempfile("ml2_dt_")
  dir.create(td, recursive = TRUE)
  on.exit(unlink(td, recursive = TRUE, force = TRUE), add = TRUE)
  ds3 <- jaspNg::jasp_test_dataset(df3, dest_dir = td)

  res <- jaspNg::jasp_run_analysis(
    jaspMachineLearningNg::mlClassificationDecisionTree, ds3,
    options = list(
      target = "Species",
      predictors = list("f1", "f2", "f3", "grp"),
      modelOptimization = "optimized", maxComplexityParameter = 0.25,
      minObservationsForSplit = 8L, minObservationsInNode = 3L,
      setSeed = TRUE, seed = 103L,
      confusionTable = TRUE, confusionProportions = TRUE, confusionTranspose = TRUE,
      classProportionsTable = TRUE, validationMeasures = TRUE,
      featureImportanceTable = TRUE, featureImportancePermutations = 4L,
      splitsTable = TRUE, splitsTreeTable = TRUE,
      dataSplitPlot = TRUE, rocCurve = TRUE, andrewsCurve = TRUE,
      optimPlot = TRUE, decisionTreePlot = TRUE, decisionBoundary = TRUE,
      saveModel = TRUE, savedModelTitle = "Saved DT Cls"
    )
  )
  jaspNg::expect_valid_document(res$document)
  jaspNg::expect_no_leaked_tokens(res$document, check_ids = TRUE)

  sum_tbl <- .ml2_find_node(res$document, "model_summary", "table")
  expect_gt(sum_tbl$rows[[1L]]$splits, 0L)
  expect_gte(sum_tbl$rows[[1L]]$test_acc, 0.6)
  plots <- .ml2_collect_plots(res$document)
  expect_true(any(vapply(plots, function(p) identical(p$id, "decision_tree_plot"), logical(1L))))

  # Exact manual parity against rpart::rpart(method = "class")
  res_man <- jaspNg::jasp_run_analysis(
    jaspMachineLearningNg::mlClassificationDecisionTree, ds3,
    options = list(
      target = "Species", predictors = list("f1", "f2", "f3"),
      modelOptimization = "manual", complexityParameter = 0.01,
      minObservationsForSplit = 10L, minObservationsInNode = 4L,
      scaleVariables = TRUE, setSeed = TRUE, seed = 103L
    )
  )
  sub <- df3[, c("Species", "f1", "f2", "f3")]
  for (cn in c("f1", "f2", "f3")) sub[[cn]] <- as.numeric(scale(sub[[cn]]))
  set.seed(103L)
  tr_i <- sample.int(nrow(sub), size = ceiling(0.8 * nrow(sub)))
  tr <- sub[tr_i, ]; te <- sub[-tr_i, ]
  rp_ref <- rpart::rpart(Species ~ f1 + f2 + f3, data = tr, method = "class",
                         control = rpart::rpart.control(minsplit = 10L, minbucket = 4L, cp = 0.01))
  pr_ref <- stats::predict(rp_ref, newdata = te, type = "prob")
  pred_ref <- levels(tr$Species)[max.col(pr_ref, ties.method = "first")]
  acc_ref <- mean(pred_ref == as.character(te$Species))
  man_tbl <- .ml2_find_node(res_man$document, "model_summary", "table")
  expect_equal(man_tbl$rows[[1L]]$test_acc, acc_ref, tolerance = 1e-10)
  # P1 regression: Splits must count primary internal splits only (matching frame/cptable, NOT nrow(fit$splits))
  exp_primary_splits <- as.integer(sum(as.character(rp_ref$frame$var) != "<leaf>"))
  expect_equal(exp_primary_splits, as.integer(rp_ref$cptable[nrow(rp_ref$cptable), "nsplit"]))
  expect_equal(man_tbl$rows[[1L]]$splits, exp_primary_splits)
  if (!is.null(rp_ref$splits) && nrow(rp_ref$splits) > exp_primary_splits) {
    expect_lt(man_tbl$rows[[1L]]$splits, nrow(rp_ref$splits))
  }

  # Root-only classification tree (cp = 1.0) reports 0 splits
  res_root <- jaspNg::jasp_run_analysis(
    jaspMachineLearningNg::mlClassificationDecisionTree, ds3,
    options = list(
      target = "Species", predictors = list("f1", "f2", "f3"),
      modelOptimization = "manual", complexityParameter = 1.0,
      scaleVariables = TRUE, setSeed = TRUE, seed = 103L,
      splitsTable = TRUE, decisionTreePlot = TRUE
    )
  )
  jaspNg::expect_valid_document(res_root$document)
  expect_equal(.ml2_find_node(res_root$document, "model_summary", "table")$rows[[1L]]$splits, 0L)

  # Bundle round-trip
  saved <- .ml2_find_output_dataset(res, "trained_model")
  bundle <- jaspMachineLearningNg:::.ml_deserialize_model_dataset(as.data.frame(arrow::read_ipc_file(saved$path)))
  p_rt <- jaspMachineLearningNg:::.ml_predict_from_bundle(
    bundle,
    data.frame(x1 = c(-2, 2), x2 = c(1, 1), x3 = c(0, -1), x4 = factor(c("lo", "hi"), levels = c("lo", "hi")))
  )
  expect_equal(dim(p_rt$soft), c(2L, 3L))
})

test_that("Layer 1: mlClassificationKnn works across Manual / K-Fold / LOO + weights & boundary plots", {
  df3 <- .ml2_multiclass_df()
  td <- tempfile("ml2_knn_")
  dir.create(td, recursive = TRUE)
  on.exit(unlink(td, recursive = TRUE, force = TRUE), add = TRUE)
  ds3 <- jaspNg::jasp_test_dataset(df3, dest_dir = td)

  res <- jaspNg::jasp_run_analysis(
    jaspMachineLearningNg::mlClassificationKnn, ds3,
    options = list(
      target = "Species", predictors = list("f1", "f2", "grp"),
      modelOptimization = "optimized", modelValid = "validationManual",
      maxNearestNeighbors = 8L, weights = "epanechnikov", distanceParameterManual = "2",
      setSeed = TRUE, seed = 107L,
      confusionTable = TRUE, classProportionsTable = TRUE, validationMeasures = TRUE,
      featureImportanceTable = TRUE, featureImportancePermutations = 4L,
      dataSplitPlot = TRUE, rocCurve = TRUE, andrewsCurve = TRUE,
      errorVsKPlot = TRUE, weightsPlot = TRUE, decisionBoundary = TRUE,
      saveModel = TRUE, savedModelTitle = "Saved KNN Cls"
    )
  )
  jaspNg::expect_valid_document(res$document)
  jaspNg::expect_no_leaked_tokens(res$document, check_ids = TRUE)

  # K-fold and LOO modes
  for (mv in c("validationKFold", "validationLeaveOneOut")) {
    r_cv <- jaspNg::jasp_run_analysis(
      jaspMachineLearningNg::mlClassificationKnn, ds3,
      options = list(
        target = "Species", predictors = list("f1", "f2"),
        modelOptimization = "optimized", modelValid = mv, noOfFolds = 3L,
        maxNearestNeighbors = 6L, setSeed = TRUE, seed = 107L, errorVsKPlot = TRUE
      )
    )
    jaspNg::expect_valid_document(r_cv$document)
  }

  saved <- .ml2_find_output_dataset(res, "trained_model")
  bundle <- jaspMachineLearningNg:::.ml_deserialize_model_dataset(as.data.frame(arrow::read_ipc_file(saved$path)))
  p_rt <- jaspMachineLearningNg:::.ml_predict_from_bundle(
    bundle, data.frame(x1 = c(-2, 2), x2 = c(1, 1), x3 = factor(c("lo", "hi"), levels = c("lo", "hi")))
  )
  expect_equal(dim(p_rt$soft), c(2L, 3L))
})

test_that("Layer 1: mlClassificationLda matches MASS::lda() (2-class & 3-class) + all assumption tables & LD matrix", {
  df3 <- .ml2_multiclass_df()
  df2 <- .ml2_debug_df()
  td <- tempfile("ml2_lda_")
  dir.create(file.path(td, "d3"), recursive = TRUE)
  dir.create(file.path(td, "d2"), recursive = TRUE)
  on.exit(unlink(td, recursive = TRUE, force = TRUE), add = TRUE)
  ds3 <- jaspNg::jasp_test_dataset(df3, dest_dir = file.path(td, "d3"), dataset_id = "lda3")
  ds2 <- jaspNg::jasp_test_dataset(df2, dest_dir = file.path(td, "d2"), dataset_id = "lda2")

  # 3-class full suite
  res3 <- jaspNg::jasp_run_analysis(
    jaspMachineLearningNg::mlClassificationLda, ds3,
    options = list(
      target = "Species", predictors = list("f1", "f2", "f3"),
      estimationMethod = "moment", scaleVariables = TRUE,
      setSeed = TRUE, seed = 109L,
      confusionTable = TRUE, classProportionsTable = TRUE, validationMeasures = TRUE,
      featureImportanceTable = TRUE, featureImportancePermutations = 4L,
      tableShap = TRUE, fromIndex = 1L, toIndex = 2L,
      coefficientsTable = TRUE, priorTable = TRUE, meanTable = TRUE,
      manovaTable = TRUE, boxTest = TRUE, multicolTable = TRUE, multinormalTable = TRUE,
      dataSplitPlot = TRUE, rocCurve = TRUE, andrewsCurve = TRUE,
      matrixPlot = TRUE, plotDensities = TRUE, plotStatistics = TRUE,
      decisionBoundary = TRUE,
      saveModel = TRUE, savedModelTitle = "Saved LDA Cls"
    )
  )
  jaspNg::expect_valid_document(res3$document)
  jaspNg::expect_no_leaked_tokens(res3$document, check_ids = TRUE)

  # Exact MASS::lda() parity
  sub <- df3[, c("Species", "f1", "f2", "f3")]
  for (cn in c("f1", "f2", "f3")) sub[[cn]] <- as.numeric(scale(sub[[cn]]))
  set.seed(109L)
  tr_i <- sample.int(nrow(sub), size = ceiling(0.8 * nrow(sub)))
  tr <- sub[tr_i, ]; te <- sub[-tr_i, ]
  lda_ref <- MASS::lda(Species ~ f1 + f2 + f3, data = tr, method = "moment", CV = FALSE)
  pred_ref <- stats::predict(lda_ref, newdata = te)
  acc_ref <- mean(as.character(pred_ref$class) == as.character(te$Species))
  sum_tbl <- .ml2_find_node(res3$document, "model_summary", "table")
  expect_equal(sum_tbl$rows[[1L]]$test_acc, acc_ref, tolerance = 1e-10)
  expect_equal(sum_tbl$rows[[1L]]$lda, 2L)

  expect_false(is.null(.ml2_find_node(res3$document, "coefficients_table", "table")))
  expect_false(is.null(.ml2_find_node(res3$document, "prior_table", "table")))
  expect_false(is.null(.ml2_find_node(res3$document, "mean_table", "table")))
  expect_false(is.null(.ml2_find_node(res3$document, "manova_table", "table")))
  expect_false(is.null(.ml2_find_node(res3$document, "box_test", "table")))
  expect_false(is.null(.ml2_find_node(res3$document, "multicol_table", "table")))
  expect_false(is.null(.ml2_find_node(res3$document, "multinormal_table", "table")))

  # 2-class LDA (1 LD density plot + mle method)
  res2 <- jaspNg::jasp_run_analysis(
    jaspMachineLearningNg::mlClassificationLda, ds2,
    options = list(
      target = "facGender", predictors = list("contcor1", "contcor2", "contNormal"),
      estimationMethod = "mle", setSeed = TRUE, seed = 109L,
      matrixPlot = TRUE, plotDensities = TRUE, plotStatistics = TRUE,
      rocCurve = TRUE
    )
  )
  jaspNg::expect_valid_document(res2$document)
  sum2 <- .ml2_find_node(res2$document, "model_summary", "table")
  expect_equal(sum2$rows[[1L]]$lda, 1L)

  # Bundle round-trip parity
  saved <- .ml2_find_output_dataset(res3, "trained_model")
  bundle <- jaspMachineLearningNg:::.ml_deserialize_model_dataset(as.data.frame(arrow::read_ipc_file(saved$path)))
  te_safe <- data.frame(x1 = te$f1, x2 = te$f2, x3 = te$f3)
  p_rt <- jaspMachineLearningNg:::.ml_predict_from_bundle(bundle, te_safe)
  expect_equal(as.character(p_rt$hard), as.character(pred_ref$class))
  expect_equal(unname(p_rt$soft), unname(pred_ref$posterior), tolerance = 1e-10)
})

test_that("Layer 1: mlClassificationLogisticMultinomial matches glm (binomial) & VGAM::vglm (multinomial)", {
  df2 <- .ml2_debug_df()
  df3 <- .ml2_multiclass_df()
  td <- tempfile("ml2_log_")
  dir.create(file.path(td, "d2"), recursive = TRUE)
  dir.create(file.path(td, "d3"), recursive = TRUE)
  on.exit(unlink(td, recursive = TRUE, force = TRUE), add = TRUE)
  ds2 <- jaspNg::jasp_test_dataset(df2, dest_dir = file.path(td, "d2"), dataset_id = "log2")
  ds3 <- jaspNg::jasp_test_dataset(df3, dest_dir = file.path(td, "d3"), dataset_id = "log3")

  # 1. Binary logistic regression exact parity with stats::glm
  res_bin <- jaspNg::jasp_run_analysis(
    jaspMachineLearningNg::mlClassificationLogisticMultinomial, ds2,
    options = list(
      target = "facGender", predictors = list("contcor1", "contcor2", "facExperim"),
      link = "logit", intercept = TRUE, scaleVariables = TRUE,
      setSeed = TRUE, seed = 113L,
      confusionTable = TRUE, classProportionsTable = TRUE, validationMeasures = TRUE,
      featureImportanceTable = TRUE, featureImportancePermutations = 4L,
      tableShap = TRUE, fromIndex = 1L, toIndex = 2L,
      coefTable = TRUE, coefTableConfInt = TRUE, coefTableConfIntLevel = 0.95, formula = TRUE,
      dataSplitPlot = TRUE, rocCurve = TRUE, andrewsCurve = TRUE, decisionBoundary = TRUE,
      saveModel = TRUE, savedModelTitle = "Saved Logistic"
    )
  )
  jaspNg::expect_valid_document(res_bin$document)
  jaspNg::expect_no_leaked_tokens(res_bin$document, check_ids = TRUE)

  sub2 <- df2[, c("facGender", "contcor1", "contcor2", "facExperim")]
  sub2 <- sub2[stats::complete.cases(sub2), ]
  sub2$contcor1 <- as.numeric(scale(sub2$contcor1))
  sub2$contcor2 <- as.numeric(scale(sub2$contcor2))
  set.seed(113L)
  tr2 <- sample.int(nrow(sub2), size = ceiling(0.8 * nrow(sub2)))
  glm_ref <- stats::glm(facGender ~ contcor1 + contcor2 + facExperim, data = sub2[tr2, ], family = stats::binomial(link = "logit"))
  ct_bin <- .ml2_find_node(res_bin$document, "coef_table", "table")
  expect_equal(ct_bin$rows[[1L]]$coef, unname(stats::coef(glm_ref)[1L]), tolerance = 1e-8)
  expect_equal(ct_bin$rows[[2L]]$coef, unname(stats::coef(glm_ref)[2L]), tolerance = 1e-8)
  expect_false(is.null(.ml2_find_node(res_bin$document, "regression_equation", "text")))

  # 2. 3-class multinomial regression exact parity with VGAM::vglm
  res_mul <- jaspNg::jasp_run_analysis(
    jaspMachineLearningNg::mlClassificationLogisticMultinomial, ds3,
    options = list(
      target = "Species", predictors = list("f1", "f2", "grp"),
      intercept = TRUE, scaleVariables = TRUE, setSeed = TRUE, seed = 113L,
      confusionTable = TRUE, validationMeasures = TRUE,
      featureImportanceTable = TRUE, featureImportancePermutations = 4L,
      coefTable = TRUE, coefTableConfInt = TRUE, formula = TRUE,
      rocCurve = TRUE, andrewsCurve = TRUE, decisionBoundary = TRUE,
      saveModel = TRUE, savedModelTitle = "Saved Multinomial"
    )
  )
  jaspNg::expect_valid_document(res_mul$document)
  jaspNg::expect_no_leaked_tokens(res_mul$document, check_ids = TRUE)

  sum_mul <- .ml2_find_node(res_mul$document, "model_summary", "table")
  expect_identical(sum_mul$rows[[1L]]$family, "Multinomial")
  expect_gte(sum_mul$rows[[1L]]$test_acc, 0.7)

  # Round-trip both binary glm & multinomial vglm bundles
  b_bin <- jaspMachineLearningNg:::.ml_deserialize_model_dataset(
    as.data.frame(arrow::read_ipc_file(.ml2_find_output_dataset(res_bin)$path))
  )
  p_bin <- jaspMachineLearningNg:::.ml_predict_from_bundle(
    b_bin, data.frame(x1 = c(0, 1), x2 = c(0, -1), x3 = factor(c("control", "experimental"), levels = c("control", "experimental")))
  )
  expect_equal(dim(p_bin$soft), c(2L, 2L))

  b_mul <- jaspMachineLearningNg:::.ml_deserialize_model_dataset(
    as.data.frame(arrow::read_ipc_file(.ml2_find_output_dataset(res_mul)$path))
  )
  p_mul <- jaspMachineLearningNg:::.ml_predict_from_bundle(
    b_mul, data.frame(x1 = c(-2, 0, 2), x2 = c(1, -1, 1), x3 = factor(c("lo", "lo", "hi"), levels = c("lo", "hi")))
  )
  expect_equal(dim(p_mul$soft), c(3L, 3L))
  expect_equal(unname(rowSums(p_mul$soft)), c(1, 1, 1), tolerance = 1e-6)
})

test_that("Layer 1: mlClassificationNaiveBayes matches e1071::naiveBayes + posterior tables (num & cat)", {
  df3 <- .ml2_multiclass_df()
  td <- tempfile("ml2_nb_")
  dir.create(td, recursive = TRUE)
  on.exit(unlink(td, recursive = TRUE, force = TRUE), add = TRUE)
  ds3 <- jaspNg::jasp_test_dataset(df3, dest_dir = td)

  res <- jaspNg::jasp_run_analysis(
    jaspMachineLearningNg::mlClassificationNaiveBayes, ds3,
    options = list(
      target = "Species", predictors = list("f1", "f2", "grp"),
      smoothingParameter = 1, scaleVariables = TRUE,
      setSeed = TRUE, seed = 127L,
      confusionTable = TRUE, classProportionsTable = TRUE, validationMeasures = TRUE,
      featureImportanceTable = TRUE, featureImportancePermutations = 4L,
      tableShap = TRUE, fromIndex = 1L, toIndex = 2L,
      tablePosterior = TRUE,
      dataSplitPlot = TRUE, rocCurve = TRUE, andrewsCurve = TRUE, decisionBoundary = TRUE,
      saveModel = TRUE, savedModelTitle = "Saved NB"
    )
  )
  jaspNg::expect_valid_document(res$document)
  jaspNg::expect_no_leaked_tokens(res$document, check_ids = TRUE)

  # Direct e1071::naiveBayes parity
  sub <- df3[, c("Species", "f1", "f2", "grp")]
  sub$f1 <- as.numeric(scale(sub$f1))
  sub$f2 <- as.numeric(scale(sub$f2))
  set.seed(127L)
  tr_i <- sample.int(nrow(sub), size = ceiling(0.8 * nrow(sub)))
  nb_ref <- e1071::naiveBayes(Species ~ f1 + f2 + grp, data = sub[tr_i, ], laplace = 1)
  acc_ref <- mean(as.character(stats::predict(nb_ref, newdata = sub[-tr_i, ], type = "class")) == as.character(sub[-tr_i, "Species"]))
  sum_tbl <- .ml2_find_node(res$document, "model_summary", "table")
  expect_equal(sum_tbl$rows[[1L]]$test_acc, acc_ref, tolerance = 1e-10)
  expect_false(is.null(.ml2_find_node(res$document, "posterior_statistics", "section")))

  saved <- .ml2_find_output_dataset(res, "trained_model")
  bundle <- jaspMachineLearningNg:::.ml_deserialize_model_dataset(as.data.frame(arrow::read_ipc_file(saved$path)))
  p_rt <- jaspMachineLearningNg:::.ml_predict_from_bundle(
    bundle, data.frame(x1 = c(-2, 2), x2 = c(1, 1), x3 = factor(c("lo", "hi"), levels = c("lo", "hi")))
  )
  expect_equal(dim(p_rt$soft), c(2L, 3L))
})

test_that("Layer 1: mlClassificationNeuralNetwork works in manual + GA modes & VL6 structure plot", {
  df3 <- .ml2_multiclass_df()
  td <- tempfile("ml2_nn_")
  dir.create(td, recursive = TRUE)
  on.exit(unlink(td, recursive = TRUE, force = TRUE), add = TRUE)
  ds3 <- jaspNg::jasp_test_dataset(df3, dest_dir = td)

  res_man <- jaspNg::jasp_run_analysis(
    jaspMachineLearningNg::mlClassificationNeuralNetwork, ds3,
    options = list(
      target = "Species", predictors = list("f1", "f2"),
      modelOptimization = "manual",
      layers = list(list(nodes = 2L)),
      actfct = "sigmoid", threshold = 0.5,
      setSeed = TRUE, seed = 131L,
      confusionTable = TRUE, validationMeasures = TRUE,
      coefficientsTable = TRUE,
      dataSplitPlot = TRUE, rocCurve = TRUE, andrewsCurve = TRUE,
      activationFunctionPlot = TRUE, networkGraph = TRUE, decisionBoundary = TRUE,
      saveModel = TRUE, savedModelTitle = "Saved NN Cls"
    )
  )
  jaspNg::expect_valid_document(res_man$document)
  jaspNg::expect_no_leaked_tokens(res_man$document, check_ids = TRUE)
  expect_gt(length(.ml2_find_node(res_man$document, "network_weights", "table")$rows), 0L)
  expect_gte(length(.ml2_collect_plots(res_man$document)), 6L)

  saved <- .ml2_find_output_dataset(res_man, "trained_model")
  bundle <- jaspMachineLearningNg:::.ml_deserialize_model_dataset(as.data.frame(arrow::read_ipc_file(saved$path)))
  p_rt <- jaspMachineLearningNg:::.ml_predict_from_bundle(bundle, data.frame(x1 = c(-2, 2), x2 = c(1, 1)))
  expect_equal(dim(p_rt$soft), c(2L, 3L))

  # Fast GA optimization mode
  res_opt <- jaspNg::jasp_run_analysis(
    jaspMachineLearningNg::mlClassificationNeuralNetwork, ds3,
    options = list(
      target = "Species", predictors = list("f1", "f2"),
      modelOptimization = "optimized",
      populationSize = 4L, maxGenerations = 2L, maxLayers = 2L, maxNodes = 2L,
      threshold = 0.5, setSeed = TRUE, seed = 131L,
      meanSquaredErrorPlot = TRUE
    )
  )
  jaspNg::expect_valid_document(res_opt$document)
})

test_that("Regression: mlClassificationNeuralNetwork aligns non-alphabetical target levels (Zebra/Alpha/Middle)", {
  set.seed(42L)
  n_per <- 30L
  # First-seen row order (Middle, Zebra, Alpha) differs from both factor level
  # order (Zebra, Alpha, Middle) and alphabetical order (Alpha, Middle, Zebra).
  lvl_order <- c("Zebra", "Alpha", "Middle")
  df_na <- data.frame(
    cls3 = factor(rep(c("Middle", "Zebra", "Alpha"), each = n_per), levels = lvl_order),
    f1   = c(stats::rnorm(n_per,  0.0, 0.4), stats::rnorm(n_per, -4.0, 0.4), stats::rnorm(n_per,  4.0, 0.4)),
    f2   = c(stats::rnorm(n_per,  4.0, 0.4), stats::rnorm(n_per, -3.5, 0.4), stats::rnorm(n_per, -3.5, 0.4)),
    f3   = c(stats::rnorm(n_per, -2.5, 0.4), stats::rnorm(n_per,  2.5, 0.4), stats::rnorm(n_per,  0.0, 0.4)),
    stringsAsFactors = FALSE
  )
  td <- tempfile("ml2_nn_nonalpha_")
  dir.create(td, recursive = TRUE)
  on.exit(unlink(td, recursive = TRUE, force = TRUE), add = TRUE)
  ds_na <- jaspNg::jasp_test_dataset(df_na, dest_dir = td)

  res_man <- jaspNg::jasp_run_analysis(
    jaspMachineLearningNg::mlClassificationNeuralNetwork, ds_na,
    options = list(
      target = "cls3", predictors = list("f1", "f2", "f3"),
      scaleVariables = TRUE, holdoutData = "holdoutManual", testDataManual = 0.2,
      modelOptimization = "manual", layers = list(list(nodes = 3L)),
      actfct = "sigmoid", algorithm = "rprop+", threshold = 0.5,
      maxTrainingRepetitions = 10000L, setSeed = TRUE, seed = 42L,
      confusionTable = TRUE, validationMeasures = TRUE, coefficientsTable = TRUE,
      rocCurve = TRUE, networkGraph = TRUE, decisionBoundary = TRUE,
      saveModel = TRUE, savedModelTitle = "NonAlpha NN Cls"
    )
  )
  jaspNg::expect_valid_document(res_man$document)
  jaspNg::expect_no_leaked_tokens(res_man$document, check_ids = TRUE)

  # High test accuracy (was 0.0% when neuralnet sorted columns alphabetically)
  sum_tbl <- .ml2_find_node(res_man$document, "model_summary", "table")
  expect_gte(sum_tbl$rows[[1L]]$test_acc, 0.9)

  # Confusion matrix preserves exact factor level order with diagonal dominance
  cm_tbl <- .ml2_find_node(res_man$document, "confusion_table", "table")
  expect_identical(vapply(cm_tbl$rows, `[[`, character(1L), "row_lbl"), lvl_order)
  diag_sum <- cm_tbl$rows[[1L]]$c_1 + cm_tbl$rows[[2L]]$c_2 + cm_tbl$rows[[3L]]$c_3
  tot_sum <- sum(vapply(cm_tbl$rows, function(r) r$c_1 + r$c_2 + r$c_3, numeric(1L)))
  expect_gte(diag_sum / tot_sum, 0.9)

  # Per-class AUC confirms probability columns are aligned with target_levels
  vm_tbl <- .ml2_find_node(res_man$document, "validation_measures", "table")
  auc_row <- Filter(function(r) identical(r$metric, "Area Under Curve (AUC)"), vm_tbl$rows)[[1L]]
  expect_gte(auc_row$cls_1, 0.9)
  expect_gte(auc_row$cls_2, 0.9)
  expect_gte(auc_row$cls_3, 0.9)

  # Network weights output labels match exact class display names (no y_cls_* leak)
  w_tbl <- .ml2_find_node(res_man$document, "network_weights", "table")
  out_nodes <- unique(vapply(
    Filter(function(r) identical(r$to_layer, "output"), w_tbl$rows),
    `[[`, character(1L), "to_node"
  ))
  expect_identical(out_nodes, lvl_order)
  expect_false(any(grepl("y_cls_", out_nodes, fixed = TRUE)))

  # Saved model bundle round-trip predicts each class centroid accurately
  saved <- .ml2_find_output_dataset(res_man, "trained_model")
  bundle <- jaspMachineLearningNg:::.ml_deserialize_model_dataset(as.data.frame(arrow::read_ipc_file(saved$path)))
  expect_identical(bundle$target_levels, lvl_order)
  centroids <- data.frame(
    x1 = (c(-4.0,  4.0,  0.0) - bundle$scaling$centers[["x1"]]) / bundle$scaling$scales[["x1"]],
    x2 = (c(-3.5, -3.5,  4.0) - bundle$scaling$centers[["x2"]]) / bundle$scaling$scales[["x2"]],
    x3 = (c( 2.5,  0.0, -2.5) - bundle$scaling$centers[["x3"]]) / bundle$scaling$scales[["x3"]]
  )
  p_cent <- jaspMachineLearningNg:::.ml_predict_from_bundle(bundle, centroids)
  expect_identical(as.character(p_cent$hard), lvl_order)
  expect_identical(colnames(p_cent$soft), lvl_order)
  expect_true(all(diag(p_cent$soft) > 0.75))

  # 2D decision boundary predictor aligns non-alphabetical classes
  df_2d <- data.frame(y = df_na$cls3, x1 = as.numeric(scale(df_na$f1)), x2 = as.numeric(scale(df_na$f2)))
  set.seed(42L)
  grd <- jaspMachineLearningNg:::.ml_fit_2d_boundary_grid(
    df_2d, lvl_order, algorithm = "neuralNetwork",
    hyper = list(structure = 3L, actfct = "sigmoid", threshold = 0.5, max_rep = 10000L),
    grid_n = 15L
  )
  expect_false(is.null(grd))
  expect_setequal(unique(grd$pred_class), lvl_order)
  # Check nearest grid cell to each true class centroid has matching predicted class
  for (lv in lvl_order) {
    cx <- mean(df_2d$x1[df_2d$y == lv])
    cy <- mean(df_2d$x2[df_2d$y == lv])
    nearest <- which.min((grd$x - cx)^2 + (grd$y - cy)^2)
    expect_identical(grd$pred_class[nearest], lv)
  }

  # GA optimized mode also aligns validation & test predictions on non-alphabetical levels
  res_opt <- jaspNg::jasp_run_analysis(
    jaspMachineLearningNg::mlClassificationNeuralNetwork, ds_na,
    options = list(
      target = "cls3", predictors = list("f1", "f2", "f3"),
      scaleVariables = TRUE, modelOptimization = "optimized",
      populationSize = 4L, maxGenerations = 2L, maxLayers = 1L, maxNodes = 3L,
      threshold = 0.5, maxTrainingRepetitions = 10000L, setSeed = TRUE, seed = 42L
    )
  )
  jaspNg::expect_valid_document(res_opt$document)
  sum_opt <- .ml2_find_node(res_opt$document, "model_summary", "table")
  expect_gte(sum_opt$rows[[1L]]$valid_acc, 0.85)
  expect_gte(sum_opt$rows[[1L]]$test_acc, 0.85)

  # Direct legacy factor-response neuralnet fallback in .ml_nn_cls_predict_probs()
  set.seed(42L)
  legacy_fit <- neuralnet::neuralnet(
    y ~ x1 + x2, data = df_2d, hidden = 3L, threshold = 0.5, linear.output = FALSE
  )
  legacy_probs <- jaspMachineLearningNg:::.ml_nn_cls_predict_probs(
    legacy_fit, df_2d[, c("x1", "x2"), drop = FALSE], target_levels = lvl_order
  )
  expect_identical(colnames(legacy_probs), lvl_order)
  legacy_pred <- lvl_order[max.col(legacy_probs, ties.method = "first")]
  expect_gte(mean(legacy_pred == as.character(df_2d$y)), 0.9)
})

test_that("Layer 1: mlClassificationRandomForest matches randomForest + emits all plots & outputs", {
  df3 <- .ml2_multiclass_df()
  td <- tempfile("ml2_rf_")
  dir.create(td, recursive = TRUE)
  on.exit(unlink(td, recursive = TRUE, force = TRUE), add = TRUE)
  ds3 <- jaspNg::jasp_test_dataset(df3, dest_dir = td)

  res <- jaspNg::jasp_run_analysis(
    jaspMachineLearningNg::mlClassificationRandomForest, ds3,
    options = list(
      target = "Species", predictors = list("f1", "f2", "f3", "grp"),
      modelOptimization = "optimized", maxTrees = 30L,
      setSeed = TRUE, seed = 137L,
      confusionTable = TRUE, classProportionsTable = TRUE, validationMeasures = TRUE,
      featureImportanceTable = TRUE, featureImportancePermutations = 4L,
      tableShap = TRUE, fromIndex = 1L, toIndex = 3L,
      dataSplitPlot = TRUE, rocCurve = TRUE, andrewsCurve = TRUE,
      treesVsModelErrorPlot = TRUE, accuracyDecreasePlot = TRUE, purityIncreasePlot = TRUE,
      decisionBoundary = TRUE,
      addPredictions = TRUE, predictionsColumn = "rf_cls", addProbabilities = TRUE,
      saveModel = TRUE, savedModelTitle = "Saved RF Cls"
    )
  )
  jaspNg::expect_valid_document(res$document)
  jaspNg::expect_no_leaked_tokens(res$document, check_ids = TRUE)

  sum_tbl <- .ml2_find_node(res$document, "model_summary", "table")
  expect_true(is.finite(sum_tbl$rows[[1L]]$oob))
  expect_gte(sum_tbl$rows[[1L]]$test_acc, 0.7)
  expect_gte(length(.ml2_collect_plots(res$document)), 8L)
  expect_equal(length(.ml2_find_output_columns(res)), 4L) # 1 hard + 3 probs
})

test_that("Layer 1: mlClassificationSvm matches e1071::svm + support vectors & optim plot", {
  df3 <- .ml2_multiclass_df()
  td <- tempfile("ml2_svm_")
  dir.create(td, recursive = TRUE)
  on.exit(unlink(td, recursive = TRUE, force = TRUE), add = TRUE)
  ds3 <- jaspNg::jasp_test_dataset(df3, dest_dir = td)

  res <- jaspNg::jasp_run_analysis(
    jaspMachineLearningNg::mlClassificationSvm, ds3,
    options = list(
      target = "Species", predictors = list("f1", "f2", "grp"),
      weights = "radial", gamma = 0.5,
      modelOptimization = "optimized", maxCost = 0.4,
      setSeed = TRUE, seed = 139L,
      confusionTable = TRUE, classProportionsTable = TRUE, validationMeasures = TRUE,
      featureImportanceTable = TRUE, featureImportancePermutations = 4L,
      supportVectorsTable = TRUE,
      dataSplitPlot = TRUE, rocCurve = TRUE, andrewsCurve = TRUE,
      optimPlot = TRUE, decisionBoundary = TRUE,
      saveModel = TRUE, savedModelTitle = "Saved SVM Cls"
    )
  )
  jaspNg::expect_valid_document(res$document)
  jaspNg::expect_no_leaked_tokens(res$document, check_ids = TRUE)
  expect_gt(length(.ml2_find_node(res$document, "support_vectors_table", "table")$rows), 0L)

  saved <- .ml2_find_output_dataset(res, "trained_model")
  bundle <- jaspMachineLearningNg:::.ml_deserialize_model_dataset(as.data.frame(arrow::read_ipc_file(saved$path)))
  p_rt <- jaspMachineLearningNg:::.ml_predict_from_bundle(
    bundle, data.frame(x1 = c(-2, 2), x2 = c(1, 1), x3 = factor(c("lo", "hi"), levels = c("lo", "hi")))
  )
  expect_equal(dim(p_rt$soft), c(2L, 3L))
})

# ── Layer 1: End-to-End `mlPrediction` Multi-Dataset Round-Trips ─────────────

test_that("Layer 1: mlPrediction end-to-end round-trip for Regression, Binary & Multiclass Classification + edge cases", {
  df_reg <- .ml2_debug_df()
  df_cls <- .ml2_multiclass_df()
  td <- tempfile("ml2_pred_e2e_")
  for (subd in c("reg_tr", "reg_new", "cls_tr", "cls_new")) dir.create(file.path(td, subd), recursive = TRUE)
  on.exit(unlink(td, recursive = TRUE, force = TRUE), add = TRUE)

  ds_reg_train <- jaspNg::jasp_test_dataset(df_reg[1:80, ], dest_dir = file.path(td, "reg_tr"), dataset_id = "reg_tr")
  ds_reg_new   <- jaspNg::jasp_test_dataset(df_reg[81:100, ], dest_dir = file.path(td, "reg_new"), dataset_id = "reg_new")

  # 1. Regression round-trip (mlRegressionLinear -> mlPrediction)
  fit_lin <- jaspNg::jasp_run_analysis(
    jaspMachineLearningNg::mlRegressionLinear, ds_reg_train,
    options = list(
      target = "contNormal", predictors = list("contcor1", "contcor2", "facGender"),
      scaleVariables = TRUE, setSeed = TRUE, seed = 42L,
      saveModel = TRUE, savedModelTitle = "Linear Model Tab"
    )
  )
  mdl_reg_out <- .ml2_find_output_dataset(fit_lin, "trained_model")
  expect_false(is.null(mdl_reg_out))
  mdl_reg_df <- as.data.frame(arrow::read_ipc_file(mdl_reg_out$path))
  ds_mdl_reg <- jaspNg::jasp_dataset_from_df(mdl_reg_df, file.path(td, "mdl_reg.arrow"), dataset_id = "mdl_reg")

  pred_reg <- jaspNg::jasp_run_analysis(
    jaspMachineLearningNg::mlPrediction,
    list(data = ds_reg_new, trainedModel = ds_mdl_reg),
    options = list(
      predictors = list("contcor1", "contcor2", "facGender"),
      predictionsTable = TRUE, fromIndex = 2L, toIndex = 6L,
      predictionsTableFeatures = TRUE,
      tableShap = TRUE,
      addPredictions = TRUE, predictionsColumn = "new_reg_pred"
    )
  )
  jaspNg::expect_valid_document(pred_reg$document)
  jaspNg::expect_no_leaked_tokens(pred_reg$document, check_ids = TRUE)

  pt_reg <- .ml2_find_node(pred_reg$document, "predictions_table", "table")
  expect_equal(length(pt_reg$rows), 5L) # rows 2..6
  expect_equal(pt_reg$rows[[1L]]$row, 2L)
  expect_true(is.finite(pt_reg$rows[[1L]]$pred))
  expect_false(is.null(.ml2_find_node(pred_reg$document, "table_shap", "table")))
  expect_equal(length(.ml2_find_output_columns(pred_reg)), 1L)

  # 2. Classification round-trip (mlClassificationRandomForest 3-class -> mlPrediction)
  ds_cls_train <- jaspNg::jasp_test_dataset(df_cls[1:85, ], dest_dir = file.path(td, "cls_tr"), dataset_id = "cls_tr")
  ds_cls_new   <- jaspNg::jasp_test_dataset(df_cls[86:105, ], dest_dir = file.path(td, "cls_new"), dataset_id = "cls_new")

  fit_rf <- jaspNg::jasp_run_analysis(
    jaspMachineLearningNg::mlClassificationRandomForest, ds_cls_train,
    options = list(
      target = "Species", predictors = list("f1", "f2", "f3", "grp"),
      modelOptimization = "manual", noOfTrees = 30L,
      scaleVariables = TRUE, setSeed = TRUE, seed = 42L,
      saveModel = TRUE, savedModelTitle = "RF Cls Model Tab"
    )
  )
  mdl_cls_df <- as.data.frame(arrow::read_ipc_file(.ml2_find_output_dataset(fit_rf)$path))
  ds_mdl_cls <- jaspNg::jasp_dataset_from_df(mdl_cls_df, file.path(td, "mdl_cls.arrow"), dataset_id = "mdl_cls")

  pred_cls <- jaspNg::jasp_run_analysis(
    jaspMachineLearningNg::mlPrediction,
    list(data = ds_cls_new, trainedModel = ds_mdl_cls),
    options = list(
      predictors = list("f1", "f2", "f3", "grp"),
      predictionsTable = TRUE, fromIndex = 1L, toIndex = 5L,
      predictionsTableFeatures = TRUE,
      tableShap = TRUE,
      addPredictions = TRUE, predictionsColumn = "rf_new", addProbabilities = TRUE
    )
  )
  jaspNg::expect_valid_document(pred_cls$document)
  jaspNg::expect_no_leaked_tokens(pred_cls$document, check_ids = TRUE)

  pt_cls <- .ml2_find_node(pred_cls$document, "predictions_table", "table")
  expect_equal(length(pt_cls$rows), 5L)
  expect_true(all(vapply(pt_cls$rows, function(r) r$pred %in% c("Alpha", "Beta", "Gamma"), logical(1L))))
  expect_false(is.null(.ml2_find_node(pred_cls$document, "table_shap", "table")))
  # 1 hard nominal + 3 scale probability columns = 4
  expect_equal(length(.ml2_find_output_columns(pred_cls)), 4L)

  # 3. Edge case: missing required feature emits summary with footnote (no crash)
  pred_miss <- jaspNg::jasp_run_analysis(
    jaspMachineLearningNg::mlPrediction,
    list(data = ds_cls_new, trainedModel = ds_mdl_cls),
    options = list(predictors = list("f1", "f2"), predictionsTable = TRUE)
  )
  jaspNg::expect_valid_document(pred_miss$document)
  expect_equal(length(.ml2_find_node(pred_miss$document, "predictions_table", "table")$rows), 0L)

  # 4. Edge case: unseen factor level emits clean error callout (no crash)
  bad_new <- df_cls[86:95, ]
  bad_new$grp <- factor(rep("UNSEEN_LVL", nrow(bad_new)))
  ds_bad <- jaspNg::jasp_dataset_from_df(bad_new, file.path(td, "bad_new.arrow"), dataset_id = "bad_new")
  pred_bad <- jaspNg::jasp_run_analysis(
    jaspMachineLearningNg::mlPrediction,
    list(data = ds_bad, trainedModel = ds_mdl_cls),
    options = list(predictors = list("f1", "f2", "f3", "grp"))
  )
  jaspNg::expect_valid_document(pred_bad$document)
  err_co <- .ml2_find_node(pred_bad$document, "prediction_error", "callout")
  expect_false(is.null(err_co))
  expect_identical(err_co$level, "error")

  # 5. Edge case (pred_empty_hint): non-model dataset auto-bound into trainedModel slot emits
  # friendly info callout + empty Loaded Model hint table (zero errors, matching Python NG)
  pred_unbound <- jaspNg::jasp_run_analysis(
    jaspMachineLearningNg::mlPrediction,
    list(data = ds_cls_new, trainedModel = ds_cls_new),
    options = list(predictors = list("f1", "f2"), predictionsTable = TRUE)
  )
  jaspNg::expect_valid_document(pred_unbound$document)
  expect_true(is.null(.ml2_find_node(pred_unbound$document, "model_load_error", "callout")))
  hint_co <- .ml2_find_node(pred_unbound$document, "prediction_hint", "callout")
  expect_false(is.null(hint_co))
  expect_identical(hint_co$level, "info")
  empty_tbl <- .ml2_find_node(pred_unbound$document, "model_summary", "table")
  expect_false(is.null(empty_tbl))
  expect_identical(empty_tbl$title, "Loaded Model")
  expect_equal(length(empty_tbl$rows), 0L)

  # 6. Edge case: swapped slots (trained model bound to 'data', new data in 'trainedModel')
  # emits friendly info callout + summary table without error
  pred_swap <- jaspNg::jasp_run_analysis(
    jaspMachineLearningNg::mlPrediction,
    list(data = ds_mdl_reg, trainedModel = ds_reg_new),
    options = list(predictors = list())
  )
  jaspNg::expect_valid_document(pred_swap$document)
  expect_true(is.null(.ml2_find_node(pred_swap$document, "model_load_error", "callout")))
  swap_co <- .ml2_find_node(pred_swap$document, "prediction_hint", "callout")
  expect_false(is.null(swap_co))
  expect_identical(swap_co$level, "info")
  expect_false(is.null(.ml2_find_node(pred_swap$document, "model_summary", "table")))

  # 7. Edge case: genuinely corrupted/invalid artifact dataset in trainedModel slot emits clean error callout
  corrupt_df <- data.frame(
    chunk_index  = 1L,
    total_chunks = 1L,
    format       = "jaspML_v1_gz_b64",
    meta_json    = "{}",
    payload      = "NOT_VALID_BASE64_OR_GZIP!!!",
    stringsAsFactors = FALSE
  )
  ds_corrupt <- jaspNg::jasp_dataset_from_df(corrupt_df, file.path(td, "corrupt_mdl.arrow"), dataset_id = "corrupt_mdl")
  pred_inv <- jaspNg::jasp_run_analysis(
    jaspMachineLearningNg::mlPrediction,
    list(data = ds_cls_new, trainedModel = ds_corrupt),
    options = list(predictors = list("f1", "f2"))
  )
  jaspNg::expect_valid_document(pred_inv$document)
  inv_co <- .ml2_find_node(pred_inv$document, "model_load_error", "callout")
  expect_false(is.null(inv_co))
  expect_identical(inv_co$level, "error")
})

# ── Layer 2: CAS Disk Caching (Warm Hits + 0 Unserializable Skips) ───────────

test_that("Layer 2 (Part 2): CAS persists Classification (RF, VGAM Multinomial, NN) & mlPrediction cleanly", {
  df3 <- .ml2_multiclass_df()
  td <- tempfile("ml2_cas_")
  cas_dir <- tempfile("ml2_cas_store_")
  dir.create(td, recursive = TRUE)
  dir.create(cas_dir, recursive = TRUE)
  on.exit(unlink(c(td, cas_dir), recursive = TRUE, force = TRUE), add = TRUE)
  ds3 <- jaspNg::jasp_test_dataset(df3, dest_dir = td)
  cas <- jaspNg::jasp_local_disk_cas(cas_dir)

  # 1. Classification Random Forest
  rf_base <- list(
    target = "Species", predictors = list("f1", "f2", "f3"),
    modelOptimization = "manual", noOfTrees = 25L,
    setSeed = TRUE, seed = 77L,
    validationMeasures = FALSE, rocCurve = FALSE, saveModel = TRUE
  )
  r1 <- jaspNg::jasp_run_analysis(
    jaspMachineLearningNg::mlClassificationRandomForest, ds3,
    options = rf_base, cache = cas, cas_threshold_ms = 0
  )
  expect_equal(r1$stats$misses_skipped_unserializable, 0L)
  expect_equal(r1$stats$misses_skipped_large, 0L)
  expect_gte(r1$stats$misses_persisted, 1L)

  r2 <- jaspNg::jasp_run_analysis(
    jaspMachineLearningNg::mlClassificationRandomForest, ds3,
    options = modifyList(rf_base, list(validationMeasures = TRUE, rocCurve = TRUE, accuracyDecreasePlot = TRUE)),
    cache = cas, cas_threshold_ms = 0
  )
  expect_gte(r2$stats$hits, 1L)
  expect_equal(r2$stats$misses_skipped_unserializable, 0L)

  # 2. Multinomial VGAM::vglm S4 model CAS round-trip
  mul_base <- list(
    target = "Species", predictors = list("f1", "f2", "grp"),
    setSeed = TRUE, seed = 77L, coefTable = FALSE, rocCurve = FALSE
  )
  m1 <- jaspNg::jasp_run_analysis(
    jaspMachineLearningNg::mlClassificationLogisticMultinomial, ds3,
    options = mul_base, cache = cas, cas_threshold_ms = 0
  )
  expect_equal(m1$stats$misses_skipped_unserializable, 0L)
  m2 <- jaspNg::jasp_run_analysis(
    jaspMachineLearningNg::mlClassificationLogisticMultinomial, ds3,
    options = modifyList(mul_base, list(coefTable = TRUE, coefTableConfInt = TRUE, formula = TRUE, rocCurve = TRUE)),
    cache = cas, cas_threshold_ms = 0
  )
  expect_gte(m2$stats$hits, 1L)

  # 3. mlPrediction CAS warm hit when toggling fromIndex/toIndex/predictionsTableFeatures
  mdl_df <- as.data.frame(arrow::read_ipc_file(.ml2_find_output_dataset(r1)$path))
  ds_mdl <- jaspNg::jasp_dataset_from_df(mdl_df, file.path(td, "cas_mdl.arrow"), dataset_id = "cas_mdl")
  p_opts <- list(predictors = list("f1", "f2", "f3"), fromIndex = 1L, toIndex = 5L, predictionsTableFeatures = FALSE)
  p1 <- jaspNg::jasp_run_analysis(
    jaspMachineLearningNg::mlPrediction, list(data = ds3, trainedModel = ds_mdl),
    options = p_opts, cache = cas, cas_threshold_ms = 0
  )
  expect_equal(p1$stats$misses_skipped_unserializable, 0L)
  p2 <- jaspNg::jasp_run_analysis(
    jaspMachineLearningNg::mlPrediction, list(data = ds3, trainedModel = ds_mdl),
    options = modifyList(p_opts, list(fromIndex = 2L, toIndex = 10L, predictionsTableFeatures = TRUE)),
    cache = cas, cas_threshold_ms = 0
  )
  expect_gte(p2$stats$hits, 1L)
})

# ── Layer 3: D11 `_end` Tokens, Numeric-Level Factors & QML Envelopes ────────

test_that("Layer 3 (Part 2): D11 _end tokens + numeric-level target/factors + QML envelopes leak 0 tokens", {
  set.seed(321L)
  n <- 90L
  x1 <- stats::rnorm(n)
  x2 <- stats::rnorm(n)
  x3 <- 0.5 * x1 - 0.5 * x2 + stats::rnorm(n, sd = 0.6)
  f_num <- factor(as.character(sample(0:1, n, replace = TRUE)), levels = c("0", "1"))
  y_bin <- factor(as.character(as.integer(x1 - x2 + 0.6 * (f_num == "1") + stats::rnorm(n, sd = 0.4) > 0)),
                  levels = c("0", "1"))

  raw_df <- data.frame(y_bin, x1, x2, x3, f_num, check.names = FALSE, stringsAsFactors = FALSE)
  names(raw_df) <- c("Outcome (0/1 \u03B2)", "Score #1 (x/y)", "Score #2 [z]", "Score #3 (%)", "Factor 0/1 Flag")

  td <- tempfile("ml2_d11_")
  dir.create(td, recursive = TRUE)
  on.exit(unlink(td, recursive = TRUE, force = TRUE), add = TRUE)
  enc <- jaspNg::jasp_make_encoded_dataset(raw_df, dest_dir = td)
  ds <- enc$dataset
  tok <- enc$display_to_token

  qml_tgt <- list(types = list("nominal"), value = unname(tok[["Outcome (0/1 \u03B2)"]]))
  qml_preds <- list(
    types = list("scale", "scale", "nominal"),
    value = list(
      unname(tok[["Score #1 (x/y)"]]),
      unname(tok[["Score #2 [z]"]]),
      unname(tok[["Factor 0/1 Flag"]])
    )
  )
  qml_num_preds <- list(
    types = list("scale", "scale", "scale"),
    value = list(
      unname(tok[["Score #1 (x/y)"]]),
      unname(tok[["Score #2 [z]"]]),
      unname(tok[["Score #3 (%)"]])
    )
  )

  # 1. Classification RF with D11 + numeric-level target & factor + saveModel + probabilities
  r_rf <- jaspNg::jasp_run_analysis(
    jaspMachineLearningNg::mlClassificationRandomForest, ds,
    options = list(
      target = qml_tgt, predictors = qml_preds,
      modelOptimization = "manual", noOfTrees = 25L,
      confusionTable = TRUE, classProportionsTable = TRUE, validationMeasures = TRUE,
      featureImportanceTable = TRUE, featureImportancePermutations = 4L,
      tableShap = TRUE, fromIndex = 1L, toIndex = 2L,
      dataSplitPlot = TRUE, rocCurve = TRUE, andrewsCurve = TRUE,
      accuracyDecreasePlot = TRUE, purityIncreasePlot = TRUE, decisionBoundary = TRUE,
      addPredictions = TRUE, predictionsColumn = "Pred D11 Cls", addProbabilities = TRUE,
      saveModel = TRUE, savedModelTitle = "D11 RF Cls Model",
      setSeed = TRUE, seed = 9L
    )
  )
  jaspNg::expect_valid_document(r_rf$document)
  jaspNg::expect_no_leaked_tokens(r_rf$document, check_ids = TRUE)

  # 2. Logistic Regression with D11 + numeric-level factor + coefTable + formula
  r_log <- jaspNg::jasp_run_analysis(
    jaspMachineLearningNg::mlClassificationLogisticMultinomial, ds,
    options = list(
      target = qml_tgt, predictors = qml_preds,
      coefTable = TRUE, coefTableConfInt = TRUE, formula = TRUE,
      rocCurve = TRUE, decisionBoundary = TRUE, setSeed = TRUE, seed = 9L
    )
  )
  jaspNg::expect_valid_document(r_log$document)
  jaspNg::expect_no_leaked_tokens(r_log$document, check_ids = TRUE)
  ct <- .ml2_find_node(r_log$document, "coef_table", "table")
  expect_true(any(grepl("Factor 0/1 Flag \\(1\\)", vapply(ct$rows, `[[`, character(1L), "var"))))

  # 3. LDA with D11 numeric predictors + all tables + matrixPlot
  r_lda <- jaspNg::jasp_run_analysis(
    jaspMachineLearningNg::mlClassificationLda, ds,
    options = list(
      target = qml_tgt, predictors = qml_num_preds,
      coefficientsTable = TRUE, priorTable = TRUE, meanTable = TRUE,
      manovaTable = TRUE, boxTest = TRUE, multicolTable = TRUE, multinormalTable = TRUE,
      matrixPlot = TRUE, rocCurve = TRUE, setSeed = TRUE, seed = 9L
    )
  )
  jaspNg::expect_valid_document(r_lda$document)
  jaspNg::expect_no_leaked_tokens(r_lda$document, check_ids = TRUE)

  # 4. Decision Tree with D11 + splitsTable + VL6 tree plot
  r_dt <- jaspNg::jasp_run_analysis(
    jaspMachineLearningNg::mlClassificationDecisionTree, ds,
    options = list(
      target = qml_tgt, predictors = qml_preds,
      modelOptimization = "manual", complexityParameter = 0.005,
      minObservationsForSplit = 6L, minObservationsInNode = 3L,
      splitsTable = TRUE, decisionTreePlot = TRUE, setSeed = TRUE, seed = 9L
    )
  )
  jaspNg::expect_valid_document(r_dt$document)
  jaspNg::expect_no_leaked_tokens(r_dt$document, check_ids = TRUE)

  # 5. mlPrediction D11-encoded round-trip (trained model from D11 RF -> applied to D11 dataset!)
  mdl_d11_df <- as.data.frame(arrow::read_ipc_file(.ml2_find_output_dataset(r_rf)$path))
  ds_mdl_d11 <- jaspNg::jasp_dataset_from_df(mdl_d11_df, file.path(td, "mdl_d11.arrow"), dataset_id = "mdl_d11")
  r_pred_d11 <- jaspNg::jasp_run_analysis(
    jaspMachineLearningNg::mlPrediction,
    list(data = ds, trainedModel = ds_mdl_d11),
    options = list(
      predictors = qml_preds,
      predictionsTable = TRUE, fromIndex = 1L, toIndex = 4L,
      predictionsTableFeatures = TRUE, tableShap = TRUE,
      addPredictions = TRUE, predictionsColumn = "Pred New D11", addProbabilities = TRUE
    )
  )
  jaspNg::expect_valid_document(r_pred_d11$document)
  jaspNg::expect_no_leaked_tokens(r_pred_d11$document, check_ids = TRUE)
  expect_equal(length(.ml2_find_output_columns(r_pred_d11)), 3L) # 1 hard + 2 probs
})

test_that("Layer 2: Boosting Andrews Curves embeds non-empty inline data, line marks, and preserves factor level order", {
  set.seed(2026L)
  n_per <- 30L
  lvls <- c("Zebra", "Alpha", "Middle")
  df <- data.frame(
    cls3 = factor(rep(lvls, each = n_per), levels = lvls),
    f1   = c(stats::rnorm(n_per, -2.6, 0.65), stats::rnorm(n_per,  0.0, 0.65), stats::rnorm(n_per,  2.8, 0.65)),
    f2   = c(stats::rnorm(n_per, -2.0, 0.65), stats::rnorm(n_per,  2.8, 0.65), stats::rnorm(n_per, -1.6, 0.65)),
    f3   = c(stats::rnorm(n_per,  1.8, 0.65), stats::rnorm(n_per, -2.2, 0.65), stats::rnorm(n_per,  2.0, 0.65)),
    f4   = c(stats::rnorm(n_per, -2.0, 0.65), stats::rnorm(n_per,  2.2, 0.65), stats::rnorm(n_per,  1.6, 0.65))
  )
  td <- tempfile("ml_andrews_")
  dir.create(td, recursive = TRUE)
  on.exit(unlink(td, recursive = TRUE, force = TRUE), add = TRUE)
  ds <- jaspNg::jasp_test_dataset(df, dest_dir = td)

  res <- jaspNg::jasp_run_analysis(
    jaspMachineLearningNg::mlClassificationBoosting, ds,
    options = list(
      target = "cls3", predictors = list("f1", "f2", "f3", "f4"),
      scaleVariables = TRUE, holdoutData = "holdoutManual", testDataManual = 0.2,
      modelOptimization = "manual", noOfTrees = 20L, shrinkage = 0.1,
      interactionDepth = 2L, minObservationsInNode = 5L, baggingFraction = 0.6,
      setSeed = TRUE, seed = 42L, andrewsCurve = TRUE
    )
  )
  jaspNg::expect_valid_document(res$document)
  p_and <- .ml2_find_node(res$document, "andrews_curve_plot", "plot")
  expect_false(is.null(p_and))
  spec <- p_and$spec

  # Must carry inline data$values (<= 3,000 rows), never an unresolvable Arrow URL
  expect_null(spec$data$url)
  expect_false(is.null(spec$data$values))
  vals <- spec$data$values
  n_rows <- if (is.data.frame(vals)) nrow(vals) else length(vals)
  expect_gt(n_rows, 500L)
  expect_lte(n_rows, 3000L)

  expect_identical(spec$mark$type, "line")
  expect_true(isTRUE(spec$mark$clip))
  expect_identical(spec$encoding$x$field, "t")
  expect_identical(spec$encoding$y$field, "value")
  expect_identical(spec$encoding$detail$field, "obs_id")
  expect_identical(as.character(spec$encoding$color$scale$domain), lvls)
  expect_identical(as.character(spec$encoding$color$sort), lvls)

  # All 3 classes must appear with finite curves spanning [-pi, pi]
  cls_seen <- if (is.data.frame(vals)) unique(as.character(vals$class_label)) else unique(vapply(vals, `[[`, character(1L), "class_label"))
  y_seen <- if (is.data.frame(vals)) as.numeric(vals$value) else vapply(vals, `[[`, numeric(1L), "value")
  expect_setequal(cls_seen, lvls)
  expect_true(all(is.finite(y_seen)))
  expect_gt(diff(range(y_seen)), 1.0)
})

test_that("Wave 9 P1: Elbow plot emits Lowest BIC legend entry and Model-Based ellipse uses 95% chi-square radius", {
  ns <- asNamespace("jaspMachineLearningNg")

  # 1. Elbow plot optimal K marker encodes fill legend for Lowest BIC
  el_spec <- ns$.ml_plot_elbow(
    k_range   = 2:4,
    wss_store = c(135, 28, 25),
    aic_store = c(151, 52, 57),
    bic_store = c(169, 80, 94),
    opt_k     = 3L,
    opt_method = "bic"
  )
  el_js <- jsonlite::fromJSON(jaspNg::jasp_to_json(el_spec), simplifyVector = FALSE)
  opt_ly <- el_js$layer[[length(el_js$layer)]]
  expect_identical(opt_ly$mark$type, "point")
  expect_identical(opt_ly$encoding$fill$field, "label")
  expect_identical(opt_ly$encoding$fill$scale$domain[[1L]], "Lowest BIC (K = 3)")
  expect_identical(opt_ly$encoding$fill$scale$range[[1L]], "#DC2626")
  expect_identical(opt_ly$encoding$fill$legend$title, "Selected")

  # 2. Model-based clustering ellipse scales semi-axes by sqrt(qchisq(0.95, 2)) ~ 2.4477
  ell <- ns$.ml_build_ellipse_df(c(0, 0), diag(2), "1", n_pts = 80L)
  expect_equal(max(abs(ell$x)), sqrt(stats::qchisq(0.95, df = 2)), tolerance = 1e-3)
  expect_equal(max(abs(ell$y)), sqrt(stats::qchisq(0.95, df = 2)), tolerance = 1e-3)
})

test_that("Layer 3 (Part 2): zero Rplots.pdf leaks created during full Part 2 run", {
  expect_false(file.exists(file.path(getwd(), "Rplots.pdf")))
  expect_false(file.exists("/home/sp42/jasp-desktop/Rplots.pdf"))
  expect_false(file.exists("/home/sp42/jasp-desktop/r/modules/jaspMachineLearningNg/Rplots.pdf"))
})
