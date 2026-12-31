# Module descriptor for `jaspMachineLearningNg`
# (Full 24 analyses: 8 Regression + 9 Classification + 1 Prediction + 6 Clustering).

#' Module descriptor for `jaspMachineLearningNg`.
#' @export
MODULE <- jaspNg::jasp_module(
  name     = "jaspMachineLearningNg",
  version  = "0.1.0",
  analyses = list(
    mlRegressionBoosting                = mlRegressionBoosting,
    mlRegressionDecisionTree            = mlRegressionDecisionTree,
    mlRegressionKnn                     = mlRegressionKnn,
    mlRegressionLinear                  = mlRegressionLinear,
    mlRegressionNeuralNetwork           = mlRegressionNeuralNetwork,
    mlRegressionRandomForest            = mlRegressionRandomForest,
    mlRegressionRegularized             = mlRegressionRegularized,
    mlRegressionSvm                     = mlRegressionSvm,
    mlClassificationBoosting            = mlClassificationBoosting,
    mlClassificationDecisionTree        = mlClassificationDecisionTree,
    mlClassificationKnn                 = mlClassificationKnn,
    mlClassificationLda                 = mlClassificationLda,
    mlClassificationLogisticMultinomial = mlClassificationLogisticMultinomial,
    mlClassificationNaiveBayes          = mlClassificationNaiveBayes,
    mlClassificationNeuralNetwork       = mlClassificationNeuralNetwork,
    mlClassificationRandomForest        = mlClassificationRandomForest,
    mlClassificationSvm                 = mlClassificationSvm,
    mlPrediction                        = mlPrediction,
    mlClusteringDensityBased            = mlClusteringDensityBased,
    mlClusteringFuzzyCMeans             = mlClusteringFuzzyCMeans,
    mlClusteringHierarchical            = mlClusteringHierarchical,
    mlClusteringModelBased              = mlClusteringModelBased,
    mlClusteringKMeans                  = mlClusteringKMeans,
    mlClusteringRandomForest            = mlClusteringRandomForest
  )
)

.onLoad <- function(libname, pkgname) {
  jaspNg::jasp_bind_package_metadata(asNamespace(pkgname), pkgname)
}
