# API reference

## Public estimators

Import the constructors from `metarnn`. The generic classes are RecurrentRegressor, RecurrentClassifier, MetaRecurrentRegressor, MetaRecurrentClassifier, HybridRecurrentRegressor and HybridRecurrentClassifier. Combine each [architecture stem](architectures.md) with the optional Meta or Hybrid prefix and Regressor or Classifier suffix. For example, `HybridBiLstmClassifier` and `MetaMinGruRegressor` share the constructor below. The class supplies a default cell which an explicit architecture overrides.

Every fit returns self. Learned state includes model_, n_features_in_, n_outputs_, n_parameters_, history_, training_time_, n_gradient_updates_, n_samples_processed_, n_function_evaluations_ and optimization_history_. Classifiers add classes_. Weight searches add best_solution_, best_fitness_ and population_bytes_. Configuration searches expose best_estimator_, best_params_, best_score_, selected_features_, feature_mask_, cv_results_ and rejected_. MultiObjectiveSearch adds pareto_front_.

::: metarnn.models.RecurrentBase
    options:
      members: [__init__, fit, predict, evaluate, save, export]

::: metarnn.models.RecurrentRegressor

::: metarnn.models.RecurrentClassifier

::: metarnn.models.load_model

## Network and preprocessing

::: metarnn.architectures.RecurrentNet

::: metarnn.architectures.register_architecture

::: metarnn.preprocessing

::: metarnn.forecasting

## Search

Import MetaheuristicSearchCV, TemporalSearch, FeatureSearch and MultiObjectiveSearch from `metarnn.model_selection`. The last three inherit the same constructor and use fold-specific fit and prediction logic.

::: metarnn.optimization.search.MetaheuristicSearchCV
    options:
      members: [__init__, fit, predict, score, export]

::: metarnn.optimization.parameters.ParameterCodec

::: metarnn.optimization.space.SearchSpace

::: metarnn.optimization.adapter.optimizers

::: metarnn.optimization.adapter.solve

::: metarnn.optimization.pareto

## Metrics and experiment tools

::: metarnn.metrics

::: metarnn.runtime.environment

::: metarnn.visualization
