"""Apply one PSO readout strategy to every built-in encoder."""

import numpy as np

from metarnn import (
    MetaBiGruRegressor,
    MetaBiLstmRegressor,
    MetaBiRnnRegressor,
    MetaConvLstmRegressor,
    MetaEsnRegressor,
    MetaGruRegressor,
    MetaIndRnnRegressor,
    MetaLstmRegressor,
    MetaMinGruRegressor,
    MetaMinimalRnnRegressor,
    MetaMinLstmRegressor,
    MetaRnnRegressor,
    MetaStackedRnnRegressor,
    MetaXLstmRegressor,
)


def main():
    """Run the experiment on a small, reproducible CPU dataset."""
    # Every constructor accepts the same MEALPY configuration. The output head
    # adapts to the feature width of the chosen architecture automatically.
    models = (
        MetaRnnRegressor,
        MetaLstmRegressor,
        MetaGruRegressor,
        MetaBiRnnRegressor,
        MetaBiLstmRegressor,
        MetaBiGruRegressor,
        MetaStackedRnnRegressor,
        MetaConvLstmRegressor,
        MetaEsnRegressor,
        MetaIndRnnRegressor,
        MetaMinimalRnnRegressor,
        MetaXLstmRegressor,
        MetaMinLstmRegressor,
        MetaMinGruRegressor,
    )
    rng = np.random.default_rng(23)
    signals = rng.normal(size=(48, 6, 2))
    movies = rng.normal(size=(48, 6, 1, 4, 4))
    for estimator in models:
        # Preserve both spatial axes for movies. Average only the final
        # observation to obtain one scalar target for each independent sample.
        X = movies if estimator is MetaConvLstmRegressor else signals
        y = X[:, -1].reshape(len(X), -1).mean(axis=1)
        model = estimator(
            hidden_size=4,
            optimization_strategy="partial_weights",
            selector="head",
            optimizer={"name": "OriginalPSO", "pop_size": 6, "epoch": 2},
            objective="MAE",
            random_state=42,
            device="cpu",
        ).fit(X[:36], y[:36])
        # Bidirectional encoders expose eight features and use nine readout
        # coordinates. Unidirectional encoders with width four use five.
        # The movie and signal tasks use different data and cannot be ranked together.
        print(estimator.__name__, model.best_solution_.size, model.evaluate(X[36:], y[36:], "MAE"))


if __name__ == "__main__":
    main()
