"""Tune an LSTM inside a fold-local scikit-learn pipeline."""

import numpy as np
from mealpy import DE
from sklearn.pipeline import make_pipeline

from metarnn import LstmRegressor
from metarnn.model_selection import MetaheuristicSearchCV
from metarnn.preprocessing import SequenceScaler


def main():
    """Run the experiment on a small, reproducible CPU dataset."""
    X = np.random.default_rng(7).normal(size=(90, 6, 2))
    X[:, :, 1] *= 100
    y = X[:, -1, 0] + 0.01 * X[:, 0, 1]
    # The scaler sees only the training indices of each fold. Prefix a search
    # field with the corresponding sklearn step name and two underscores.
    pipe = make_pipeline(SequenceScaler(), LstmRegressor(epochs=4, device="cpu", random_state=8))
    search = MetaheuristicSearchCV(
        pipe,
        {
            "sequencescaler__method": ["standard", "robust"],
            "lstmregressor__hidden_size": {"type": "integer", "low": 3, "high": 7},
            "lstmregressor__learning_rate": {
                "type": "float",
                "low": 0.001,
                "high": 0.02,
                "log": True,
            },
        },
        cv=3,
        scoring="neg_mean_absolute_error",
        optimizer=DE.OriginalDE(epoch=1, pop_size=6),
        trial_epochs=1,
        promote=2,
        solver={"max_evaluations": 12},
        random_state=8,
    ).fit(X[:72], y[:72])
    # Two finalists get full training in each fold in addition to 12 short
    # trials. The returned pipeline scales raw input automatically at prediction.
    print("Selected configuration", search.best_params_)
    print("Full-budget CV MAE", -search.best_score_, "evaluations", search.n_function_evaluations_)
    print("Test MAE", np.abs(search.predict(X[72:]) - y[72:]).mean())


if __name__ == "__main__":
    main()
