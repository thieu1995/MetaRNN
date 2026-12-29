"""Select paired sensors and hidden width jointly for classification."""

import numpy as np

from metarnn import GruClassifier
from metarnn.model_selection import FeatureSearch


def main():
    """Run the experiment on a small, reproducible CPU dataset."""
    X = np.random.default_rng(17).normal(size=(100, 7, 6))
    y = np.where(X[:, -1, 0] + X[:, -1, 1] > 0, "on", "off")
    # Three sensors each measure two channels. Selecting one sensor keeps both
    # channels at every time step. The penalty charges for the retained fraction.
    search = FeatureSearch(
        GruClassifier(hidden_size=4, epochs=3, random_state=2, device="cpu"),
        {"hidden_size": [4, 8]},
        groups=[[0, 1], [2, 3], [4, 5]],
        min_features=2,
        sparsity_penalty=0.02,
        scoring="balanced_accuracy",
        cv=2,
        optimizer={"name": "OriginalGWO", "epoch": 2, "pop_size": 6},
        cache=True,
        random_state=2,
    ).fit(X[:80], y[:80])
    # Supply all original columns to predict. The wrapper reapplies its mask.
    # best_estimator_ by itself expects only columns listed by selected_features_.
    print("Retained channels", search.selected_features_)
    print("Chosen hidden width", search.best_params_["hidden_size"])
    print("Test balanced accuracy", search.score(X[80:], y[80:]))
    np.testing.assert_array_equal(
        search.predict(X[80:]), search.best_estimator_.predict(X[80:, :, search.feature_mask_])
    )


if __name__ == "__main__":
    main()
