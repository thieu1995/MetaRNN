"""Use a named selector to tune only xLSTM forget gates and the output head."""

import numpy as np

from metarnn import MetaXLstmRegressor
from metarnn.optimization import ParameterCodec


def main():
    """Run the experiment on a small, reproducible CPU dataset."""
    X = np.random.default_rng(24).normal(size=(60, 9, 2))
    y = X[:, 0, 0] + X[:, -1, 1]
    # The first block has scalar memory, the second has matrix memory.
    # gate:f selects the forget projection in both, even though the gate sizes
    # differ. A list forms a union of selected coordinates.
    selection = ["gate:f", "head"]
    m = MetaXLstmRegressor(
        hidden_size=4,
        architecture_options={"blocks": ["s", "m"]},
        optimization_strategy="partial_weights",
        selector=selection,
        optimizer={"name": "OriginalPSO", "epoch": 3, "pop_size": 8},
        objective="MAE",
        bounds={"head.*": (-2, 2), "*": (-1, 1)},
        device="cpu",
        random_state=4,
    ).fit(X[:48], y[:48])
    # Inspect the selected tensor names and count. The complete network still
    # participates in prediction, including all frozen projections.
    codec = ParameterCodec(m.model_, selection)
    assert codec.size == m.best_solution_.size < m.n_parameters_
    print("Selected tensors", list(codec.shapes))
    print("Coordinates", codec.size, "of", m.n_parameters_)
    print("Test MAE", m.evaluate(X[48:], y[48:], "MAE"))


if __name__ == "__main__":
    main()
