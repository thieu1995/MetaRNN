"""Gradient regression, classification and cross-validation with fold-local scaling."""

import numpy as np
from sklearn.model_selection import cross_validate
from sklearn.pipeline import make_pipeline

from metarnn import GruClassifier, LstmRegressor, RecurrentRegressor
from metarnn.preprocessing import SequenceScaler


def run():
    """Predict a scalar and a label from independent, fixed-length windows."""
    # Each sample has eight observations with three measured features per observation.
    rng = np.random.default_rng(77)
    x = rng.normal(size=(64, 8, 3))
    # The target depends on both ends of the window. We can reuse the same
    # features for a second task by turning the sign into a string class label.
    y = x[:, -1, 1] + x[:, 0, 2]
    labels = np.where(y > 0, "positive", "negative")
    # Train two recurrent layers. The last state feeds a scalar linear readout.
    # Auto chooses an available accelerator and falls back to CPU when needed.
    model = LstmRegressor(
        hidden_size=8,
        num_layers=2,
        dropout=0.2,
        optimizer="AdamW",
        learning_rate=0.001,
        epochs=3,
        batch_size=16,
        device="auto",
        random_state=42,
    )
    # Only the first 48 samples participate in fitting. On the remaining 16,
    # smaller MAE and RMSE are better. R² can be negative on a short run.
    model.fit(x[:48], y[:48])
    print(
        model.predict(x[48:]).shape, model.evaluate(x[48:], y[48:], metrics=["MAE", "RMSE", "R2"])
    )
    # The classifier learns a label encoder during fit. Supply original labels
    # directly and let the training engine apply a logit-based loss.
    classifier = GruClassifier(
        hidden_size=8,
        num_layers=2,
        optimizer="Adam",
        epochs=3,
        batch_size=16,
        device="cpu",
        random_state=42,
    )
    classifier.fit(x[:48], labels[:48])
    # Read each probability column using classes_, including for string labels.
    print("Probability columns", classifier.classes_)
    print(classifier.predict(x[48:52]), classifier.predict_proba(x[48:52]))
    # The generic interface also supports a backward pass over the observed
    # window. This is appropriate here because the entire window is available.
    generic = RecurrentRegressor(
        architecture="gru",
        bidirectional=True,
        hidden_size=4,
        epochs=2,
        random_state=42,
        device="cpu",
    )
    # Fitting the scaler inside each fold prevents statistics leaking across folds.
    # Keep the last 16 samples untouched. Use chronological splits for a time series.
    pipeline = make_pipeline(SequenceScaler(), generic)
    print("Fold R²", cross_validate(pipeline, x[:48], y[:48], cv=3)["test_score"])


if __name__ == "__main__":
    run()
