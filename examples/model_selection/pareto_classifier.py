"""Trade classification accuracy against model size and save the observed front."""

from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib.pyplot as plt
import numpy as np

from metarnn import GruClassifier
from metarnn.optimization import MultiObjectiveSearch
from metarnn.visualization import pareto, save


def main():
    """Run the experiment on a small, reproducible CPU dataset."""
    X = np.random.default_rng(23).normal(size=(90, 8, 2))
    y = (X[:, -1, 1] > 0).astype(int)
    objectives = {"accuracy": "max", "n_parameters": "min"}
    # MEALPY solves three scalar problems. Accuracy ranges from zero to one.
    # Divide size by 500 to keep the two cost terms on comparable scales.
    search = MultiObjectiveSearch(
        GruClassifier(epochs=3, random_state=12, device="cpu"),
        {"hidden_size": [2, 4, 6, 8], "bidirectional": {"type": "binary"}},
        objectives=objectives,
        scales=[1, 500],
        weights=[[1, 0], [1, 1], [0, 1]],
        optimizer={"name": "OriginalDE", "epoch": 1, "pop_size": 6},
        cv=3,
        cache=True,
        random_state=4,
        selection="compromise",
    ).fit(X[:72], y[:72])
    # The archive contains non-dominated validation outcomes. Examine test
    # accuracy only after the compromise rule has chosen and refit a model.
    for record in search.pareto_front_:
        print("Validation accuracy and parameter count", record["values"], record["params"])
    print("Test accuracy", search.score(X[72:], y[72:]))
    # Replace the temporary directory with a persistent analysis folder to
    # retain the JSON decisions and publication figure after the example exits.
    with TemporaryDirectory() as folder:
        root = Path(folder)
        search.export(root / "search.json")
        ax = pareto(search.pareto_front_, objectives, x=1, y=0)
        save(ax, root / "front.svg")
        plt.close(ax.figure)
        print("Exported", sorted(p.name for p in root.iterdir()))


if __name__ == "__main__":
    main()
