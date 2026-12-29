"""Scientific regression checks for the training and selection objectives."""

import numpy as np
import pytest
import torch
from sklearn.base import clone
from torch import nn

from metarnn import EsnClassifier, GruClassifier, GruRegressor, HybridGruRegressor, MetaGruRegressor
from metarnn.optimization import solve
from metarnn.tasks import Target

X = np.random.default_rng(42).normal(size=(15, 4, 2))
y = X[:, -1, 0]
cfg = dict(device="cpu", random_state=6, epochs=2, hidden_size=3, batch_size=4)
meta = dict(name="OriginalPSO", epoch=1, pop_size=5)


@pytest.mark.parametrize("method", ["partial_weights", "full_weights"])
def test_holdout_is_not_training_data(method):
    a = MetaGruRegressor(**cfg, optimizer=meta, optimization_strategy=method, objective="MSE")
    b = clone(a)
    a.fit(X, y, validation_data=(X[:4], np.full(4, 100.0)))
    b.fit(X, y, validation_data=(X[:4], np.full(4, -100.0)))
    np.testing.assert_array_equal(a.best_solution_, b.best_solution_)
    assert a.best_fitness_ == pytest.approx(a.evaluate(X, y, "MSE")["MSE"])
    assert a.n_samples_processed_ == a.n_function_evaluations_ * len(X)
    assert a.history_[-1]["val_loss"] > 1000


def test_local_winner_is_actual_scored_copy(tmp_path):
    m = HybridGruRegressor(
        **cfg,
        dropout=0.4,
        meta_optimizer=meta,
        objective="MAE",
        optimization_strategy="local_refinement",
        search_options={"local_epochs": 2, "solver": {"max_evaluations": 4}},
        checkpoint=tmp_path / "local",
    )
    m.fit(X[:10], y[:10], validation_data=(X[10:], y[10:]))
    assert m.evaluate(X[10:], y[10:], "MAE")["MAE"] == pytest.approx(m.best_fitness_)
    state = torch.load(tmp_path / "local", weights_only=True)
    for k, v in m.model_.state_dict().items():
        torch.testing.assert_close(v, state[k])


def test_refinement_keeps_feasible_incumbent_and_obeys_budget():
    base = GruRegressor(**cfg).fit(X, y)
    ref = HybridGruRegressor(
        **cfg,
        meta_optimizer=meta,
        optimization_strategy="refinement",
        objective="MSE",
        search_options={"solver": {"max_evaluations": 1}},
    ).fit(X, y)
    assert ref.n_function_evaluations_ == 1
    np.testing.assert_allclose(base.predict(X), ref.predict(X))
    assert ref.history_[-1]["best_fitness"] == pytest.approx(base.evaluate(X, y, "MSE")["MSE"])


def test_hybrid_hpo_resets_previous_state_and_tunes_optimizer():
    m = HybridGruRegressor(
        **cfg,
        gradient_optimizer="SGD",
        meta_optimizer=meta,
        search_options={"solver": {"max_evaluations": 2}},
    ).fit(X, y)
    assert hasattr(m, "best_solution_")
    m.set_params(
        optimization_strategy="hyperparameter",
        search_options={
            "search_space": {"optimizer": ["AdamW"]},
            "cv": 2,
            "solver": {"max_evaluations": 2},
        },
    ).fit(X, y)
    assert isinstance(m.optimizer_, torch.optim.AdamW)
    assert not hasattr(m, "best_solution_")


def test_weighted_cross_entropy_matches_torch():
    labels = np.array([0, 1, 2, 2])
    task = Target(labels, True, False, False, 0.5, "cross_entropy")
    z = torch.tensor([[1.0, 0.0, 0.3], [0.1, 0.1, 0.2], [0.8, 0.5, 0.7], [0.2, 0.1, 0.6]])
    w = torch.tensor([2.0, 1.0, 5.0])
    loss = task.loss_function("cross_entropy", w, "cpu")
    torch.testing.assert_close(
        loss(z, torch.tensor(labels)), nn.CrossEntropyLoss(weight=w)(z, torch.tensor(labels))
    )


def test_weighted_minibatch_accumulation():
    labels = np.arange(len(X)) % 3
    options = dict(
        class_weight=[2.0, 1.0, 5.0],
        loss="cross_entropy",
        optimizer="SGD",
        learning_rate=0.08,
        **{**cfg, "epochs": 1},
    )
    a = GruClassifier(**options, training_options={"accumulation": 4}).fit(X, labels)
    b = clone(a).set_params(batch_size=15).fit(X, labels)
    np.testing.assert_allclose(a.decision_function(X), b.decision_function(X), atol=1e-6)


def test_custom_binary_cross_entropy_and_ridge_multilabel():
    a = GruClassifier(**cfg, loss=nn.CrossEntropyLoss()).fit(X, y > 0)
    assert a.task_.width == 2
    labels = np.stack((y > 0, y > np.median(y)), axis=1)
    m = EsnClassifier(**cfg, readout="ridge").fit(X, labels)
    assert (m.predict(X) == 0).any()
    assert m.score(X, labels) > 0


def test_search_bounds_and_budget_validation():
    with pytest.raises(ValueError):
        solve(sum, [0], [1], max_evaluations=1.5)
    with pytest.raises(ValueError):
        MetaGruRegressor(
            **cfg, optimizer=meta, search_options={"solver": {"max_evaluations": 0}}
        ).fit(X, y)


def test_warm_start_refuses_changed_recurrence():
    est = GruRegressor(**cfg, warm_start=True).fit(X, y)
    with pytest.raises(ValueError, match="warm"):
        est.set_params(pooling="max").fit(X, y)


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA hardware required")
def test_cuda_amp_updates():
    model = GruRegressor(**{**cfg, "device": "cuda"}, training_options={"amp": True}).fit(X, y)
    assert model.n_gradient_updates_ > 0
    assert np.isfinite(model.predict(X)).all()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.model_.parameters())
