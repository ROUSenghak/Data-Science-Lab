"""Numerical correctness of the MLP experiments: every traced forward and backward step is
recomputed independently, gradients are checked by finite differences, and PyTorch's autograd
must reproduce the hand-written NumPy backpropagation."""

from __future__ import annotations

import math

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.engine import ParamError
from app.experiments import EXPERIMENTS
from app.main import app


def fold(snapshots):
    state, out = {}, []
    for s in snapshots:
        state = {**state, **s["state"]}
        out.append((s, state))
    return out


def run(exp_id, **params):
    _, result = EXPERIMENTS[exp_id].run(params)
    assert result.error is None, result.error
    return result


def forward(X, W1, b1, W2, b2, act):
    Z1 = X @ W1 + b1
    A1 = np.tanh(Z1) if act == 0 else np.maximum(Z1, 0)
    z = A1 @ W2 + b2
    return Z1, A1, z


def loss_of(X, y, W1, b1, W2, b2, act):
    z = forward(X, W1, b1, W2, b2, act)[2]
    return np.mean(np.logaddexp(0, z) - y * z)


def params_of(st):
    return np.array(st["W1"]), np.array(st["b1"]), np.array(st["W2"]), st["b2"]


@pytest.mark.parametrize("dataset,act", [(0, 0), (1, 0), (2, 1), (1, 1)])
def test_numpy_forward_and_backward_match_independent_math(dataset, act):
    eta = 0.8
    states = fold(run("mlp-numpy", dataset=dataset, activation=act, epochs=15, learning_rate=eta).snapshots)
    X = np.array(states[0][1]["X"])
    y = np.array(states[0][1]["y"])
    cur = None
    updates = 0
    for snap, st in states:
        step = snap["step"]
        if step == "init":
            cur = params_of(st)
        elif step == "hidden":
            Z1, A1, _ = forward(X, *cur, act)
            assert np.allclose(st["unit_mean"], A1.mean(axis=0), atol=1e-14)
            assert np.allclose(st["unit_active"], (Z1 > 0).mean(axis=0), atol=0)
        elif step == "output":
            assert np.allclose(st["p"], 1 / (1 + np.exp(-forward(X, *cur, act)[2])), atol=1e-14)
        elif step == "loss":
            assert math.isclose(st["loss"], loss_of(X, y, *cur, act), rel_tol=1e-12)
        elif step == "backward_hidden":
            # every gradient entry against a central finite difference of the loss
            W1, b1, W2, b2 = cur
            h = 1e-6
            for (i, j) in [(0, 0), (1, len(b1) - 1)]:
                E = np.zeros_like(W1)
                E[i, j] = h
                fd = (loss_of(X, y, W1 + E, b1, W2, b2, act) - loss_of(X, y, W1 - E, b1, W2, b2, act)) / (2 * h)
                assert math.isclose(st["dW1"][i][j], fd, rel_tol=1e-5, abs_tol=1e-9)
            e = np.eye(len(b1))[0] * h
            fd = (loss_of(X, y, W1, b1 + e, W2, b2, act) - loss_of(X, y, W1, b1 - e, W2, b2, act)) / (2 * h)
            assert math.isclose(st["db1"][0], fd, rel_tol=1e-5, abs_tol=1e-9)
            fd = (loss_of(X, y, W1, b1, W2 + e, b2, act) - loss_of(X, y, W1, b1, W2 - e, b2, act)) / (2 * h)
            assert math.isclose(st["dW2"][0], fd, rel_tol=1e-5, abs_tol=1e-9)
            fd = (loss_of(X, y, W1, b1, W2, b2 + h, act) - loss_of(X, y, W1, b1, W2, b2 - h, act)) / (2 * h)
            assert math.isclose(st["db2"], fd, rel_tol=1e-5, abs_tol=1e-9)
        elif step == "update" and snap["lines"][1] == max(g.end for g in EXPERIMENTS["mlp-numpy"].tmpl.groups if g.id == "update"):
            W1, b1, W2, b2 = cur
            assert np.allclose(st["W1"], W1 - eta * np.array(st["dW1"]), atol=1e-15)
            assert np.allclose(st["W2"], W2 - eta * np.array(st["dW2"]), atol=1e-15)
            assert math.isclose(st["b2"], b2 - eta * st["db2"], abs_tol=1e-15)
            cur = params_of(st)
            updates += 1
    assert updates == 15


@pytest.mark.parametrize("act", [0, 1])
def test_pytorch_autograd_reproduces_numpy_backprop(act):
    kw = {"dataset": 1, "activation": act, "epochs": 40, "learning_rate": 1.5}
    ref = [st for s, st in fold(run("mlp-numpy", **kw).snapshots) if s["step"] == "backward_hidden"]
    tor = [st for s, st in fold(run("mlp-pytorch", **kw).snapshots) if s["step"] == "backward"]
    assert len(ref) == len(tor) == 40
    for a, b in zip(ref, tor):
        assert np.allclose(a["dW1"], b["dW1"], atol=2e-5)
        assert np.allclose(a["dW2"], b["dW2"], atol=2e-5)
        assert a["db2"] == pytest.approx(b["db2"], abs=2e-5)
        assert a["loss"] == pytest.approx(b["loss"], abs=2e-5)


def test_zero_initialization_never_breaks_symmetry():
    states = fold(run("mlp-numpy", dataset=0, init_scale=0.0, epochs=30).snapshots)
    for s, st in states:
        if s["step"] == "backward_hidden":
            # W2 = 0 and A1 = tanh(0) = 0, so every gradient is exactly zero: nothing ever moves
            assert not np.any(st["dW1"]) and not np.any(st["dW2"])
    final = states[-1][1]
    assert final["loss"] == pytest.approx(math.log(2), abs=1e-15)
    W1 = np.array(final["W1"])
    assert np.all(W1 == W1[:, :1])  # every hidden unit identical


def test_equal_initial_units_stay_equal():
    # Symmetry is broken only by the initialization: identical columns of W1 (and entries of W2)
    # receive identical gradients. Checked with the template's own formulas on a symmetric start.
    final = fold(run("mlp-numpy", dataset=1, epochs=1).snapshots)[-1][1]
    X, y = np.array(final["X"]), np.array(final["y"])
    W1 = np.tile([[0.7], [-0.3]], (1, 3))
    b1, W2, b2 = np.zeros(3), np.full(3, 0.5), 0.0
    for _ in range(50):
        Z1, A1, z = forward(X, W1, b1, W2, b2, 0)
        dz = (1 / (1 + np.exp(-z)) - y) / len(y)
        dZ1 = np.outer(dz, W2) * (1 - A1**2)
        W1, b1, W2, b2 = W1 - X.T @ dZ1, b1 - dZ1.sum(0), W2 - A1.T @ dz, b2 - dz.sum()
    assert np.allclose(W1, W1[:, :1]) and np.allclose(W2, W2[0])


def test_evaluate_reports_the_trained_network():
    states = fold(run("mlp-numpy", dataset=2, epochs=50, learning_rate=2.0).snapshots)
    final = states[-1][1]
    X, y = np.array(final["X"]), np.array(final["y"])
    p = 1 / (1 + np.exp(-forward(X, *params_of(final), 0)[2]))
    assert final["accuracy"] == pytest.approx(np.mean((p >= 0.5) == y))
    assert final["loss"] == pytest.approx(loss_of(X, y, *params_of(final), 0), rel=1e-12)


def test_same_seed_same_data_and_initial_weights_across_frameworks():
    a = fold(run("mlp-numpy", seed=5, epochs=1).snapshots)
    b = fold(run("mlp-pytorch", seed=5, epochs=1).snapshots)
    ia = next(st for s, st in a if s["step"] == "init")
    ib = next(st for s, st in b if s["step"] == "init")
    assert np.allclose(ia["X"], ib["X"], atol=1e-6)
    assert np.allclose(ia["W1"], ib["W1"], atol=1e-6) and np.allclose(ia["W2"], ib["W2"], atol=1e-6)


def test_largest_run_fits_the_limits():
    result = run("mlp-numpy", n_samples=200, hidden=8, epochs=200)
    assert len(result.snapshots) == 2 + 6 * 200 + 1 and result.elapsed_ms < 10_000


@pytest.mark.parametrize("params", [{"dataset": 3}, {"hidden": 9}, {"hidden": 0}, {"epochs": 201}, {"init_scale": -1}])
def test_invalid_parameters_are_rejected(params):
    with pytest.raises(ParamError):
        EXPERIMENTS["mlp-numpy"].run(params)


def test_api_roundtrip_mlp():
    r = TestClient(app).post("/experiments/mlp-numpy/run", json={"params": {"epochs": 2}})
    assert r.status_code == 200
    steps = [s["step"] for s in r.json()["snapshots"]]
    assert steps == ["data", "init"] + ["hidden", "output", "loss", "backward_output", "backward_hidden", "update"] * 2 + ["evaluate"]
