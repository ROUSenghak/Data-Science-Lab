"""Numerical correctness of the logistic-regression experiments.

Every check recomputes values independently from the recorded snapshots (or from the raw data),
so a mismatch between code, trace and mathematics fails the test.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from fastapi.testclient import TestClient
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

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


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def objective(X, y, w, b, lam):
    z = X @ w + b
    return np.mean(np.logaddexp(0, z) - y * z) + 0.5 * lam * w @ w


def newton(X, y, lam, iters=50):
    """Independent reference optimum: Newton's method on the penalized mean cross-entropy."""
    A = np.column_stack([X, np.ones(len(y))])
    theta = np.zeros(A.shape[1])
    P = lam * np.eye(A.shape[1])
    P[-1, -1] = 0  # intercept not penalized
    for _ in range(iters):
        p = sigmoid(A @ theta)
        g = A.T @ (p - y) / len(y) + P @ theta
        H = A.T @ (A * (p * (1 - p))[:, None]) / len(y) + P
        theta = theta - np.linalg.solve(H, g)
    return theta[:-1], theta[-1]


def raw_data(dataset, seed=0, n_samples=200, class_sep=2.0, test_size=0.25, all_features=0):
    """The templates' data and split, rebuilt here from the same seeds."""
    if dataset == 0:
        rng = np.random.default_rng(seed)
        y = np.repeat([0, 1], [n_samples - n_samples // 2, n_samples // 2])
        X = rng.normal(size=(n_samples, 2)) + np.where(y[:, None] == 1, 0.5, -0.5) * class_sep / np.sqrt(2)
    else:
        d = load_breast_cancer()
        X = d.data if all_features else d.data[:, [0, 1]]
        y = 1 - d.target
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=seed)


# ------------------------------------------------------------------ NumPy: every traced step


@pytest.mark.parametrize("dataset,l2", [(0, 0.0), (0, 0.05), (1, 0.0)])
def test_numpy_steps_match_the_formulas(dataset, l2):
    eta = 0.4
    result = run("logreg-numpy", dataset=dataset, l2=l2, learning_rate=eta, epochs=20)
    states = fold(result.snapshots)
    X = np.array(states[-1][1]["X_train"])
    y = np.array(states[-1][1]["y_train"])
    n = len(y)
    w = b = None
    updates = 0
    for snap, st in states:
        step = snap["step"]
        if step == "init":
            w, b = np.array(st["w"]), st["b"]
            assert not w.any() and b == 0
        elif step == "forward":
            assert np.allclose(st["p"], sigmoid(X @ w + b), rtol=0, atol=1e-14)
        elif step == "loss":
            assert math.isclose(st["loss"], objective(X, y, w, b, l2), rel_tol=1e-12)
        elif step == "gradient":
            p = sigmoid(X @ w + b)
            assert np.allclose(st["dw"], X.T @ (p - y) / n + l2 * w, rtol=1e-12, atol=1e-15)
            assert math.isclose(st["db"], np.mean(p - y), rel_tol=1e-12, abs_tol=1e-15)
            # analytic gradient agrees with central finite differences of the objective
            h = 1e-6
            for j in range(len(w)):
                e = np.eye(len(w))[j] * h
                fd = (objective(X, y, w + e, b, l2) - objective(X, y, w - e, b, l2)) / (2 * h)
                assert math.isclose(st["dw"][j], fd, rel_tol=1e-6, abs_tol=1e-9)
            fd_b = (objective(X, y, w, b + h, l2) - objective(X, y, w, b - h, l2)) / (2 * h)
            assert math.isclose(st["db"], fd_b, rel_tol=1e-6, abs_tol=1e-9)
        elif step == "update":
            assert np.allclose(st["w"], w - eta * np.array(st["dw"]), rtol=1e-12)
            assert math.isclose(st["b"], b - eta * st["db"], rel_tol=1e-12, abs_tol=1e-15)
            w, b = np.array(st["w"]), st["b"]
            updates += 1
    assert updates == 20


def test_numpy_loss_decreases_and_final_loss_belongs_to_final_parameters():
    # On standardized data the Hessian is at most (1/4) * lambda_max(A^T A / n); eta = 0.5 is well below 2 / that.
    result = run("logreg-numpy", epochs=60)
    states = fold(result.snapshots)
    losses = [st["loss"] for s, st in states if s["step"] == "loss"]
    assert all(a > b for a, b in zip(losses, losses[1:]))
    snap, final = states[-1]
    X, y = np.array(final["X_train"]), np.array(final["y_train"])
    ev = next(st for s, st in reversed(states) if s["step"] == "evaluate")
    assert ev["loss"] == pytest.approx(objective(X, y, np.array(final["w"]), final["b"], 0.0), rel=1e-12)
    assert ev["loss"] < losses[-1]


def test_gradient_descent_approaches_the_newton_optimum():
    result = run("logreg-numpy", epochs=200, learning_rate=2.0, l2=0.01)
    final = fold(result.snapshots)[-1][1]
    X, y = np.array(final["X_train"]), np.array(final["y_train"])
    w_star, b_star = newton(X, y, 0.01)
    assert np.allclose(final["w"], w_star, atol=1e-6)
    assert final["b"] == pytest.approx(b_star, abs=1e-6)


# ------------------------------------------------------------------ split and preprocessing


@pytest.mark.parametrize("exp_id", ["logreg-numpy", "logreg-pytorch", "logreg-sklearn"])
@pytest.mark.parametrize("dataset", [0, 1])
def test_split_is_stratified_and_scaling_uses_training_rows_only(exp_id, dataset):
    result = run(exp_id, dataset=dataset, **({"epochs": 2} if exp_id != "logreg-sklearn" else {}))
    final = fold(result.snapshots)[-1][1]
    X_tr_raw, X_te_raw, y_tr, y_te = raw_data(dataset)
    assert final["y_train"] == pytest.approx(y_tr) and final["y_test"] == pytest.approx(y_te)
    # stratified: each part has the overall positive fraction, up to one row of rounding
    frac = (y_tr.sum() + y_te.sum()) / (len(y_tr) + len(y_te))
    assert abs(y_te.sum() - frac * len(y_te)) <= 1
    mu, sd = X_tr_raw.mean(axis=0), X_tr_raw.std(axis=0)
    if "mu" in final:
        assert np.allclose(final["mu"], mu, rtol=1e-12) and np.allclose(final["sd"], sd, rtol=1e-12)
    # no leakage: statistics of all rows differ, and the test rows use the training statistics
    mu_all = np.vstack([X_tr_raw, X_te_raw]).mean(axis=0)
    assert not np.allclose(mu, mu_all, rtol=1e-6)
    tol = 1e-6 if exp_id == "logreg-pytorch" else 1e-12
    assert np.allclose(final["X_train"], (X_tr_raw - mu) / sd, atol=tol)
    assert np.allclose(final["X_test"], (X_te_raw - mu) / sd, atol=1e-12)
    train_mean = np.array(final["X_train"]).mean(axis=0)
    assert np.allclose(train_mean, 0, atol=1e-6)


def test_breast_cancer_positive_class_is_malignant():
    final = fold(run("logreg-numpy", dataset=1, epochs=1).snapshots)[-1][1]
    y = np.concatenate([final["y_train"], final["y_test"]])
    assert len(y) == 569 and int(y.sum()) == 212  # 212 malignant tumours


# ------------------------------------------------------------------ test-set evaluation


@pytest.mark.parametrize("exp_id", ["logreg-numpy", "logreg-pytorch", "logreg-sklearn"])
def test_confusion_counts_match_the_threshold(exp_id):
    for t in (0.2, 0.5, 0.8):
        final = fold(run(exp_id, threshold=t).snapshots)[-1][1]
        p, y = np.array(final["p_test"]), np.array(final["y_test"])
        pred = p >= t
        assert final["tp"] == int(np.sum(pred & (y == 1))) and final["fp"] == int(np.sum(pred & (y == 0)))
        assert final["fn"] == int(np.sum(~pred & (y == 1))) and final["tn"] == int(np.sum(~pred & (y == 0)))
        assert final["accuracy"] == pytest.approx(np.mean(pred == y), rel=1e-12)


def test_numpy_test_probabilities_use_the_final_parameters():
    final = fold(run("logreg-numpy", dataset=1).snapshots)[-1][1]
    expected = sigmoid(np.array(final["X_test"]) @ np.array(final["w"]) + final["b"])
    assert np.allclose(final["p_test"], expected, atol=1e-15)


# ------------------------------------------------------------------ PyTorch


@pytest.mark.parametrize("l2", [0.0, 0.1])
def test_pytorch_matches_numpy_and_reports_the_data_gradient(l2):
    kw = {"epochs": 30, "learning_rate": 0.8, "l2": l2}
    ref = fold(run("logreg-numpy", **kw).snapshots)
    tor = fold(run("logreg-pytorch", **kw).snapshots)
    upd_np = [st for s, st in ref if s["step"] == "update"]
    upd_pt = [st for s, st in tor if s["step"] == "update"]
    assert len(upd_np) == len(upd_pt) == 30
    for a, c in zip(upd_np, upd_pt):
        assert np.allclose(a["w"], c["w"], atol=1e-4) and a["b"] == pytest.approx(c["b"], abs=1e-4)
    # .grad is the cross-entropy gradient only; weight decay adds l2 * w inside optimizer.step()
    X = np.array(tor[-1][1]["X_train"])
    y = np.array(tor[-1][1]["y_train"])
    w = b = None
    for s, st in tor:
        if s["step"] == "forward":
            w, b = np.array(st["w"]), st["b"]
        if s["step"] == "backward":
            p = sigmoid(X @ w + b)
            assert np.allclose(st["dw"], X.T @ (p - y) / len(y), atol=1e-5)
            assert st["db"] == pytest.approx(np.mean(p - y), abs=1e-5)
        if s["step"] == "loss":
            assert st["loss"] == pytest.approx(objective(X, y, w, b, l2), abs=1e-5)


# ------------------------------------------------------------------ scikit-learn


@pytest.mark.parametrize("cfg", [{"dataset": 0}, {"dataset": 1}, {"dataset": 1, "all_features": 1}, {"dataset": 0, "C": 0.05}])
def test_sklearn_matches_an_independent_newton_solve(cfg):
    final = fold(run("logreg-sklearn", **cfg).snapshots)[-1][1]
    X_tr, X_te, y_tr, _ = raw_data(cfg["dataset"], all_features=cfg.get("all_features", 0))
    mu, sd = X_tr.mean(axis=0), X_tr.std(axis=0)
    Z = (X_tr - mu) / sd
    C = cfg.get("C", 1.0)
    w_star, b_star = newton(Z, y_tr, 1 / (C * len(y_tr)))
    # lbfgs stops when the gradient is below tol = 1e-4. That bounds the objective gap, not the
    # coefficients: with 30 correlated features the loss is flat in some directions, so the
    # coefficients differ from the exact optimum by 1.6e-2 while the objective gap is 2.6e-6
    # (measured; with 2 features: <= 6.4e-4 and <= 3e-8).
    lam = 1 / (C * len(y_tr))
    gap = objective(Z, y_tr, np.array(final["w"]), final["b"], lam) - objective(Z, y_tr, w_star, b_star, lam)
    assert -1e-12 <= gap <= 1e-5
    if Z.shape[1] == 2:
        assert np.allclose(final["w"], w_star, atol=2e-3)
        assert final["b"] == pytest.approx(b_star, abs=2e-3)
    # the template's own optimality check is what it claims to be
    g = np.concatenate([final["grad_w"], [final["grad_b"]]])
    assert np.abs(g).max() <= 1e-4
    p = sigmoid(Z @ np.array(final["w"]) + final["b"])
    assert np.allclose(final["grad_w"], Z.T @ (p - y_tr) / len(y_tr) + np.array(final["w"]) / (C * len(y_tr)), atol=1e-12)
    # predict_proba is sigma(Xw + b) on the test rows standardized with training statistics
    assert np.allclose(final["p_test"], sigmoid(((X_te - mu) / sd) @ np.array(final["w"]) + final["b"]), atol=1e-12)
    assert final["n_iter"] >= 1


def test_sklearn_all_features_omits_large_arrays_but_keeps_results():
    final = fold(run("logreg-sklearn", dataset=1, all_features=1).snapshots)[-1][1]
    assert final["X_train"] is None  # 426 x 30 exceeds the trace limit
    assert len(final["w"]) == 30 and len(final["p_test"]) == 143
    assert final["accuracy"] > 0.95 and final["auc"] > 0.99


# ------------------------------------------------------------------ reproducibility and limits


def test_same_seed_same_data_across_frameworks():
    a = fold(run("logreg-numpy", seed=7, epochs=1).snapshots)[-1][1]
    b = fold(run("logreg-pytorch", seed=7, epochs=1).snapshots)[-1][1]
    c = fold(run("logreg-sklearn", seed=7).snapshots)[-1][1]
    assert np.allclose(a["X_test"], c["X_test"]) and a["y_train"] == c["y_train"]
    assert np.allclose(a["X_train"], b["X_train"], atol=1e-6)


def test_largest_runs_fit_the_serialization_limits():
    for exp_id in ("logreg-numpy", "logreg-pytorch"):
        result = run(exp_id, dataset=1, epochs=200)
        final = fold(result.snapshots)[-1][1]
        assert len(final["X_train"]) == 426 and final["p"] is not None


@pytest.mark.parametrize("params", [{"dataset": 2}, {"learning_rate": 0}, {"threshold": 1.0}, {"test_size": 0.9}, {"epochs": 201}, {"l2": -1}])
def test_invalid_parameters_are_rejected(params):
    with pytest.raises(ParamError):
        EXPERIMENTS["logreg-numpy"].run(params)


def test_api_roundtrip_logreg():
    client = TestClient(app)
    r = client.post("/experiments/logreg-numpy/run", json={"params": {"epochs": 3, "dataset": 1}})
    assert r.status_code == 200
    steps = [s["step"] for s in r.json()["snapshots"]]
    assert steps == ["data", "split", "scale", "init"] + ["forward", "loss", "gradient", "update"] * 3 + ["evaluate", "test"]
    assert client.post("/experiments/logreg-sklearn/run", json={"params": {"C": 0}}).status_code == 422
