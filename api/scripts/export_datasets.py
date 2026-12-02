"""Export the small real datasets used by the browser labs to web/src/data/real/.

The data come from the copies bundled with scikit-learn (no download). Each file stores the raw
observations, their provenance, a SHA-256 checksum of the data arrays and a few reference
statistics computed here with NumPy, which the TypeScript tests use as an independent check.

    cd api && .venv/bin/python -m scripts.export_datasets
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import math

import numpy as np
import sklearn
from sklearn.calibration import calibration_curve
from sklearn.cluster import KMeans
from sklearn.datasets import load_breast_cancer, load_diabetes, load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

OUT = Path(__file__).resolve().parents[2] / "web" / "src" / "data" / "real"


def num(v: float) -> int | float:
    """Rounded value; whole numbers as int, so that Python and JavaScript serialize them alike."""
    r = round(float(v), 4)
    return int(r) if r.is_integer() else r


def checksum(arrays: dict[str, list]) -> str:
    """SHA-256 of the compact, key-sorted JSON of the data arrays (reproduced in TypeScript)."""
    blob = json.dumps(arrays, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()


def diabetes_bmi() -> dict:
    d = load_diabetes(scaled=False)
    bmi = d.data[:, d.feature_names.index("bmi")]
    y = d.target
    arrays = {"x": [num(v) for v in bmi], "y": [num(v) for v in y]}
    x = np.array(arrays["x"])
    t = np.array(arrays["y"])
    A = np.column_stack([x, np.ones_like(x)])
    (w, b), *_ = np.linalg.lstsq(A, t, rcond=None)
    H = 2 * A.T @ A / len(x)
    lam = np.linalg.eigvalsh(H)
    return {
        "id": "diabetes-bmi",
        "name": "Diabetes: disease progression vs BMI",
        "source": "Efron, Hastie, Johnstone & Tibshirani (2004), Least Angle Regression, Annals of Statistics 32(2). Copy bundled with scikit-learn (load_diabetes(scaled=False)).",
        "url": "https://www4.stat.ncsu.edu/~boos/var.select/diabetes.html",
        "license": "No explicit data licence is stated by the original source; redistributed in scikit-learn (BSD-3-Clause). Used here for teaching.",
        "exported_with": f"scikit-learn {sklearn.__version__}",
        "x_name": "bmi",
        "x_description": "Body mass index at baseline (kg/m²)",
        "y_name": "progression",
        "y_description": "Quantitative measure of disease progression one year after baseline (unitless score)",
        **arrays,
        "sha256": checksum(arrays),
        "reference": {
            "n": len(x),
            "mean_x": float(x.mean()),
            "mean_y": float(t.mean()),
            "w": float(w),
            "b": float(b),
            "mse": float(np.mean((A @ [w, b] - t) ** 2)),
            "hessian_eigenvalues": [float(v) for v in lam],
        },
    }


def iris() -> dict:
    d = load_iris()
    arrays = {"X": [[num(v) for v in row] for row in d.data], "species": [int(v) for v in d.target]}
    X = np.array(arrays["X"])
    return {
        "id": "iris",
        "name": "Iris flowers (Fisher, 1936)",
        "source": "R. A. Fisher (1936), The use of multiple measurements in taxonomic problems, Annals of Eugenics 7(2). Values as in Fisher's paper (and R); the UCI file differs in two entries. Copy bundled with scikit-learn (load_iris).",
        "url": "https://archive.ics.uci.edu/dataset/53/iris",
        "license": "CC BY 4.0 (UCI Machine Learning Repository)",
        "exported_with": f"scikit-learn {sklearn.__version__}",
        "feature_names": ["sepal length", "sepal width", "petal length", "petal width"],
        "unit": "cm",
        "species_names": [str(s) for s in d.target_names],
        **arrays,
        "sha256": checksum(arrays),
        "reference": {
            "n": len(X),
            "mean": [float(v) for v in X.mean(axis=0)],
            "std": [float(v) for v in X.std(axis=0)],
            # best inertia of sklearn.cluster.KMeans(3, n_init=20, random_state=0) on two features
            "kmeans3_inertia": {
                f"{a},{b}": float(KMeans(3, n_init=20, random_state=0).fit(X[:, [a, b]]).inertia_) for a, b in [(2, 3), (0, 1)]
            },
        },
    }


# ---------------------------------------------------------------- the browser's split, ported


def mulberry32(seed: int):
    """Port of web/src/lib/ml/random.ts (mulberry32): the same floats in [0, 1) for the same seed."""
    M = 0xFFFFFFFF
    a = seed & M

    def nxt() -> float:
        nonlocal a
        a = (a + 0x6D2B79F5) & M
        t = a
        t = ((t ^ (t >> 15)) * (t | 1)) & M
        t = (t ^ ((t + (((t ^ (t >> 7)) * (t | 61)) & M)) & M)) & M
        return ((t ^ (t >> 14)) & M) / 4294967296

    return nxt


def stratified_split(y: list[int], test_fraction: float, seed: int) -> tuple[list[int], list[int]]:
    """Port of web/src/lib/data/split.ts: per class (ascending), Fisher-Yates shuffle, first round(f * n_c) to test."""
    rnd = mulberry32(seed)
    train: list[int] = []
    test: list[int] = []
    for c in sorted(set(y)):
        idx = [i for i, v in enumerate(y) if v == c]
        for i in range(len(idx) - 1, 0, -1):
            j = math.floor(rnd() * (i + 1))
            idx[i], idx[j] = idx[j], idx[i]
        k = math.floor(test_fraction * len(idx) + 0.5)
        test += idx[:k]
        train += idx[k:]
    return sorted(train), sorted(test)


BC_FEATURES_2D = [0, 1]  # mean radius, mean texture
BC_SPLIT = {"seed": 0, "test_fraction": 0.2}


def breast_cancer() -> dict:
    d = load_breast_cancer()
    # Positive class = malignant (scikit-learn codes malignant as 0, benign as 1).
    arrays = {"X": [[num(v) for v in row] for row in d.data], "y": [int(1 - v) for v in d.target]}
    X = np.array(arrays["X"], dtype=float)
    y = np.array(arrays["y"])
    train, test = stratified_split(arrays["y"], BC_SPLIT["test_fraction"], BC_SPLIT["seed"])
    mu, sd = X[train].mean(axis=0), X[train].std(axis=0)  # fitted on the training rows only
    Z = (X - mu) / sd

    def fit(cols: list[int]) -> dict:
        C = 1.0
        m = LogisticRegression(C=C, tol=1e-12, max_iter=100000).fit(Z[np.ix_(train, cols)], y[train])
        p = m.predict_proba(Z[np.ix_(test, cols)])[:, 1]
        frac, mean_p = calibration_curve(y[test], p, n_bins=10, strategy="uniform")
        return {
            "features": cols,
            "C": C,
            "coef": [float(v) for v in m.coef_[0]],
            "intercept": float(m.intercept_[0]),
            "test_p": [float(v) for v in p],
            "test_accuracy": float(np.mean((p >= 0.5) == y[test])),
            "test_auc": float(roc_auc_score(y[test], p)),
            "test_brier": float(brier_score_loss(y[test], p)),
            "test_log_loss": float(log_loss(y[test], p)),
            "calibration": {"fraction_positive": [float(v) for v in frac], "mean_predicted": [float(v) for v in mean_p]},
        }

    return {
        "id": "breast-cancer-wisconsin",
        "name": "Breast Cancer Wisconsin (Diagnostic)",
        "source": "W. Wolberg, O. Mangasarian, N. Street, W. Street (1993), Breast Cancer Wisconsin (Diagnostic), UCI Machine Learning Repository, doi:10.24432/C5DW2B. Features computed from digitized images of fine-needle aspirates of breast masses (Street, Wolberg & Mangasarian, 1993). Copy bundled with scikit-learn (load_breast_cancer).",
        "url": "https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic",
        "license": "CC BY 4.0 (UCI Machine Learning Repository)",
        "exported_with": f"scikit-learn {sklearn.__version__}",
        "feature_names": [str(f) for f in d.feature_names],
        "class_names": ["benign", "malignant"],
        **arrays,
        "sha256": checksum(arrays),
        "reference": {
            "n": len(y),
            "positives": int(y.sum()),
            "mean": [float(v) for v in X.mean(axis=0)],
            "std": [float(v) for v in X.std(axis=0)],
            "split": {**BC_SPLIT, "test_idx": test, "train_mean": [float(v) for v in mu], "train_std": [float(v) for v in sd]},
            # scikit-learn LogisticRegression (lbfgs, L2, C = 1) on the standardized training rows
            "fit_2d": fit(BC_FEATURES_2D),
            "fit_all": fit(list(range(X.shape[1]))),
        },
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, data in [("diabetes-bmi.json", diabetes_bmi()), ("iris.json", iris()), ("breast-cancer.json", breast_cancer())]:
        (OUT / name).write_text(json.dumps(data, indent=None, separators=(",", ":")) + "\n")
        print(f"wrote {OUT / name} ({data['sha256'][:12]}…)")


if __name__ == "__main__":
    main()
