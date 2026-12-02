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

import numpy as np
import sklearn
from sklearn.cluster import KMeans
from sklearn.datasets import load_diabetes, load_iris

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


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, data in [("diabetes-bmi.json", diabetes_bmi()), ("iris.json", iris())]:
        (OUT / name).write_text(json.dumps(data, indent=None, separators=(",", ":")) + "\n")
        print(f"wrote {OUT / name} ({data['sha256'][:12]}…)")


if __name__ == "__main__":
    main()
