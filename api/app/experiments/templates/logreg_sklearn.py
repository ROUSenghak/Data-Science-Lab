import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Parameters
dataset = 0  # 0: two Gaussian classes (synthetic), 1: Breast Cancer Wisconsin
seed = 0
n_samples = 200  # synthetic data only
class_sep = 2.0  # synthetic data only: distance between the class means
test_size = 0.25
all_features = 0  # Breast Cancer only: 1 = all 30 features, 0 = mean radius and mean texture
C = 1.0  # inverse regularization strength: minimizes C * sum(cross-entropy) + 0.5 * |w|^2
threshold = 0.5

# Same data and split as the NumPy example
if dataset == 0:
    rng = np.random.default_rng(seed)
    y = np.repeat([0, 1], [n_samples - n_samples // 2, n_samples // 2])
    X = rng.normal(size=(n_samples, 2)) + np.where(y[:, None] == 1, 0.5, -0.5) * class_sep / np.sqrt(2)
else:
    data = load_breast_cancer()
    X = data.data if all_features == 1 else data.data[:, [0, 1]]
    y = 1 - data.target  # 1 = malignant
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, stratify=y, random_state=seed)  # @step split

# StandardScaler learns mean and std from the training rows only, then transforms both parts
scaler = StandardScaler()  # @step scale
X_train = scaler.fit_transform(X_train)  # @step scale
X_test = scaler.transform(X_test)  # @step scale

model = LogisticRegression(C=C)  # L2 penalty, lbfgs solver  # @step model
model.fit(X_train, y_train)  # @step fit
w, b = model.coef_[0], model.intercept_[0]  # @step fit

p_test = model.predict_proba(X_test)[:, 1]  # @step test
y_pred = (p_test >= threshold).astype(int)  # @step test
tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()  # @step test
accuracy = (tp + tn) / len(y_test)  # @step test
auc = roc_auc_score(y_test, p_test)  # @step test

# Independent check with our own NumPy code: at the optimum the gradient of
# (1/n) sum(cross-entropy) + |w|^2 / (2 C n) is (close to) zero
n_train = len(y_train)  # @step check
p_train = 1 / (1 + np.exp(-(X_train @ w + b)))  # @step check
grad_w = X_train.T @ (p_train - y_train) / n_train + w / (C * n_train)  # @step check
grad_b = np.mean(p_train - y_train)  # @step check

print(f"scikit-learn: coef_ = {np.round(w, 4)}, intercept_ = {b:.4f}, n_iter_ = {model.n_iter_[0]}")
print(f"test: accuracy = {accuracy:.3f}, AUC = {auc:.4f}; max |gradient| at the solution = {max(np.abs(grad_w).max(), abs(grad_b)):.2e}")
