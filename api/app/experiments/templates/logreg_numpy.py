import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

# Parameters
dataset = 0  # 0: two Gaussian classes (synthetic), 1: Breast Cancer Wisconsin (mean radius, mean texture)
seed = 0
n_samples = 200  # synthetic data only
class_sep = 2.0  # synthetic data only: distance between the class means
test_size = 0.25
learning_rate = 0.5
epochs = 100
l2 = 0.0
threshold = 0.5

if dataset == 0:  # x | y ~ N(+-class_sep/2 * (1, 1)/sqrt(2), I), equal class sizes
    rng = np.random.default_rng(seed)
    y = np.repeat([0, 1], [n_samples - n_samples // 2, n_samples // 2])
    X = rng.normal(size=(n_samples, 2)) + np.where(y[:, None] == 1, 0.5, -0.5) * class_sep / np.sqrt(2)
else:
    data = load_breast_cancer()
    X = data.data[:, [0, 1]]  # mean radius, mean texture
    y = 1 - data.target  # 1 = malignant (scikit-learn stores malignant as 0)
n_features = X.shape[1]  # @step data

# Stratified split: the test rows are not touched until the end
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, stratify=y, random_state=seed)  # @step split

# Standardize with statistics of the training rows only (no information from the test set)
mu = X_train.mean(axis=0)  # @step scale
sd = X_train.std(axis=0)  # @step scale
X_train = (X_train - mu) / sd  # @step scale
X_test = (X_test - mu) / sd  # @step scale
n_train = len(y_train)

# Model: p(y = 1 | x) = sigmoid(w . x + b)
w, b = np.zeros(n_features), 0.0  # @step init

for epoch in range(epochs):
    z = X_train @ w + b  # logits (log-odds)  # @step forward
    p = 1 / (1 + np.exp(-z))  # @step forward
    # cross-entropy, written as softplus(z) - y z so that it never takes log(0)
    loss = np.mean(np.logaddexp(0, z) - y_train * z) + 0.5 * l2 * (w @ w)  # @step loss
    dw = X_train.T @ (p - y_train) / n_train + l2 * w  # @step gradient
    db = np.mean(p - y_train)  # @step gradient
    w = w - learning_rate * dw  # @step update
    b = b - learning_rate * db  # @step update

# In the loop, loss is computed before each update; evaluate the final (w, b)
z = X_train @ w + b  # @step evaluate
loss = np.mean(np.logaddexp(0, z) - y_train * z) + 0.5 * l2 * (w @ w)  # @step evaluate

# Held-out test rows: probabilities, decisions at the threshold, confusion counts
p_test = 1 / (1 + np.exp(-(X_test @ w + b)))  # @step test
y_pred = (p_test >= threshold).astype(int)  # @step test
tp = int(np.sum((y_pred == 1) & (y_test == 1)))  # @step test
fp = int(np.sum((y_pred == 1) & (y_test == 0)))  # @step test
fn = int(np.sum((y_pred == 0) & (y_test == 1)))  # @step test
tn = int(np.sum((y_pred == 0) & (y_test == 0)))  # @step test
accuracy = (tp + tn) / len(y_test)  # @step test

print(f"after {epochs} epochs: w = {np.round(w, 4)}, b = {b:.4f}, training loss = {loss:.4f}")
print(f"test: accuracy = {accuracy:.3f}, confusion [[tn fp] [fn tp]] = [[{tn} {fp}] [{fn} {tp}]]")
