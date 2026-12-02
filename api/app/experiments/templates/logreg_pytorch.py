import numpy as np
import torch
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from torch import nn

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

# Same data, split and standardization as the NumPy example
if dataset == 0:
    rng = np.random.default_rng(seed)
    y = np.repeat([0, 1], [n_samples - n_samples // 2, n_samples // 2])
    X = rng.normal(size=(n_samples, 2)) + np.where(y[:, None] == 1, 0.5, -0.5) * class_sep / np.sqrt(2)
else:
    data = load_breast_cancer()
    X = data.data[:, [0, 1]]  # mean radius, mean texture
    y = 1 - data.target  # 1 = malignant
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, stratify=y, random_state=seed)  # @step split
mu, sd = X_train.mean(axis=0), X_train.std(axis=0)  # training rows only  # @step split
Xt = torch.tensor((X_train - mu) / sd, dtype=torch.float32)  # @step tensors
yt = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1)  # shape (n, 1)  # @step tensors
Xt_test = torch.tensor((X_test - mu) / sd, dtype=torch.float32)  # training statistics  # @step tensors

torch.manual_seed(seed)
model = nn.Linear(in_features=2, out_features=1)
with torch.no_grad():
    model.weight.zero_()  # @step init
    model.bias.zero_()  # @step init
loss_fn = nn.BCEWithLogitsLoss()  # sigmoid and cross-entropy in one numerically stable function
# weight decay l2 on the weights only, so the intercept is not penalized (as in the NumPy version)
optimizer = torch.optim.SGD([{"params": [model.weight], "weight_decay": l2}, {"params": [model.bias], "weight_decay": 0.0}], lr=learning_rate)

for epoch in range(epochs):
    optimizer.zero_grad()  # @step zero_grad
    z = model(Xt)  # logits, shape (n, 1)  # @step forward
    p = torch.sigmoid(z.detach())  # probabilities, for inspection only  # @step forward
    loss = loss_fn(z, yt)  # data term only  # @step loss
    objective = loss.item() + 0.5 * l2 * model.weight.detach().pow(2).sum().item()  # @step loss
    loss.backward()  # @step backward
    optimizer.step()  # theta <- theta - lr * (grad + l2 * w)  # @step update

with torch.no_grad():
    z = model(Xt)  # @step evaluate
    objective = loss_fn(z, yt).item() + 0.5 * l2 * model.weight.pow(2).sum().item()  # @step evaluate
    p_test = torch.sigmoid(model(Xt_test)).squeeze(1).numpy()  # @step test
y_pred = (p_test >= threshold).astype(int)  # @step test
tp = int(np.sum((y_pred == 1) & (y_test == 1)))  # @step test
fp = int(np.sum((y_pred == 1) & (y_test == 0)))  # @step test
fn = int(np.sum((y_pred == 0) & (y_test == 1)))  # @step test
tn = int(np.sum((y_pred == 0) & (y_test == 0)))  # @step test
accuracy = (tp + tn) / len(y_test)  # @step test

print(f"after {epochs} epochs: w = {model.weight.detach().numpy().round(4)}, b = {model.bias.item():.4f}, objective = {objective:.4f}")
print(f"test: accuracy = {accuracy:.3f}, confusion [[tn fp] [fn tp]] = [[{tn} {fp}] [{fn} {tp}]]")
