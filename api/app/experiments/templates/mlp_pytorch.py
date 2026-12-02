import numpy as np
import torch
from torch import nn

# Parameters
dataset = 0  # 0: XOR, 1: two moons, 2: two circles
seed = 0
n_samples = 200
noise = 0.3
hidden = 4  # units in the hidden layer
activation = 0  # 0: tanh, 1: ReLU
init_scale = 1.0  # weights ~ N(0, (init_scale / sqrt(fan_in))^2); 0 = all-zero start
learning_rate = 1.0
epochs = 100

# Same data and the same initial weights as the NumPy example
rng = np.random.default_rng(seed)
if dataset == 0:
    blob = np.arange(n_samples) % 4
    X_np = np.array([[1.5, 1.5], [-1.5, -1.5], [-1.5, 1.5], [1.5, -1.5]])[blob] + rng.normal(0, noise + 0.2, size=(n_samples, 2))
    y_np = (blob < 2).astype(int)
elif dataset == 1:
    y_np = np.arange(n_samples) % 2
    t = rng.uniform(0, np.pi, size=n_samples)
    X_np = np.where(y_np[:, None] == 0, np.c_[np.cos(t), np.sin(t)], np.c_[1 - np.cos(t), 0.5 - np.sin(t)]) - [0.5, 0.25] + rng.normal(0, noise, size=(n_samples, 2))
else:
    y_np = np.arange(n_samples) % 2
    t = rng.uniform(0, 2 * np.pi, size=n_samples)
    X_np = np.where(y_np == 0, 1.6, 0.7)[:, None] * np.c_[np.cos(t), np.sin(t)] + rng.normal(0, noise, size=(n_samples, 2))
X = torch.tensor(X_np, dtype=torch.float32)  # @step data
y = torch.tensor(y_np, dtype=torch.float32).unsqueeze(1)  # @step data

torch.manual_seed(seed)
model = nn.Sequential(nn.Linear(2, hidden), nn.Tanh() if activation == 0 else nn.ReLU(), nn.Linear(hidden, 1))
rng_init = np.random.default_rng(seed + 1)
W1 = rng_init.normal(0, init_scale / np.sqrt(2), size=(2, hidden))
W2 = rng_init.normal(0, init_scale / np.sqrt(hidden), size=hidden)
with torch.no_grad():  # nn.Linear stores weights as (out, in): the transpose of W1
    model[0].weight.copy_(torch.tensor(W1.T))  # @step init
    model[0].bias.zero_()  # @step init
    model[2].weight.copy_(torch.tensor(W2[None, :]))  # @step init
    model[2].bias.zero_()  # @step init
loss_fn = nn.BCEWithLogitsLoss()
optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)

for epoch in range(epochs):
    optimizer.zero_grad()  # @step zero_grad
    z = model(X)  # logits (n, 1); autograd records the graph  # @step forward
    p = torch.sigmoid(z.detach())  # probabilities, for inspection only  # @step forward
    loss = loss_fn(z, y)  # @step loss
    loss.backward()  # backpropagation through both layers  # @step backward
    optimizer.step()  # @step update

with torch.no_grad():
    z = model(X)  # @step evaluate
    loss = loss_fn(z, y)  # @step evaluate
    accuracy = ((torch.sigmoid(z) >= 0.5).float() == y).float().mean().item()  # @step evaluate

print(f"after {epochs} epochs: loss = {loss.item():.4f}, training accuracy = {accuracy:.3f}")
