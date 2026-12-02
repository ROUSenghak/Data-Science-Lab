import numpy as np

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

rng = np.random.default_rng(seed)
if dataset == 0:  # XOR: four blobs at (+-1.5, +-1.5); class 1 for the blobs with x1 * x2 > 0
    blob = np.arange(n_samples) % 4
    X = np.array([[1.5, 1.5], [-1.5, -1.5], [-1.5, 1.5], [1.5, -1.5]])[blob] + rng.normal(0, noise + 0.2, size=(n_samples, 2))
    y = (blob < 2).astype(int)
elif dataset == 1:  # two interleaved half-circles, centred
    y = np.arange(n_samples) % 2
    t = rng.uniform(0, np.pi, size=n_samples)
    X = np.where(y[:, None] == 0, np.c_[np.cos(t), np.sin(t)], np.c_[1 - np.cos(t), 0.5 - np.sin(t)]) - [0.5, 0.25] + rng.normal(0, noise, size=(n_samples, 2))
else:  # two concentric circles, radii 1.6 and 0.7
    y = np.arange(n_samples) % 2
    t = rng.uniform(0, 2 * np.pi, size=n_samples)
    X = np.where(y == 0, 1.6, 0.7)[:, None] * np.c_[np.cos(t), np.sin(t)] + rng.normal(0, noise, size=(n_samples, 2))
n_features = X.shape[1]  # @step data

# Parameters of the two layers: W1 (d x H), b1 (H), W2 (H), b2
rng_init = np.random.default_rng(seed + 1)
W1 = rng_init.normal(0, init_scale / np.sqrt(n_features), size=(n_features, hidden))  # @step init
b1 = np.zeros(hidden)  # @step init
W2 = rng_init.normal(0, init_scale / np.sqrt(hidden), size=hidden)  # @step init
b2 = 0.0  # @step init

for epoch in range(epochs):
    # forward: hidden layer, then output layer
    Z1 = X @ W1 + b1  # pre-activations (n x H)  # @step hidden
    A1 = np.tanh(Z1) if activation == 0 else np.maximum(Z1, 0)  # @step hidden
    z = A1 @ W2 + b2  # output logits (n)  # @step output
    p = 1 / (1 + np.exp(-z))  # @step output
    loss = np.mean(np.logaddexp(0, z) - y * z)  # cross-entropy  # @step loss
    # backward: the chain rule, from the loss back to the first layer
    dz = (p - y) / n_samples  # dL/dz  # @step backward_output
    dW2 = A1.T @ dz  # @step backward_output
    db2 = np.sum(dz)  # @step backward_output
    dA1 = np.outer(dz, W2)  # dL/dA1 (n x H)  # @step backward_hidden
    dZ1 = dA1 * ((1 - A1**2) if activation == 0 else (Z1 > 0))  # times phi'(Z1)  # @step backward_hidden
    dW1 = X.T @ dZ1  # @step backward_hidden
    db1 = dZ1.sum(axis=0)  # @step backward_hidden
    W1 = W1 - learning_rate * dW1  # @step update
    b1 = b1 - learning_rate * db1  # @step update
    W2 = W2 - learning_rate * dW2  # @step update
    b2 = b2 - learning_rate * db2  # @step update

# Loss and accuracy of the trained network (the loop's loss belongs to the parameters before each update)
Z1 = X @ W1 + b1  # @step evaluate
A1 = np.tanh(Z1) if activation == 0 else np.maximum(Z1, 0)  # @step evaluate
z = A1 @ W2 + b2  # @step evaluate
p = 1 / (1 + np.exp(-z))  # @step evaluate
loss = np.mean(np.logaddexp(0, z) - y * z)  # @step evaluate
accuracy = np.mean((p >= 0.5) == y)  # @step evaluate

print(f"after {epochs} epochs: loss = {loss:.4f}, training accuracy = {accuracy:.3f}")
print("hidden units never active (dead):", int(np.sum(np.all(Z1 <= 0, axis=0))) if activation == 1 else "n/a for tanh")
