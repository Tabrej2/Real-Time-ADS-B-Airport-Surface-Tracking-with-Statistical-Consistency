"""Tiny MLP for log(alpha) regression."""
import numpy as np

from ..utils import set_seed


class TinyMLP:
    def __init__(self, in_dim: int, hidden: int = 16, seed: int = 0):
        set_seed(seed)
        self.W1 = 0.1 * np.random.randn(in_dim, hidden)
        self.b1 = np.zeros(hidden)
        self.W2 = 0.1 * np.random.randn(hidden, 1)
        self.b2 = np.zeros(1)

    @staticmethod
    def relu(x):
        return np.maximum(0.0, x)

    def forward(self, X):
        h = self.relu(X @ self.W1 + self.b1)
        y = h @ self.W2 + self.b2
        return y.squeeze(-1)

    def fit(self, X, y, lr: float = 1e-2, epochs: int = 200):
        n = X.shape[0]
        for _ in range(epochs):
            z1 = X @ self.W1 + self.b1
            h1 = self.relu(z1)
            yhat = (h1 @ self.W2 + self.b2).reshape(-1)
            dy = (2.0 / n) * (yhat - y)
            dW2 = h1.T @ dy.reshape(-1, 1)
            db2 = dy.sum()
            dh1 = dy.reshape(-1, 1) @ self.W2.T
            dz1 = dh1 * (z1 > 0.0)
            dW1 = X.T @ dz1
            db1 = dz1.sum(axis=0)
            self.W1 -= lr * dW1
            self.b1 -= lr * db1
            self.W2 -= lr * dW2
            self.b2 -= lr * np.array([db2])

    def predict_log_alpha(self, feat):
        return float(self.forward(feat.reshape(1, -1))[0])
