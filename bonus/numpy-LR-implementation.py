import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error


class LinearRegressionGD:
  def __init__(self, lr=0.1, n_iters=1000):
    self.lr = lr
    self.n_iters = n_iters
    self.weights = None
    self.bias = 0.0

  def fit(self, X, y):
    n_samples, n_features = X.shape
    self.weights = np.zeros(n_features)
    self.bias = 0.0

    for _ in range(self.n_iters):
      y_pred = X @ self.weights + self.bias
      error = y_pred - y

      dw = (2 / n_samples) * (X.T @ error)
      db = (2 / n_samples) * np.sum(error)

      self.weights -= self.lr * dw
      self.bias -= self.lr * db

  def predict(self, X):
    return X @ self.weights + self.bias


rng = np.random.default_rng(42)
X = rng.normal(size=(200, 2))
y = 3.0 * X[:, 0] - 2.0 * X[:, 1] + 5.0 + rng.normal(scale=0.5, size=200)

my_model = LinearRegressionGD(lr=0.1, n_iters=1000)
my_model.fit(X, y)

sk_model = LinearRegression()
sk_model.fit(X, y)

my_preds = my_model.predict(X)
sk_preds = sk_model.predict(X)

print(
    f"NumPy   -> weights: {np.round(my_model.weights, 4)}, bias:"
    f" {my_model.bias:.4f}, MSE: {mean_squared_error(y, my_preds):.4f}"
)
print(
    f"Sklearn -> weights: {np.round(sk_model.coef_, 4)}, bias:"
    f" {sk_model.intercept_:.4f}, MSE: {mean_squared_error(y, sk_preds):.4f}"
)