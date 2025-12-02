import numpy as np
from sklearn.linear_model import LinearRegression as SklearnLR

class LinearRegressionTiny:
    def __init__(self):
        self.weights = None
        self.bias = 0.0

    def fit(self, X, y, lr=0.01):
        n_samples, n_features = X.shape

        if self.weights is None:
            self.weights = np.zeros(n_features)

        # predictions
        y_pred = X @ self.weights + self.bias

        error = y_pred - y

        # gradients
        grad_w = (2 / n_samples) * (X.T @ error)
        grad_b = (2 / n_samples) * error.sum()

        # update
        self.weights -= lr * grad_w
        self.bias -= lr * grad_b

    def predict(self, X):
        return X @ self.weights + self.bias

    def __repr__(self):
        return f"LinearRegressionTiny(weights={self.weights}, bias={self.bias})"



def compare_with_sklearn(X, y):
    """Fit your model (one-step GD).
    Fit sklearn’s LinearRegression.
    Print the predictions side-by-side."""

    my_model = LinearRegressionTiny()
    my_model.fit(X, y)
    my_preds = my_model.predict(X)

    # sklearn model
    skl_model = SklearnLR()
    skl_model.fit(X, y)
    skl_preds = skl_model.predict(X)

    # compare
    print("Your model predictions (after ONE GD step):")
    print(my_preds)

    print("\nSklearn predictions (closed form solution):")
    print(skl_preds)

    # optional: differences
    diff = skl_preds - my_preds
    print("\nDifference:")
    print(diff)