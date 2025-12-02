# Used to perform linear regression on a given dataset to test
# data pipeline effectiveness.

import numpy as np


class LinearRegressionScratch:
    def __init__(self, learning_rate=0.01, n_iterations=1000):
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.weights = None
        self.bias = None

    def predict(self, X):
        y_predicted = np.dot(X, self.weights) + self.bias
        return y_predicted

    def fit(self, X, Y):
        # In this context, 'features' refer to the individual measurable properties or
        # characteristics of the data points and 
        # 'samples' refer to the individual data points or observations in the dataset.
        # So, basically features are the columns and samples are the rows
        n_samples, n_features = X.shape
        self.weights = np.zeros(n_features)
        self.bias = 0

        # the gradient descent algorithm
        for _ in range(self.n_iterations):
            y_predicted = self.predict(X)


            dw = (1 / n_samples) * np.dot(X.T, (y_predicted - Y))
            db = (1 / n_samples) * np.sum(y_predicted - Y)

            # The gradient formulas come from calculus (derivatives of the MSE loss)

            # dw means derivative with respect to weights
            # db means derivative with respect to bias

            self.weights -= self.learning_rate * dw
            self.bias -= self.learning_rate * db

        
    def mse(self, y_true, y_pred):
        return np.mean((y_true - y_pred) ** 2)
    