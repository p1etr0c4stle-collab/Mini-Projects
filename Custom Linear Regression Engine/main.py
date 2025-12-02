import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

# fake data for demonstration
x = np.array([[1, 2], [2, 3], [3, 4], [4, 5]])
y = 2 * x[:, 0] + 3 + np.random.randn(4) * 0.5 # y = 2*feature1 + 3 + noise

class LinearRegressionScratch:
    def __init__(self, learning_rate=0.01, n_iterations=1000, l2=0.0):
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.weights = None
        self.bias = None
        self.l2 = l2  # L2 regularization parameter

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
        losses = []

        # the gradient descent algorithm
        for _ in range(self.n_iterations):
            y_predicted = self.predict(X)


            dw = (1 / n_samples) * np.dot(X.T, (y_predicted - Y))
            if self.l2 > 0:
                dw += (self.l2 / n_samples) * self.weights

            db = (1 / n_samples) * np.sum(y_predicted - Y)

            # The gradient formulas come from calculus (derivatives of the MSE loss)

            # dw means derivative with respect to weights
            # db means derivative with respect to bias

            self.weights -= self.learning_rate * dw
            self.bias -= self.learning_rate * db

            # Track loss
            loss = self.mse(Y, y_predicted)
            losses.append(loss)

        return losses

        
    def mse(self, y_true, y_pred):
        return np.mean((y_true - y_pred) ** 2)
    


# Compare with sklearn
sk_model = LinearRegression()
sk_model.fit(x, y)
y_pred_sklearn = sk_model.predict(x)

scratch_model = LinearRegressionScratch(learning_rate=0.01, n_iterations=1000, l2=0.1)
losses = scratch_model.fit(x, y)
y_pred_scratch = scratch_model.predict(x)

print("Sklearn MSE:", mean_squared_error(y, y_pred_sklearn))
print("Scratch MSE:", mean_squared_error(y, y_pred_scratch))

print("Custom weights:", scratch_model.weights)
print("Sklearn weights:", sk_model.coef_)
print("Custom bias:", scratch_model.bias)
print("Sklearn bias:", sk_model.intercept_)
print("MSE (Custom):", scratch_model.mse(y, y_pred_scratch))
print("MSE (Sklearn):", mean_squared_error(y, y_pred_sklearn))

