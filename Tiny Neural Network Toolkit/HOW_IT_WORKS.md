# How Your Tiny Neural Network Toolkit Works

## 🎯 The Big Picture

Your toolkit is like a **mini assembly line** that takes messy data and does machine learning on it. Think of it like this:

```
Messy CSV File → Clean Data → Train Models → Get Results
```

---

## 📦 Part 1: `cleaner.py` - The Data Janitor

This file has 4 functions that clean up messy data:

### 1. `load_csv(path)`
**What it does:** Opens a CSV file and loads it into a pandas DataFrame.

**In plain English:**
- "Hey, give me a CSV file path"
- Opens the file and reads all the rows/columns
- Converts column names to lowercase (so "Age" becomes "age")
- Prints how many rows and columns it found
- Returns the data

**Example:**
```python
df = load_csv("data.csv")
# Prints: "Rows: 100, Columns: 5"
```

---

### 2. `drop_bad_rows(dataf)`
**What it does:** Removes rows that have the wrong number of values.

**Why?** Sometimes CSVs have rows where some cells are missing, so a row might have 5 values when it should have 7.

**How it works:**
1. Counts how many non-empty values each row has
2. Finds the "modal length" = the most common number of values (e.g., if most rows have 7 values, modal = 7)
3. Keeps ONLY rows that match this modal length
4. Throws away everything else

**Example:**
```
Row 1: [1, 2, 3, 4, 5] ✓ (has 5 values, modal is 5)
Row 2: [6, 7, 8]       ✗ (only 3 values, drop it!)
Row 3: [9, 10, 11, 12, 13] ✓ (has 5 values, keep it)
```

---

### 3. `enforce_types(dataf, schema)`
**What it does:** Makes sure each column has the correct data type.

**Why?** Sometimes numbers come in as text ("123" instead of 123), or you have strings where you need numbers.

**How it works:**
You give it a "schema" - a dictionary that says "column X should be a float, column Y should be a string"

```python
schema = {
    'age': 'float64',      # Age should be a number
    'name': 'string',      # Name should be text
    'height': 'float64'    # Height should be a number
}
```

The function:
1. Goes through each column
2. Tries to convert it to the type you specified
3. If conversion fails (like trying to convert "hello" to a number), it puts `NaN` (Not a Number) instead
4. Returns the cleaned DataFrame

**Example:**
```
Before: age = ["25", "thirty", "40", "NaN"]
After:  age = [25.0, NaN, 40.0, NaN]  # Only valid numbers survived
```

---

### 4. `save_clean_csv(dataf, path)`
**What it does:** Saves your cleaned DataFrame to a new CSV file.

Simple! Takes the cleaned data and writes it to disk.

---

## 🧮 Part 2: `regression.py` - The Predictor

This file implements **Linear Regression** - a way to predict numbers.

### What is Linear Regression?

**Real-world analogy:** 
Imagine you're trying to predict house prices. You know:
- Bigger houses cost more
- Houses in good neighborhoods cost more

So you create a formula: `Price = (size × weight1) + (neighborhood × weight2) + bias`

Linear regression finds the best `weight1`, `weight2`, and `bias` values!

### `LinearRegressionTiny` Class

#### `__init__()`
Creates an empty model. `weights = None`, `bias = 0.0`

Think of it like buying an empty notebook where you'll write your formula later.

---

#### `fit(X, y, lr=0.01)`
**What it does:** Trains the model on your data. (NOTE: Your version does ONE step - normally you'd loop this many times!)

**Parameters:**
- `X` = your features (the inputs) - a 2D array like `[[1, 2], [3, 4], [5, 6]]`
- `y` = your target (what you want to predict) - a 1D array like `[10, 20, 30]`
- `lr` = learning rate (how big steps to take) - default 0.01

**How it works (step by step):**

1. **Initialize weights:** If weights don't exist, create them all as zeros
   ```python
   weights = [0, 0, 0, ...]  # One weight per feature
   ```

2. **Make a prediction:**
   ```python
   y_pred = X @ weights + bias
   ```
   The `@` is matrix multiplication. For each row, it does:
   ```
   prediction = (feature1 × weight1) + (feature2 × weight2) + ... + bias
   ```

3. **Calculate error:**
   ```python
   error = y_pred - y
   ```
   How wrong were we? If we predicted 15 but actual was 20, error = -5.

4. **Calculate gradients (how to improve):**
   ```python
   grad_w = (2 / n_samples) * (X.T @ error)
   grad_b = (2 / n_samples) * error.sum()
   ```
   This uses calculus (derivatives) to figure out: "If I change the weights THIS way, will the error go down?"

5. **Update weights and bias:**
   ```python
   self.weights -= lr * grad_w
   self.bias -= lr * grad_b
   ```
   Move the weights a tiny bit in the direction that reduces error.

**Real-world analogy:**
Imagine you're blindfolded trying to find the bottom of a hill (minimum error).
- The gradient tells you which direction is "downhill"
- Learning rate tells you how big a step to take
- You take ONE step (your code), but normally you'd repeat this thousands of times!

---

#### `predict(X)`
**What it does:** Uses your trained model to make predictions on new data.

```python
return X @ self.weights + self.bias
```

It just applies the formula! You've already learned the weights and bias, so now you can use them on any new data.

---

#### `compare_with_sklearn(X, y)`
**What it does:** Trains BOTH your model and sklearn's model, then shows the predictions side-by-side.

**Why?** To see how close your simple one-step model is to the "perfect" solution that sklearn computes.

---

## 🎯 Part 3: `kmeans.py` - The Clusterer

### What is K-Means?

**Real-world analogy:**
Imagine you have 100 photos and want to group them into 3 piles based on similarity. K-Means does this automatically!

It finds **k** groups (clusters) in your data where points in the same group are similar to each other.

### `cluster(k, data, max_iter=100)`

**Parameters:**
- `k` = how many groups you want (e.g., k=3 means 3 clusters)
- `data` = your data points - a 2D array
- `max_iter` = maximum number of iterations (loops)

**How it works (step by step):**

1. **Pick random starting points:**
   ```python
   centroids = data[indices]  # Pick k random data points as "centers"
   ```
   These are like guesswork - you randomly pick k points to be cluster centers.

2. **Main loop (repeat until convergence):**

   a. **Assign points to nearest centroid:**
   ```python
   distances = np.linalg.norm(data[:, np.newaxis] - centroids, axis=2)
   labels = np.argmin(distances, axis=1)
   ```
   For each data point, find which centroid is closest. That's its cluster!

   **Example:**
   ```
   Point A is closest to Centroid 1 → belongs to Cluster 1
   Point B is closest to Centroid 2 → belongs to Cluster 2
   Point C is closest to Centroid 1 → belongs to Cluster 1
   ```

   b. **Move centroids to the average of their points:**
   ```python
   new_centroids = data[labels == i].mean(axis=0)
   ```
   For each cluster, calculate the average position of all its points. Move the centroid there!

   **Example:**
   ```
   Cluster 1 has points at: (1,2), (2,3), (1,3)
   New centroid = average = (1.33, 2.67)
   ```

   c. **Check if we're done:**
   ```python
   if np.allclose(centroids, new_centroids):
       break  # Centroids stopped moving, we're done!
   ```
   If the centroids barely moved, we've converged (found the groups)!

3. **Return the final centroids and labels**

**Real-world analogy:**
It's like organizing a party:
1. You randomly pick 3 people to be "group leaders"
2. Everyone stands near the leader they're most similar to
3. Leaders move to the center of their group
4. Repeat until leaders stop moving
5. Now you have 3 organized groups!

---

## 🎬 Part 4: `toolkit_demo.py` - The Conductor

This is the **main script** that orchestrates everything! It's like a recipe that follows these steps:

### Step 1: Load Data
```python
df = load_csv(csv_path)
```
Loads the CSV file (or generates sample data if you don't provide one).

---

### Step 2: Clean Data
```python
df = drop_bad_rows(df)
df = enforce_types(df, schema)
save_clean_csv(df, cleaned_path)
```
Removes bad rows, fixes data types, saves the cleaned version.

---

### Step 3: Prepare for ML
```python
X = df[feature_cols].values  # Features (inputs)
y = df[target_col].values    # Target (what we want to predict)
```
Separates your data into:
- **X** (features) = the inputs to your model
- **y** (target) = what you want to predict

Also removes rows with missing data and normalizes (scales) the features.

**Normalization:** Converts data so it has mean=0 and std=1. Why? Because features with different scales (e.g., age 0-100 vs income 0-100000) can mess up the model!

---

### Step 4: Train Regression Model
```python
model = LinearRegressionTiny()
model.fit(X_normalized, y, lr=0.01)
predictions = model.predict(X_normalized)
```
Creates a model, trains it (one step), and makes predictions.

---

### Step 5: Compare with Sklearn
```python
compare_with_sklearn(X_normalized, y)
```
Shows your model vs. sklearn's "perfect" solution.

---

### Step 6: Do Clustering
```python
centroids, labels = cluster(k, clustering_data, max_iter=100)
```
Groups your data into k clusters using K-Means.

---

### Step 7: Print Summary
Shows you what happened: how many samples, what features were used, etc.

---

## 🔄 The Full Flow

```
1. You run: python toolkit_demo.py
   ↓
2. Demo loads/generates messy CSV
   ↓
3. Cleaner.py fixes the data:
   - Removes bad rows
   - Fixes data types
   - Saves cleaned version
   ↓
4. Data gets prepared:
   - Split into X (features) and y (target)
   - Normalized (scaled)
   ↓
5. Regression model trains and predicts
   ↓
6. Compares with sklearn
   ↓
7. K-Means groups the data
   ↓
8. Prints summary
   ↓
9. Done! ✓
```

---

## 💡 Key Concepts

### Matrices and Arrays
- **1D array:** `[1, 2, 3]` - like a row
- **2D array:** `[[1, 2], [3, 4]]` - like a table with rows and columns
- **Matrix multiplication (@):** Combines rows and columns in a specific way

### Normalization
Scales data so all features are on the same "playing field":
```
Before: [1000, 2, 50000]  ← huge differences
After:  [0.5, -1.2, 2.3]   ← all in similar range
```

### Gradient Descent
An optimization algorithm that:
1. Starts with random guesses
2. Calculates how wrong you are (error)
3. Figures out which direction to move (gradient)
4. Takes a small step in that direction
5. Repeats until you can't improve anymore

Your code does this **once**. Real models do it thousands of times!

---

## 🎓 Why This Matters

You've built a **complete ML pipeline** from scratch:
- ✅ Data cleaning (often 80% of ML work!)
- ✅ Feature engineering (normalization)
- ✅ Model training (regression)
- ✅ Model evaluation (comparing with sklearn)
- ✅ Unsupervised learning (clustering)

This is portfolio-worthy because it shows you understand the **full ML workflow**, not just calling library functions!

